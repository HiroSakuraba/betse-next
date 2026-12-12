"""Milestone 5: Zero-eval() JAX-Compiled Gene Regulatory Networks (GRN) & SBML Importer.

Replaces BETSE's 13 runtime eval() calls (betse/science/chemistry/networks.py:2840-3293)
with typed Pydantic reaction schemas compiled into pure JAX tensors, plus a safe
SBML Level 2/3 XML parser using xml.etree.ElementTree (zero eval/exec).
"""

from __future__ import annotations

from typing import Literal, NamedTuple
import xml.etree.ElementTree as ET
import jax
import jax.numpy as jnp
import numpy as np
from pydantic import BaseModel, Field, PositiveFloat

jax.config.update("jax_enable_x64", True)

from betse_next.config import SimulationConfig
from betse_next.mesh import TissueMesh
from betse_next.physics import (
    ControlParams,
    MeshArrays,
    SimState,
    default_controls,
    initialize_state,
    mesh_to_jax,
    step_state,
)


class SpeciesSpec(BaseModel):
    """A single intracellular/morphogen chemical species in a compiled GRN."""

    id: str
    init_conc: float = Field(0.1, ge=0.0, description="Initial concentration [a.u. or mM]")
    k_deg: float = Field(0.05, ge=0.0, description="First-order degradation rate [1/s]")
    D_gj: float = Field(1.0e-10, ge=0.0, description="Intercellular GJ diffusivity [m^2/s]")
    # Optional feedback from gene expression back onto membrane ion permeability Dm
    dm_feedback_ion_idx: int | None = Field(
        None, description="Ion index modulated by this species (0=Na, 1=K, 2=Cl)"
    )
    dm_feedback_gain: float = Field(
        0.0, description="Multiplicative Dm shift per unit species concentration"
    )


class HillRegulation(BaseModel):
    """Hill activation or repression term from a regulator species."""

    regulator_id: str
    mode: Literal["activate", "repress"] = "activate"
    K_half: PositiveFloat = Field(0.5)
    hill_n: PositiveFloat = Field(2.0)


class VoltageRegulation(BaseModel):
    """Transmembrane voltage (Vmem) transcriptional gating term."""

    mode: Literal["depolarize_activates", "hyperpolarize_activates"] = "depolarize_activates"
    v_half_mV: float = Field(-40.0)
    v_slope_mV: PositiveFloat = Field(10.0)


class ReactionSpec(BaseModel):
    """Compiled production/conversion reaction with Hill + Vmem gating (zero eval())."""

    id: str
    target_species_id: str
    v_max: float = Field(0.15, ge=0.0, description="Max production rate [conc/s]")
    stoichiometry: float = Field(1.0, description="Stoichiometric coefficient on target species")
    regulators: tuple[HillRegulation, ...] = ()
    voltage_gate: VoltageRegulation | None = None


class ReactionNetworkConfig(BaseModel):
    """Complete typed GRN specification compiled into JAX arrays."""

    name: str = "custom_grn"
    species: tuple[SpeciesSpec, ...]
    reactions: tuple[ReactionSpec, ...]


class CompiledGRN(NamedTuple):
    """Pure JAX PyTree representation of a compiled reaction network."""

    n_species: int
    n_reactions: int
    init_conc: jnp.ndarray        # (S,)
    k_deg: jnp.ndarray            # (S,)
    D_gj: jnp.ndarray             # (S,)
    dm_ion_idx: tuple[int, ...]   # length S (-1 if unused)
    dm_gain: jnp.ndarray          # (S,)
    # Reaction matrices
    rxn_target: jnp.ndarray       # (R,) int32 species index
    rxn_vmax: jnp.ndarray         # (R,)
    rxn_stoich: jnp.ndarray       # (R,)
    # Dense Hill regulation matrices (R, S)
    reg_mask: jnp.ndarray         # (R, S) 1.0 if species s regulates reaction r
    reg_is_act: jnp.ndarray       # (R, S) 1.0 if activator, 0.0 if repressor
    reg_K: jnp.ndarray            # (R, S) K_half
    reg_n: jnp.ndarray            # (R, S) Hill exponent
    # Voltage regulation per reaction (R,)
    v_has_gate: jnp.ndarray       # (R,) bool
    v_depol_act: jnp.ndarray      # (R,) bool (True if depolarization activates)
    v_half_v: jnp.ndarray         # (R,) [V]
    v_slope_v: jnp.ndarray        # (R,) [V]


def compile_grn(net: ReactionNetworkConfig) -> CompiledGRN:
    """Compile a Pydantic ReactionNetworkConfig into pure JAX arrays (zero eval())."""
    S = len(net.species)
    R = len(net.reactions)
    sp_idx = {sp.id: i for i, sp in enumerate(net.species)}

    init_conc = np.array([sp.init_conc for sp in net.species], dtype=np.float64)
    k_deg = np.array([sp.k_deg for sp in net.species], dtype=np.float64)
    D_gj = np.array([sp.D_gj for sp in net.species], dtype=np.float64)
    dm_ion_idx = tuple(-1 if sp.dm_feedback_ion_idx is None else int(sp.dm_feedback_ion_idx) for sp in net.species)
    dm_gain = np.array([sp.dm_feedback_gain for sp in net.species], dtype=np.float64)

    rxn_target = np.zeros(R, dtype=np.int32)
    rxn_vmax = np.zeros(R, dtype=np.float64)
    rxn_stoich = np.zeros(R, dtype=np.float64)

    reg_mask = np.zeros((R, S), dtype=np.float64)
    reg_is_act = np.zeros((R, S), dtype=np.float64)
    reg_K = np.ones((R, S), dtype=np.float64)
    reg_n = np.ones((R, S), dtype=np.float64)

    v_has_gate = np.zeros(R, dtype=bool)
    v_depol_act = np.ones(R, dtype=bool)
    v_half_v = np.full(R, -0.04, dtype=np.float64)
    v_slope_v = np.full(R, 0.01, dtype=np.float64)

    for r_i, rxn in enumerate(net.reactions):
        if rxn.target_species_id not in sp_idx:
            raise ValueError(f"Unknown target species '{rxn.target_species_id}' in reaction '{rxn.id}'")
        rxn_target[r_i] = sp_idx[rxn.target_species_id]
        rxn_vmax[r_i] = rxn.v_max
        rxn_stoich[r_i] = rxn.stoichiometry

        for reg in rxn.regulators:
            if reg.regulator_id not in sp_idx:
                raise ValueError(f"Unknown regulator '{reg.regulator_id}' in reaction '{rxn.id}'")
            s_i = sp_idx[reg.regulator_id]
            reg_mask[r_i, s_i] = 1.0
            reg_is_act[r_i, s_i] = 1.0 if reg.mode == "activate" else 0.0
            reg_K[r_i, s_i] = reg.K_half
            reg_n[r_i, s_i] = reg.hill_n

        if rxn.voltage_gate is not None:
            v_has_gate[r_i] = True
            v_depol_act[r_i] = rxn.voltage_gate.mode == "depolarize_activates"
            v_half_v[r_i] = rxn.voltage_gate.v_half_mV * 1e-3
            v_slope_v[r_i] = rxn.voltage_gate.v_slope_mV * 1e-3

    return CompiledGRN(
        n_species=S,
        n_reactions=R,
        init_conc=jnp.asarray(init_conc),
        k_deg=jnp.asarray(k_deg),
        D_gj=jnp.asarray(D_gj),
        dm_ion_idx=dm_ion_idx,
        dm_gain=jnp.asarray(dm_gain),
        rxn_target=jnp.asarray(rxn_target),
        rxn_vmax=jnp.asarray(rxn_vmax),
        rxn_stoich=jnp.asarray(rxn_stoich),
        reg_mask=jnp.asarray(reg_mask),
        reg_is_act=jnp.asarray(reg_is_act),
        reg_K=jnp.asarray(reg_K),
        reg_n=jnp.asarray(reg_n),
        v_has_gate=jnp.asarray(v_has_gate),
        v_depol_act=jnp.asarray(v_depol_act),
        v_half_v=jnp.asarray(v_half_v),
        v_slope_v=jnp.asarray(v_slope_v),
    )


def step_compiled_grn(
    conc: jnp.ndarray,
    vm: jnp.ndarray,
    gj_open: jnp.ndarray,
    mesh_arr: MeshArrays,
    grn: CompiledGRN,
    dt: float,
    gj_surface: float = 5.0e-8,
    gj_len: float = 26.0e-9,
) -> jnp.ndarray:
    """Advance compiled GRN concentrations (S, N) by dt with Hill, Vmem, and GJ diffusion."""
    S, N = conc.shape
    c_pos = jnp.maximum(conc, 1e-12)  # (S, N)

    # Evaluate Hill factor for every (R, S, N)
    # c_rsn: (1, S, N), K: (R, S, 1), n: (R, S, 1)
    c_rsn = c_pos[None, :, :]
    K_rs1 = grn.reg_K[:, :, None]
    n_rs1 = grn.reg_n[:, :, None]
    c_pow = jnp.power(c_rsn, n_rs1)
    K_pow = jnp.power(K_rs1, n_rs1)

    act_term = c_pow / (K_pow + c_pow + 1e-18)
    rep_term = K_pow / (K_pow + c_pow + 1e-18)
    hill_val = jnp.where(grn.reg_is_act[:, :, None] > 0.5, act_term, rep_term)
    # Unmasked entries contribute neutral factor 1.0 to product
    factor = jnp.where(grn.reg_mask[:, :, None] > 0.5, hill_val, 1.0)
    hill_prod = jnp.prod(factor, axis=1)  # (R, N)

    # Voltage gating per reaction (R, N)
    z_v = (vm[None, :] - grn.v_half_v[:, None]) / grn.v_slope_v[:, None]
    sig_depol = jax.nn.sigmoid(z_v)
    sig_hyper = jax.nn.sigmoid(-z_v)
    v_factor = jnp.where(
        grn.v_has_gate[:, None],
        jnp.where(grn.v_depol_act[:, None], sig_depol, sig_hyper),
        1.0,
    )

    # Production rates (R, N) scattered into species (S, N)
    rates = grn.rxn_vmax[:, None] * grn.rxn_stoich[:, None] * hill_prod * v_factor
    dc_dt = jnp.zeros((S, N), dtype=jnp.float64)
    dc_dt = dc_dt.at[grn.rxn_target].add(rates)

    # First-order degradation
    dc_dt = dc_dt - grn.k_deg[:, None] * c_pos

    # Intercellular gap-junction diffusion across DEC edges
    if mesh_arr.edge_src.shape[0] > 0:
        c_src = c_pos[:, mesh_arr.edge_src]
        c_dst = c_pos[:, mesh_arr.edge_dst]
        # Conductance factor [m/s * m^2 / m^3 = 1/s]
        coeff = (
            grn.D_gj[:, None]
            * (gj_surface * gj_open[None, :] * mesh_arr.edge_area[None, :])
            / gj_len
        )
        flux = coeff * (c_dst - c_src)  # (S, E) [mol/s]
        dc_dt = dc_dt.at[:, mesh_arr.edge_src].add(flux / mesh_arr.cell_vol[None, mesh_arr.edge_src])
        dc_dt = dc_dt.at[:, mesh_arr.edge_dst].add(-flux / mesh_arr.cell_vol[None, mesh_arr.edge_dst])

    return jnp.maximum(c_pos + dt * dc_dt, 0.0)


def grn_feedback_dm_scale(
    conc: jnp.ndarray,
    grn: CompiledGRN,
    base_dm_scale: jnp.ndarray,
) -> jnp.ndarray:
    """Compute ion-channel Dm modulation from GRN species expression (closed-loop feedback)."""
    dm_scale = base_dm_scale
    for s_i, ion_idx in enumerate(grn.dm_ion_idx):
        if ion_idx >= 0:
            gain = grn.dm_gain[s_i]
            mult = jnp.maximum(0.1, 1.0 + gain * conc[s_i])
            dm_scale = dm_scale.at[ion_idx].set(dm_scale[ion_idx] * mult)
    return dm_scale


def run_coupled_grn_simulation(
    cfg: SimulationConfig,
    mesh: TissueMesh,
    net: ReactionNetworkConfig,
    n_steps: int = 200,
    controls: ControlParams | None = None,
    init_state: SimState | None = None,
    init_grn: jnp.ndarray | None = None,
) -> tuple[SimState, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Run fully JAX-differentiable closed-loop Bioelectric <-> Compiled GRN simulation.

    Returns (final_state, final_grn_conc, vmem_traj (T, N), grn_traj (T, S, N)).
    """
    compiled = compile_grn(net)
    mesh_arr = mesh_to_jax(mesh)
    state0 = initialize_state(cfg, mesh) if init_state is None else init_state
    ctrl0 = default_controls(cfg, mesh) if controls is None else controls
    grn0 = (
        jnp.broadcast_to(compiled.init_conc[:, None], (compiled.n_species, mesh.n_cells)).copy()
        if init_grn is None
        else init_grn
    )
    dt = cfg.solver.dt

    def _scan_step(carry, _):
        st, gc = carry
        mod_dm = grn_feedback_dm_scale(gc, compiled, ctrl0.dm_scale)
        step_ctrl = ControlParams(
            dm_scale=mod_dm,
            pump_block=ctrl0.pump_block,
            gj_block=ctrl0.gj_block,
            v_clamp_i=ctrl0.v_clamp_i,
        )
        st_next = step_state(st, mesh_arr, step_ctrl, cfg, dt=dt)
        gc_next = step_compiled_grn(
            gc,
            st_next.vm,
            st_next.gj_open,
            mesh_arr,
            compiled,
            dt=dt,
            gj_surface=cfg.gj.gj_surface,
            gj_len=cfg.gj.gj_len,
        )
        return (st_next, gc_next), (st_next.vm, gc_next)

    (final_st, final_gc), (vm_traj, grn_traj) = jax.lax.scan(
        _scan_step, (state0, grn0), None, length=n_steps
    )
    return final_st, final_gc, vm_traj, grn_traj


def load_sbml_network(sbml_xml: str) -> ReactionNetworkConfig:
    """Safely parse a standard SBML Level 2/3 XML document into ReactionNetworkConfig.

    Uses xml.etree.ElementTree (zero eval/exec). Reads <listOfSpecies>, <listOfReactions>,
    products, modifiers (Hill activation/repression), and <listOfLocalParameters>
    (v_max, k_deg, K_half, hill_n, v_half_mV).
    """
    root = ET.fromstring(sbml_xml)

    def _strip_ns(tag: str) -> str:
        return tag.split("}", 1)[-1] if "}" in tag else tag

    def _find_child(elem: ET.Element, name: str) -> ET.Element | None:
        for ch in elem:
            if _strip_ns(ch.tag) == name:
                return ch
        return None

    def _find_children(elem: ET.Element, name: str) -> list[ET.Element]:
        return [ch for ch in elem if _strip_ns(ch.tag) == name]

    model = _find_child(root, "model")
    if model is None:
        raise ValueError("Invalid SBML XML: missing <model> element.")
    model_name = model.attrib.get("id") or model.attrib.get("name") or "sbml_network"

    # Parse species
    species_list: list[SpeciesSpec] = []
    los = _find_child(model, "listOfSpecies")
    if los is not None:
        for sp_el in _find_children(los, "species"):
            sid = sp_el.attrib["id"]
            init_c = float(sp_el.attrib.get("initialConcentration", sp_el.attrib.get("initialAmount", "0.1")))
            k_deg = float(sp_el.attrib.get("k_deg", "0.05"))
            d_gj = float(sp_el.attrib.get("D_gj", "1.0e-10"))
            species_list.append(SpeciesSpec(id=sid, init_conc=init_c, k_deg=k_deg, D_gj=d_gj))

    if not species_list:
        raise ValueError("Invalid SBML XML: no <species> entries found.")

    # Parse reactions
    reactions_list: list[ReactionSpec] = []
    lor = _find_child(model, "listOfReactions")
    if lor is not None:
        for r_el in _find_children(lor, "reaction"):
            rid = r_el.attrib.get("id", f"rxn_{len(reactions_list)}")
            # Extract local parameters from kineticLaw if present
            params: dict[str, float] = {}
            kl = _find_child(r_el, "kineticLaw")
            if kl is not None:
                for p_container in ("listOfLocalParameters", "listOfParameters"):
                    lp = _find_child(kl, p_container)
                    if lp is not None:
                        for p_el in lp:
                            if _strip_ns(p_el.tag) in ("localParameter", "parameter"):
                                pid = p_el.attrib.get("id") or p_el.attrib.get("name")
                                if pid and "value" in p_el.attrib:
                                    params[pid] = float(p_el.attrib["value"])

            # Modifiers -> Hill regulators
            regs: list[HillRegulation] = []
            lom = _find_child(r_el, "listOfModifiers")
            if lom is not None:
                for m_el in _find_children(lom, "modifierSpeciesReference"):
                    mod_sp = m_el.attrib["species"]
                    sbo = m_el.attrib.get("sboTerm", "")
                    role = m_el.attrib.get("role", "activate")
                    # SBO:0000020 = inhibitor / repressor
                    mode: Literal["activate", "repress"] = (
                        "repress" if (sbo == "SBO:0000020" or role == "repress") else "activate"
                    )
                    regs.append(
                        HillRegulation(
                            regulator_id=mod_sp,
                            mode=mode,
                            K_half=params.get("K_half", 0.5),
                            hill_n=params.get("hill_n", 2.0),
                        )
                    )

            # Optional voltage regulation parameter
            v_gate: VoltageRegulation | None = None
            if "v_half_mV" in params:
                v_mode: Literal["depolarize_activates", "hyperpolarize_activates"] = (
                    "hyperpolarize_activates" if params.get("v_hyper", 0.0) > 0.5 else "depolarize_activates"
                )
                v_gate = VoltageRegulation(
                    mode=v_mode,
                    v_half_mV=params["v_half_mV"],
                    v_slope_mV=params.get("v_slope_mV", 10.0),
                )

            # Products -> target species
            lop = _find_child(r_el, "listOfProducts")
            if lop is not None:
                for pr_el in _find_children(lop, "speciesReference"):
                    target_sp = pr_el.attrib["species"]
                    stoich = float(pr_el.attrib.get("stoichiometry", "1.0"))
                    reactions_list.append(
                        ReactionSpec(
                            id=rid,
                            target_species_id=target_sp,
                            v_max=params.get("v_max", 0.15),
                            stoichiometry=stoich,
                            regulators=tuple(regs),
                            voltage_gate=v_gate,
                        )
                    )

    return ReactionNetworkConfig(
        name=model_name,
        species=tuple(species_list),
        reactions=tuple(reactions_list),
    )


def planarian_ap_polarity_grn() -> ReactionNetworkConfig:
    """Built-in Planarian Anterior-Posterior (Notum / Beta-Catenin) bioelectric toggle switch.

    - Depolarization activates Anterior/Head morphogen (Notum), which represses Beta-Catenin
      and feeds back positively onto Na+ permeability.
    - Hyperpolarization activates Posterior/Tail morphogen (BetaCatenin), which represses Notum
      and reinforces K+ permeability.
    """
    return ReactionNetworkConfig(
        name="planarian_ap_polarity",
        species=(
            SpeciesSpec(
                id="Notum", init_conc=0.2, k_deg=0.15, D_gj=2.0e-10,
                dm_feedback_ion_idx=0, dm_feedback_gain=0.6,
            ),
            SpeciesSpec(
                id="BetaCatenin", init_conc=0.2, k_deg=0.15, D_gj=2.0e-10,
                dm_feedback_ion_idx=1, dm_feedback_gain=0.4,
            ),
        ),
        reactions=(
            ReactionSpec(
                id="notum_prod",
                target_species_id="Notum",
                v_max=0.45,
                regulators=(HillRegulation(regulator_id="BetaCatenin", mode="repress", K_half=0.5, hill_n=2.0),),
                voltage_gate=VoltageRegulation(mode="depolarize_activates", v_half_mV=-45.0, v_slope_mV=10.0),
            ),
            ReactionSpec(
                id="bcat_prod",
                target_species_id="BetaCatenin",
                v_max=0.45,
                regulators=(HillRegulation(regulator_id="Notum", mode="repress", K_half=0.5, hill_n=2.0),),
                voltage_gate=VoltageRegulation(mode="hyperpolarize_activates", v_half_mV=-45.0, v_slope_mV=10.0),
            ),
        ),
    )


def repressilator_bioelectric_grn() -> ReactionNetworkConfig:
    """3-gene cyclic repressilator (G1 -| G2 -| G3 -| G1) with GJ coupling."""
    return ReactionNetworkConfig(
        name="repressilator_bioelectric",
        species=(
            SpeciesSpec(id="G1", init_conc=0.8, k_deg=0.25, D_gj=1.5e-10, dm_feedback_ion_idx=0, dm_feedback_gain=0.35),
            SpeciesSpec(id="G2", init_conc=0.1, k_deg=0.25, D_gj=1.5e-10),
            SpeciesSpec(id="G3", init_conc=0.1, k_deg=0.25, D_gj=1.5e-10),
        ),
        reactions=(
            ReactionSpec(id="r1", target_species_id="G1", v_max=0.9, regulators=(HillRegulation(regulator_id="G3", mode="repress", K_half=0.4, hill_n=3.0),)),
            ReactionSpec(id="r2", target_species_id="G2", v_max=0.9, regulators=(HillRegulation(regulator_id="G1", mode="repress", K_half=0.4, hill_n=3.0),)),
            ReactionSpec(id="r3", target_species_id="G3", v_max=0.9, regulators=(HillRegulation(regulator_id="G2", mode="repress", K_half=0.4, hill_n=3.0),)),
        ),
    )
