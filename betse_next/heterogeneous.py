"""Heterogeneous Multi-Cell-Type Tissue Builder on a Shared DEC Mesh & ECM.

Supports mixing arbitrary presets (e.g., M1 Patch-seq neurons + Cx43/Kir4.1 astrocytes +
uncoupled OPC progenitors, or depolarized tumor islands inside healthy epithelium) with:
- Exact per-cell passive Dm, Na+/K+-ATPase rate, and voltage-gated Nav/Kv/Kir densities
- Homotypic vs. heterotypic gap-junction coupling matrix (e.g., Cx43 astrocyte syncytia
  coupled to astrocytes, Cx36 interneurons coupled to interneurons, zero direct GJ between
  neurons and astrocytes so they interact via shared extracellular [K+]o and Phi_env)
- Per-cell-type telemetry aggregation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence
import jax.numpy as jnp
import numpy as np

from betse_next.atlas_importer import get_mini_atlas_preset, load_mini_atlas_presets
from betse_next.channels import init_channel_state
from betse_next.config import (
    ChannelConfig,
    ECMConfig,
    GapJunctionConfig,
    IonConfig,
    PhysicalConstants,
    PumpConfig,
    SimulationConfig,
    SolverConfig,
)
from betse_next.mesh import TissueMesh
from betse_next.physics import ControlParams, SimState, compute_vmem
from betse_next.presets import AnimalPresetMetadata, get_animal_preset, list_animal_presets


@dataclass
class HeterogeneousTissue:
    """Compiled heterogeneous multi-cell-type tissue ready for run_simulation."""

    mesh: TissueMesh
    cell_types: tuple[str, ...]
    presets_used: dict[str, AnimalPresetMetadata]
    config: SimulationConfig
    controls: ControlParams
    init_state: SimState


def _resolve_preset(
    name: str,
    custom_catalog: Mapping[str, AnimalPresetMetadata] | None = None,
) -> AnimalPresetMetadata:
    if custom_catalog and name in custom_catalog:
        return custom_catalog[name]
    if name in list_animal_presets():
        return get_animal_preset(name)  # type: ignore[arg-type]
    mini = load_mini_atlas_presets()
    key = name.strip().lower()
    if key in mini or f"m1_{key}" in mini:
        return get_mini_atlas_preset(name)
    raise ValueError(f"Unknown preset '{name}' for heterogeneous tissue.")


def _default_edge_coupling(
    type_a: str,
    type_b: str,
    preset_a: AnimalPresetMetadata,
    preset_b: AnimalPresetMetadata,
    ref_gj_surface: float,
) -> float:
    """Biological default homotypic/heterotypic gap-junction coupling factor in [0, 1]."""
    ga = preset_a.config.gj.gj_surface if preset_a.config.gj.enabled else 0.0
    gb = preset_b.config.gj.gj_surface if preset_b.config.gj.enabled else 0.0
    if ga <= 0.0 or gb <= 0.0 or ref_gj_surface <= 0.0:
        return 0.0

    def _class(t: str) -> str:
        tl = t.lower()
        if "astro" in tl:
            return "astro"
        if "opc" in tl or "progenitor" in tl:
            return "opc"
        if tl.startswith("m1_") or "neuron" in tl or "excitable" in tl:
            return "neuron"
        if "cancer" in tl:
            return "cancer"
        return "epithelium"

    ca, cb = _class(type_a), _class(type_b)
    if ca == "opc" or cb == "opc":
        return 0.0
    # Neurons and astrocytes do NOT form direct gap junctions; they interact via shared ECM
    if {ca, cb} == {"neuron", "astro"}:
        return 0.0
    # Homotypic coupling uses geometric mean normalized to ref_gj_surface
    base = float(np.sqrt(ga * gb) / ref_gj_surface)
    if ca != cb:
        # Reduced heterotypic coupling (e.g., cancer island vs healthy epithelium)
        base *= 0.25
    return float(np.clip(base, 0.0, 2.5))


def build_heterogeneous_tissue(
    mesh: TissueMesh,
    cell_type_assignments: Sequence[str],
    coupling_matrix: Mapping[tuple[str, str], float] | None = None,
    custom_catalog: Mapping[str, AnimalPresetMetadata] | None = None,
    enable_ecm: bool = True,
    dt: float = 2.0e-3,
    substeps: int = 4,
    total_time: float = 1.0,
) -> HeterogeneousTissue:
    """Compile per-cell presets onto a shared DEC mesh with homotypic/heterotypic GJs."""
    n_cells = mesh.n_cells
    if len(cell_type_assignments) != n_cells:
        raise ValueError(
            f"cell_type_assignments length ({len(cell_type_assignments)}) != mesh.n_cells ({n_cells})"
        )

    unique_types = sorted(set(cell_type_assignments))
    presets_used = {t: _resolve_preset(t, custom_catalog) for t in unique_types}

    # Reference shared config parameters (mean T, cm, bath, reference Dm/pump/channel max)
    first_cfg = presets_used[unique_types[0]].config
    n_ions = len(first_cfg.ions.names)
    ref_T = float(np.mean([p.config.constants.T for p in presets_used.values()]))
    ref_cm = float(np.mean([p.config.constants.cm for p in presets_used.values()]))
    ref_c_env = tuple(
        float(np.mean([p.config.ions.c_env_init[i] for p in presets_used.values()]))
        for i in range(n_ions)
    )
    ref_Dm = tuple(
        max(1.0e-18, float(np.mean([p.config.ions.Dm[i] for p in presets_used.values()])))
        if first_cfg.ions.mobile_mask[i]
        else 0.0
        for i in range(n_ions)
    )
    ref_pump = max(1.0e-8, float(np.mean([p.config.pump.alpha_NaK for p in presets_used.values()])))
    ref_nav = max(
        1.0e-18,
        max(
            (p.config.channels.nav1p2_max_Dm if p.config.channels.enable_nav1p2 else 0.0)
            for p in presets_used.values()
        ),
    )
    ref_kv = max(
        1.0e-18,
        max(
            (p.config.channels.kv1p2_max_Dm if p.config.channels.enable_kv1p2 else 0.0)
            for p in presets_used.values()
        ),
    )
    ref_kir = max(
        1.0e-18,
        max(
            (p.config.channels.kir2p1_max_Dm if p.config.channels.enable_kir2p1 else 0.0)
            for p in presets_used.values()
        ),
    )
    any_nav = any(p.config.channels.enable_nav1p2 for p in presets_used.values())
    any_kv = any(p.config.channels.enable_kv1p2 for p in presets_used.values())
    any_kir = any(p.config.channels.enable_kir2p1 for p in presets_used.values())

    ref_gj_surface = max(
        1.0e-8,
        max(
            (p.config.gj.gj_surface if p.config.gj.enabled else 0.0)
            for p in presets_used.values()
        ),
    )

    shared_cfg = SimulationConfig(
        name="heterogeneous_" + "_".join(unique_types[:3]),
        constants=PhysicalConstants(T=ref_T, cm=ref_cm),
        ions=IonConfig(
            names=first_cfg.ions.names,
            valences=first_cfg.ions.valences,
            c_cell_init=first_cfg.ions.c_cell_init,
            c_env_init=ref_c_env,
            Dm=ref_Dm,
            D_gj=first_cfg.ions.D_gj,
            mobile_mask=first_cfg.ions.mobile_mask,
        ),
        pump=PumpConfig(enabled=True, alpha_NaK=ref_pump),
        channels=ChannelConfig(
            enable_nav1p2=any_nav,
            nav1p2_max_Dm=ref_nav,
            enable_kv1p2=any_kv,
            kv1p2_max_Dm=ref_kv,
            enable_kir2p1=any_kir,
            kir2p1_max_Dm=ref_kir,
        ),
        ecm=ECMConfig(enabled=enable_ecm),
        gj=GapJunctionConfig(enabled=True, gj_surface=ref_gj_surface),
        solver=SolverConfig(dt=dt, substeps=substeps, total_time=total_time),
    )

    # Assemble per-cell arrays
    dm_scale = np.ones((n_ions, n_cells), dtype=np.float64)
    pump_block = np.ones(n_cells, dtype=np.float64)
    nav_scale = np.zeros(n_cells, dtype=np.float64)
    kv_scale = np.zeros(n_cells, dtype=np.float64)
    kir_scale = np.zeros(n_cells, dtype=np.float64)
    c_cells_init = np.zeros((n_ions, n_cells), dtype=np.float64)
    c_env_init = np.broadcast_to(
        np.asarray(ref_c_env, dtype=np.float64)[:, None], (n_ions, n_cells)
    ).copy()

    for idx, tname in enumerate(cell_type_assignments):
        pcfg = presets_used[tname].config
        for ion_i in range(n_ions):
            c_cells_init[ion_i, idx] = pcfg.ions.c_cell_init[ion_i]
            if ref_Dm[ion_i] > 0.0:
                dm_scale[ion_i, idx] = pcfg.ions.Dm[ion_i] / ref_Dm[ion_i]
        pump_block[idx] = (pcfg.pump.alpha_NaK / ref_pump) if pcfg.pump.enabled else 0.0
        nav_scale[idx] = (pcfg.channels.nav1p2_max_Dm / ref_nav) if pcfg.channels.enable_nav1p2 else 0.0
        kv_scale[idx] = (pcfg.channels.kv1p2_max_Dm / ref_kv) if pcfg.channels.enable_kv1p2 else 0.0
        kir_scale[idx] = (pcfg.channels.kir2p1_max_Dm / ref_kir) if pcfg.channels.enable_kir2p1 else 0.0

    # Assemble per-edge homotypic/heterotypic GJ coupling
    gj_block = np.zeros(mesh.n_edges, dtype=np.float64)
    for e_i, (s, d) in enumerate(zip(mesh.edge_src, mesh.edge_dst)):
        ta, tb = cell_type_assignments[int(s)], cell_type_assignments[int(d)]
        if coupling_matrix is not None:
            if (ta, tb) in coupling_matrix:
                gj_block[e_i] = float(coupling_matrix[(ta, tb)])
            elif (tb, ta) in coupling_matrix:
                gj_block[e_i] = float(coupling_matrix[(tb, ta)])
            else:
                gj_block[e_i] = _default_edge_coupling(
                    ta, tb, presets_used[ta], presets_used[tb], ref_gj_surface
                )
        else:
            gj_block[e_i] = _default_edge_coupling(
                ta, tb, presets_used[ta], presets_used[tb], ref_gj_surface
            )

    controls = ControlParams(
        dm_scale=jnp.asarray(dm_scale),
        pump_block=jnp.asarray(pump_block),
        gj_block=jnp.asarray(gj_block),
        v_clamp_i=jnp.zeros((n_cells,), dtype=jnp.float64),
        nav_scale=jnp.asarray(nav_scale),
        kv_scale=jnp.asarray(kv_scale),
        kir_scale=jnp.asarray(kir_scale),
    )

    zs = jnp.asarray(shared_cfg.ions.valences, dtype=jnp.float64)
    c_cells_j = jnp.asarray(c_cells_init)
    phi_env_j = jnp.zeros((n_cells,), dtype=jnp.float64)
    vm0 = compute_vmem(
        c_cells_j,
        zs,
        jnp.asarray(mesh.cell_vol),
        jnp.asarray(mesh.cell_sa),
        shared_cfg.constants.F,
        shared_cfg.constants.cm,
        phi_env=phi_env_j,
    )
    init_state = SimState(
        c_cells=c_cells_j,
        c_env=jnp.asarray(c_env_init),
        vm=vm0,
        phi_env=phi_env_j,
        gj_open=jnp.asarray(np.where(gj_block > 0.0, 1.0, 0.0), dtype=jnp.float64),
        channels=init_channel_state(vm0),
        grn=jnp.full((2, n_cells), 0.1, dtype=jnp.float64),
        t=jnp.array(0.0, dtype=jnp.float64),
    )

    return HeterogeneousTissue(
        mesh=mesh,
        cell_types=tuple(cell_type_assignments),
        presets_used=presets_used,
        config=shared_cfg,
        controls=controls,
        init_state=init_state,
    )


def build_cortical_neuroglial_tissue(
    mesh: TissueMesh,
    astrocyte_fraction: float = 0.30,
    pvalb_fraction: float = 0.20,
    opc_fraction: float = 0.10,
    seed: int = 42,
) -> HeterogeneousTissue:
    """Build a mixed mouse M1 neuro-glial syncytium on a shared DEC mesh & ECM.

    Mixes:
    - `m1_it` (glutamatergic pyramidal neurons, remainder fraction)
    - `m1_pvalb` (fast-spiking interneurons with homotypic Cx36 coupling)
    - `mouse_astrocyte` (Kir4.1 + Cx43 homotypic syncytium, no GJ to neurons)
    - `mouse_opc_progenitor` (uncoupled glial progenitors)
    """
    rng = np.random.default_rng(seed)
    n = mesh.n_cells
    u = rng.random(n)
    assignments: list[str] = []
    for val in u:
        if val < astrocyte_fraction:
            assignments.append("mouse_astrocyte")
        elif val < astrocyte_fraction + pvalb_fraction:
            assignments.append("m1_pvalb")
        elif val < astrocyte_fraction + pvalb_fraction + opc_fraction:
            assignments.append("mouse_opc_progenitor")
        else:
            assignments.append("m1_it")
    return build_heterogeneous_tissue(mesh, assignments, enable_ecm=True)


def build_tumor_in_epithelium(
    mesh: TissueMesh,
    tumor_radius_fraction: float = 0.38,
) -> HeterogeneousTissue:
    """Embed a depolarized `cancer_depolarized` island inside `mammalian_epithelium`."""
    r_max = float(np.max(np.linalg.norm(mesh.cell_xy, axis=1)))
    r_cut = tumor_radius_fraction * r_max
    assignments = [
        "cancer_depolarized" if np.linalg.norm(xy) <= r_cut else "mammalian_epithelium"
        for xy in mesh.cell_xy
    ]
    return build_heterogeneous_tissue(mesh, assignments, enable_ecm=True, dt=4.0e-3, substeps=2)


def summarize_by_cell_type(
    het: HeterogeneousTissue,
    vmem_final: np.ndarray,
    c_env_final: np.ndarray | None = None,
) -> dict[str, dict[str, float]]:
    """Aggregate final Vmem [mV] and extracellular [K+]o [mM] grouped by cell type."""
    vm_mV = np.asarray(vmem_final, dtype=np.float64) * 1e3
    types_arr = np.array(het.cell_types)
    out: dict[str, dict[str, float]] = {}
    for tname in sorted(set(het.cell_types)):
        mask = types_arr == tname
        entry = {
            "count": int(mask.sum()),
            "mean_vmem_mV": float(np.mean(vm_mV[mask])),
            "min_vmem_mV": float(np.min(vm_mV[mask])),
            "max_vmem_mV": float(np.max(vm_mV[mask])),
        }
        if c_env_final is not None and c_env_final.shape[0] >= 2:
            entry["mean_Ko_mM"] = float(np.mean(np.asarray(c_env_final[1])[mask]))
        out[tname] = entry
    return out
