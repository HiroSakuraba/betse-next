"""JAX-differentiable bioelectric physics kernels matching BETSE's exact equations.

Equations implemented and validated against betsee/betse:
1. Goldman-Hodgkin-Katz (GHK) electrodiffusion flux (betse/science/sim_toolbox.py:18)
2. Na+/K+-ATPase thermodynamic pump (betse/science/sim_toolbox.py:71)
3. Harris (1983) voltage-gated gap junctions (betse/science/channels/gap_junction.py:67)
4. Hodgkin-Huxley Nav1.2, Kv1.2, Kir2.1 channels (betse/science/channels/vg_na.py, vg_k.py)
5. Sparse matrix-free CG Extracellular Space (ECM) Poisson & electrodiffusion coupling
6. Capacitive transmembrane voltage Vmem = rho_surf / cm - Phi_env
7. Compiled voltage-coupled GRN toggle switch (zero eval())
"""

from __future__ import annotations

from typing import NamedTuple
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from betse_next.channels import ChannelState, init_channel_state, step_channels
from betse_next.config import SimulationConfig
from betse_next.mesh import TissueMesh


class SimState(NamedTuple):
    """Pure functional JAX PyTree holding the complete bioelectric tissue state."""

    c_cells: jnp.ndarray      # (n_ions, N) intracellular concentrations [mol/m^3 == mM]
    c_env: jnp.ndarray        # (n_ions, N) extracellular concentrations [mol/m^3 == mM]
    vm: jnp.ndarray           # (N,) transmembrane voltage Vmem [V]
    phi_env: jnp.ndarray      # (N,) extracellular electric potential Phi_env [V]
    gj_open: jnp.ndarray      # (E,) fractional gap-junction openness [0, 1]
    channels: ChannelState    # Hodgkin-Huxley Nav1.2, Kv1.2, Kir2.1 gating states
    grn: jnp.ndarray          # (2, N) morphogen concentrations [A, B]
    t: jnp.ndarray            # scalar simulation time [s]


class MeshArrays(NamedTuple):
    """JAX-ready static geometry arrays extracted from TissueMesh."""

    cell_vol: jnp.ndarray     # (N,)
    cell_sa: jnp.ndarray      # (N,)
    edge_src: jnp.ndarray     # (E,) int32
    edge_dst: jnp.ndarray     # (E,) int32
    edge_len: jnp.ndarray     # (E,)
    edge_area: jnp.ndarray    # (E,)
    is_boundary: jnp.ndarray  # (N,) bool
    junction_contact: jnp.ndarray | None = None  # (E,) living membrane contact


class ControlParams(NamedTuple):
    """Differentiable spatial control parameters (per-cell/per-edge perturbations)."""

    dm_scale: jnp.ndarray     # (n_ions, N) multiplicative membrane permeability scale
    pump_block: jnp.ndarray   # (N,) Na+/K+-ATPase activity multiplier (1.0 = unblocked)
    gj_block: jnp.ndarray     # (E,) gap junction openness multiplier (1.0 = open, 0.0 = cut/blocked)
    v_clamp_i: jnp.ndarray    # (N,) optional external injected current density [A/m^2]
    nav_scale: jnp.ndarray | None = None  # optional (N,) per-cell Nav1.2 conductance multiplier
    kv_scale: jnp.ndarray | None = None   # optional (N,) per-cell Kv1.2 conductance multiplier
    kir_scale: jnp.ndarray | None = None  # optional (N,) per-cell Kir2.1 conductance multiplier


def mesh_to_jax(mesh: TissueMesh) -> MeshArrays:
    contact = getattr(mesh, "junction_contact", None)
    return MeshArrays(
        cell_vol=jnp.asarray(mesh.cell_vol, dtype=jnp.float64),
        cell_sa=jnp.asarray(mesh.cell_sa, dtype=jnp.float64),
        edge_src=jnp.asarray(mesh.edge_src, dtype=jnp.int32),
        edge_dst=jnp.asarray(mesh.edge_dst, dtype=jnp.int32),
        edge_len=jnp.asarray(mesh.edge_len, dtype=jnp.float64),
        edge_area=jnp.asarray(mesh.edge_area, dtype=jnp.float64),
        is_boundary=jnp.asarray(mesh.is_boundary, dtype=jnp.bool_),
        junction_contact=None if contact is None else jnp.asarray(contact, dtype=jnp.bool_),
    )


def default_controls(cfg: SimulationConfig, mesh: TissueMesh) -> ControlParams:
    n_ions = len(cfg.ions.names)
    n_cells = mesh.n_cells
    n_edges = mesh.n_edges
    return ControlParams(
        dm_scale=jnp.ones((n_ions, n_cells), dtype=jnp.float64),
        pump_block=jnp.ones((n_cells,), dtype=jnp.float64),
        gj_block=jnp.ones((n_edges,), dtype=jnp.float64),
        v_clamp_i=jnp.zeros((n_cells,), dtype=jnp.float64),
    )


def electroflux_ghk(
    cA: jnp.ndarray,
    cB: jnp.ndarray,
    Dc: jnp.ndarray,
    d: float | jnp.ndarray,
    zc: float | jnp.ndarray,
    vBA: jnp.ndarray,
    T: float,
    F: float,
    R: float,
    rho: float | jnp.ndarray = 1.0,
) -> jnp.ndarray:
    """Smooth, JAX-differentiable Goldman-Hodgkin-Katz electrodiffusion flux [mol/(m^2·s)]."""
    alpha = (zc * vBA * F) / (R * T)
    small = jnp.abs(alpha) < 1.0e-5
    alpha_safe = jnp.where(small, 1.0, alpha)
    exp_neg_alpha = jnp.exp(-alpha_safe)
    deno = -jnp.expm1(-alpha_safe)

    flux_general = -((Dc * alpha_safe) / d) * ((cB - cA * exp_neg_alpha) / deno)
    flux_small = -(Dc / d) * (
        (cB - cA) + 0.5 * alpha * (cB + cA) + (alpha * alpha / 12.0) * (cB - cA)
    )
    return jnp.where(small, flux_small, flux_general) * rho


def pump_nak_atp(
    cNai: jnp.ndarray,
    cNao: jnp.ndarray,
    cKi: jnp.ndarray,
    cKo: jnp.ndarray,
    vm: jnp.ndarray,
    cfg: SimulationConfig,
    block: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Thermodynamic Na+/K+-ATPase pump flux [mol/(m^2·s)] matching BETSE pumpNaKATP."""
    p = cfg.pump
    c = cfg.constants

    Q_num = (p.cADP * 1e-3) * (p.cPi * 1e-3) * ((cNao * 1e-3) ** 3) * ((cKi * 1e-3) ** 2)
    Q_den = (p.cATP * 1e-3) * ((cNai * 1e-3) ** 3) * ((cKo * 1e-3) ** 2)
    Q_den_safe = jnp.maximum(Q_den, 1.0e-15)
    Q = Q_num / Q_den_safe

    Keq = jnp.exp(-(p.deltaGATP / (c.R * c.T) - (c.F * vm) / (c.R * c.T)))

    na_r = (cNai / p.KmNK_Na) ** 3
    k_r = (cKo / p.KmNK_K) ** 2
    atp_r = p.cATP / p.KmNK_ATP
    fwd_co = (na_r * k_r * atp_r) / ((1.0 + na_r) * (1.0 + k_r) * (1.0 + atp_r))

    f_Na = -3.0 * block * p.alpha_NaK * fwd_co * (1.0 - Q / Keq)
    f_K = -(2.0 / 3.0) * f_Na
    return f_Na, f_K


def compute_vmem(
    c_cells: jnp.ndarray,
    zs: jnp.ndarray,
    cell_vol: jnp.ndarray,
    cell_sa: jnp.ndarray,
    F: float,
    cm: float,
    phi_env: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Capacitive transmembrane potential Vmem [V] = rho_surf / cm - Phi_env."""
    rho_cells = F * jnp.sum(zs[:, None] * c_cells, axis=0)
    rho_surf = rho_cells * (cell_vol / cell_sa)
    vm = rho_surf / cm
    if phi_env is not None:
        vm = vm - phi_env
    return vm


def harris_gj_step(
    gj_open: jnp.ndarray,
    vgj: jnp.ndarray,
    gj_block: jnp.ndarray,
    dt: float,
    cfg: SimulationConfig,
) -> jnp.ndarray:
    """Implicit-Euler Harris (1983) gap-junction voltage gating matching BETSE gap_junction.py."""
    g = cfg.gj
    if not g.voltage_sensitive:
        return gj_block

    v1_mV = 1.0e3 * jnp.sqrt(vgj * vgj + 1.0e-18)
    alpha = g.lamb * jnp.exp(-g.A1 * (v1_mV - g.gj_vthresh))
    beta_raw = g.lamb * jnp.exp(g.A2 * (v1_mV - g.gj_vthresh))
    beta = beta_raw / (1.0 + 50.0 * beta_raw)

    dt_ms = dt * 1.0e3
    open_next = (gj_open + dt_ms * (alpha + beta * g.gj_min)) / (1.0 + (alpha + beta) * dt_ms)
    return gj_block * open_next


def initialize_state(cfg: SimulationConfig, mesh: TissueMesh) -> SimState:
    """Initialize cellular/ECM ion concentrations, Vmem, GJs, HH channels, and GRN."""
    n_cells = mesh.n_cells
    n_edges = mesh.n_edges
    c_cells = jnp.broadcast_to(
        jnp.asarray(cfg.ions.c_cell_init, dtype=jnp.float64)[:, None],
        (len(cfg.ions.names), n_cells),
    ).copy()
    c_env = jnp.broadcast_to(
        jnp.asarray(cfg.ions.c_env_init, dtype=jnp.float64)[:, None],
        (len(cfg.ions.names), n_cells),
    ).copy()
    zs = jnp.asarray(cfg.ions.valences, dtype=jnp.float64)
    phi_env = jnp.zeros((n_cells,), dtype=jnp.float64)
    vm = compute_vmem(
        c_cells,
        zs,
        jnp.asarray(mesh.cell_vol, dtype=jnp.float64),
        jnp.asarray(mesh.cell_sa, dtype=jnp.float64),
        cfg.constants.F,
        cfg.constants.cm,
        phi_env=phi_env,
    )
    gj_open = jnp.ones((n_edges,), dtype=jnp.float64)
    contact = getattr(mesh, "junction_contact", None)
    if contact is not None:
        gj_open = jnp.where(contact, gj_open, 0.0)
    ch_state = init_channel_state(vm)
    grn = jnp.full((2, n_cells), 0.1, dtype=jnp.float64)
    return SimState(
        c_cells=c_cells,
        c_env=c_env,
        vm=vm,
        phi_env=phi_env,
        gj_open=gj_open,
        channels=ch_state,
        grn=grn,
        t=jnp.asarray(0.0, dtype=jnp.float64),
    )


def _single_substep(
    state: SimState,
    mesh_arr: MeshArrays,
    controls: ControlParams,
    cfg: SimulationConfig,
    dt_val: float,
) -> SimState:
    """One IMEX micro-step: implicit HH & GJ gates + explicit GHK fluxes + optional sparse CG ECM."""
    from betse_next.ecm import solve_ecm_potential, step_ecm_concentrations

    c = cfg.constants
    zs = jnp.asarray(cfg.ions.valences, dtype=jnp.float64)
    Dm_base = jnp.asarray(cfg.ions.Dm, dtype=jnp.float64)[:, None]
    D_gj_base = jnp.asarray(cfg.ions.D_gj, dtype=jnp.float64)[:, None]
    mobile = jnp.asarray(cfg.ions.mobile_mask, dtype=jnp.float64)[:, None]

    n_ions = state.c_cells.shape[0]

    # 1. Semi-implicit Hodgkin-Huxley voltage-gated channels (Nav1.2, Kv1.2, Kir2.1)
    ch_next, dDm_Na, dDm_K = step_channels(
        state.channels,
        state.vm,
        dt_val,
        cfg.channels,
        nav_scale=1.0 if controls.nav_scale is None else controls.nav_scale,
        kv_scale=1.0 if controls.kv_scale is None else controls.kv_scale,
        kir_scale=1.0 if controls.kir_scale is None else controls.kir_scale,
    )
    Dm_eff = Dm_base * controls.dm_scale
    if n_ions >= 2:
        Dm_eff = Dm_eff.at[0].add(dDm_Na).at[1].add(dDm_K)

    # 2. Transmembrane GHK electrodiffusion flux for all ions
    flux_mem = electroflux_ghk(
        cA=state.c_env,
        cB=state.c_cells,
        Dc=Dm_eff,
        d=c.tm,
        zc=zs[:, None],
        vBA=state.vm[None, :],
        T=c.T,
        F=c.F,
        R=c.R,
    ) * mobile

    # 3. Na+/K+-ATPase pump
    if cfg.pump.enabled and n_ions >= 2:
        f_Na, f_K = pump_nak_atp(
            cNai=state.c_cells[0],
            cNao=state.c_env[0],
            cKi=state.c_cells[1],
            cKo=state.c_env[1],
            vm=state.vm,
            cfg=cfg,
            block=controls.pump_block,
        )
        flux_mem = flux_mem.at[0].add(f_Na).at[1].add(f_K)

    # Optional external current clamp injected as Na+ equivalent flux [mol/(m^2·s)]
    flux_mem = flux_mem.at[0].add(controls.v_clamp_i / c.F)

    # 4. Sparse DEC gap-junction electrodiffusion over edges (E,) -> scatter-add to (n_ions, N)
    if cfg.gj.enabled and mesh_arr.edge_src.shape[0] > 0:
        src = mesh_arr.edge_src
        dst = mesh_arr.edge_dst
        vgj = state.vm[dst] - state.vm[src]
        gj_open_next = harris_gj_step(state.gj_open, vgj, controls.gj_block, dt_val, cfg)
        if mesh_arr.junction_contact is not None:
            gj_open_next = jnp.where(mesh_arr.junction_contact, gj_open_next, 0.0)

        D_gj_eff = D_gj_base * cfg.gj.gj_surface * gj_open_next[None, :]
        flux_gj_edge = electroflux_ghk(
            cA=state.c_cells[:, src],
            cB=state.c_cells[:, dst],
            Dc=D_gj_eff,
            d=cfg.gj.gj_len,
            zc=zs[:, None],
            vBA=vgj[None, :],
            T=c.T,
            F=c.F,
            R=c.R,
        ) * mobile

        molar_rate_edge = flux_gj_edge * mesh_arr.edge_area[None, :]
        dc_gj = jnp.zeros_like(state.c_cells)
        dc_gj = dc_gj.at[:, dst].add(molar_rate_edge)
        dc_gj = dc_gj.at[:, src].add(-molar_rate_edge)
        dc_gj = dc_gj / mesh_arr.cell_vol[None, :]
    else:
        gj_open_next = state.gj_open
        dc_gj = jnp.zeros_like(state.c_cells)

    # 5. Update intracellular concentrations
    dc_mem = flux_mem * (mesh_arr.cell_sa / mesh_arr.cell_vol)[None, :]
    c_cells_next = jnp.maximum(state.c_cells + dt_val * (dc_mem + dc_gj), cfg.solver.clamp_c_min)

    # 6. Optional Extracellular Space (ECM) sparse CG Poisson & electrodiffusion
    if cfg.ecm.enabled and mesh_arr.edge_src.shape[0] > 0:
        I_mem_total = c.F * jnp.sum(zs[:, None] * flux_mem, axis=0)  # [A/m^2]
        phi_env_next = solve_ecm_potential(I_mem_total, state.c_env, mesh_arr, cfg)
        c_env_next = step_ecm_concentrations(
            state.c_env, phi_env_next, flux_mem, mesh_arr, cfg, dt_val
        )
    else:
        phi_env_next = state.phi_env
        c_env_next = state.c_env

    # 7. Recompute capacitive Vmem = rho_surf / cm - Phi_env
    vm_next = compute_vmem(
        c_cells_next, zs, mesh_arr.cell_vol, mesh_arr.cell_sa, c.F, c.cm, phi_env=phi_env_next
    )

    # 8. Optional compiled voltage-coupled GRN toggle switch (zero eval())
    if cfg.grn.enabled:
        gcfg = cfg.grn
        v_mV = vm_next * 1.0e3
        sig_depol = jax.nn.sigmoid((v_mV - gcfg.v_half_mV) / gcfg.v_slope_mV)
        sig_hyper = 1.0 - sig_depol

        A, B = state.grn[0], state.grn[1]
        inhib_B = 1.0 / (1.0 + (B / gcfg.K_half) ** gcfg.hill_n)
        inhib_A = 1.0 / (1.0 + (A / gcfg.K_half) ** gcfg.hill_n)

        dA = gcfg.k_prod * sig_depol * inhib_B - gcfg.k_deg * A
        dB = gcfg.k_prod * sig_hyper * inhib_A - gcfg.k_deg * B

        if cfg.gj.enabled and mesh_arr.edge_src.shape[0] > 0 and gcfg.D_morph_gj > 0.0:
            src, dst = mesh_arr.edge_src, mesh_arr.edge_dst
            k_diff = gcfg.D_morph_gj * gj_open_next * mesh_arr.edge_area / cfg.gj.gj_len
            fA = k_diff * (A[src] - A[dst])
            fB = k_diff * (B[src] - B[dst])
            dA = dA.at[dst].add(fA / mesh_arr.cell_vol[dst]).at[src].add(-fA / mesh_arr.cell_vol[src])
            dB = dB.at[dst].add(fB / mesh_arr.cell_vol[dst]).at[src].add(-fB / mesh_arr.cell_vol[src])

        grn_next = jnp.maximum(jnp.stack([A + dt_val * dA, B + dt_val * dB], axis=0), 0.0)
    else:
        grn_next = state.grn

    return SimState(
        c_cells=c_cells_next,
        c_env=c_env_next,
        vm=vm_next,
        phi_env=phi_env_next,
        gj_open=gj_open_next,
        channels=ch_next,
        grn=grn_next,
        t=state.t + dt_val,
    )


def step_state(
    state: SimState,
    mesh_arr: MeshArrays,
    controls: ControlParams,
    cfg: SimulationConfig,
    dt: float | None = None,
) -> SimState:
    """Advance the tissue by one macro timestep dt using IMEX internal sub-stepping."""
    dt_macro = cfg.solver.dt if dt is None else dt
    n_sub = cfg.solver.substeps
    if n_sub <= 1:
        return _single_substep(state, mesh_arr, controls, cfg, dt_macro)
    dt_sub = dt_macro / float(n_sub)

    def _body(st: SimState, _):
        return _single_substep(st, mesh_arr, controls, cfg, dt_sub), None

    st_next, _ = jax.lax.scan(_body, state, None, length=n_sub)
    return st_next
