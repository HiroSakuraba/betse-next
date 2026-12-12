"""Differentiable Intracellular Ca2+ Signaling, ER/IP3R Waves & K_Ca Feedback.

Implements a pure-JAX Li-Rinzel / De Young-Keizer reduced ER Ca2+ oscillator coupled to:
- Voltage-gated Ca2+ channels (VGCCs) driven by Vmem
- Plasma-membrane Ca2+-ATPase (PMCA) extrusion
- ER IP3R Ca2+-induced Ca2+ release (CICR) & SERCA re-uptake
- Gap-junctional intercellular IP3 and Ca2+ diffusion (propagating astrocytic Ca2+ waves)
- Ca2+-activated K+ (BK/SK) hyperpolarizing current feeding back into bioelectric Vmem.
"""

from __future__ import annotations

from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np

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


class CalciumConfig(NamedTuple):
    """Biophysical parameters for cytosolic/ER Ca2+ and IP3 wave dynamics (uM, s)."""

    ca_cyt_init: float = 0.08          # resting cytosolic Ca2+ [uM]
    ca_er_init: float = 180.0          # resting ER luminal Ca2+ [uM]
    ip3_init: float = 0.05             # resting cytosolic IP3 [uM]
    v_ip3r_max: float = 12.0           # max IP3R release rate [1/s]
    v_er_leak: float = 0.015           # passive ER leak rate [1/s]
    v_serca: float = 12.0              # max SERCA uptake [uM/s]
    k_serca: float = 0.25              # SERCA half-activation [uM]
    v_pmca: float = 2.0                # max PMCA extrusion [uM/s]
    k_pmca: float = 0.30               # PMCA half-activation [uM]
    j_in_leak: float = 0.08            # basal plasma-membrane Ca2+ influx [uM/s]
    v_vgcc: float = 2.5                # max VGCC influx [uM/s]
    v_half_vgcc_V: float = -0.025      # VGCC half-activation [V]
    k_vgcc_V: float = 0.008            # VGCC slope [V]
    d_ip3: float = 0.13                # IP3R IP3 dissociation [uM]
    d_act: float = 0.082               # IP3R Ca2+ activation [uM]
    d_inh: float = 1.05                # IP3R Ca2+ inactivation [uM]
    a_inh: float = 0.20                # IP3R inactivation rate [1/(uM*s)]
    k_ip3_deg: float = 0.35            # IP3 degradation rate [1/s]
    v_plc_ca: float = 0.12             # Ca2+-dependent PLC-delta IP3 production [uM/s]
    k_plc: float = 0.45                # PLC-delta Ca2+ half-activation [uM]
    d_gj_ip3: float = 2.0e-10          # GJ IP3 diffusivity [m^2/s]
    d_gj_ca: float = 2.0e-11           # GJ Ca2+ diffusivity [m^2/s]
    vol_er_ratio: float = 0.185        # V_ER / V_cyt ratio
    g_kca_max: float = 0.06            # max BK/SK K_Ca feedback conductance [S/m^2]
    k_kca: float = 0.40                # BK/SK Ca2+ half-activation [uM]


class CalciumState(NamedTuple):
    """Per-cell intracellular Ca2+, ER Ca2+, IP3, and IP3R inactivation gate."""

    ca_cyt: jnp.ndarray   # (N,) [uM]
    ca_er: jnp.ndarray    # (N,) [uM]
    ip3: jnp.ndarray      # (N,) [uM]
    h_ip3r: jnp.ndarray   # (N,) dimensionless [0, 1]


def init_calcium_state(n_cells: int, ca_cfg: CalciumConfig | None = None) -> CalciumState:
    """Initialize resting cytosolic Ca2+, ER store, IP3, and IP3R gate."""
    c = CalciumConfig() if ca_cfg is None else ca_cfg
    return CalciumState(
        ca_cyt=jnp.full((n_cells,), c.ca_cyt_init, dtype=jnp.float64),
        ca_er=jnp.full((n_cells,), c.ca_er_init, dtype=jnp.float64),
        ip3=jnp.full((n_cells,), c.ip3_init, dtype=jnp.float64),
        h_ip3r=jnp.full((n_cells,), 0.85, dtype=jnp.float64),
    )


def compute_kca_current(
    vm: jnp.ndarray,
    ca_cyt: jnp.ndarray,
    ca_cfg: CalciumConfig,
    e_k_V: float = -0.085,
) -> jnp.ndarray:
    """Ca2+-activated K+ (BK/SK) hyperpolarizing current [A/m^2] (negative = hyperpolarizing)."""
    open_prob = (ca_cyt ** 2) / (ca_cfg.k_kca ** 2 + ca_cyt ** 2)
    # Outward K+ current hyperpolarizes cell -> negative injected v_clamp_i convention
    return -ca_cfg.g_kca_max * open_prob * (vm - e_k_V)


def step_calcium(
    ca_state: CalciumState,
    vm: jnp.ndarray,
    gj_open: jnp.ndarray,
    mesh_arr: MeshArrays,
    ca_cfg: CalciumConfig,
    dt: float,
    ip3_stim: jnp.ndarray | None = None,
) -> CalciumState:
    """Advance intracellular Ca2+/ER/IP3 and intercellular GJ wave diffusion by dt."""
    ca = jnp.maximum(ca_state.ca_cyt, 1e-4)
    ca_er = jnp.maximum(ca_state.ca_er, 1e-2)
    ip3 = jnp.maximum(ca_state.ip3, 1e-5)
    h = jnp.clip(ca_state.h_ip3r, 0.0, 1.0)

    # 1. Li-Rinzel IP3R open probability: m_inf^3 * n_inf^3 * h^3
    m_inf = ip3 / (ip3 + ca_cfg.d_ip3)
    n_inf = ca / (ca + ca_cfg.d_act)
    j_ip3r = ca_cfg.v_ip3r_max * (m_inf ** 3) * (n_inf ** 3) * (h ** 3) * (ca_er - ca)
    j_er_leak = ca_cfg.v_er_leak * (ca_er - ca)
    j_serca = ca_cfg.v_serca * (ca ** 2) / (ca_cfg.k_serca ** 2 + ca ** 2)

    # 2. Plasma-membrane VGCC influx & PMCA extrusion
    p_vgcc = jax.nn.sigmoid((vm - ca_cfg.v_half_vgcc_V) / ca_cfg.k_vgcc_V)
    j_vgcc = ca_cfg.v_vgcc * p_vgcc
    j_pmca = ca_cfg.v_pmca * (ca ** 2) / (ca_cfg.k_pmca ** 2 + ca ** 2)

    # 3. Gap-junctional IP3 & Ca2+ diffusion across Cx43/Cx36 edges
    src = mesh_arr.edge_src
    dst = mesh_arr.edge_dst
    g_geom = gj_open * mesh_arr.edge_area / jnp.maximum(mesh_arr.edge_len, 1e-7)

    flux_ip3 = ca_cfg.d_gj_ip3 * g_geom * (ip3[src] - ip3[dst])
    flux_ca = ca_cfg.d_gj_ca * g_geom * (ca[src] - ca[dst])

    d_ip3_gj = jnp.zeros_like(ip3).at[dst].add(flux_ip3).at[src].add(-flux_ip3)
    d_ip3_gj = d_ip3_gj / jnp.maximum(mesh_arr.cell_vol, 1e-20)

    d_ca_gj = jnp.zeros_like(ca).at[dst].add(flux_ca).at[src].add(-flux_ca)
    d_ca_gj = d_ca_gj / jnp.maximum(mesh_arr.cell_vol, 1e-20)

    # 4. IP3 dynamics: Ca2+-regenerative PLC-delta + external agonist + degradation
    stim = jnp.zeros_like(ip3) if ip3_stim is None else ip3_stim
    j_plc = ca_cfg.v_plc_ca * (ca ** 2) / (ca_cfg.k_plc ** 2 + ca ** 2)
    dip3_dt = stim + j_plc - ca_cfg.k_ip3_deg * (ip3 - ca_cfg.ip3_init) + d_ip3_gj

    # 5. IP3R inactivation gate h (exact exponential integrator for unconditional stability)
    h_inf = ca_cfg.d_inh / (ca + ca_cfg.d_inh)
    tau_h = 1.0 / (ca_cfg.a_inh * (ca + ca_cfg.d_inh))
    h_next = h_inf + (h - h_inf) * jnp.exp(-dt / jnp.maximum(tau_h, 1e-6))

    dca_dt = (j_ip3r + j_er_leak - j_serca) + (ca_cfg.j_in_leak + j_vgcc - j_pmca) + d_ca_gj
    dca_er_dt = -(j_ip3r + j_er_leak - j_serca) / ca_cfg.vol_er_ratio

    return CalciumState(
        ca_cyt=jnp.clip(ca + dt * dca_dt, 1e-4, 25.0),
        ca_er=jnp.clip(ca_er + dt * dca_er_dt, 1.0, 500.0),
        ip3=jnp.clip(ip3 + dt * dip3_dt, 1e-5, 20.0),
        h_ip3r=jnp.clip(h_next, 0.0, 1.0),
    )


def run_calcium_wave_simulation(
    cfg: SimulationConfig,
    mesh: TissueMesh,
    ca_cfg: CalciumConfig | None = None,
    n_steps: int = 200,
    dt: float | None = None,
    controls: ControlParams | None = None,
    ip3_stim: jnp.ndarray | None = None,
) -> tuple[SimState, CalciumState, jnp.ndarray, jnp.ndarray]:
    """Run coupled bioelectric + Ca2+/ER/IP3 wave simulation inside jax.lax.scan.

    Returns (final_sim_state, final_ca_state, vm_traj (T, N), ca_traj (T, N)).
    Fully differentiable via jax.grad w.r.t. ip3_stim or controls.
    """
    c_cfg = CalciumConfig() if ca_cfg is None else ca_cfg
    mesh_arr = mesh_to_jax(mesh)
    st0 = initialize_state(cfg, mesh)
    ca0 = init_calcium_state(mesh.n_cells, c_cfg)
    ctrl0 = default_controls(cfg, mesh) if controls is None else controls
    step_dt = float(cfg.solver.dt if dt is None else dt)
    stim = jnp.zeros((mesh.n_cells,), dtype=jnp.float64) if ip3_stim is None else ip3_stim

    def _body(carry, _):
        st, ca = carry
        i_kca = compute_kca_current(st.vm, ca.ca_cyt, c_cfg)
        ctrl_step = ctrl0._replace(v_clamp_i=ctrl0.v_clamp_i + i_kca)
        st_next = step_state(st, mesh_arr, ctrl_step, cfg, dt=step_dt)
        ca_next = step_calcium(
            ca, st_next.vm, st_next.gj_open, mesh_arr, c_cfg, dt=step_dt, ip3_stim=stim
        )
        return (st_next, ca_next), (st_next.vm, ca_next.ca_cyt)

    (st_end, ca_end), (vm_traj, ca_traj) = jax.lax.scan(_body, (st0, ca0), None, length=n_steps)
    return st_end, ca_end, vm_traj, ca_traj
