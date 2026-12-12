"""Differentiable Chemical Synapses (AMPA / NMDA / GABA-A + Short-Term Plasticity).

Layers directed sparse chemical synapses onto heterogeneous neuro-glial tissues so
excitatory (E) and inhibitory (I) neurons interact via both chemical synaptic currents
and ephaptic ECM / Cx36 gap junctions, while astrocytes/OPCs remain non-synaptic glia.
"""

from __future__ import annotations

from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from betse_next.config import SimulationConfig
from betse_next.heterogeneous import HeterogeneousTissue
from betse_next.physics import (
    ControlParams,
    SimState,
    default_controls,
    initialize_state,
    mesh_to_jax,
    step_state,
)


class SynapticConfig(NamedTuple):
    """Conductance, reversal, kinetic, and Tsodyks-Markram STP parameters."""

    tau_ampa: float = 0.005       # AMPA decay [s]
    tau_nmda: float = 0.060       # NMDA decay [s]
    tau_gaba: float = 0.012       # GABA-A decay [s]
    e_exc_V: float = 0.0          # Excitatory reversal potential [V]
    e_inh_V: float = -0.078       # GABA-A reversal potential [V]
    mg_mM: float = 1.0            # Extracellular Mg2+ for NMDA block [mM]
    v_pre_thresh_V: float = -0.030  # Smooth presynaptic release threshold [V]
    v_pre_slope_V: float = 0.006    # Presynaptic release slope [V]
    release_rate_max: float = 60.0  # Max synaptic transmitter release rate [1/s]
    u_stp: float = 0.25           # Baseline utilization of synaptic efficacy
    tau_rec: float = 0.25         # Vesicle recovery time constant [s]
    nmda_ratio: float = 0.35      # NMDA / AMPA conductance ratio on excitatory synapses


class SynapticGraph(NamedTuple):
    """Sparse directed chemical synapse topology."""

    pre_idx: jnp.ndarray        # (S,) int32 presynaptic cell index
    post_idx: jnp.ndarray       # (S,) int32 postsynaptic cell index
    g_max: jnp.ndarray          # (S,) float64 max synaptic conductance [S/m^2]
    is_inhibitory: jnp.ndarray  # (S,) float64 (0.0 = E AMPA/NMDA, 1.0 = I GABA-A)


class SynapticState(NamedTuple):
    """Per-synapse conductance gates and Tsodyks-Markram available resource x."""

    s_ampa: jnp.ndarray   # (S,)
    s_nmda: jnp.ndarray   # (S,)
    s_gaba: jnp.ndarray   # (S,)
    x_res: jnp.ndarray    # (S,) available neurotransmitter vesicle fraction [0, 1]


def init_synaptic_state(n_synapses: int) -> SynapticState:
    return SynapticState(
        s_ampa=jnp.zeros((n_synapses,), dtype=jnp.float64),
        s_nmda=jnp.zeros((n_synapses,), dtype=jnp.float64),
        s_gaba=jnp.zeros((n_synapses,), dtype=jnp.float64),
        x_res=jnp.ones((n_synapses,), dtype=jnp.float64),
    )


def build_cortical_synapses(
    het: HeterogeneousTissue,
    max_radius_um: float = 55.0,
    g_exc: float = 0.12,
    g_inh: float = 0.18,
    connect_prob: float = 0.55,
    seed: int = 42,
) -> SynapticGraph:
    """Wire directed E (AMPA/NMDA) and I (GABA-A) synapses between neurons in a HeterogeneousTissue.

    Astrocytes and OPCs are excluded from chemical synapses and interact via Cx43/ECM only.
    """
    rng = np.random.default_rng(seed)
    xy_um = np.asarray(het.mesh.cell_xy, dtype=np.float64) * 1.0e6
    cell_types = [str(c) for c in het.cell_types]
    n_cells = het.mesh.n_cells

    exc_keys = ("neuron_e", "m1_it", "m1_et", "m1_ct", "m1_np")
    inh_keys = ("neuron_i", "m1_pvalb", "m1_sst", "m1_vip", "m1_lamp5", "m1_sncg")

    is_exc = np.array([any(k in ct.lower() for k in exc_keys) for ct in cell_types])
    is_inh = np.array([any(k in ct.lower() for k in inh_keys) for ct in cell_types])
    is_neuron = is_exc | is_inh

    pre_list: list[int] = []
    post_list: list[int] = []
    g_list: list[float] = []
    inh_list: list[float] = []

    for i in range(n_cells):
        if not is_neuron[i]:
            continue
        for j in range(n_cells):
            if i == j or not is_neuron[j]:
                continue
            dist = float(np.linalg.norm(xy_um[i] - xy_um[j]))
            if dist <= max_radius_um and rng.random() < connect_prob:
                pre_list.append(i)
                post_list.append(j)
                if is_inh[i]:
                    g_list.append(g_inh * (1.0 - 0.3 * dist / max_radius_um))
                    inh_list.append(1.0)
                else:
                    g_list.append(g_exc * (1.0 - 0.3 * dist / max_radius_um))
                    inh_list.append(0.0)

    if not pre_list:
        return SynapticGraph(
            pre_idx=jnp.zeros((0,), dtype=jnp.int32),
            post_idx=jnp.zeros((0,), dtype=jnp.int32),
            g_max=jnp.zeros((0,), dtype=jnp.float64),
            is_inhibitory=jnp.zeros((0,), dtype=jnp.float64),
        )

    return SynapticGraph(
        pre_idx=jnp.asarray(pre_list, dtype=jnp.int32),
        post_idx=jnp.asarray(post_list, dtype=jnp.int32),
        g_max=jnp.asarray(g_list, dtype=jnp.float64),
        is_inhibitory=jnp.asarray(inh_list, dtype=jnp.float64),
    )


def step_synapses(
    syn_state: SynapticState,
    vm: jnp.ndarray,
    graph: SynapticGraph,
    syn_cfg: SynapticConfig,
    dt: float,
) -> tuple[SynapticState, jnp.ndarray]:
    """Advance synaptic conductances & STP, returning (new_syn_state, i_syn_per_cell [A/m^2])."""
    n_cells = vm.shape[0]
    if graph.pre_idx.shape[0] == 0:
        return syn_state, jnp.zeros((n_cells,), dtype=jnp.float64)

    v_pre = vm[graph.pre_idx]
    v_post = vm[graph.post_idx]

    # Smooth presynaptic release probability & rate
    rel_prob = jax.nn.sigmoid((v_pre - syn_cfg.v_pre_thresh_V) / syn_cfg.v_pre_slope_V)
    rate = syn_cfg.release_rate_max * rel_prob
    eff_drive = rate * syn_cfg.u_stp * syn_state.x_res

    is_exc = 1.0 - graph.is_inhibitory
    is_inh = graph.is_inhibitory

    # Semi-implicit exponential update for gates
    ds_ampa = eff_drive * is_exc * (1.0 - syn_state.s_ampa) - syn_state.s_ampa / syn_cfg.tau_ampa
    ds_nmda = 0.5 * eff_drive * is_exc * (1.0 - syn_state.s_nmda) - syn_state.s_nmda / syn_cfg.tau_nmda
    ds_gaba = eff_drive * is_inh * (1.0 - syn_state.s_gaba) - syn_state.s_gaba / syn_cfg.tau_gaba
    dx_res = (1.0 - syn_state.x_res) / syn_cfg.tau_rec - eff_drive

    s_ampa_n = jnp.clip(syn_state.s_ampa + dt * ds_ampa, 0.0, 1.0)
    s_nmda_n = jnp.clip(syn_state.s_nmda + dt * ds_nmda, 0.0, 1.0)
    s_gaba_n = jnp.clip(syn_state.s_gaba + dt * ds_gaba, 0.0, 1.0)
    x_res_n = jnp.clip(syn_state.x_res + dt * dx_res, 0.05, 1.0)

    # NMDA Mg2+ voltage-dependent unblock (v_post in V -> mV = v_post * 1e3)
    mg_block = 1.0 / (1.0 + (syn_cfg.mg_mM / 3.57) * jnp.exp(-0.062 * (v_post * 1.0e3)))

    # Synaptic currents (positive = depolarizing inward current into postsynaptic cell)
    i_exc = graph.g_max * (s_ampa_n + syn_cfg.nmda_ratio * s_nmda_n * mg_block) * (syn_cfg.e_exc_V - v_post)
    i_inh = graph.g_max * s_gaba_n * (syn_cfg.e_inh_V - v_post)
    i_edge = is_exc * i_exc + is_inh * i_inh

    i_cell = jnp.zeros((n_cells,), dtype=jnp.float64).at[graph.post_idx].add(i_edge)
    return SynapticState(s_ampa=s_ampa_n, s_nmda=s_nmda_n, s_gaba=s_gaba_n, x_res=x_res_n), i_cell


def run_neuroglial_synaptic_simulation(
    het: HeterogeneousTissue,
    graph: SynapticGraph,
    syn_cfg: SynapticConfig | None = None,
    n_steps: int = 120,
    dt: float | None = None,
    extra_v_clamp_i: jnp.ndarray | None = None,
) -> tuple[SimState, SynapticState, jnp.ndarray]:
    """Run heterogeneous neuro-glial tissue with live AMPA/NMDA/GABA-A synapses + ECM/GJ coupling."""
    s_cfg = SynapticConfig() if syn_cfg is None else syn_cfg
    cfg = het.config
    mesh = het.mesh
    mesh_arr = mesh_to_jax(mesh)
    st0 = het.init_state if het.init_state is not None else initialize_state(cfg, mesh)
    syn0 = init_synaptic_state(int(graph.pre_idx.shape[0]))
    base_ctrl = het.controls if het.controls is not None else default_controls(cfg, mesh)
    ext_i = (
        jnp.zeros((mesh.n_cells,), dtype=jnp.float64)
        if extra_v_clamp_i is None
        else extra_v_clamp_i
    )
    step_dt = float(cfg.solver.dt if dt is None else dt)

    def _body(carry, _):
        st, syn = carry
        syn_next, i_syn = step_synapses(syn, st.vm, graph, s_cfg, step_dt)
        ctrl_step = base_ctrl._replace(v_clamp_i=base_ctrl.v_clamp_i + ext_i + i_syn)
        st_next = step_state(st, mesh_arr, ctrl_step, cfg, dt=step_dt)
        return (st_next, syn_next), st_next.vm

    (st_end, syn_end), vm_traj = jax.lax.scan(_body, (st0, syn0), None, length=n_steps)
    return st_end, syn_end, vm_traj
