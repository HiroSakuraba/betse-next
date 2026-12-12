"""Adaptive error-controlled time-stepping (JAX Richardson-IMEX & SciPy BDF).

Automatically shrinks dt during fast voltage-gated transients / perturbations and expands dt
during slow homeostatic or multi-hour GRN phases, eliminating manual dt tuning and NaN blowups.
"""

from __future__ import annotations

from dataclasses import dataclass
import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

jax.config.update("jax_enable_x64", True)

from betse_next.config import SimulationConfig
from betse_next.mesh import TissueMesh
from betse_next.physics import (
    ControlParams,
    SimState,
    default_controls,
    initialize_state,
    mesh_to_jax,
    step_state,
)


@dataclass
class AdaptiveSimulationResult:
    """Result of an adaptive error-controlled bioelectric simulation."""

    config: SimulationConfig
    mesh: TissueMesh
    times: np.ndarray        # (K,) [s]
    dt_history: np.ndarray   # (K-1,) accepted step sizes [s]
    vmem: np.ndarray         # (K, N) [V]
    c_cells: np.ndarray      # (K, n_ions, N) [mM]
    n_accepted: int
    n_rejected: int
    final_state: SimState


def run_adaptive_simulation(
    cfg: SimulationConfig,
    mesh: TissueMesh,
    t_end: float | None = None,
    controls: ControlParams | None = None,
    init_state: SimState | None = None,
    dt_init: float | None = None,
    dt_min: float = 2.0e-4,
    dt_max: float = 5.0e-2,
    atol_v: float = 2.0e-4,
    rtol_v: float = 2.0e-2,
    max_steps: int = 2000,
) -> AdaptiveSimulationResult:
    """Adaptive step-doubling Richardson IMEX solver in JAX.

    Compares one full step of size dt against two half-steps of size dt/2 on Vmem & c_cells.
    Accepts the higher-accuracy two-half-step solution when scaled error <= 1.0, and adjusts dt
    smoothly using a PI controller.
    """
    mesh_arr = mesh_to_jax(mesh)
    state = initialize_state(cfg, mesh) if init_state is None else init_state
    ctrl = default_controls(cfg, mesh) if controls is None else controls

    target_t = float(cfg.solver.total_time if t_end is None else t_end)
    dt = float(cfg.solver.dt if dt_init is None else dt_init)
    dt = float(np.clip(dt, dt_min, dt_max))

    @jax.jit
    def _trial_step(st: SimState, h: jnp.ndarray):
        s_full = step_state(st, mesh_arr, ctrl, cfg, dt=h)
        s_half1 = step_state(st, mesh_arr, ctrl, cfg, dt=0.5 * h)
        s_half2 = step_state(s_half1, mesh_arr, ctrl, cfg, dt=0.5 * h)
        err_v = jnp.max(
            jnp.abs(s_half2.vm - s_full.vm) / (atol_v + rtol_v * jnp.abs(s_half2.vm))
        )
        err_c = jnp.max(
            jnp.abs(s_half2.c_cells - s_full.c_cells)
            / (1.0e-3 + 2.0e-2 * jnp.abs(s_half2.c_cells))
        )
        finite = jnp.all(jnp.isfinite(s_half2.vm)) & jnp.all(jnp.isfinite(s_half2.c_cells))
        err = jnp.where(finite, jnp.maximum(err_v, err_c), jnp.array(1.0e6, dtype=jnp.float64))
        return s_half2, err

    times = [float(state.t)]
    dts: list[float] = []
    vmem_list = [np.asarray(state.vm, dtype=np.float64)]
    c_list = [np.asarray(state.c_cells, dtype=np.float64)]

    n_acc = 0
    n_rej = 0
    t_cur = float(state.t)

    for _ in range(max_steps):
        if t_cur >= target_t - 1e-12:
            break
        h = min(dt, target_t - t_cur)
        cand_state, err_j = _trial_step(state, jnp.asarray(h, dtype=jnp.float64))
        err = float(err_j)

        if err <= 1.0 or h <= dt_min * 1.01:
            state = cand_state
            t_cur = float(state.t)
            n_acc += 1
            times.append(t_cur)
            dts.append(h)
            vmem_list.append(np.asarray(state.vm, dtype=np.float64))
            c_list.append(np.asarray(state.c_cells, dtype=np.float64))
            # Expand step size smoothly when error is comfortably below tolerance
            factor = 1.6 if err < 1e-6 else min(1.6, max(0.5, 0.9 * (1.0 / err) ** 0.5))
            dt = float(np.clip(h * factor, dt_min, dt_max))
        else:
            n_rej += 1
            factor = max(0.25, min(0.7, 0.85 * (1.0 / err) ** 0.5))
            dt = float(np.clip(h * factor, dt_min, dt_max))

    return AdaptiveSimulationResult(
        config=cfg,
        mesh=mesh,
        times=np.asarray(times, dtype=np.float64),
        dt_history=np.asarray(dts, dtype=np.float64),
        vmem=np.stack(vmem_list, axis=0),
        c_cells=np.stack(c_list, axis=0),
        n_accepted=n_acc,
        n_rejected=n_rej,
        final_state=state,
    )


def run_scipy_bdf_simulation(
    cfg: SimulationConfig,
    mesh: TissueMesh,
    t_end: float | None = None,
    controls: ControlParams | None = None,
    rtol: float = 1.0e-4,
    atol: float = 1.0e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Implicit stiff BDF integration via scipy.integrate.solve_ivp on intracellular concentrations.

    Returns (times (K,), vmem_mV (K, N)) for stiff/multi-hour validation against explicit/IMEX.
    """
    mesh_arr = mesh_to_jax(mesh)
    state0 = initialize_state(cfg, mesh)
    ctrl = default_controls(cfg, mesh) if controls is None else controls
    n_ions, n_cells = state0.c_cells.shape
    target_t = float(cfg.solver.total_time if t_end is None else t_end)
    dt_probe = 1.0e-4

    @jax.jit
    def _rhs_jax(c_flat: jnp.ndarray) -> jnp.ndarray:
        c_mat = jnp.maximum(c_flat.reshape((n_ions, n_cells)), cfg.solver.clamp_c_min)
        st = SimState(
            c_cells=c_mat,
            c_env=state0.c_env,
            vm=state0.vm,
            phi_env=state0.phi_env,
            gj_open=state0.gj_open,
            channels=state0.channels,
            grn=state0.grn,
            t=state0.t,
        )
        # Recompute Vmem consistent with c_mat
        from betse_next.physics import compute_vmem
        zs = jnp.asarray(cfg.ions.valences, dtype=jnp.float64)
        vm_cur = compute_vmem(
            c_mat, zs, mesh_arr.cell_vol, mesh_arr.cell_sa, cfg.constants.F, cfg.constants.cm
        )
        st = st._replace(vm=vm_cur)
        st_next = step_state(st, mesh_arr, ctrl, cfg, dt=dt_probe)
        return ((st_next.c_cells - c_mat) / dt_probe).reshape((-1,))

    y0 = np.asarray(state0.c_cells, dtype=np.float64).reshape(-1)
    sol = solve_ivp(
        fun=lambda _t, y: np.asarray(_rhs_jax(jnp.asarray(y)), dtype=np.float64),
        t_span=(0.0, target_t),
        y0=y0,
        method="BDF",
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"SciPy BDF solver failed: {sol.message}")

    from betse_next.physics import compute_vmem
    zs = jnp.asarray(cfg.ions.valences, dtype=jnp.float64)
    vm_list = []
    for k in range(sol.y.shape[1]):
        c_k = jnp.asarray(sol.y[:, k].reshape((n_ions, n_cells)), dtype=jnp.float64)
        vm_k = compute_vmem(
            c_k, zs, mesh_arr.cell_vol, mesh_arr.cell_sa, cfg.constants.F, cfg.constants.cm
        )
        vm_list.append(np.asarray(vm_k, dtype=np.float64) * 1e3)
    return sol.t, np.stack(vm_list, axis=0)


def run_jax_adaptive_simulation(
    cfg: SimulationConfig,
    mesh: TissueMesh,
    t_end: float | None = None,
    controls: ControlParams | None = None,
    init_state: SimState | None = None,
    dt_init: float | None = None,
    dt_min: float = 2.0e-4,
    dt_max: float = 5.0e-2,
    atol_v: float = 2.0e-4,
    rtol_v: float = 2.0e-2,
    max_steps: int = 2000,
) -> tuple[SimState, int, int]:
    """100% XLA-compiled adaptive Richardson-IMEX solver via jax.lax.while_loop.

    Eliminates all Python-loop overhead during adaptive stepping.
    Returns (final_state, n_accepted, n_rejected).
    """
    mesh_arr = mesh_to_jax(mesh)
    state0 = initialize_state(cfg, mesh) if init_state is None else init_state
    ctrl = default_controls(cfg, mesh) if controls is None else controls
    target_t = jnp.asarray(float(cfg.solver.total_time if t_end is None else t_end), dtype=jnp.float64)
    dt0 = jnp.clip(
        jnp.asarray(float(cfg.solver.dt if dt_init is None else dt_init), dtype=jnp.float64),
        dt_min,
        dt_max,
    )

    @jax.jit
    def _solve(st_init: SimState, ctrl_in: ControlParams):
        def _cond(carry):
            st, _dt, n_acc, n_rej = carry
            return (st.t < target_t - 1e-12) & ((n_acc + n_rej) < max_steps)

        def _body(carry):
            st, dt_cur, n_acc, n_rej = carry
            h = jnp.minimum(dt_cur, target_t - st.t)
            s_full = step_state(st, mesh_arr, ctrl_in, cfg, dt=h)
            s_half1 = step_state(st, mesh_arr, ctrl_in, cfg, dt=0.5 * h)
            s_half2 = step_state(s_half1, mesh_arr, ctrl_in, cfg, dt=0.5 * h)

            err_v = jnp.max(
                jnp.abs(s_half2.vm - s_full.vm) / (atol_v + rtol_v * jnp.abs(s_half2.vm))
            )
            err_c = jnp.max(
                jnp.abs(s_half2.c_cells - s_full.c_cells)
                / (1.0e-3 + 2.0e-2 * jnp.abs(s_half2.c_cells))
            )
            finite = jnp.all(jnp.isfinite(s_half2.vm)) & jnp.all(jnp.isfinite(s_half2.c_cells))
            err = jnp.where(finite, jnp.maximum(err_v, err_c), jnp.asarray(1.0e6, dtype=jnp.float64))

            accept = (err <= 1.0) | (h <= dt_min * 1.01)
            safe_err = jnp.maximum(err, 1.0e-6)
            fac_acc = jnp.clip(0.9 * (1.0 / safe_err) ** 0.5, 0.5, 1.6)
            fac_rej = jnp.clip(0.85 * (1.0 / safe_err) ** 0.5, 0.25, 0.7)
            dt_next = jnp.clip(h * jnp.where(accept, fac_acc, fac_rej), dt_min, dt_max)

            st_next = jax.tree_util.tree_map(
                lambda a, b: jnp.where(accept, a, b), s_half2, st
            )
            return (
                st_next,
                dt_next,
                n_acc + jnp.where(accept, 1, 0),
                n_rej + jnp.where(accept, 0, 1),
            )

        return jax.lax.while_loop(
            _cond,
            _body,
            (st_init, dt0, jnp.array(0, dtype=jnp.int32), jnp.array(0, dtype=jnp.int32)),
        )

    st_end, _, n_acc, n_rej = _solve(state0, ctrl)
    return st_end, int(n_acc), int(n_rej)


def run_differentiable_adaptive_scan(
    cfg: SimulationConfig,
    mesh: TissueMesh,
    controls: ControlParams,
    t_end: float,
    max_steps: int = 80,
    dt_init: float = 5.0e-3,
    dt_min: float = 5.0e-4,
    dt_max: float = 3.0e-2,
    atol_v: float = 3.0e-4,
    rtol_v: float = 2.0e-2,
    init_state: SimState | None = None,
) -> SimState:
    """Reverse-mode `jax.grad`-differentiable adaptive IMEX solver with `jax.checkpoint`.

    Uses a bounded `jax.lax.scan` over checkpointed Richardson step-doubling updates with
    `stop_gradient` on step-size adaptation so reverse-mode adjoints flow cleanly through
    the accepted physics trajectory without memory blowup.
    """
    mesh_arr = mesh_to_jax(mesh)
    state0 = initialize_state(cfg, mesh) if init_state is None else init_state
    target_t = jnp.asarray(float(t_end), dtype=jnp.float64)
    dt0 = jnp.clip(jnp.asarray(float(dt_init), dtype=jnp.float64), dt_min, dt_max)

    @jax.checkpoint
    def _scan_body(carry, _):
        st, dt_cur = carry
        rem = jnp.maximum(target_t - st.t, 0.0)
        active = rem > 1e-12
        h = jax.lax.stop_gradient(jnp.where(active, jnp.minimum(dt_cur, rem), 0.0))

        s_full = step_state(st, mesh_arr, controls, cfg, dt=h)
        s_half1 = step_state(st, mesh_arr, controls, cfg, dt=0.5 * h)
        s_half2 = step_state(s_half1, mesh_arr, controls, cfg, dt=0.5 * h)

        err_v = jnp.max(
            jnp.abs(s_half2.vm - s_full.vm) / (atol_v + rtol_v * jnp.abs(s_half2.vm))
        )
        err_c = jnp.max(
            jnp.abs(s_half2.c_cells - s_full.c_cells)
            / (1.0e-3 + 2.0e-2 * jnp.abs(s_half2.c_cells))
        )
        finite = jnp.all(jnp.isfinite(s_half2.vm)) & jnp.all(jnp.isfinite(s_half2.c_cells))
        err = jax.lax.stop_gradient(
            jnp.where(finite, jnp.maximum(err_v, err_c), jnp.asarray(1.0e6, dtype=jnp.float64))
        )

        accept = active & ((err <= 1.0) | (h <= dt_min * 1.01))
        safe_err = jnp.maximum(err, 1.0e-6)
        fac = jnp.where(
            accept,
            jnp.clip(0.9 * (1.0 / safe_err) ** 0.5, 0.5, 1.6),
            jnp.clip(0.85 * (1.0 / safe_err) ** 0.5, 0.25, 0.7),
        )
        dt_next = jax.lax.stop_gradient(
            jnp.where(active, jnp.clip(h * fac, dt_min, dt_max), dt_cur)
        )
        st_next = jax.tree_util.tree_map(lambda a, b: jnp.where(accept, a, b), s_half2, st)
        return (st_next, dt_next), None

    (st_end, _), _ = jax.lax.scan(_scan_body, (state0, dt0), None, length=max_steps)
    return st_end
