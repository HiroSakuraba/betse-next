"""Milestone 5: Closed-Loop Differentiable MPC & PI Bioelectric Control Benchmarks.

Provides:
- PIBioelectricController: fast closed-loop proportional-integral Na+/K+ channel controller
- BioelectricMPC: JAX-differentiable receding-horizon Model Predictive Controller using
  exact jax.grad through the live DEC bioelectric PDE
- run_control_benchmark: standardized disturbance-rejection benchmark comparing
  Open-Loop vs. PI Feedback vs. Differentiable MPC
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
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


@dataclass
class ControlRunMetrics:
    """Quantitative metrics for a single closed-loop control benchmark run."""

    controller_name: str
    times: np.ndarray            # (K,) [s]
    mse_mV2: np.ndarray          # (K,) MSE(Vmem, Vtarget) [mV^2]
    control_effort: np.ndarray   # (K,) ||log(dm_scale)||_2^2 / N
    final_mse_mV2: float
    mean_post_disturbance_mse_mV2: float
    final_vmem_mV: np.ndarray    # (N,)


class PIBioelectricController:
    """Closed-loop Proportional-Integral controller modulating per-cell Na+ & K+ Dm."""

    def __init__(
        self,
        n_cells: int,
        kp: float = 35.0,
        ki: float = 12.0,
        log_clamp: float = 2.8,
    ) -> None:
        self.kp = float(kp)
        self.ki = float(ki)
        self.log_clamp = float(log_clamp)
        self.integral_err = np.zeros(n_cells, dtype=np.float64)

    def reset(self) -> None:
        self.integral_err.fill(0.0)

    def compute_action(self, vmem: np.ndarray, target_vmem: np.ndarray, dt_ctrl: float) -> np.ndarray:
        """Return log_dm_scale array of shape (2, N) for [Na+, K+]."""
        err = target_vmem - vmem  # > 0 means cell needs depolarization (+Na, -K)
        self.integral_err = np.clip(self.integral_err + err * dt_ctrl, -0.25, 0.25)
        u = self.kp * err + self.ki * self.integral_err
        u_na = np.clip(u, -self.log_clamp, self.log_clamp)
        u_k = np.clip(-0.75 * u, -self.log_clamp, self.log_clamp)
        return np.vstack([u_na, u_k])


class BioelectricMPC:
    """JAX-differentiable Receding-Horizon Model Predictive Controller.

    At each control update, differentiates the multi-step DEC bioelectric rollout
    via jax.value_and_grad to minimize predicted tracking MSE + control effort penalty.
    """

    def __init__(
        self,
        cfg: SimulationConfig,
        mesh_arr: MeshArrays,
        horizon_steps: int = 12,
        n_opt_iters: int = 6,
        lr: float = 0.65,
        effort_weight: float = 0.25,
        log_clamp: float = 2.8,
    ) -> None:
        self.cfg = cfg
        self.mesh_arr = mesh_arr
        self.horizon_steps = int(horizon_steps)
        self.n_opt_iters = int(n_opt_iters)
        self.lr = float(lr)
        self.effort_weight = float(effort_weight)
        self.log_clamp = float(log_clamp)
        self.n_cells = int(mesh_arr.cell_vol.shape[0])
        self.n_ions = len(cfg.ions.names)
        self.n_edges = int(mesh_arr.edge_src.shape[0])
        self._warm_u = jnp.zeros((2, self.n_cells), dtype=jnp.float64)

        # Pre-compile receding-horizon value_and_grad function
        def _loss_fn(u_log: jnp.ndarray, state: SimState, target_v: jnp.ndarray, dist_dm: jnp.ndarray) -> jnp.ndarray:
            dm_scale = jnp.ones((self.n_ions, self.n_cells), dtype=jnp.float64)
            dm_scale = dm_scale.at[0].set(jnp.exp(jnp.clip(u_log[0], -self.log_clamp, self.log_clamp)))
            dm_scale = dm_scale.at[1].set(jnp.exp(jnp.clip(u_log[1], -self.log_clamp, self.log_clamp)))
            dm_scale = dm_scale * dist_dm
            ctrl = ControlParams(
                dm_scale=dm_scale,
                pump_block=jnp.ones((self.n_cells,), dtype=jnp.float64),
                gj_block=jnp.ones((self.n_edges,), dtype=jnp.float64),
                v_clamp_i=jnp.zeros((self.n_cells,), dtype=jnp.float64),
            )

            def _step(st, _):
                st_n = step_state(st, self.mesh_arr, ctrl, self.cfg)
                return st_n, st_n.vm

            final_st, vm_h = jax.lax.scan(_step, state, None, length=self.horizon_steps)
            err_mV = (vm_h - target_v[None, :]) * 1e3
            track_loss = jnp.mean(err_mV * err_mV) + 2.0 * jnp.mean(((final_st.vm - target_v) * 1e3) ** 2)
            effort_loss = self.effort_weight * jnp.mean(u_log * u_log)
            return track_loss + effort_loss

        self._val_and_grad = jax.jit(jax.value_and_grad(_loss_fn))

    def reset(self) -> None:
        self._warm_u = jnp.zeros((2, self.n_cells), dtype=jnp.float64)

    def compute_action(
        self,
        state: SimState,
        target_vmem: jnp.ndarray,
        disturbance_dm: jnp.ndarray | None = None,
    ) -> np.ndarray:
        """Optimize (2, N) log_dm_scale over receding horizon using warm-started Adam/GD."""
        if disturbance_dm is None:
            disturbance_dm = jnp.ones((self.n_ions, self.n_cells), dtype=jnp.float64)
        u = self._warm_u
        for _ in range(self.n_opt_iters):
            _loss, grad = self._val_and_grad(u, state, target_vmem, disturbance_dm)
            # Normalized gradient step for fast convergence across voltage scales
            g_norm = jnp.sqrt(jnp.mean(grad * grad) + 1e-12)
            step = self.lr * grad / jnp.maximum(g_norm, 1.0)
            u = jnp.clip(u - step, -self.log_clamp, self.log_clamp)
        self._warm_u = u
        return np.asarray(u, dtype=np.float64)


def run_control_benchmark(
    cfg: SimulationConfig,
    mesh: TissueMesh,
    target_vmem: np.ndarray,
    n_control_steps: int = 12,
    sim_steps_per_control: int = 15,
    disturbance_step: int = 4,
    disturbance_fn: Callable[[TissueMesh], np.ndarray] | None = None,
    mpc_horizon: int = 10,
    mpc_iters: int = 5,
) -> dict[str, ControlRunMetrics]:
    """Compare Open-Loop, PI Feedback, and Differentiable MPC under a mid-run perturbation.

    disturbance_fn(mesh) returns a multiplicative (n_ions, N) Dm perturbation active from
    `disturbance_step` onward (default: 8x Na+ leak tumor-like depolarization on left half).
    """
    mesh_arr = mesh_to_jax(mesh)
    target_j = jnp.asarray(target_vmem, dtype=jnp.float64)
    n_ions = len(cfg.ions.names)
    n_cells = mesh.n_cells
    dt_ctrl = cfg.solver.dt * sim_steps_per_control

    if disturbance_fn is None:
        dist_dm_np = np.ones((n_ions, n_cells), dtype=np.float64)
        left_mask = mesh.cell_xy[:, 0] < 0.0
        dist_dm_np[0, left_mask] = 8.0  # Sudden depolarizing tumor-like Na+ channel leak
    else:
        dist_dm_np = np.asarray(disturbance_fn(mesh), dtype=np.float64)
    dist_dm_j = jnp.asarray(dist_dm_np, dtype=jnp.float64)
    ones_dm_j = jnp.ones((n_ions, n_cells), dtype=jnp.float64)

    @jax.jit
    def _advance(st: SimState, u_log: jnp.ndarray, active_dist: jnp.ndarray) -> SimState:
        dm_scale = jnp.ones((n_ions, n_cells), dtype=jnp.float64)
        dm_scale = dm_scale.at[0].set(jnp.exp(u_log[0]))
        dm_scale = dm_scale.at[1].set(jnp.exp(u_log[1]))
        dm_scale = dm_scale * active_dist
        ctrl = ControlParams(
            dm_scale=dm_scale,
            pump_block=jnp.ones((n_cells,), dtype=jnp.float64),
            gj_block=jnp.ones((mesh.n_edges,), dtype=jnp.float64),
            v_clamp_i=jnp.zeros((n_cells,), dtype=jnp.float64),
        )
        def _body(s, _):
            return step_state(s, mesh_arr, ctrl, cfg), None
        s_out, _ = jax.lax.scan(_body, st, None, length=sim_steps_per_control)
        return s_out

    pi_ctrl = PIBioelectricController(n_cells)
    mpc_ctrl = BioelectricMPC(cfg, mesh_arr, horizon_steps=mpc_horizon, n_opt_iters=mpc_iters)

    results: dict[str, ControlRunMetrics] = {}
    for mode in ("open_loop", "pi_feedback", "differentiable_mpc"):
        state = initialize_state(cfg, mesh)
        pi_ctrl.reset()
        mpc_ctrl.reset()

        times = [0.0]
        mses = [float(np.mean(((np.asarray(state.vm) - target_vmem) * 1e3) ** 2))]
        efforts = [0.0]

        for k in range(1, n_control_steps + 1):
            active_dist = dist_dm_j if k >= disturbance_step else ones_dm_j
            if mode == "open_loop":
                u_log = np.zeros((2, n_cells), dtype=np.float64)
            elif mode == "pi_feedback":
                u_log = pi_ctrl.compute_action(np.asarray(state.vm), target_vmem, dt_ctrl)
            else:
                # MPC uses nominal plant model (unaware of unknown disturbance) or online estimate
                u_log = mpc_ctrl.compute_action(state, target_j, ones_dm_j)

            state = _advance(state, jnp.asarray(u_log), active_dist)
            vm_np = np.asarray(state.vm, dtype=np.float64)
            mse_val = float(np.mean(((vm_np - target_vmem) * 1e3) ** 2))
            eff_val = float(np.mean(u_log * u_log))

            times.append(float(state.t))
            mses.append(mse_val)
            efforts.append(eff_val)

        mses_arr = np.array(mses, dtype=np.float64)
        results[mode] = ControlRunMetrics(
            controller_name=mode,
            times=np.array(times, dtype=np.float64),
            mse_mV2=mses_arr,
            control_effort=np.array(efforts, dtype=np.float64),
            final_mse_mV2=float(mses_arr[-1]),
            mean_post_disturbance_mse_mV2=float(np.mean(mses_arr[disturbance_step:])),
            final_vmem_mV=np.asarray(state.vm, dtype=np.float64) * 1e3,
        )

    return results
