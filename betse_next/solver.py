"""JIT-compiled trajectory solver, vectorized sweeps, and differentiable inverse design."""

from __future__ import annotations

from dataclasses import dataclass
import jax
import jax.numpy as jnp
import numpy as np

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
class SimulationResult:
    """In-memory sampled trajectory returned by run_simulation."""

    config: SimulationConfig
    mesh: TissueMesh
    times: np.ndarray        # (T,) [s]
    vmem: np.ndarray         # (T, N) [V]
    c_cells: np.ndarray      # (T, n_ions, N) [mM]
    gj_open: np.ndarray      # (T, E)
    grn: np.ndarray          # (T, 2, N)
    final_state: SimState


@dataclass
class InverseDesignResult:
    """Result of gradient-based inverse bioelectric pattern optimization."""

    loss_history: list[float]
    optimized_dm_scale: np.ndarray  # (n_ions, N)
    final_vmem: np.ndarray          # (N,) [V]
    target_vmem: np.ndarray         # (N,) [V]


def run_simulation(
    cfg: SimulationConfig,
    mesh: TissueMesh,
    controls: ControlParams | None = None,
    init_state: SimState | None = None,
) -> SimulationResult:
    """Run a JIT-compiled bioelectric trajectory using jax.lax.scan (zero Python loop overhead)."""
    mesh_arr = mesh_to_jax(mesh)
    state0 = initialize_state(cfg, mesh) if init_state is None else init_state
    ctrl = default_controls(cfg, mesh) if controls is None else controls

    n_steps = max(1, int(round(cfg.solver.total_time / cfg.solver.dt)))
    sample_every = max(1, cfg.solver.sample_every)
    n_blocks = max(1, n_steps // sample_every)

    def sub_step(st: SimState, _):
        return step_state(st, mesh_arr, ctrl, cfg), None

    def sample_block(st: SimState, _):
        st_next, _ = jax.lax.scan(sub_step, st, None, length=sample_every)
        return st_next, (st_next.t, st_next.vm, st_next.c_cells, st_next.gj_open, st_next.grn)

    @jax.jit
    def _run(st0: SimState, ctrl_in: ControlParams):
        # Bind ctrl_in inside scan so recompilation isn't triggered by control value changes
        def _sub(st: SimState, _):
            return step_state(st, mesh_arr, ctrl_in, cfg), None

        def _blk(st: SimState, _):
            st_next, _ = jax.lax.scan(_sub, st, None, length=sample_every)
            return st_next, (st_next.t, st_next.vm, st_next.c_cells, st_next.gj_open, st_next.grn)

        return jax.lax.scan(_blk, st0, None, length=n_blocks)

    final_state, (times, vmem, c_cells, gj_open, grn) = _run(state0, ctrl)

    # Prepend t=0 initial frame
    times_all = np.concatenate([[float(state0.t)], np.asarray(times)])
    vmem_all = np.concatenate([np.asarray(state0.vm)[None, :], np.asarray(vmem)], axis=0)
    c_all = np.concatenate([np.asarray(state0.c_cells)[None, :, :], np.asarray(c_cells)], axis=0)
    gj_all = np.concatenate([np.asarray(state0.gj_open)[None, :], np.asarray(gj_open)], axis=0)
    grn_all = np.concatenate([np.asarray(state0.grn)[None, :, :], np.asarray(grn)], axis=0)

    return SimulationResult(
        config=cfg,
        mesh=mesh,
        times=times_all,
        vmem=vmem_all,
        c_cells=c_all,
        gj_open=gj_all,
        grn=grn_all,
        final_state=final_state,
    )


def run_parameter_sweep(
    cfg: SimulationConfig,
    mesh: TissueMesh,
    dm_scales_batch: np.ndarray,
    n_steps: int = 200,
) -> np.ndarray:
    """Vectorized batch sweep over B permeability profiles using jax.vmap + jax.jit.

    Parameters
    ----------
    dm_scales_batch : ndarray of shape (B, n_ions, N)
    n_steps : int

    Returns
    -------
    final_vmem_batch : ndarray of shape (B, N) [V]
    """
    mesh_arr = mesh_to_jax(mesh)
    state0 = initialize_state(cfg, mesh)
    base_ctrl = default_controls(cfg, mesh)

    def _single_run(dm_scale: jnp.ndarray) -> jnp.ndarray:
        ctrl = base_ctrl._replace(dm_scale=dm_scale)

        def _body(st: SimState, _):
            return step_state(st, mesh_arr, ctrl, cfg), None

        st_final, _ = jax.lax.scan(_body, state0, None, length=n_steps)
        return st_final.vm

    vmapped = jax.jit(jax.vmap(_single_run))
    return np.asarray(vmapped(jnp.asarray(dm_scales_batch, dtype=jnp.float64)))


def optimize_bioelectric_pattern(
    cfg: SimulationConfig,
    mesh: TissueMesh,
    target_vmem: np.ndarray,
    n_sim_steps: int = 120,
    n_opt_iters: int = 35,
    lr: float = 0.25,
    reg_weight: float = 1.0e-4,
) -> InverseDesignResult:
    """Differentiable inverse bioelectric design via exact reverse-mode AD through the PDE.

    Optimizes log-scale spatial Na+ and K+ membrane permeabilities (log_dm_scale) so that
    the simulated tissue reaches `target_vmem` [V] after `n_sim_steps` timesteps.
    """
    mesh_arr = mesh_to_jax(mesh)
    state0 = initialize_state(cfg, mesh)
    base_ctrl = default_controls(cfg, mesh)
    target = jnp.asarray(target_vmem, dtype=jnp.float64)
    n_cells = mesh.n_cells

    # Optimize Na+ (idx 0) and K+ (idx 1) log-permeability multipliers in [-2.5, +2.5]
    log_theta = jnp.zeros((2, n_cells), dtype=jnp.float64)

    def _loss_fn(lt: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        lt_clipped = jnp.clip(lt, -2.5, 2.5)
        dm_scale = base_ctrl.dm_scale.at[0].set(jnp.exp(lt_clipped[0])).at[1].set(
            jnp.exp(lt_clipped[1])
        )
        ctrl = base_ctrl._replace(dm_scale=dm_scale)

        def _body(st: SimState, _):
            return step_state(st, mesh_arr, ctrl, cfg), None

        st_final, _ = jax.lax.scan(_body, state0, None, length=n_sim_steps)
        # MSE in mV^2 for clean gradient scaling + small L2 regularization on log-scale
        err_mV = (st_final.vm - target) * 1.0e3
        loss = jnp.mean(err_mV * err_mV) + reg_weight * jnp.mean(lt_clipped * lt_clipped)
        return loss, st_final.vm

    val_and_grad = jax.jit(jax.value_and_grad(_loss_fn, has_aux=True))

    # Adam optimizer in pure JAX (no extra optax dependency required)
    m = jnp.zeros_like(log_theta)
    v = jnp.zeros_like(log_theta)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    loss_history: list[float] = []
    final_vm = state0.vm

    for step in range(1, n_opt_iters + 1):
        (loss, final_vm), grad = val_and_grad(log_theta)
        loss_history.append(float(loss))

        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad * grad)
        m_hat = m / (1.0 - beta1**step)
        v_hat = v / (1.0 - beta2**step)
        log_theta = jnp.clip(log_theta - lr * m_hat / (jnp.sqrt(v_hat) + eps), -2.5, 2.5)

    opt_dm = np.asarray(
        base_ctrl.dm_scale.at[0].set(jnp.exp(log_theta[0])).at[1].set(jnp.exp(log_theta[1]))
    )
    return InverseDesignResult(
        loss_history=loss_history,
        optimized_dm_scale=opt_dm,
        final_vmem=np.asarray(final_vm),
        target_vmem=np.asarray(target_vmem),
    )
