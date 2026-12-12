"""Gymnasium closed-loop bioelectric control environment.

Allows RL, active-inference, or evolutionary controllers to perturb spatial
Na+/K+ channel permeabilities and steer tissue Vmem toward a target morphogenetic pattern.
"""

from __future__ import annotations

from typing import Any
import gymnasium as gym
from gymnasium import spaces
import jax
import jax.numpy as jnp
import numpy as np

from betse_next.config import SimulationConfig
from betse_next.mesh import TissueMesh, build_voronoi_tissue
from betse_next.physics import (
    ControlParams,
    SimState,
    default_controls,
    initialize_state,
    mesh_to_jax,
    step_state,
)


class BioelectricTissueEnv(gym.Env):
    """Gymnasium environment wrapping the JAX bioelectric tissue solver.

    Action space: continuous vector in [-1, 1] of length `2 * n_regions` controlling
    log-scale Na+ and K+ membrane permeability modulation across spatial tissue regions
    (default: anterior / posterior / central zones, or per-cell if `n_regions == n_cells`).

    Observation space: per-cell transmembrane potential Vmem [mV].
    Reward: negative RMSE [mV] to the target bioelectric pattern.
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        cfg: SimulationConfig | None = None,
        mesh: TissueMesh | None = None,
        target_vmem: np.ndarray | None = None,
        substeps_per_action: int = 20,
        max_episode_steps: int = 50,
    ) -> None:
        super().__init__()
        self.cfg = cfg or SimulationConfig.preset("dipole")
        self.mesh = mesh or build_voronoi_tissue(self.cfg.tissue)
        self.mesh_arr = mesh_to_jax(self.mesh)
        self.substeps = substeps_per_action
        self.max_episode_steps = max_episode_steps
        self.n_cells = self.mesh.n_cells

        # Partition tissue into 2 spatial control zones (left/anterior vs right/posterior)
        x = self.mesh.cell_xy[:, 0]
        self._zone_masks = jnp.stack(
            [(x < 0.0).astype(jnp.float64), (x >= 0.0).astype(jnp.float64)], axis=0
        )  # (2, N)

        if target_vmem is None:
            # Default anterior-posterior dipole: -20 mV left, -65 mV right
            self.target_vmem = np.where(x < 0.0, -0.020, -0.065).astype(np.float64)
        else:
            self.target_vmem = np.asarray(target_vmem, dtype=np.float64)

        # Action: [log_Na_left, log_Na_right, log_K_left, log_K_right] in [-1, 1] -> scaled by 2.0
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-200.0, high=200.0, shape=(self.n_cells,), dtype=np.float32
        )

        self._base_ctrl = default_controls(self.cfg, self.mesh)
        self._state: SimState | None = None
        self._step_count = 0

        @jax.jit
        def _advance(st: SimState, ctrl: ControlParams) -> SimState:
            def _body(s: SimState, _):
                return step_state(s, self.mesh_arr, ctrl, self.cfg), None

            s_next, _ = jax.lax.scan(_body, st, None, length=self.substeps)
            return s_next

        self._advance_jit = _advance

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._state = initialize_state(self.cfg, self.mesh)
        self._step_count = 0
        obs = (np.asarray(self._state.vm) * 1.0e3).astype(np.float32)
        return obs, {"time_s": 0.0}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self._state is not None, "Call reset() before step()."
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0) * 2.0

        na_log = act[0] * self._zone_masks[0] + act[1] * self._zone_masks[1]
        k_log = act[2] * self._zone_masks[0] + act[3] * self._zone_masks[1]
        dm_scale = (
            self._base_ctrl.dm_scale.at[0]
            .set(jnp.exp(na_log))
            .at[1]
            .set(jnp.exp(k_log))
        )
        ctrl = self._base_ctrl._replace(dm_scale=dm_scale)

        self._state = self._advance_jit(self._state, ctrl)
        self._step_count += 1

        vm_mV = np.asarray(self._state.vm) * 1.0e3
        target_mV = self.target_vmem * 1.0e3
        rmse_mV = float(np.sqrt(np.mean((vm_mV - target_mV) ** 2)))
        reward = -rmse_mV

        terminated = rmse_mV < 2.0
        truncated = self._step_count >= self.max_episode_steps
        info = {
            "time_s": float(self._state.t),
            "rmse_mV": rmse_mV,
            "mean_vmem_mV": float(np.mean(vm_mV)),
        }
        return vm_mV.astype(np.float32), reward, terminated, truncated, info
