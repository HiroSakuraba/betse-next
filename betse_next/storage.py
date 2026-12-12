"""Zarr v3 chunked scientific storage replacing BETSE's brittle pickle files.

Supports both one-shot saves (`save_trajectory_zarr`) and bounded-RAM out-of-core streaming
(`StreamingZarrWriter`, `run_streaming_simulation`) that flush fixed-size frame blocks
directly to resizable Zarr v3 arrays.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import jax
import numpy as np
import zarr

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
from betse_next.solver import SimulationResult


def _write_mesh_group(root: Any, mesh: TissueMesh) -> None:
    geom = root.create_group("mesh")
    geom.create_array("cell_xy", data=np.asarray(mesh.cell_xy, dtype=np.float64))
    if hasattr(mesh, "cell_xyz"):
        geom.create_array("cell_xyz", data=np.asarray(mesh.cell_xyz, dtype=np.float64))
        root.attrs["dimension"] = mesh.dimension
    else:
        root.attrs["dimension"] = "2d"
    if hasattr(mesh, "cell_area"):
        geom.create_array("cell_area", data=np.asarray(mesh.cell_area, dtype=np.float64))
    geom.create_array("cell_vol", data=np.asarray(mesh.cell_vol, dtype=np.float64))
    geom.create_array("cell_sa", data=np.asarray(mesh.cell_sa, dtype=np.float64))
    geom.create_array("edge_src", data=np.asarray(mesh.edge_src, dtype=np.int32))
    geom.create_array("edge_dst", data=np.asarray(mesh.edge_dst, dtype=np.int32))
    geom.create_array("edge_area", data=np.asarray(mesh.edge_area, dtype=np.float64))


def save_trajectory_zarr(result: SimulationResult, store_path: str | Path) -> Path:
    """Write a SimulationResult to a self-describing Zarr v3 directory store."""
    path = Path(store_path)
    root = zarr.open_group(str(path), mode="w")

    # Store validated Pydantic JSON schema directly in Zarr attributes (zero pickle)
    root.attrs["format"] = "betse_next_zarr_v1"
    root.attrs["config_json"] = result.config.model_dump_json()
    root.attrs["ion_names"] = list(result.config.ions.names)
    root.attrs["n_cells"] = result.mesh.n_cells
    root.attrs["n_edges"] = result.mesh.n_edges

    # Trajectory arrays
    traj = root.create_group("trajectory")
    traj.create_array("times", data=np.asarray(result.times, dtype=np.float64))
    traj.create_array("vmem", data=np.asarray(result.vmem, dtype=np.float64))
    traj.create_array("c_cells", data=np.asarray(result.c_cells, dtype=np.float64))
    traj.create_array("gj_open", data=np.asarray(result.gj_open, dtype=np.float64))
    traj.create_array("grn", data=np.asarray(result.grn, dtype=np.float64))

    _write_mesh_group(root, result.mesh)
    return path


class StreamingZarrWriter:
    """Out-of-core chunked Zarr v3 writer that streams trajectory blocks to disk.

    Holds at most `chunk_frames` frames in RAM at once, enabling arbitrarily long
    morphogenetic or multi-hour runs without accumulating full-state Python lists.
    """

    def __init__(
        self,
        store_path: str | Path,
        cfg: SimulationConfig,
        mesh: TissueMesh,
        chunk_frames: int = 32,
    ) -> None:
        self.path = Path(store_path)
        self.cfg = cfg
        self.mesh = mesh
        self.chunk_frames = max(1, int(chunk_frames))
        self.n_frames = 0

        n_cells = mesh.n_cells
        n_edges = mesh.n_edges
        n_ions = len(cfg.ions.names)

        self.root = zarr.open_group(str(self.path), mode="w")
        self.root.attrs["format"] = "betse_next_zarr_v1_stream"
        self.root.attrs["config_json"] = cfg.model_dump_json()
        self.root.attrs["ion_names"] = list(cfg.ions.names)
        self.root.attrs["n_cells"] = n_cells
        self.root.attrs["n_edges"] = n_edges

        traj = self.root.create_group("trajectory")
        self._times = traj.create_array(
            "times", shape=(0,), chunks=(self.chunk_frames,), dtype=np.float64
        )
        self._vmem = traj.create_array(
            "vmem", shape=(0, n_cells), chunks=(self.chunk_frames, n_cells), dtype=np.float64
        )
        self._c_cells = traj.create_array(
            "c_cells",
            shape=(0, n_ions, n_cells),
            chunks=(self.chunk_frames, n_ions, n_cells),
            dtype=np.float64,
        )
        self._gj_open = traj.create_array(
            "gj_open",
            shape=(0, n_edges),
            chunks=(self.chunk_frames, max(1, n_edges)),
            dtype=np.float64,
        )
        self._grn = traj.create_array(
            "grn", shape=(0, 2, n_cells), chunks=(self.chunk_frames, 2, n_cells), dtype=np.float64
        )
        _write_mesh_group(self.root, mesh)

    def append_block(
        self,
        times: np.ndarray,
        vmem: np.ndarray,
        c_cells: np.ndarray,
        gj_open: np.ndarray,
        grn: np.ndarray,
    ) -> None:
        """Append a contiguous block of K frames directly into the Zarr v3 store."""
        k = int(times.shape[0])
        if k == 0:
            return
        start = self.n_frames
        end = start + k

        self._times.resize((end,))
        self._times[start:end] = np.asarray(times, dtype=np.float64)

        self._vmem.resize((end, self.mesh.n_cells))
        self._vmem[start:end] = np.asarray(vmem, dtype=np.float64)

        self._c_cells.resize((end, c_cells.shape[1], self.mesh.n_cells))
        self._c_cells[start:end] = np.asarray(c_cells, dtype=np.float64)

        self._gj_open.resize((end, self.mesh.n_edges))
        self._gj_open[start:end] = np.asarray(gj_open, dtype=np.float64)

        self._grn.resize((end, grn.shape[1], self.mesh.n_cells))
        self._grn[start:end] = np.asarray(grn, dtype=np.float64)

        self.n_frames = end

    def append_state(self, state: SimState) -> None:
        """Append a single SimState frame to the Zarr v3 store."""
        self.append_block(
            times=np.array([float(state.t)], dtype=np.float64),
            vmem=np.asarray(state.vm, dtype=np.float64)[None, :],
            c_cells=np.asarray(state.c_cells, dtype=np.float64)[None, :, :],
            gj_open=np.asarray(state.gj_open, dtype=np.float64)[None, :],
            grn=np.asarray(state.grn, dtype=np.float64)[None, :, :],
        )


def run_streaming_simulation(
    cfg: SimulationConfig,
    mesh: TissueMesh,
    store_path: str | Path,
    controls: ControlParams | None = None,
    init_state: SimState | None = None,
    block_frames: int = 20,
) -> tuple[Path, SimState]:
    """Run a JAX-compiled simulation streaming fixed-size blocks directly to Zarr v3.

    Unlike `run_simulation`, this never holds the full trajectory in host or device RAM:
    each `jax.lax.scan` advances `block_frames * sample_every` steps and flushes the
    sampled frames straight to disk before starting the next block.
    """
    mesh_arr = mesh_to_jax(mesh)
    state = initialize_state(cfg, mesh) if init_state is None else init_state
    ctrl = default_controls(cfg, mesh) if controls is None else controls

    n_steps = int(round(cfg.solver.total_time / cfg.solver.dt))
    sample_every = max(1, int(cfg.solver.sample_every))
    total_sampled = n_steps // sample_every

    writer = StreamingZarrWriter(store_path, cfg, mesh, chunk_frames=block_frames)
    # Record t=0 initial frame
    writer.append_state(state)

    def _advance_sample(st: SimState) -> SimState:
        def _body(s, _):
            return step_state(s, mesh_arr, ctrl, cfg), None

        s_out, _ = jax.lax.scan(_body, st, None, length=sample_every)
        return s_out

    def _run_block(st: SimState, n_frames_in_block: int):
        def _frame_step(s, _):
            s_next = _advance_sample(s)
            return s_next, (s_next.t, s_next.vm, s_next.c_cells, s_next.gj_open, s_next.grn)

        return jax.lax.scan(_frame_step, st, None, length=n_frames_in_block)

    run_full_block = jax.jit(lambda st: _run_block(st, block_frames))

    remaining = total_sampled
    while remaining > 0:
        if remaining >= block_frames:
            state, (ts, vms, cs, gjs, grns) = run_full_block(state)
            remaining -= block_frames
        else:
            state, (ts, vms, cs, gjs, grns) = _run_block(state, remaining)
            remaining = 0

        writer.append_block(
            times=np.asarray(ts, dtype=np.float64),
            vmem=np.asarray(vms, dtype=np.float64),
            c_cells=np.asarray(cs, dtype=np.float64),
            gj_open=np.asarray(gjs, dtype=np.float64),
            grn=np.asarray(grns, dtype=np.float64),
        )

    return Path(store_path), state


def load_trajectory_zarr(store_path: str | Path) -> dict[str, Any]:
    """Load a Zarr v3 bioelectric trajectory and reconstruct its typed SimulationConfig."""
    root = zarr.open_group(str(store_path), mode="r")
    cfg = SimulationConfig.model_validate_json(root.attrs["config_json"])
    traj = root["trajectory"]
    geom = root["mesh"]
    return {
        "config": cfg,
        "times": np.asarray(traj["times"]),
        "vmem": np.asarray(traj["vmem"]),
        "c_cells": np.asarray(traj["c_cells"]),
        "gj_open": np.asarray(traj["gj_open"]),
        "grn": np.asarray(traj["grn"]),
        "cell_xy": np.asarray(geom["cell_xy"]),
        "edge_src": np.asarray(geom["edge_src"]),
        "edge_dst": np.asarray(geom["edge_dst"]),
    }
