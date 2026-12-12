"""Zarr v3 chunked scientific storage replacing BETSE's brittle pickle files."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import zarr

from betse_next.config import SimulationConfig
from betse_next.solver import SimulationResult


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

    # Mesh geometry arrays
    geom = root.create_group("mesh")
    geom.create_array("cell_xy", data=np.asarray(result.mesh.cell_xy, dtype=np.float64))
    if hasattr(result.mesh, "cell_xyz"):
        geom.create_array("cell_xyz", data=np.asarray(result.mesh.cell_xyz, dtype=np.float64))
        root.attrs["dimension"] = result.mesh.dimension
    else:
        root.attrs["dimension"] = "2d"
    if hasattr(result.mesh, "cell_area"):
        geom.create_array("cell_area", data=np.asarray(result.mesh.cell_area, dtype=np.float64))
    geom.create_array("cell_vol", data=np.asarray(result.mesh.cell_vol, dtype=np.float64))
    geom.create_array("cell_sa", data=np.asarray(result.mesh.cell_sa, dtype=np.float64))
    geom.create_array("edge_src", data=np.asarray(result.mesh.edge_src, dtype=np.int32))
    geom.create_array("edge_dst", data=np.asarray(result.mesh.edge_dst, dtype=np.int32))
    geom.create_array("edge_area", data=np.asarray(result.mesh.edge_area, dtype=np.float64))

    return path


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
