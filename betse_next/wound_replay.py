"""Export paired, solver-generated wound experiments as an offline HTML replay."""

from __future__ import annotations

from importlib.resources import files
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from betse_next.config import MorphogenesisConfig, SolverConfig, TissueConfig
from betse_next.mesh import build_voronoi_tissue
from betse_next.morphogenesis import run_morphogenesis
from betse_next.presets import get_animal_preset
from betse_next.solver import run_simulation


def run_wound_replay(seed: int = 11, epochs: int = 20) -> dict:
    """Branch three conditions from a common pre-wound epithelial state."""
    if epochs < 1 or seed < 0:
        raise ValueError("Use a nonnegative seed and at least one post-cut epoch")

    cfg = get_animal_preset("mammalian_epithelium").config.model_copy(deep=True)
    cfg.tissue = TissueConfig(nx=9, ny=9, circular_clip=True, seed=seed)
    cfg.solver = SolverConfig(dt=5e-4, total_time=0.40, sample_every=800)
    cfg.morphogenesis = MorphogenesisConfig(
        enabled=True, mitosis_enabled=False, piezo_strain_half=0.04, mech_substeps=4,
    )
    mesh = build_voronoi_tissue(cfg.tissue)
    state = run_simulation(cfg, mesh).final_state
    warmup = run_morphogenesis(cfg, mesh, n_epochs=3, bio_steps_per_epoch=40, init_state=state, seed=seed)
    mesh = warmup.meshes[-1]
    cut_time = float(warmup.final_state.t)

    cell_radius = cfg.tissue.cell_radius
    wound_radius = 2.35 * cell_radius
    remove = np.linalg.norm(mesh.cell_xy, axis=1) < wound_radius
    survivors = np.flatnonzero(~remove).tolist()
    grid = np.linspace(-wound_radius, wound_radius, 101)
    samples = np.column_stack([axis.ravel() for axis in np.meshgrid(grid, grid)])
    samples = samples[np.linalg.norm(samples, axis=1) <= wound_radius]

    low_coupling = cfg.model_copy(deep=True)
    low_coupling.gj.gj_surface *= 0.15
    low_feedback = cfg.model_copy(deep=True)
    low_feedback.morphogenesis.piezo_enabled = False
    low_feedback.morphogenesis.vmem_swelling_gain = 0.0
    low_feedback.morphogenesis.galvanotaxis_mobility = 0.0

    conditions = (
        ("Intact feedback", "Standard signaling and mechanical feedback", cfg),
        ("Reduced gap junctions", "Gap-junction permeability at 15% of intact", low_coupling),
        ("Feedback off", "Piezo, voltage-driven swelling and galvanotaxis off. Passive mechanics stays on.",
         low_feedback),
    )
    runs = []
    for label, detail, condition in conditions:
        trajectory = run_morphogenesis(
            condition, mesh, n_epochs=epochs, bio_steps_per_epoch=40, init_state=warmup.final_state,
            ablation_schedule={1: lambda _: remove}, seed=seed,
        )
        frames = []
        for i, geometry in enumerate(trajectory.meshes):
            ids = list(range(mesh.n_cells)) if i == 0 else survivors
            distances = cKDTree(geometry.cell_xy).query(samples)[0]
            fields = {
                "voltage": trajectory.vmem[i] * 1000,
                "potassium": trajectory.extracellular[i][cfg.ions.names.index("K")],
                "strain": trajectory.strains[i] * 100,
            }
            if not all(np.isfinite(value).all() for value in (*fields.values(), geometry.cell_xy)):
                raise RuntimeError(f"{label} produced a nonfinite state at frame {i}")
            frames.append({
                "time": round(trajectory.times[i] - cut_time, 6),
                "ids": ids,
                "centers": (geometry.cell_xy * 1e6).round(4).tolist(),
                "polygons": [(p * 1e6).round(4).tolist() for p in geometry.polygons],
                "fields": {name: values.round(5).tolist() for name, values in fields.items()},
                "open_area": round(float(np.mean(distances > cell_radius) * np.pi * (wound_radius * 1e6) ** 2), 4),
                "fluid_only_edges": int(np.count_nonzero(~geometry.contact_mask)),
            })
        runs.append({
            "label": label, "detail": detail, "frames": frames,
            "removed_fmol": (np.sum(trajectory.removed_ions, axis=0) * 1e15).round(5).tolist(),
        })

    bounds = np.concatenate([p for run in runs for frame in run["frames"] for p in frame["polygons"]])
    scales = {}
    for name, label, unit in (
        ("voltage", "Membrane voltage", "mV"),
        ("potassium", "Extracellular potassium", "mM"),
        ("strain", "Tensile strain", "%"),
    ):
        values = np.concatenate([frame["fields"][name] for run in runs for frame in run["frames"]])
        scales[name] = {"label": label, "unit": unit, "min": float(values.min()), "max": float(values.max())}

    return {
        "version": 1, "seed": seed, "cut_cells": int(remove.sum()),
        "cell_count": mesh.n_cells, "wound_radius_um": wound_radius * 1e6,
        "bounds_um": [bounds.min(axis=0).tolist(), bounds.max(axis=0).tolist()],
        "ion_names": cfg.ions.names, "fields": scales, "runs": runs,
    }


def write_wound_replay(output: Path, *, seed: int = 11, epochs: int = 20) -> dict:
    """Embed validated replay frames in the packaged offline viewer."""
    replay = run_wound_replay(seed=seed, epochs=epochs)
    template = files("betse_next").joinpath("data/wound_replay.html").read_text(encoding="utf-8")
    payload = json.dumps(replay, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("<!-- REPLAY_DATA -->", payload), encoding="utf-8")
    return replay
