"""Run paired wound experiments and export them as offline HTML replays."""

from __future__ import annotations

from functools import lru_cache
from importlib.resources import files
import json
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.spatial import cKDTree

from betse_next.config import MorphogenesisConfig, SolverConfig, TissueConfig
from betse_next.mesh import build_voronoi_tissue
from betse_next.morphogenesis import run_morphogenesis
from betse_next.presets import get_animal_preset
from betse_next.solver import run_simulation

BIO_STEPS = 40


class WoundExperiment(BaseModel):
    """Portable settings for one cut and a paired gap-junction intervention."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    version: Literal[1] = 1
    seed: int = Field(11, ge=0, le=2**32 - 1)
    epochs: int = Field(12, ge=1, le=80)
    cut_epoch: int = Field(1, ge=1)
    cut_points_um: tuple[tuple[float, float], tuple[float, float]]
    radius_um: float = Field(6.0, ge=2.0, le=18.0)
    junction_percent: float = Field(15.0, ge=0.0, le=100.0)

    @model_validator(mode="after")
    def check_schedule(self) -> WoundExperiment:
        if self.cut_epoch > self.epochs:
            raise ValueError("The cut must occur before the run ends.")
        if np.max(np.abs(self.cut_points_um)) > 250:
            raise ValueError("Cut coordinates must be inside the experiment field.")
        return self


@lru_cache(maxsize=4)
def _prepare_sheet(seed):
    cfg = get_animal_preset("mammalian_epithelium").config.model_copy(deep=True)
    cfg.tissue = TissueConfig(nx=9, ny=9, circular_clip=True, seed=seed)
    cfg.solver = SolverConfig(dt=5e-4, total_time=0.40, sample_every=800)
    cfg.morphogenesis = MorphogenesisConfig(
        enabled=True, mitosis_enabled=False, piezo_strain_half=0.04, mech_substeps=4,
    )
    mesh = build_voronoi_tissue(cfg.tissue)
    state = run_simulation(cfg, mesh).final_state
    warmup = run_morphogenesis(cfg, mesh, n_epochs=3, bio_steps_per_epoch=BIO_STEPS,
                              init_state=state, seed=seed)
    return cfg, warmup.meshes[-1], warmup.final_state


def wound_preview(seed: int) -> dict:
    """Return the actual equilibrated geometry at the start of the replay."""
    cfg, mesh, _ = _prepare_sheet(seed)
    polygons = [p * 1e6 for p in mesh.polygons]
    vertices = np.concatenate(polygons)
    return {
        "centers": (mesh.cell_xy * 1e6).tolist(),
        "polygons": [p.tolist() for p in polygons],
        "bounds_um": [vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()],
        "frame_ms": 1000 * BIO_STEPS * cfg.solver.dt,
    }


def _distance_to_cut(points, endpoints):
    start, end = endpoints
    segment = end - start
    squared_length = segment @ segment
    if squared_length == 0:
        return np.linalg.norm(points - start, axis=1)
    fraction = np.clip((points - start) @ segment / squared_length, 0.0, 1.0)
    return np.linalg.norm(points - start - fraction[:, None] * segment, axis=1)


def _replay_frames(trajectory, start_time, cut_epoch, survivors, samples, cut_area, cell_radius, potassium):
    for i, geometry in enumerate(trajectory.meshes):
        ids = list(range(geometry.n_cells)) if i < cut_epoch else survivors
        distances = cKDTree(geometry.cell_xy).query(samples)[0]
        fields = {
            "voltage": trajectory.vmem[i] * 1000,
            "potassium": trajectory.extracellular[i][potassium],
            "strain": trajectory.strains[i] * 100,
        }
        if not all(np.isfinite(value).all() for value in (*fields.values(), geometry.cell_xy)):
            raise RuntimeError(f"The solver produced a nonfinite state at frame {i}.")
        yield {
            "time": round(trajectory.times[i] - start_time, 6),
            "ids": ids,
            "centers": (geometry.cell_xy * 1e6).round(4).tolist(),
            "polygons": [(p * 1e6).round(4).tolist() for p in geometry.polygons],
            "fields": {name: values.round(5).tolist() for name, values in fields.items()},
            "open_area": round(float(np.mean(distances > cell_radius) * cut_area), 4),
            "fluid_only_edges": int(np.count_nonzero(~geometry.contact_mask)),
        }


def run_wound_replay(seed: int = 11, epochs: int = 20, *, experiment: WoundExperiment | None = None) -> dict:
    """Branch conditions at the cut from one shared epithelial trajectory."""
    if experiment is not None:
        seed, epochs = experiment.seed, experiment.epochs
    if epochs < 1 or seed < 0:
        raise ValueError("Use a nonnegative seed and at least one epoch.")

    cfg, initial_mesh, state = _prepare_sheet(seed)
    start_time = float(state.t)
    cell_radius = cfg.tissue.cell_radius
    cut_radius = 2.35 * cell_radius if experiment is None else experiment.radius_um * 1e-6
    cut_epoch = 1 if experiment is None else experiment.cut_epoch
    endpoints = np.zeros((2, 2)) if experiment is None else np.asarray(experiment.cut_points_um) * 1e-6
    percent = 15 if experiment is None else experiment.junction_percent
    axes = [np.linspace(col.min() - cut_radius, col.max() + cut_radius, 101) for col in endpoints.T]
    samples = np.column_stack([axis.ravel() for axis in np.meshgrid(*axes)])
    samples = samples[_distance_to_cut(samples, endpoints) <= cut_radius]
    cut_area = (np.pi * cut_radius**2 + 2 * cut_radius * np.linalg.norm(endpoints[1] - endpoints[0])) * 1e12
    potassium = cfg.ions.names.index("K")

    mesh = initial_mesh
    prefix = []
    if cut_epoch > 1:
        before = run_morphogenesis(
            cfg, mesh, n_epochs=cut_epoch - 1, bio_steps_per_epoch=BIO_STEPS, init_state=state, seed=seed,
        )
        mesh, state = before.meshes[-1], before.final_state
        prefix = list(_replay_frames(before, start_time, cut_epoch, [], samples, cut_area,
                                     cell_radius, potassium))[:-1]
    remove = _distance_to_cut(mesh.cell_xy, endpoints) < cut_radius
    if not np.any(remove):
        raise ValueError("The cut misses every cell. Move it onto the tissue or widen it.")
    survivors = np.flatnonzero(~remove).tolist()
    if len(survivors) < 4:
        raise ValueError("This cut removes too much tissue. Draw a shorter or narrower cut.")

    low_coupling = cfg.model_copy(deep=True)
    low_coupling.gj.gj_surface *= percent / 100
    conditions = [
        ("Intact feedback", "Standard signaling and mechanical feedback", cfg),
        (f"Junctions at {percent:g}%" if experiment else "Reduced gap junctions",
         f"Gap-junction permeability at {percent:g}% of intact", low_coupling),
    ]
    if experiment is None:
        low_feedback = cfg.model_copy(deep=True)
        low_feedback.morphogenesis.piezo_enabled = False
        low_feedback.morphogenesis.vmem_swelling_gain = 0.0
        low_feedback.morphogenesis.galvanotaxis_mobility = 0.0
        conditions.append(("Feedback off", "Piezo, voltage-driven swelling and galvanotaxis off. "
                           "Passive mechanics stays on.", low_feedback))

    runs = []
    for label, detail, condition in conditions:
        trajectory = run_morphogenesis(
            condition, mesh, n_epochs=epochs - cut_epoch + 1, bio_steps_per_epoch=BIO_STEPS,
            init_state=state, ablation_schedule={1: lambda _: remove}, seed=seed,
        )
        suffix = list(_replay_frames(trajectory, start_time, 1, survivors, samples, cut_area,
                                    cell_radius, potassium))
        runs.append({
            "label": label, "detail": detail, "frames": prefix + suffix,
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
        "version": 1, "seed": seed, "cut_cells": int(remove.sum()), "cut_frame": cut_epoch,
        "cell_count": initial_mesh.n_cells, "wound_radius_um": cut_radius * 1e6,
        "cut_points_um": (endpoints * 1e6).tolist(),
        "bounds_um": [bounds.min(axis=0).tolist(), bounds.max(axis=0).tolist()],
        "ion_names": cfg.ions.names, "fields": scales, "runs": runs,
        "experiment": None if experiment is None else experiment.model_dump(mode="json"),
    }


def replay_template() -> str:
    return files("betse_next").joinpath("data/wound_replay.html").read_text(encoding="utf-8")


def render_replay(replay: dict) -> str:
    payload = json.dumps(replay, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return replay_template().replace("<!-- REPLAY_DATA -->", payload)


def write_wound_replay(output: Path, *, seed: int = 11, epochs: int = 20,
                       experiment: WoundExperiment | None = None) -> dict:
    """Embed validated replay frames in the packaged offline viewer."""
    replay = run_wound_replay(seed=seed, epochs=epochs, experiment=experiment)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_replay(replay), encoding="utf-8")
    return replay
