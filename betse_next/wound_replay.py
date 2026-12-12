"""Run paired wound experiments and export them as offline HTML replays.

Supports multi-preset tissues (mammalian_epithelium, planarian_blastema, axolotl_blastema,
xenopus_embryo, cancer_depolarized), pharmacological GJ & Na+/K+-ATPase pump interventions,
depolarization-gated mitosis, coupled mechanosensitive Ca2+/IP3 wound waves, and JAX
inverse-design bioelectric rescue optimization.
"""

from __future__ import annotations

from functools import lru_cache
from importlib.resources import files
import json
from pathlib import Path
from typing import Literal

import jax.numpy as jnp
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.spatial import cKDTree

from betse_next.calcium import CalciumConfig, init_calcium_state, step_calcium
from betse_next.config import MorphogenesisConfig, SolverConfig, TissueConfig
from betse_next.mesh import build_voronoi_tissue
from betse_next.morphogenesis import ablate_cells, run_morphogenesis
from betse_next.physics import default_controls, mesh_to_jax
from betse_next.presets import get_animal_preset, list_animal_presets
from betse_next.solver import optimize_bioelectric_pattern, run_simulation

BIO_STEPS = 40


class WoundExperiment(BaseModel):
    """Portable settings for one cut and paired bioelectric/pharmacological interventions."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    version: Literal[1] = 1
    seed: int = Field(11, ge=0, le=2**32 - 1)
    preset: str = "mammalian_epithelium"
    epochs: int = Field(12, ge=1, le=80)
    cut_epoch: int = Field(1, ge=1)
    cut_points_um: tuple[tuple[float, float], tuple[float, float]]
    radius_um: float = Field(6.0, ge=2.0, le=18.0)
    junction_percent: float = Field(15.0, ge=0.0, le=100.0)
    pump_percent: float = Field(100.0, ge=0.0, le=200.0)
    mitosis_enabled: bool = False
    calcium_wave: bool = False
    optimize_rescue: bool = False
    target_vmem_mV: float = Field(-65.0, ge=-100.0, le=10.0)

    @model_validator(mode="after")
    def check_schedule(self) -> WoundExperiment:
        if self.cut_epoch > self.epochs:
            raise ValueError("The cut must occur before the run ends.")
        if np.max(np.abs(self.cut_points_um)) > 250:
            raise ValueError("Cut coordinates must be inside the experiment field.")
        valid_presets = set(list_animal_presets())
        if self.preset not in valid_presets:
            raise ValueError(f"Unknown preset '{self.preset}'. Choose from: {sorted(valid_presets)}")
        return self


@lru_cache(maxsize=8)
def _prepare_sheet(seed: int, preset: str = "mammalian_epithelium", mitosis_enabled: bool = False):
    cfg = get_animal_preset(preset).config.model_copy(deep=True)
    cfg.tissue = TissueConfig(nx=9, ny=9, circular_clip=True, seed=seed)
    cfg.solver = SolverConfig(dt=5e-4, total_time=0.40, sample_every=800)
    cfg.morphogenesis = MorphogenesisConfig(
        enabled=True,
        mitosis_enabled=mitosis_enabled,
        piezo_strain_half=0.04,
        mech_substeps=4,
    )
    mesh = build_voronoi_tissue(cfg.tissue)
    state = run_simulation(cfg, mesh).final_state
    warmup = run_morphogenesis(
        cfg,
        mesh,
        n_epochs=3,
        bio_steps_per_epoch=BIO_STEPS,
        init_state=state,
        seed=seed,
    )
    return cfg, warmup.meshes[-1], warmup.final_state


def wound_preview(seed: int, preset: str = "mammalian_epithelium") -> dict:
    """Return the actual equilibrated geometry at the start of the replay."""
    cfg, mesh, _ = _prepare_sheet(seed, preset=preset)
    polygons = [p * 1e6 for p in mesh.polygons]
    vertices = np.concatenate(polygons)
    return {
        "preset": preset,
        "presets": list_animal_presets(),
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


def _compute_wound_calcium_frames(trajectory, cut_epoch: int, endpoints: np.ndarray, cut_radius: float, gj_scale: float):
    """Integrate mechanosensitive Piezo1 -> IP3 -> ER Ca2+ wound wave across replay frames."""
    ca_cfg = CalciumConfig()
    ca_frames: list[np.ndarray] = []
    ca_state = init_calcium_state(trajectory.meshes[0].n_cells, ca_cfg)

    for i, geometry in enumerate(trajectory.meshes):
        n = geometry.n_cells
        if ca_state.ca_cyt.shape[0] != n:
            # Remap Ca2+ state cleanly after ablation/mitosis via nearest-neighbor cell positions
            prev_xy = trajectory.meshes[i - 1].cell_xy
            _, nn = cKDTree(prev_xy).query(geometry.cell_xy)
            ca_state = type(ca_state)(
                ca_cyt=jnp.asarray(np.asarray(ca_state.ca_cyt)[nn], dtype=jnp.float64),
                ca_er=jnp.asarray(np.asarray(ca_state.ca_er)[nn], dtype=jnp.float64),
                ip3=jnp.asarray(np.asarray(ca_state.ip3)[nn], dtype=jnp.float64),
                h_ip3r=jnp.asarray(np.asarray(ca_state.h_ip3r)[nn], dtype=jnp.float64),
            )
        if i >= cut_epoch:
            mesh_arr = mesh_to_jax(geometry)
            vm_j = jnp.asarray(trajectory.vmem[i], dtype=jnp.float64)
            gj_open = jnp.asarray(geometry.contact_mask, dtype=jnp.float64) * float(gj_scale)
            # Mechanosensitive IP3 burst at wound edge + strained cells
            dist = _distance_to_cut(geometry.cell_xy, endpoints)
            margin = np.exp(-((np.maximum(dist - cut_radius, 0.0)) / (1.8 * trajectory.config.tissue.cell_radius)) ** 2)
            strain_drive = np.clip(trajectory.strains[i] * 8.0, 0.0, 1.0)
            ip3_stim = jnp.asarray(1.4 * margin + 0.4 * strain_drive, dtype=jnp.float64)
            for _ in range(10):
                ca_state = step_calcium(
                    ca_state, vm_j, gj_open, mesh_arr, ca_cfg, dt=0.01, ip3_stim=ip3_stim
                )
        ca_frames.append(np.asarray(ca_state.ca_cyt, dtype=np.float64))
    return ca_frames


def _replay_frames(
    trajectory,
    start_time,
    cut_epoch,
    survivors,
    samples,
    cut_area,
    cell_radius,
    potassium,
    ca_frames: list[np.ndarray] | None = None,
):
    for i, geometry in enumerate(trajectory.meshes):
        n_cells = geometry.n_cells
        if i < cut_epoch:
            ids = list(range(n_cells))
        elif len(survivors) == n_cells:
            ids = survivors
        else:
            ids = list(range(n_cells))
        distances = cKDTree(geometry.cell_xy).query(samples)[0]
        fields = {
            "voltage": trajectory.vmem[i] * 1000,
            "potassium": trajectory.extracellular[i][potassium],
            "strain": trajectory.strains[i] * 100,
        }
        if ca_frames is not None:
            fields["calcium"] = ca_frames[i]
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
    preset = "mammalian_epithelium"
    mitosis_enabled = False
    calcium_wave = False
    optimize_rescue = False
    pump_percent = 100.0
    target_vmem_mV = -65.0

    if experiment is not None:
        seed, epochs = experiment.seed, experiment.epochs
        preset = experiment.preset
        mitosis_enabled = experiment.mitosis_enabled
        calcium_wave = experiment.calcium_wave
        optimize_rescue = experiment.optimize_rescue
        pump_percent = experiment.pump_percent
        target_vmem_mV = experiment.target_vmem_mV
    if epochs < 1 or seed < 0:
        raise ValueError("Use a nonnegative seed and at least one epoch.")

    cfg, initial_mesh, state = _prepare_sheet(seed, preset=preset, mitosis_enabled=mitosis_enabled)
    start_time = float(state.t)
    cell_radius = cfg.tissue.cell_radius
    cut_radius = 2.35 * cell_radius if experiment is None else experiment.radius_um * 1e-6
    cut_epoch = 1 if experiment is None else experiment.cut_epoch
    endpoints = np.zeros((2, 2)) if experiment is None else np.asarray(experiment.cut_points_um) * 1e-6
    percent = 15.0 if experiment is None else experiment.junction_percent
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
        pre_ca = (
            _compute_wound_calcium_frames(before, cut_epoch + 10, endpoints, cut_radius, 1.0)
            if calcium_wave
            else None
        )
        prefix = list(
            _replay_frames(before, start_time, cut_epoch, [], samples, cut_area, cell_radius, potassium, pre_ca)
        )[:-1]
    remove = _distance_to_cut(mesh.cell_xy, endpoints) < cut_radius
    if not np.any(remove):
        raise ValueError("The cut misses every cell. Move it onto the tissue or widen it.")
    survivors = np.flatnonzero(~remove).tolist()
    if len(survivors) < 4:
        raise ValueError("This cut removes too much tissue. Draw a shorter or narrower cut.")

    low_coupling = cfg.model_copy(deep=True)
    low_coupling.gj.gj_surface *= percent / 100.0
    if pump_percent != 100.0:
        low_coupling.pump.alpha_NaK *= pump_percent / 100.0

    interv_label = f"Junctions at {percent:g}%" if experiment else "Reduced gap junctions"
    interv_detail = f"Gap-junction permeability at {percent:g}% of intact"
    if pump_percent != 100.0:
        interv_label += f" · Pump {pump_percent:g}%"
        interv_detail += f"; Na+/K+ pump at {pump_percent:g}%"

    conditions: list[tuple[str, str, object, float]] = [
        ("Intact feedback", "Standard signaling and mechanical feedback", cfg, 1.0),
        (interv_label, interv_detail, low_coupling, percent / 100.0),
    ]
    if experiment is None:
        low_feedback = cfg.model_copy(deep=True)
        low_feedback.morphogenesis.piezo_enabled = False
        low_feedback.morphogenesis.vmem_swelling_gain = 0.0
        low_feedback.morphogenesis.galvanotaxis_mobility = 0.0
        conditions.append((
            "Feedback off",
            "Piezo, voltage-driven swelling and galvanotaxis off. Passive mechanics stays on.",
            low_feedback,
            1.0,
        ))

    rescue_meta: dict | None = None
    if optimize_rescue:
        wounded_mesh, wounded_state = ablate_cells(mesh, state, remove)
        opt_cfg = cfg.model_copy(deep=True)
        opt_cfg.solver = SolverConfig(dt=cfg.solver.dt, total_time=cfg.solver.dt * 25, sample_every=25)
        target_v = np.full(wounded_mesh.n_cells, target_vmem_mV * 1.0e-3, dtype=np.float64)
        inv = optimize_bioelectric_pattern(
            opt_cfg,
            wounded_mesh,
            target_vmem=target_v,
            n_sim_steps=25,
            n_opt_iters=12,
            lr=0.18,
        )
        na_mult = float(np.mean(np.asarray(inv.optimized_dm_scale[0])))
        k_mult = float(np.mean(np.asarray(inv.optimized_dm_scale[1])))
        rescue_cfg = cfg.model_copy(deep=True)
        dm = list(rescue_cfg.ions.Dm)
        dm[0] = dm[0] * float(np.clip(na_mult, 0.15, 4.0))
        dm[1] = dm[1] * float(np.clip(k_mult, 0.25, 4.0))
        rescue_cfg.ions.Dm = tuple(dm)
        rescue_meta = {
            "target_vmem_mV": target_vmem_mV,
            "initial_loss_mV2": round(float(inv.loss_history[0]) * 1e6, 3),
            "final_loss_mV2": round(float(inv.loss_history[-1]) * 1e6, 3),
            "mean_dm_na_mult": round(na_mult, 3),
            "mean_dm_k_mult": round(k_mult, 3),
        }
        conditions.append((
            "JAX Optimized Rescue",
            f"jax.grad inverse design targeting {target_vmem_mV:g} mV (Dm_Na×{na_mult:.2f}, Dm_K×{k_mult:.2f})",
            rescue_cfg,
            1.0,
        ))

    runs = []
    for label, detail, condition, gj_s in conditions:
        trajectory = run_morphogenesis(
            condition, mesh, n_epochs=epochs - cut_epoch + 1, bio_steps_per_epoch=BIO_STEPS,
            init_state=state, ablation_schedule={1: lambda _: remove}, seed=seed,
        )
        ca_suf = (
            _compute_wound_calcium_frames(trajectory, 1, endpoints, cut_radius, gj_s)
            if calcium_wave
            else None
        )
        suffix = list(
            _replay_frames(trajectory, start_time, 1, survivors, samples, cut_area, cell_radius, potassium, ca_suf)
        )
        runs.append({
            "label": label, "detail": detail, "frames": prefix + suffix,
            "removed_fmol": (np.sum(trajectory.removed_ions, axis=0) * 1e15).round(5).tolist(),
        })

    bounds = np.concatenate([p for run in runs for frame in run["frames"] for p in frame["polygons"]])
    field_defs = [
        ("voltage", "Membrane voltage", "mV"),
        ("potassium", "Extracellular potassium", "mM"),
        ("strain", "Tensile strain", "%"),
    ]
    if calcium_wave:
        field_defs.append(("calcium", "Cytosolic Ca2+ wave", "µM"))

    scales = {}
    for name, label, unit in field_defs:
        values = np.concatenate([frame["fields"][name] for run in runs for frame in run["frames"]])
        scales[name] = {"label": label, "unit": unit, "min": float(values.min()), "max": float(values.max())}

    out = {
        "version": 1, "seed": seed, "preset": preset, "cut_cells": int(remove.sum()), "cut_frame": cut_epoch,
        "cell_count": initial_mesh.n_cells, "wound_radius_um": cut_radius * 1e6,
        "cut_points_um": (endpoints * 1e6).tolist(),
        "bounds_um": [bounds.min(axis=0).tolist(), bounds.max(axis=0).tolist()],
        "ion_names": cfg.ions.names, "fields": scales, "runs": runs,
        "experiment": None if experiment is None else experiment.model_dump(mode="json"),
    }
    if rescue_meta is not None:
        out["rescue_optimization"] = rescue_meta
    return out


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
