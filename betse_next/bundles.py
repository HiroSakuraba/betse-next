"""Portable Experiment Bundles, Versioned Manifests & GitHub Pages Demo Builder.

Provides:
- ExperimentManifest: versioned schema ("1.0") with config, seed, Zarr store, offline HTML
  replay, summary metrics, and SHA-256 artifact checksums.
- create_experiment_bundle / verify_experiment_bundle / replay_experiment_bundle:
  deterministic creation, tamper verification, and bit-reproducible re-execution.
- build_pages_site: static GitHub Pages demo gallery combining freshly generated offline
  replays with the interactive HTML viewers.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import shutil
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field
import zarr

from betse_next.config import SimulationConfig, TissueConfig
from betse_next.mesh import build_voronoi_tissue
from betse_next.presets import get_animal_preset
from betse_next.solver import run_simulation
from betse_next.storage import save_trajectory_zarr
from betse_next.wound_replay import WoundExperiment, run_wound_replay, write_wound_replay


BUNDLE_SCHEMA_VERSION = "1.0"
PACKAGE_VERSION = "0.2.0"


class ExperimentManifest(BaseModel):
    """Versioned, self-describing experiment manifest for reproducible bioelectric runs."""

    schema_version: str = BUNDLE_SCHEMA_VERSION
    betse_next_version: str = PACKAGE_VERSION
    experiment_type: Literal["simulation", "wound", "cortical"] = "wound"
    preset: str = "mammalian_epithelium"
    seed: int = 11
    epochs: int = 6
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    config: dict[str, Any] = Field(default_factory=dict)
    artifacts: dict[str, str] = Field(default_factory=dict)
    checksums_sha256: dict[str, str] = Field(default_factory=dict)
    summary: dict[str, Any] = Field(default_factory=dict)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_simple_simulation_replay_html(
    out_path: Path,
    preset: str,
    seed: int,
    times: np.ndarray,
    vmem_mV: np.ndarray,
) -> None:
    """Write a lightweight self-contained offline HTML summary/plot for a simulation bundle."""
    t_list = [round(float(x), 4) for x in times]
    mean_v = [round(float(np.mean(row)), 3) for row in vmem_mV]
    min_v = [round(float(np.min(row)), 3) for row in vmem_mV]
    max_v = [round(float(np.max(row)), 3) for row in vmem_mV]
    payload = json.dumps({"t": t_list, "mean": mean_v, "min": min_v, "max": max_v})
    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>betse-next Replay — {html.escape(preset)}</title>
<style>
  body {{ margin:0; font-family: system-ui, sans-serif; background:#0b1020; color:#e5ecff; padding:24px; }}
  .card {{ max-width:900px; margin:0 auto; background:#121a30; border:1px solid #263354; border-radius:12px; padding:20px; }}
  h1 {{ margin:0 0 8px; font-size:20px; }}
  p {{ color:#9fb2d9; margin:0 0 16px; font-size:14px; }}
  canvas {{ width:100%; height:320px; background:#090e1c; border-radius:8px; }}
</style>
</head>
<body>
<div class="card">
  <h1>betse-next Portable Simulation Replay</h1>
  <p>Preset: <b>{html.escape(preset)}</b> | Seed: <b>{seed}</b> | Cells: <b>{vmem_mV.shape[1]}</b> | Frames: <b>{len(t_list)}</b> | Final mean Vmem: <b>{mean_v[-1]:.2f} mV</b></p>
  <canvas id="plot" width="860" height="320"></canvas>
</div>
<script>
const data = {payload};
const c = document.getElementById('plot'), ctx = c.getContext('2d');
const pad = 42, w = c.width - 2*pad, h = c.height - 2*pad;
const vmin = Math.min(...data.min) - 2, vmax = Math.max(...data.max) + 2;
const tx = i => pad + (i / Math.max(1, data.t.length - 1)) * w;
const ty = v => pad + (1 - (v - vmin) / Math.max(1e-6, vmax - vmin)) * h;
ctx.strokeStyle = '#243252'; ctx.strokeRect(pad, pad, w, h);
ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 2; ctx.beginPath();
data.mean.forEach((v, i) => i ? ctx.lineTo(tx(i), ty(v)) : ctx.moveTo(tx(i), ty(v)));
ctx.stroke();
ctx.fillStyle = '#9fb2d9'; ctx.font = '12px monospace';
ctx.fillText(vmax.toFixed(1)+' mV', 4, pad+4);
ctx.fillText(vmin.toFixed(1)+' mV', 4, pad+h);
ctx.fillText('t = '+data.t[data.t.length-1]+' s', pad+w-80, pad+h+20);
</script>
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")


def create_experiment_bundle(
    out_dir: str | Path,
    *,
    experiment_type: Literal["simulation", "wound", "cortical"] = "wound",
    preset: str = "mammalian_epithelium",
    seed: int = 11,
    epochs: int = 6,
    nx: int = 6,
    ny: int = 6,
    total_time: float = 0.25,
    wound_experiment: WoundExperiment | None = None,
) -> Path:
    """Create a portable, checksummed experiment bundle directory and return `manifest.json` path."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / "config.json"
    zarr_path = root / "trajectory.zarr"
    replay_path = root / "replay.html"
    manifest_path = root / "manifest.json"

    if zarr_path.exists():
        shutil.rmtree(zarr_path)

    if experiment_type == "simulation":
        meta = get_animal_preset(preset)
        cfg = meta.config.model_copy(deep=True)
        cfg.tissue = TissueConfig(nx=nx, ny=ny, circular_clip=True, seed=seed)
        cfg.solver.total_time = float(total_time)
        mesh = build_voronoi_tissue(cfg.tissue)
        res = run_simulation(cfg, mesh)
        save_trajectory_zarr(res, zarr_path)
        vmem_mV = np.asarray(res.vmem, dtype=np.float64) * 1.0e3
        _write_simple_simulation_replay_html(replay_path, preset, seed, np.asarray(res.times), vmem_mV)

        cfg_dict = cfg.model_dump(mode="json")
        config_path.write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")
        summary = {
            "n_cells": int(mesh.n_cells),
            "frames": int(vmem_mV.shape[0]),
            "final_mean_vmem_mV": float(np.mean(vmem_mV[-1])),
            "final_std_vmem_mV": float(np.std(vmem_mV[-1])),
        }
    elif experiment_type == "wound":
        design = wound_experiment or WoundExperiment(preset=preset, seed=seed, epochs=epochs, cut_points_um=[(-12.0, 0.0), (12.0, 0.0)])
        replay = write_wound_replay(replay_path, seed=design.seed, epochs=design.epochs, experiment=design)

        # Save structured wound trajectory arrays to Zarr v3
        store = zarr.open_group(str(zarr_path), mode="w")
        store.attrs["experiment_type"] = "wound"
        store.attrs["preset"] = design.preset
        store.attrs["seed"] = int(design.seed)
        for idx, run in enumerate(replay["runs"]):
            grp = store.create_group(f"condition_{idx}")
            grp.attrs["label"] = run["label"]
            times_arr = np.array([fr["time"] for fr in run["frames"]], dtype=np.float64)
            mean_vm = np.array([float(np.mean(fr["fields"]["voltage"])) for fr in run["frames"]], dtype=np.float64)
            grp.create_array("times", data=times_arr)
            grp.create_array("mean_vmem_mV", data=mean_vm)

        cfg_dict = design.model_dump(mode="json")
        config_path.write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")
        last_frame = replay["runs"][0]["frames"][-1]
        summary = {
            "cut_cells": int(replay["cut_cells"]),
            "conditions": [r["label"] for r in replay["runs"]],
            "frames_per_condition": int(len(replay["runs"][0]["frames"])),
            "final_mean_vmem_mV": float(np.mean(last_frame["fields"]["voltage"])),
        }
        preset = design.preset
        seed = int(design.seed)
        epochs = int(design.epochs)
    else:
        from betse_next.neuroglial_workbench import CorticalExperiment, run_cortical_experiment

        exp = CorticalExperiment(seed=seed, n_steps=max(20, epochs * 10))
        out = run_cortical_experiment(exp)
        store = zarr.open_group(str(zarr_path), mode="w")
        store.attrs["experiment_type"] = "cortical"
        store.create_array("times", data=np.asarray(out["times"], dtype=np.float64))
        store.create_array("lfp_baseline", data=np.asarray(out["baseline"]["lfp"], dtype=np.float64))
        store.create_array("lfp_pulsed", data=np.asarray(out["pulsed"]["lfp"], dtype=np.float64))

        vm_dummy = np.asarray(out["pulsed"]["mean_vmem_mV"], dtype=np.float64)[:, None]
        _write_simple_simulation_replay_html(replay_path, "allen_cortex", seed, np.asarray(out["times"]), vm_dummy)
        cfg_dict = exp.model_dump(mode="json")
        config_path.write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")
        summary = {
            "n_cells": int(out["n_cells"]),
            "pci_baseline": float(out["baseline"]["metrics"]["pci"]),
            "pci_pulsed": float(out["pulsed"]["metrics"]["pci"]),
            "final_mean_vmem_mV": float(out["pulsed"]["mean_vmem_mV"][-1]),
        }

    artifacts = {
        "config": config_path.name,
        "zarr": zarr_path.name,
        "replay_html": replay_path.name,
    }
    checksums = {
        "config": _sha256_file(config_path),
        "replay_html": _sha256_file(replay_path),
    }

    manifest = ExperimentManifest(
        experiment_type=experiment_type,
        preset=preset,
        seed=seed,
        epochs=epochs,
        config=cfg_dict,
        artifacts=artifacts,
        checksums_sha256=checksums,
        summary=summary,
    )
    manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return manifest_path


def verify_experiment_bundle(manifest_path: str | Path, *, strict: bool = True) -> dict[str, Any]:
    """Validate an ExperimentManifest and verify SHA-256 checksums of bundled files."""
    mpath = Path(manifest_path)
    root = mpath.parent
    manifest = ExperimentManifest.model_validate_json(mpath.read_text(encoding="utf-8"))

    errors: list[str] = []
    checked: list[str] = []
    for key, rel in manifest.artifacts.items():
        target = root / rel
        if not target.exists():
            errors.append(f"Missing artifact '{key}': {rel}")
            continue
        if key in manifest.checksums_sha256:
            actual = _sha256_file(target)
            expected = manifest.checksums_sha256[key]
            if actual != expected:
                errors.append(f"SHA-256 mismatch for '{key}' ({rel}): expected {expected[:12]}, got {actual[:12]}")
            else:
                checked.append(rel)

    if errors and strict:
        raise ValueError("; ".join(errors))
    return {"valid": not errors, "errors": errors, "checked_files": checked, "manifest": manifest}


def replay_experiment_bundle(
    manifest_path: str | Path,
    *,
    out_html: str | Path | None = None,
) -> dict[str, Any]:
    """Re-execute a bundled experiment from `manifest.json` and check deterministic reproduction."""
    check = verify_experiment_bundle(manifest_path, strict=True)
    manifest: ExperimentManifest = check["manifest"]

    if manifest.experiment_type == "simulation":
        cfg = SimulationConfig.model_validate(manifest.config)
        mesh = build_voronoi_tissue(cfg.tissue)
        res = run_simulation(cfg, mesh)
        vmem_mV = np.asarray(res.vmem, dtype=np.float64) * 1.0e3
        reproduced_mean = float(np.mean(vmem_mV[-1]))
        if out_html is not None:
            _write_simple_simulation_replay_html(Path(out_html), manifest.preset, manifest.seed, np.asarray(res.times), vmem_mV)
    elif manifest.experiment_type == "wound":
        design = WoundExperiment.model_validate(manifest.config)
        if out_html is not None:
            replay = write_wound_replay(Path(out_html), seed=design.seed, epochs=design.epochs, experiment=design)
        else:
            replay = run_wound_replay(seed=design.seed, epochs=design.epochs, experiment=design)
        reproduced_mean = float(np.mean(replay["runs"][0]["frames"][-1]["fields"]["voltage"]))
    else:
        from betse_next.neuroglial_workbench import CorticalExperiment, run_cortical_experiment

        exp = CorticalExperiment.model_validate(manifest.config)
        out = run_cortical_experiment(exp)
        reproduced_mean = float(out["pulsed"]["mean_vmem_mV"][-1])

    recorded_mean = float(manifest.summary.get("final_mean_vmem_mV", reproduced_mean))
    diff_mV = abs(reproduced_mean - recorded_mean)
    return {
        "reproduced": diff_mV < 1.0e-6,
        "recorded_mean_vmem_mV": recorded_mean,
        "reproduced_mean_vmem_mV": reproduced_mean,
        "abs_diff_mV": diff_mV,
        "experiment_type": manifest.experiment_type,
        "preset": manifest.preset,
        "seed": manifest.seed,
    }


def build_pages_site(
    out_dir: str | Path,
    *,
    generate_wound_demo: bool = True,
    seed: int = 11,
    epochs: int = 8,
) -> Path:
    """Build a static GitHub Pages gallery containing offline replays and interactive viewers."""
    site = Path(out_dir)
    site.mkdir(parents=True, exist_ok=True)
    (site / ".nojekyll").write_text("", encoding="utf-8")

    repo_root = Path(__file__).resolve().parents[1]
    viewers_dir = repo_root / "viewers"
    bench_ref = repo_root / "docs" / "benchmarks" / "cpu-reference.json"

    cards: list[tuple[str, str, str]] = []

    if generate_wound_demo:
        wound_file = site / "wound_repair_demo.html"
        write_wound_replay(wound_file, seed=seed, epochs=epochs)
        cards.append((
            "Wound Repair Lab (Live Solver Replay)",
            "Offline JAX-generated circular excision comparing intact feedback, reduced gap junctions, and uncoupled mechanics.",
            wound_file.name,
        ))

    viewer_meta = [
        ("betse_next_neuroglial_viewer.html", "Cortical Neuro-Glial Syncytium", "Heterogeneous neuronal + astrocytic bioelectric tissue with live WebSocket dock."),
        ("betse_next_3d_viewer.html", "3D Organoid & Spheroid Viewer", "Interactive Three.js 2.5D curved organoid and 3D volumetric spheroid explorer."),
        ("betse_next_morphogenesis_viewer.html", "Active Vertex-Model Morphogenesis", "Piezo1 mechanosensing, vertex relaxation, and depolarization-gated division."),
        ("betse_next_control_grn_studio.html", "Closed-Loop MPC & GRN Studio", "Receding-horizon bioelectric control and compiled gene regulatory feedback."),
        ("betse_next_viewer.html", "2D Voronoi Bioelectric Viewer", "Interactive 2D tissue membrane potential and extracellular ion field viewer."),
        ("betse_next_roadmap.html", "Architecture & Validation Roadmap", "DEC solver architecture, BETSE validation metrics, and scaling benchmarks."),
    ]
    if viewers_dir.exists():
        js_client = viewers_dir / "betse_bridge_client.js"
        if js_client.exists():
            shutil.copy2(js_client, site / js_client.name)
        for fname, title, desc in viewer_meta:
            src = viewers_dir / fname
            if src.exists():
                shutil.copy2(src, site / fname)
                cards.append((title, desc, fname))

    if bench_ref.exists():
        shutil.copy2(bench_ref, site / "cpu-reference.json")

    card_html = "\n".join(
        f"""<a class="card" href="{html.escape(href)}">
  <h2>{html.escape(title)}</h2>
  <p>{html.escape(desc)}</p>
  <span class="cta">Open Demo →</span>
</a>"""
        for title, desc, href in cards
    )

    index_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>betse-next — Interactive Bioelectric Tissue Demos</title>
<style>
  :root {{ --bg:#080d1a; --panel:#111a2e; --border:#243456; --fg:#e8efff; --muted:#95a9d0; --accent:#38bdf8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family: system-ui, -apple-system, sans-serif; background:var(--bg); color:var(--fg); padding:32px 20px; }}
  header {{ max-width:1040px; margin:0 auto 28px; }}
  h1 {{ margin:0 0 8px; font-size:28px; letter-spacing:-0.02em; }}
  .sub {{ color:var(--muted); margin:0; font-size:15px; line-height:1.5; }}
  .grid {{ max-width:1040px; margin:0 auto; display:grid; grid-template-columns:repeat(auto-fit,minmax(290px,1fr)); gap:16px; }}
  .card {{ display:flex; flex-direction:column; text-decoration:none; color:inherit; background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:18px; transition:border-color 0.15s, transform 0.15s; }}
  .card:hover {{ border-color:var(--accent); transform:translateY(-2px); }}
  .card h2 {{ margin:0 0 8px; font-size:17px; color:#f4f8ff; }}
  .card p {{ margin:0 0 14px; font-size:13.5px; color:var(--muted); line-height:1.45; flex:1; }}
  .cta {{ font-size:13px; font-weight:600; color:var(--accent); }}
  footer {{ max-width:1040px; margin:28px auto 0; color:var(--muted); font-size:12.5px; }}
  footer a {{ color:var(--accent); }}
</style>
</head>
<body>
<header>
  <h1>betse-next Interactive Demos</h1>
  <p class="sub">Differentiable JAX-accelerated Discrete Exterior Calculus (DEC) bioelectric tissue simulator — offline solver replays and browser viewers.</p>
</header>
<main class="grid">
{card_html}
</main>
<footer>
  Source: <a href="https://github.com/HiroSakuraba/betse-next">HiroSakuraba/betse-next</a> (MIT License)
</footer>
</body>
</html>
"""
    index_path = site / "index.html"
    index_path.write_text(index_html, encoding="utf-8")
    return index_path
