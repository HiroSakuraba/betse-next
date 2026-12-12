"""Command-Line Interface (`betse-next`) for running, sweeping, importing, and live-serving."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
import numpy as np

from betse_next.adaptive import run_jax_adaptive_simulation
from betse_next.betse_yaml import import_betse_yaml
from betse_next.bridge import LiveSimulationBridge
from betse_next.config import SimulationConfig, TissueConfig
from betse_next.heterogeneous import build_cortical_neuroglial_tissue
from betse_next.mesh import build_voronoi_tissue
from betse_next.atlas_importer import get_mini_atlas_preset, load_mini_atlas_presets
from betse_next.presets import get_animal_preset, list_animal_presets
from betse_next.solver import run_simulation
from betse_next.storage import run_streaming_simulation, save_trajectory_zarr
from betse_next.surrogate import run_qmc_sweep


def _resolve_config(preset: str | None, nx: int, ny: int, total_time: float | None) -> SimulationConfig:
    if preset and preset != "default":
        meta = get_mini_atlas_preset(preset) if preset.startswith('m1_') else get_animal_preset(preset)
        cfg = meta.config.model_copy(deep=True)
    else:
        cfg = SimulationConfig()
    cfg.tissue = TissueConfig(nx=nx, ny=ny, circular_clip=True)
    if total_time is not None:
        cfg.solver.total_time = float(total_time)
    return cfg


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="betse-next",
        description="Differentiable JAX-accelerated DEC bioelectric tissue simulator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # list-presets
    sub.add_parser("list-presets", help="List all built-in animal and M1 Patch-seq presets.")

    # run
    p_run = sub.add_parser("run", help="Run a bioelectric tissue simulation.")
    p_run.add_argument("--preset", default="default", help="Preset name (e.g. mammalian_epithelium, m1_it).")
    p_run.add_argument("--nx", type=int, default=8, help="Tissue grid width.")
    p_run.add_argument("--ny", type=int, default=8, help="Tissue grid height.")
    p_run.add_argument("--time", type=float, default=0.5, help="Total simulation time [s].")
    p_run.add_argument("--adaptive", action="store_true", help="Use pure-JAX XLA adaptive stepping.")
    p_run.add_argument("--stream-zarr", type=str, default=None, help="Stream trajectory directly to Zarr v3 store.")
    p_run.add_argument("--out", type=str, default=None, help="Save trajectory to Zarr v3 store.")
    p_run.add_argument("--precision", choices=("float64", "mixed"), default="float64",
                       help="Mixed uses FP32 for ECM Poisson and FP64 for the remaining state and physics.")

    p_bench = sub.add_parser("benchmark", help="Measure JAX solver throughput and precision error.")
    p_bench.add_argument("--sizes", nargs="+", type=int, default=[100, 1000, 10000, 50000])
    p_bench.add_argument("--device", choices=("cpu", "gpu", "both"), default="cpu")
    p_bench.add_argument("--precision", choices=("float64", "mixed", "both"), default="both")
    p_bench.add_argument("--steps", type=int, default=20)
    p_bench.add_argument("--repeats", type=int, default=3)
    p_bench.add_argument("--seed", type=int, default=11)
    p_bench.add_argument("--out", type=Path, help="Write the JSON result to this file.")

    p_wound = sub.add_parser("wound-replay", help="Run and export a paired wound study as offline HTML.")
    p_wound.add_argument("--out", type=Path, required=True, help="Output HTML path.")
    p_wound.add_argument("--seed", type=int, default=11)
    p_wound.add_argument("--epochs", type=int, default=20, help="Number of post-cut frames per condition.")
    p_wound.add_argument("--experiment", type=Path, help="Run a saved workbench experiment JSON.")

    p_workbench = sub.add_parser("serve-wound", help="Open a local wound experiment workbench.")
    p_workbench.add_argument("--port", type=int, default=8766, help="Local listening port.")

    # sweep
    p_sw = sub.add_parser("sweep", help="Run a parallel Sobol/LHS QMC parameter sweep via jax.vmap.")
    p_sw.add_argument("--preset", default="default", help="Preset name.")
    p_sw.add_argument("--samples", type=int, default=16, help="Number of QMC samples.")
    p_sw.add_argument("--method", choices=("sobol", "lhs"), default="sobol", help="QMC sampling design.")
    p_sw.add_argument("--steps", type=int, default=80, help="Steps per trajectory.")

    # serve
    p_srv = sub.add_parser("serve", help="Start the live Python/JAX WebSocket bridge server.")
    p_srv.add_argument("--preset", default="default", help="Preset name or 'cortical' for neuro-glial syncytium.")
    p_srv.add_argument("--nx", type=int, default=8, help="Tissue grid width.")
    p_srv.add_argument("--ny", type=int, default=8, help="Tissue grid height.")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host.")
    p_srv.add_argument("--port", type=int, default=8765, help="WebSocket port.")
    p_srv.add_argument("--json", action="store_true", help="Stream JSON frames instead of binary Float32Array.")

    # import-yaml
    p_yml = sub.add_parser("import-yaml", help="Validate and convert a legacy BETSE sim_config.yaml.")
    p_yml.add_argument("yaml_path", type=str, help="Path to legacy BETSE sim_config.yaml.")
    p_yml.add_argument("--out-json", type=str, default=None, help="Optional output path for SimulationConfig JSON.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "list-presets":
        for name in list_animal_presets():
            meta = get_animal_preset(name)
            print(f"{name:24s} | {meta.species:32s} | Vrest={meta.expected_vrest_mV[0]:.0f}..{meta.expected_vrest_mV[1]:.0f} mV")
        for name, meta in load_mini_atlas_presets().items():
            print(f"{name:24s} | {meta.species:32s} | Vrest={meta.expected_vrest_mV[0]:.0f}..{meta.expected_vrest_mV[1]:.0f} mV")
        return 0

    if args.command == "run":
        cfg = _resolve_config(args.preset, args.nx, args.ny, args.time)
        cfg.ecm.poisson_precision = "float32" if args.precision == "mixed" else "float64"
        mesh = build_voronoi_tissue(cfg.tissue)
        if args.adaptive:
            st, n_acc, n_rej = run_jax_adaptive_simulation(cfg, mesh, t_end=args.time)
            mean_vm = float(np.mean(np.asarray(st.vm)) * 1e3)
            print(json.dumps({"n_cells": mesh.n_cells, "t": float(st.t), "mean_vmem_mV": round(mean_vm, 2), "n_accepted": n_acc, "n_rejected": n_rej}))
            return 0
        if args.stream_zarr:
            out_p, st = run_streaming_simulation(cfg, mesh, args.stream_zarr)
            mean_vm = float(np.mean(np.asarray(st.vm)) * 1e3)
            print(json.dumps({"zarr": str(out_p), "n_cells": mesh.n_cells, "mean_vmem_mV": round(mean_vm, 2)}))
            return 0
        res = run_simulation(cfg, mesh)
        mean_vm = float(np.mean(res.vmem[-1]) * 1e3)
        if args.out:
            save_trajectory_zarr(res, args.out)
        print(json.dumps({"n_cells": mesh.n_cells, "frames": int(res.vmem.shape[0]), "mean_vmem_mV": round(mean_vm, 2)}))
        return 0

    if args.command == "benchmark":
        from betse_next.benchmark import run_benchmark

        try:
            report = run_benchmark(args.sizes, device=args.device, precision=args.precision,
                                   steps=args.steps, repeats=args.repeats, seed=args.seed)
        except ValueError as error:
            parser.error(str(error))
        payload = json.dumps(report, indent=2, allow_nan=False)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(payload + "\n", encoding="utf-8")
        print(payload)
        return 0

    if args.command == "sweep":
        cfg = _resolve_config(args.preset, 6, 6, None)
        mesh = build_voronoi_tissue(cfg.tissue)
        ds = run_qmc_sweep(cfg, mesh, n_samples=args.samples, method=args.method, n_steps=args.steps)
        print(
            json.dumps(
                {
                    "method": args.method,
                    "samples": int(ds.X_params.shape[0]),
                    "vmem_min_mV": round(float(np.min(ds.Y_mean_vmem_mV)), 2),
                    "vmem_max_mV": round(float(np.max(ds.Y_mean_vmem_mV)), 2),
                }
            )
        )
        return 0

    if args.command == "wound-replay":
        from betse_next.wound_replay import WoundExperiment, write_wound_replay

        if args.seed < 0 or args.epochs < 1:
            parser.error("wound-replay requires a nonnegative seed and at least one epoch")
        try:
            design = None if args.experiment is None else WoundExperiment.model_validate_json(
                args.experiment.read_text(encoding="utf-8"),
            )
            replay = write_wound_replay(args.out, seed=args.seed, epochs=args.epochs, experiment=design)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(json.dumps({"output": str(args.out), "cut_cells": replay["cut_cells"],
                          "conditions": [run["label"] for run in replay["runs"]],
                          "frames_per_condition": len(replay["runs"][0]["frames"])}))
        return 0

    if args.command == "serve-wound":
        from betse_next.wound_workbench import serve_wound_workbench

        if not 0 <= args.port <= 65535:
            parser.error("serve-wound requires a port from 0 to 65535")
        serve_wound_workbench(args.port)
        return 0

    if args.command == "serve":
        mesh = build_voronoi_tissue(TissueConfig(nx=args.nx, ny=args.ny, circular_clip=True))
        if args.preset == "cortical":
            het = build_cortical_neuroglial_tissue(mesh)
            bridge = LiveSimulationBridge(
                het.config, het.mesh, controls=het.controls, init_state=het.init_state, binary_frames=not args.json
            )
        else:
            cfg = _resolve_config(args.preset, args.nx, args.ny, None)
            bridge = LiveSimulationBridge(cfg, mesh, binary_frames=not args.json)

        async def _serve_forever():
            srv = await bridge.serve(host=args.host, port=args.port)
            mode = "JSON" if args.json else "binary Float32Array"
            print(f"betse-next live bridge listening on ws://{args.host}:{args.port} ({mode}, {mesh.n_cells} cells)")
            async with srv:
                await srv.serve_forever()

        asyncio.run(_serve_forever())
        return 0

    if args.command == "import-yaml":
        cfg = import_betse_yaml(args.yaml_path)
        payload = cfg.model_dump_json(indent=2)
        if args.out_json:
            Path(args.out_json).write_text(payload, encoding="utf-8")
        else:
            print(payload)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
