"""Measure synchronized JAX stepping and audit mixed precision against FP64."""

from __future__ import annotations

from math import ceil, sqrt
from time import perf_counter

import jax
import numpy as np

from betse_next.config import SolverConfig
from betse_next.mesh import build_voronoi_from_points
from betse_next.physics import default_controls, initialize_state, mesh_to_jax, step_state
from betse_next.presets import get_animal_preset


def _devices(requested):
    result = []
    for platform in ("cpu", "gpu") if requested == "both" else (requested,):
        try:
            devices = jax.devices(platform)
        except RuntimeError as error:
            raise ValueError(f"JAX cannot initialize a {platform.upper()} backend: {error}") from error
        if not devices:
            raise ValueError(f"JAX found no {platform.upper()} device.")
        result.append(devices[0])
    return result


def _make_case(n, seed):
    cfg = get_animal_preset("mammalian_epithelium").config
    cfg.solver = SolverConfig(dt=5e-4)
    radius = cfg.tissue.cell_radius
    cols = ceil(sqrt(n))
    y, x = np.divmod(np.arange(n), cols)
    xy = np.column_stack((x, y)) * (2 * radius)
    xy -= xy.mean(axis=0)
    xy += np.random.default_rng(seed).uniform(-0.12 * radius, 0.12 * radius, xy.shape)
    mesh = build_voronoi_from_points(xy, cell_radius=radius, cell_height=cfg.tissue.cell_height)
    # A focal pulse and a spatial K+ perturbation keep the benchmark away from a null solve.
    width = max(4 * radius, float(np.ptp(xy[:, 0])) * 0.08)
    patch = np.exp(-np.sum(xy * xy, axis=1) / (2 * width**2))
    state = initialize_state(cfg, mesh)
    state = state._replace(c_env=state.c_env.at[cfg.ions.names.index("K")].add(0.25 * patch))
    controls = default_controls(cfg, mesh)
    controls = controls._replace(v_clamp_i=controls.v_clamp_i + 0.02 * patch)
    return cfg, mesh, (state, mesh_to_jax(mesh), controls)


def _time_run(cfg, inputs, steps, repeats):
    @jax.jit
    def advance(state, mesh, controls):
        def body(current, _):
            return step_state(current, mesh, controls, cfg), None

        return jax.lax.scan(body, state, None, length=steps)[0]

    start = perf_counter()
    compiled = advance.lower(*inputs).compile()
    compile_seconds = perf_counter() - start
    start = perf_counter()
    output = jax.block_until_ready(compiled(*inputs))
    first_seconds = perf_counter() - start
    timings = []
    for _ in range(repeats):
        start = perf_counter()
        jax.block_until_ready(compiled(*inputs))
        timings.append(perf_counter() - start)
    start = perf_counter()
    values = np.asarray(output.vm), np.asarray(output.c_env), np.asarray(output.phi_env)
    download = perf_counter() - start
    if not all(np.isfinite(value).all() for value in values):
        raise RuntimeError("The benchmark produced nonfinite voltage or extracellular concentrations.")

    return {
        "compile_s": compile_seconds,
        "first_execution_s": first_seconds,
        "warm_median_s": float(np.median(timings)),
        "warm_min_s": min(timings),
        "download_s": download,
    }, values


def run_benchmark(sizes, *, device="cpu", precision="both", steps=20, repeats=3, seed=11):
    sizes = list(sizes)
    if not sizes or any(n < 4 for n in sizes) or steps < 1 or repeats < 1 or seed < 0:
        raise ValueError("Use mesh sizes of at least 4 and positive steps and repeats, with a nonnegative seed.")
    devices = _devices(device)
    cpu = jax.devices("cpu")[0]
    rows = []
    for n in sizes:
        with jax.default_device(cpu):
            start = perf_counter()
            cfg, mesh, inputs = _make_case(n, seed)
            jax.block_until_ready(inputs)
            setup = perf_counter() - start
            potassium = cfg.ions.names.index("K")
        for target in devices:
            start = perf_counter()
            resident = jax.block_until_ready(jax.device_put(inputs, target))
            upload = perf_counter() - start
            modes = ("float64", "mixed") if precision == "both" else (precision,)
            reference = None
            for mode in modes:
                run_cfg = cfg.model_copy(deep=True)
                run_cfg.ecm.poisson_precision = "float32" if mode == "mixed" else "float64"
                timings, values = _time_run(run_cfg, resident, steps, repeats)
                row = {
                    "cells": mesh.n_cells,
                    "edges": mesh.n_edges,
                    "platform": target.platform,
                    "device": target.device_kind,
                    "precision": mode,
                    "setup_s": setup,
                    "upload_s": upload,
                    **timings,
                    "cell_steps_per_s": n * steps / timings["warm_median_s"],
                }
                if mode == "float64":
                    reference = values
                elif reference is not None:
                    differences = [np.max(np.abs(a - b)) for a, b in
                                   zip(values, reference, strict=True)]
                    row["max_vmem_error_mV"] = float(differences[0] * 1000)
                    row["max_potassium_error_mM"] = float(
                        np.max(np.abs(values[1][potassium] - reference[1][potassium])),
                    )
                    row["max_ecm_potential_error_mV"] = float(differences[2] * 1000)
                rows.append(row)

    return {"jax": jax.__version__, "preset": "mammalian_epithelium", "seed": seed,
            "steps": steps, "dt_s": cfg.solver.dt, "repeats": repeats, "results": rows}
