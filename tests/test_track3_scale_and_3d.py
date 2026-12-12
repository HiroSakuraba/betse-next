"""Track 3 tests: Two-level coarse-grid ECM preconditioner, 2.5D organoid morphogenesis,
mixed-precision QMC sweeps, FP32 GNN surrogates, and benchmark report comparison.
"""

from __future__ import annotations

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from betse_next import (
    BioelectricGNNSurrogate,
    SimulationConfig,
    ablate_cells_3d,
    build_gnn_node_features,
    build_organoid_sphere,
    build_voronoi_from_points,
    compare_benchmark_reports,
    initialize_state,
    run_organoid_morphogenesis,
    run_qmc_sweep,
    solve_ecm_potential,
    solve_ecm_potential_with_stats,
)
from betse_next.physics import mesh_to_jax as _mesh_to_jax


def test_two_level_coarse_grid_ecm_preconditioner():
    """Two-level coarse-grid PCG matches Jacobi/unpreconditioned CG and cuts iteration count."""
    cfg = SimulationConfig()
    cfg.ecm.enabled = True
    r = cfg.tissue.cell_radius
    # 20x20 grid (400 cells) where Jacobi PCG requires many iterations to diffuse globally
    gx, gy = np.meshgrid(np.arange(20), np.arange(20))
    xy = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float64) * (2.0 * r)
    xy -= xy.mean(axis=0)
    mesh = build_voronoi_from_points(xy, cell_radius=r, cell_height=cfg.tissue.cell_height)
    mesh_arr = _mesh_to_jax(mesh)

    state = initialize_state(cfg, mesh)
    # 20x heterogeneous extracellular conductivity + dipolar transmembrane current
    rng = np.random.default_rng(7)
    het = np.where(xy[:, 0] > 0.0, 20.0, 1.0)
    c_env = state.c_env * jnp.asarray(het[None, :], dtype=jnp.float64)
    I_mem = jnp.asarray(np.sin(xy[:, 0] / (5.0 * r)) * 1.0e-2 + rng.normal(0, 1e-4, mesh.n_cells))

    phi_jac, it_jac, res_jac = solve_ecm_potential_with_stats(
        I_mem, c_env, mesh_arr, cfg, preconditioner="jacobi", tol=1e-6, maxiter=400
    )
    phi_2l, it_2l, res_2l = solve_ecm_potential_with_stats(
        I_mem, c_env, mesh_arr, cfg, preconditioner="two_level", tol=1e-6, maxiter=400, coarse_blocks=25
    )

    assert res_jac <= 1e-5
    assert res_2l <= 1e-5
    assert it_2l < it_jac, f"Expected two_level ({it_2l}) < jacobi ({it_jac})"
    rel_diff = float(jnp.linalg.norm(phi_2l - phi_jac) / jnp.maximum(jnp.linalg.norm(phi_jac), 1e-30))
    assert rel_diff < 1e-4

    # Mixed-precision FP32 two-level solve stays accurate and finite
    cfg_fp32 = cfg.model_copy(deep=True)
    cfg_fp32.ecm.poisson_precision = "float32"
    phi_fp32 = solve_ecm_potential(
        I_mem, c_env, mesh_arr, cfg_fp32, preconditioner="two_level", tol=1e-5, maxiter=200, coarse_blocks=25
    )
    assert np.all(np.isfinite(np.asarray(phi_fp32)))
    rel_fp32 = float(jnp.linalg.norm(phi_fp32 - phi_jac) / jnp.maximum(jnp.linalg.norm(phi_jac), 1e-30))
    assert rel_fp32 < 1e-2


def test_2p5d_organoid_ablation_conserves_ions_and_relaxes():
    """2.5D curved-organoid ablation strictly conserves survivor ion moles and runs morphogenesis."""
    cfg = SimulationConfig()
    cfg.solver.dt = 1.0e-3
    cfg.morphogenesis.enabled = True
    cfg.morphogenesis.piezo_enabled = True
    cfg.morphogenesis.mech_substeps = 5

    organoid = build_organoid_sphere(n_cells=80, organoid_radius=80.0e-6, shell_thickness=10.0e-6)
    state0 = initialize_state(cfg, organoid)

    # Ablate polar cap (top z > 0.65 * max_z)
    rm_mask = organoid.cell_xyz[:, 2] > 0.65 * np.max(organoid.cell_xyz[:, 2])
    assert int(np.sum(rm_mask)) >= 4

    survivor_idx = np.flatnonzero(~rm_mask)
    moles_before = np.asarray(state0.c_cells[:, survivor_idx]) @ organoid.cell_vol[survivor_idx]

    wounded_mesh, wounded_state, removed_ions = ablate_cells_3d(organoid, state0, cfg, rm_mask)
    moles_after = np.asarray(wounded_state.c_cells) @ wounded_mesh.cell_vol

    assert wounded_mesh.n_cells == organoid.n_cells - int(np.sum(rm_mask))
    assert np.any(wounded_mesh.is_boundary), "Wound margin must be flagged as exposed boundary."
    assert np.allclose(moles_after, moles_before, rtol=1e-12, atol=1e-24)
    assert np.all(removed_ions > 0.0)

    traj = run_organoid_morphogenesis(
        cfg,
        organoid,
        n_epochs=2,
        bio_steps_per_epoch=15,
        ablation_schedule={1: lambda m: m.cell_xyz[:, 2] > 0.7 * np.max(m.cell_xyz[:, 2])},
    )
    assert len(traj.meshes) == 3
    assert traj.meshes[-1].n_cells < organoid.n_cells
    assert np.all(np.isfinite(traj.vmem[-1]))
    assert np.all(np.isfinite(traj.strains[-1]))
    assert float(np.max(np.abs(traj.strains[-1]))) > 0.0


def test_mixed_precision_qmc_sweep_and_fp32_gnn_surrogate():
    """Mixed-precision QMC sweep matches FP64 closely and FP32 GNN trains/predicts natively in float32."""
    cfg = SimulationConfig()
    cfg.solver.dt = 1.0e-3
    cfg.ecm.enabled = True
    r = cfg.tissue.cell_radius
    gx, gy = np.meshgrid(np.arange(4), np.arange(4))
    xy = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float64) * (2.0 * r)
    mesh = build_voronoi_from_points(xy, cell_radius=r, cell_height=cfg.tissue.cell_height)

    bounds = {"dm_na_scale": (0.8, 2.0), "pump_scale": (0.8, 1.4)}
    ds64 = run_qmc_sweep(cfg, mesh, bounds=bounds, n_samples=4, n_steps=20, seed=1, precision="float64")
    ds_mix = run_qmc_sweep(cfg, mesh, bounds=bounds, n_samples=4, n_steps=20, seed=1, precision="mixed")

    assert ds_mix.Y_vmem_mV.shape == (4, mesh.n_cells)
    assert np.max(np.abs(ds64.Y_vmem_mV - ds_mix.Y_vmem_mV)) < 0.5  # < 0.5 mV difference

    # Train BioelectricGNNSurrogate in native float32
    graphs = []
    for i in range(4):
        x_n = build_gnn_node_features(mesh, dm_na_scale=ds_mix.X_params[i, 0], pump_scale=ds_mix.X_params[i, 1])
        graphs.append((x_n, mesh, ds_mix.Y_vmem_mV[i]))

    gnn32 = BioelectricGNNSurrogate(hidden_dim=16, seed=0, dtype="float32")
    losses = gnn32.fit(graphs, n_epochs=60, lr=2e-2)
    assert losses[-1] < losses[0]
    assert all(v.dtype == jnp.float32 for v in gnn32.params.values())

    # Zero-shot generalization on a slightly larger 5x5 mesh in float32
    gx2, gy2 = np.meshgrid(np.arange(5), np.arange(5))
    xy2 = np.column_stack([gx2.ravel(), gy2.ravel()]).astype(np.float64) * (2.0 * r)
    mesh2 = build_voronoi_from_points(xy2, cell_radius=r, cell_height=cfg.tissue.cell_height)
    x_test = build_gnn_node_features(mesh2, dm_na_scale=1.2, pump_scale=1.0)
    pred = gnn32.predict(x_test, mesh2)
    assert pred.dtype == np.float32
    assert pred.shape == (mesh2.n_cells,)
    assert np.all(np.isfinite(pred))


def test_benchmark_report_comparison():
    """compare_benchmark_reports aligns CPU reference vs. candidate GPU report cleanly."""
    ref_path = Path(__file__).resolve().parents[1] / "docs" / "benchmarks" / "cpu-reference.json"
    baseline = json.loads(ref_path.read_text(encoding="utf-8"))

    # Construct a synthetic 5x faster GPU candidate report from baseline
    candidate = json.loads(json.dumps(baseline))
    for row in candidate["results"]:
        row["platform"] = "gpu"
        row["device"] = "NVIDIA GeForce GTX 1080"
        row["warm_median_s"] = row["warm_median_s"] / 5.0
        row["first_execution_s"] = row["first_execution_s"] / 4.0
        row["cell_steps_per_s"] = row["cell_steps_per_s"] * 5.0

    summary = compare_benchmark_reports(baseline, candidate)
    assert summary["matched_cases"] == len(baseline["results"])
    assert np.isclose(summary["geometric_mean_speedup"], 5.0, rtol=1e-6)
    assert all(np.isclose(c["speedup_warm_median"], 5.0, rtol=1e-6) for c in summary["comparisons"])
