import numpy as np

from betse_next.benchmark import run_benchmark
from betse_next.config import ECMConfig, SimulationConfig, TissueConfig
from betse_next.ecm import solve_ecm_potential, solve_ecm_potential_with_stats
from betse_next.mesh import build_voronoi_tissue
from betse_next.physics import initialize_state, mesh_to_jax


def test_fp32_poisson_preserves_small_currents_and_float64_state():
    cfg = SimulationConfig(tissue=TissueConfig(nx=7, ny=7, circular_clip=False),
                           ecm=ECMConfig(enabled=True))
    mesh = build_voronoi_tissue(cfg.tissue)
    geometry = mesh_to_jax(mesh)
    state = initialize_state(cfg, mesh)
    current = 1e-7 * np.sin(mesh.cell_xy[:, 0] * 54000)
    reference = solve_ecm_potential(current, state.c_env, geometry, cfg)
    expected = np.asarray(reference)
    assert np.max(np.abs(expected)) > 0
    cfg.ecm.poisson_precision = "float32"
    mixed = solve_ecm_potential(current, state.c_env, geometry, cfg)
    assert mixed.dtype == np.dtype("float64")
    assert np.all(np.asarray(mixed)[mesh.is_boundary] == 0)
    np.testing.assert_allclose(mixed, expected, atol=np.max(np.abs(expected)) * 8e-6, rtol=0)
    _, iterations, residual = solve_ecm_potential_with_stats(current, state.c_env, geometry, cfg)
    assert iterations > 0
    assert residual < 5e-6


def test_benchmark_returns_both_timings_and_reference_errors():
    report = run_benchmark([36], steps=2, repeats=1)
    standard, mixed = report["results"]
    assert [standard["precision"], mixed["precision"]] == ["float64", "mixed"]
    assert mixed["cells"] == standard["cells"] == 36
    assert mixed["platform"] == standard["platform"] == "cpu"
    assert standard["warm_median_s"] > 0 and mixed["warm_median_s"] > 0
    assert mixed["max_vmem_error_mV"] < 0.01
    assert mixed["max_potassium_error_mM"] < 0.001
