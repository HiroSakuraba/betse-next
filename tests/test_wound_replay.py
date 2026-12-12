import numpy as np

from betse_next.config import ECMConfig, MorphogenesisConfig, SimulationConfig
from betse_next.mesh import build_voronoi_from_points
from betse_next.morphogenesis import ablate_cells, divide_depolarized_cells, remap_state_after_remesh
from betse_next.physics import compute_vmem, default_controls, initialize_state, mesh_to_jax, step_state


def sheet():
    xy = (np.indices((7, 7)).reshape(2, -1).T - 3) * 8e-6
    xy += np.random.default_rng(24).uniform(-0.15e-6, 0.15e-6, xy.shape)
    return build_voronoi_from_points(xy)


def test_same_cell_remesh_conserves_local_ion_amounts_and_charge():
    old = sheet()
    cfg = SimulationConfig()
    state = initialize_state(cfg, old)
    c_cells = state.c_cells.at[0].add(0.001)
    vm = compute_vmem(c_cells, np.asarray(cfg.ions.valences), old.cell_vol, old.cell_sa,
                      cfg.constants.F, cfg.constants.cm)
    state = state._replace(c_cells=c_cells, vm=vm)
    points = old.cell_xy.copy()
    points[24] += [1.0e-6, 0.4e-6]
    new = build_voronoi_from_points(points)
    assert not np.allclose(new.cell_vol / old.cell_vol, 1)
    remapped, _, _ = remap_state_after_remesh(old, new, state)
    for before, after in ((state.c_cells, remapped.c_cells), (state.c_env, remapped.c_env)):
        np.testing.assert_allclose(after * new.cell_vol, before * old.cell_vol, rtol=1e-14, atol=0)
    density = (state.vm + state.phi_env) * old.cell_sa
    np.testing.assert_allclose((remapped.vm + remapped.phi_env) * new.cell_sa, density, rtol=1e-14, atol=0)


def test_ablation_keeps_survivor_amounts_and_separates_contact_from_fluid_edges():
    mesh = sheet()
    cfg = SimulationConfig(ecm=ECMConfig(enabled=True))
    state = initialize_state(cfg, mesh)
    removed = np.arange(mesh.n_cells) == 24
    wounded, mapped = ablate_cells(mesh, state, removed)
    assert not np.all(wounded.contact_mask)
    np.testing.assert_array_equal(wounded.wound_sites, mesh.cell_xy[removed])
    for before, after in ((state.c_cells, mapped.c_cells), (state.c_env, mapped.c_env)):
        np.testing.assert_allclose(after * wounded.cell_vol,
                                   before[:, ~removed] * mesh.cell_vol[~removed], rtol=1e-14, atol=0)
    advanced = step_state(mapped, mesh_to_jax(wounded), default_controls(cfg, wounded), cfg, dt=1e-5)
    assert np.all(np.asarray(advanced.gj_open)[~wounded.contact_mask] == 0)
    assert np.all(np.isfinite(advanced.c_env))


def test_division_partitions_parent_inventory_and_static_bath_stays_fixed():
    mesh = sheet()
    cfg = SimulationConfig(
        ecm=ECMConfig(enabled=True),
        morphogenesis=MorphogenesisConfig(
            mitosis_vmem_thresh_mV=-100, mitosis_area_ratio=0.5, max_divisions_per_epoch=1,
        ),
    )
    state = initialize_state(cfg, mesh)
    new, mapped, divisions = divide_depolarized_cells(
        mesh, state, cfg, np.median(mesh.cell_area), np.random.default_rng(85),
    )
    assert divisions == 1
    for before, after in ((state.c_cells, mapped.c_cells), (state.c_env, mapped.c_env)):
        np.testing.assert_allclose(after @ new.cell_vol, before @ mesh.cell_vol, rtol=1e-14, atol=0)

    moved = build_voronoi_from_points(mesh.cell_xy * [1.1, 1])
    static, _, _ = remap_state_after_remesh(mesh, moved, state, ecm_enabled=False)
    np.testing.assert_array_equal(static.c_env, state.c_env)


def test_workbench_slit_branches_at_scheduled_cut():
    from betse_next.wound_replay import WoundExperiment, render_replay, run_wound_replay

    design = WoundExperiment(epochs=3, cut_epoch=2, cut_points_um=((-15, 0), (15, 0)))
    replay = run_wound_replay(experiment=design)
    intact, reduced = replay["runs"]
    assert replay["experiment"] == design.model_dump(mode="json")
    assert replay["cut_frame"] == 2
    assert intact["frames"][:2] == reduced["frames"][:2]
    assert [f["time"] for f in intact["frames"]] == [0, 0.02, 0.04, 0.06]
    assert 0 < replay["cut_cells"] < replay["cell_count"] - 3
    assert intact["removed_fmol"] == reduced["removed_fmol"]
    assert intact["frames"][2]["ids"] == reduced["frames"][2]["ids"]
    assert len(intact["frames"][2]["ids"]) == replay["cell_count"] - replay["cut_cells"]
    assert intact["frames"][2]["fields"]["voltage"] != reduced["frames"][2]["fields"]["voltage"]
    assert 'id="replay" type="application/json">{' in render_replay(replay)
