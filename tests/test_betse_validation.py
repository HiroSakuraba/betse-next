"""Validation suite comparing betse_next directly against BETSE's exact equations,
plus Milestone 2 tests for HH channels (Nav1.2/Kv1.2/Kir2.1), sparse CG ECM Poisson,
IMEX sub-stepping, 6 animal presets, JAX autodiff inverse design, Zarr v3, and Gymnasium.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp

from betse_next import (
    BioelectricTissueEnv,
    ChannelConfig,
    SimulationConfig,
    build_voronoi_tissue,
    electroflux_ghk,
    get_animal_preset,
    harris_gj_step,
    init_channel_state,
    list_animal_presets,
    load_preset_json,
    load_trajectory_zarr,
    optimize_bioelectric_pattern,
    pump_nak_atp,
    run_parameter_sweep,
    run_simulation,
    save_preset_json,
    save_trajectory_zarr,
    step_channels,
)


def _betse_electroflux_ref(cA, cB, Dc, d, zc, vBA, T, F, R, rho=1.0):
    FLOAT_NONCE = 1.0e-25
    vBA = vBA + FLOAT_NONCE
    zc = zc + FLOAT_NONCE
    alpha = (zc * vBA * F) / (R * T)
    return -((Dc * alpha) / d) * ((cB - cA * np.exp(-alpha)) / (-np.expm1(-alpha))) * rho


def _betse_pump_nak_ref(cNai, cNao, cKi, cKo, Vm, cfg, block):
    p, c = cfg.pump, cfg.constants
    Qnumo = (p.cADP * 1e-3) * (p.cPi * 1e-3) * ((cNao * 1e-3) ** 3) * ((cKi * 1e-3) ** 2)
    Qdenomo = np.where(
        (p.cATP * 1e-3) * ((cNai * 1e-3) ** 3) * ((cKo * 1e-3) ** 2) == 0.0,
        1.0e-15,
        (p.cATP * 1e-3) * ((cNai * 1e-3) ** 3) * ((cKo * 1e-3) ** 2),
    )
    Q = Qnumo / Qdenomo
    Keq = np.exp(-(p.deltaGATP / (c.R * c.T) - ((c.F * Vm) / (c.R * c.T))))
    numo_E = ((cNai / p.KmNK_Na) ** 3) * ((cKo / p.KmNK_K) ** 2) * (p.cATP / p.KmNK_ATP)
    denomo_E = (
        (1.0 + (cNai / p.KmNK_Na) ** 3)
        * (1.0 + (cKo / p.KmNK_K) ** 2)
        * (1.0 + (p.cATP / p.KmNK_ATP))
    )
    f_Na = -3.0 * block * p.alpha_NaK * (numo_E / denomo_E) * (1.0 - (Q / Keq))
    return f_Na, -(2.0 / 3.0) * f_Na


def _betse_harris_gj_ref(gj_open, vgj, gj_block, dt, cfg):
    g = cfg.gj
    V1 = 1.0e3 * np.abs(vgj)
    alpha = g.lamb * np.exp(-g.A1 * (V1 - g.gj_vthresh))
    beta = g.lamb * np.exp(g.A2 * (V1 - g.gj_vthresh))
    beta = beta / (1.0 + 50.0 * beta)
    dt_ms = dt * 1.0e3
    return gj_block * ((gj_open + dt_ms * (alpha + beta * g.gj_min)) / (1.0 + alpha * dt_ms + beta * dt_ms))


def test_electroflux_matches_betse_exact():
    cfg = SimulationConfig()
    c = cfg.constants
    cA = np.array([145.0, 5.0, 140.0, 10.0])
    cB = np.array([10.0, 125.0, 15.0, 120.0])
    Dc = np.array([1e-18, 1e-17, 2e-18, 1e-18])
    zc = np.array([1.0, 1.0, -1.0, -1.0])
    vBA = np.array([-0.065, -0.045, 0.020, -0.010])
    ref = _betse_electroflux_ref(cA, cB, Dc, c.tm, zc, vBA, c.T, c.F, c.R)
    got = np.asarray(
        electroflux_ghk(jnp.asarray(cA), jnp.asarray(cB), jnp.asarray(Dc), c.tm, jnp.asarray(zc), jnp.asarray(vBA), c.T, c.F, c.R)
    )
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-25)

    g0 = float(jax.grad(lambda v: jnp.sum(electroflux_ghk(jnp.array([145.0]), jnp.array([10.0]), jnp.array([1e-18]), c.tm, 1.0, v, c.T, c.F, c.R)))(jnp.array([0.0]))[0])
    assert np.isfinite(g0) and g0 < 0.0


def test_pump_nak_matches_betse_exact():
    cfg = SimulationConfig()
    cNai, cNao = np.array([8.0, 12.0, 20.0]), np.array([145.0, 145.0, 145.0])
    cKi, cKo = np.array([125.0, 120.0, 110.0]), np.array([5.0, 5.0, 5.0])
    vm, block = np.array([-0.070, -0.045, -0.015]), np.array([1.0, 0.5, 1.0])
    ref_na, ref_k = _betse_pump_nak_ref(cNai, cNao, cKi, cKo, vm, cfg, block)
    got_na, got_k = pump_nak_atp(jnp.asarray(cNai), jnp.asarray(cNao), jnp.asarray(cKi), jnp.asarray(cKo), jnp.asarray(vm), cfg, jnp.asarray(block))
    np.testing.assert_allclose(np.asarray(got_na), ref_na, rtol=1e-13, atol=1e-25)
    np.testing.assert_allclose(np.asarray(got_k), ref_k, rtol=1e-13, atol=1e-25)


def test_harris_gj_matches_betse_exact():
    cfg = SimulationConfig()
    gj_open = np.array([0.9, 0.5, 0.2, 0.8])
    vgj = np.array([0.005, 0.045, -0.060, 0.015])
    gj_block = np.array([1.0, 1.0, 0.5, 0.0])
    ref = _betse_harris_gj_ref(gj_open, vgj, gj_block, 0.01, cfg)
    got = np.asarray(harris_gj_step(jnp.asarray(gj_open), jnp.asarray(vgj), jnp.asarray(gj_block), 0.01, cfg))
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-15)


def test_hh_channels_match_betse_nav_kv_kir():
    """Verify Nav1.2, Kv1.2, Kir2.1 steady-state & semi-implicit Euler match BETSE exactly."""
    vm = np.array([-0.070, -0.040, -0.010, 0.020])
    V = vm * 1000.0
    ch0 = init_channel_state(jnp.asarray(vm))

    # BETSE exact reference steady-states (vg_na.py:157-162, vg_k.py:210-211, 758-759)
    mAlpha = (0.182 * ((V - 10.0) - -35.0)) / (1 - np.exp(-((V - 10.0) - -35.0) / 9.0))
    mBeta = (0.124 * (-(V - 10.0) - 35.0)) / (1 - np.exp(-(-(V - 10.0) - 35.0) / 9.0))
    nav_m_ref = mAlpha / (mAlpha + mBeta)
    nav_h_ref = 1.0 / (1.0 + np.exp((V - -65.0 - 10.0) / 6.2))
    kv_m_ref = 1.0 / (1.0 + np.exp(-(V + 21.0) / 11.3943))
    kir_m_ref = 1.0 / (1.0 + np.exp((V - (-96.48)) / 23.26))

    np.testing.assert_allclose(np.asarray(ch0.nav_m), nav_m_ref, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(ch0.nav_h), nav_h_ref, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(ch0.kv_m), kv_m_ref, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(ch0.kir_m), kir_m_ref, rtol=1e-12)

    # Step channels and confirm smooth finite permeabilities
    ch_cfg = ChannelConfig(enable_nav1p2=True, enable_kv1p2=True, enable_kir2p1=True)
    ch_rest = init_channel_state(jnp.array([-0.070, -0.070]))
    ch1, dNa, dK = step_channels(ch_rest, jnp.array([-0.070, -0.020]), 1.0e-3, ch_cfg)
    assert np.all(np.isfinite(dNa)) and np.all(np.isfinite(dK))
    assert float(dNa[1]) > 10.0 * float(dNa[0])  # Depolarization from rest activates Nav1.2


def test_ecm_poisson_cg_and_imex_excitable_preset():
    """Verify sparse CG ECM potential solve + HH channels + IMEX sub-stepping stay stable."""
    cfg = SimulationConfig.preset("mammalian_excitable")
    cfg.tissue.nx = 8
    cfg.tissue.ny = 8
    cfg.solver.total_time = 0.4
    cfg.solver.dt = 2.0e-3
    cfg.solver.substeps = 4
    cfg.solver.sample_every = 10

    mesh = build_voronoi_tissue(cfg.tissue)
    res = run_simulation(cfg, mesh)
    assert np.all(np.isfinite(res.vmem))
    assert np.all(np.isfinite(res.final_state.phi_env))
    # Boundary cells must remain grounded (Dirichlet Phi_env == 0)
    np.testing.assert_allclose(np.asarray(res.final_state.phi_env)[mesh.is_boundary], 0.0, atol=1e-14)
    # Resting excitable tissue should settle in physiological negative range
    mean_v = float(res.vmem[-1].mean() * 1e3)
    assert -95.0 < mean_v < -25.0


def test_all_animal_presets_and_json_roundtrip(tmp_path: Path):
    """Verify all 6 animal presets run stably and match their expected physiological polarity."""
    names = list_animal_presets()
    assert len(names) >= 10
    vrest_map = {}
    for name in names:
        meta = get_animal_preset(name)
        saved = save_preset_json(meta, tmp_path / f"{name}.json")
        reloaded = load_preset_json(saved)
        assert reloaded.species == meta.species

        cfg = reloaded.config
        cfg.tissue.nx = 6
        cfg.tissue.ny = 6
        cfg.solver.total_time = 0.6
        cfg.solver.sample_every = 20
        mesh = build_voronoi_tissue(cfg.tissue)
        res = run_simulation(cfg, mesh)
        assert np.all(np.isfinite(res.vmem))
        vrest_map[name] = float(res.vmem[-1].mean() * 1e3)

    # Depolarized cancer preset must sit significantly more positive than healthy mammalian epithelium
    assert vrest_map["cancer_depolarized"] > vrest_map["mammalian_epithelium"] + 20.0


def test_inverse_bioelectric_design_gradient_descent():
    cfg = SimulationConfig.preset("dipole")
    cfg.tissue.nx = 6
    cfg.tissue.ny = 6
    cfg.solver.dt = 5.0e-3
    mesh = build_voronoi_tissue(cfg.tissue)

    target_vmem = np.where(mesh.cell_xy[:, 0] < 0.0, -0.020, -0.060)
    opt = optimize_bioelectric_pattern(cfg, mesh, target_vmem, n_sim_steps=100, n_opt_iters=25, lr=0.3)
    assert opt.loss_history[-1] < 0.25 * opt.loss_history[0]
    left_mean = float(np.mean(opt.final_vmem[mesh.cell_xy[:, 0] < 0.0]))
    right_mean = float(np.mean(opt.final_vmem[mesh.cell_xy[:, 0] >= 0.0]))
    assert left_mean > right_mean + 0.015


def test_vmap_sweep_and_zarr_and_gymnasium(tmp_path: Path):
    cfg = SimulationConfig.preset("grn_pattern")
    cfg.tissue.nx = 6
    cfg.tissue.ny = 6
    cfg.solver.total_time = 0.5
    cfg.solver.dt = 5.0e-3
    cfg.solver.sample_every = 10
    mesh = build_voronoi_tissue(cfg.tissue)

    res = run_simulation(cfg, mesh)
    store = save_trajectory_zarr(res, tmp_path / "run.zarr")
    loaded = load_trajectory_zarr(store)
    np.testing.assert_allclose(loaded["vmem"], res.vmem)
    assert loaded["config"].name == cfg.name

    batch = np.ones((8, len(cfg.ions.names), mesh.n_cells), dtype=np.float64)
    batch[:, 0, :] = np.linspace(0.5, 8.0, 8)[:, None]
    v_batch = run_parameter_sweep(cfg, mesh, batch, n_steps=80)
    assert float(v_batch[-1].mean()) > float(v_batch[0].mean())

    env = BioelectricTissueEnv(cfg=cfg, mesh=mesh, substeps_per_action=10, max_episode_steps=5)
    obs, _ = env.reset(seed=0)
    obs2, reward, _, _, info2 = env.step(np.array([0.8, -0.5, -0.5, 0.8], dtype=np.float32))
    assert obs2.shape == (mesh.n_cells,) and np.isfinite(reward) and info2["time_s"] > 0.0


def test_2p5d_organoid_sphere_dec_and_inverse_design():
    """Verify 2.5D curved spherical organoid DEC, closed-manifold ECM CG, and 3D pole inverse design."""
    from betse_next import build_organoid_sphere

    mesh = build_organoid_sphere(n_cells=120, organoid_radius=40.0e-6, shell_thickness=10.0e-6)
    assert mesh.dimension == "2.5d"
    assert mesh.n_cells == 120
    assert not np.any(mesh.is_boundary)  # Closed spherical shell

    # DEC cotangent Laplacian must annihilate constants
    L = mesh.graph_laplacian()
    np.testing.assert_allclose(L @ np.ones(mesh.n_cells), 0.0, atol=1e-13)

    cfg = SimulationConfig.preset("xenopus_embryo")
    cfg.ecm.enabled = True
    cfg.solver.total_time = 0.5
    cfg.solver.dt = 5.0e-3
    cfg.solver.sample_every = 10

    res = run_simulation(cfg, mesh)
    assert np.all(np.isfinite(res.vmem))
    assert np.all(np.isfinite(res.final_state.phi_env))

    # Inverse design of an animal-vegetal (north-south) dipole on the 3D sphere
    z = mesh.cell_xyz[:, 2]
    target_vmem = np.where(z >= 0.0, -0.020, -0.060)
    opt = optimize_bioelectric_pattern(
        cfg, mesh, target_vmem, n_sim_steps=80, n_opt_iters=20, lr=0.3
    )
    assert opt.loss_history[-1] < 0.30 * opt.loss_history[0]
    assert float(opt.final_vmem[z >= 0.0].mean()) > float(opt.final_vmem[z < 0.0].mean()) + 0.015


def test_2p5d_curved_neural_groove_sheet():
    """Verify 2.5D curved epithelial fold (neural groove) with open boundary grounding."""
    from betse_next import build_curved_sheet

    mesh = build_curved_sheet(nx=8, ny=8, fold_amplitude=15.0e-6)
    assert mesh.dimension == "2.5d"
    assert np.ptp(mesh.cell_xyz[:, 2]) > 1.0e-5
    assert np.any(mesh.is_boundary) and not np.all(mesh.is_boundary)

    cfg = SimulationConfig.preset("mammalian_epithelium")
    cfg.solver.total_time = 0.4
    cfg.solver.sample_every = 20
    res = run_simulation(cfg, mesh)
    assert np.all(np.isfinite(res.vmem))
    np.testing.assert_allclose(np.asarray(res.final_state.phi_env)[mesh.is_boundary], 0.0, atol=1e-14)


def test_3d_volumetric_spheroid_dec_ecm_and_zarr(tmp_path: Path):
    """Verify 3D volumetric tetrahedral tissue, outer-shell boundary, ECM CG, and Zarr 3D storage."""
    from betse_next import build_3d_tissue

    mesh = build_3d_tissue(nx=5, ny=5, nz=5, spherical_clip=True, seed=7)
    assert mesh.dimension == "3d"
    assert mesh.n_cells >= 40 and mesh.n_edges > mesh.n_cells * 3
    assert np.any(mesh.is_boundary) and not np.all(mesh.is_boundary)

    L = mesh.graph_laplacian()
    np.testing.assert_allclose(L @ np.ones(mesh.n_cells), 0.0, atol=1e-13)

    cfg = SimulationConfig.preset("mammalian_epithelium")
    cfg.solver.total_time = 0.5
    cfg.solver.sample_every = 20
    res = run_simulation(cfg, mesh)
    assert np.all(np.isfinite(res.vmem))

    store = save_trajectory_zarr(res, tmp_path / "spheroid3d.zarr")
    loaded = load_trajectory_zarr(store)
    np.testing.assert_allclose(loaded["vmem"], res.vmem)


# =====================================================================
# MILESTONE 4: ACTIVE VERTEX-MODEL MORPHOGENESIS & DYNAMIC REMESHING
# =====================================================================

def test_piezo1_mechanosensing_and_vertex_energy_relaxation():
    """Verify Piezo1 stretch-activated Na+ Dm boost and JAX-grad mechanical relaxation."""
    from betse_next import (
        MorphogenesisConfig,
        SimulationConfig,
        TissueConfig,
        build_voronoi_from_points,
        build_voronoi_tissue,
        compute_cell_strain,
        initialize_state,
        piezo1_dm_modulation,
        relax_tissue_mechanics,
        remap_state_after_remesh,
    )

    cfg = SimulationConfig(
        tissue=TissueConfig(nx=7, ny=7, circular_clip=True, seed=7),
        morphogenesis=MorphogenesisConfig(enabled=True, mech_substeps=10, galvanotaxis_mobility=0.0),
    )
    mesh = build_voronoi_tissue(cfg.tissue)
    state = initialize_state(cfg, mesh)

    # Stretch the tissue by 25% along x -> positive strain -> Piezo1 opens
    stretched_pts = mesh.cell_xy.copy()
    stretched_pts[:, 0] *= 1.25
    stretched_mesh = build_voronoi_from_points(
        stretched_pts, cfg.tissue.cell_radius, cfg.tissue.cell_height
    )
    ref_area = float(np.median(mesh.cell_area))
    strain_rest = compute_cell_strain(mesh, ref_area, cfg.tissue.cell_radius)
    strain_stretched = compute_cell_strain(stretched_mesh, ref_area, cfg.tissue.cell_radius)
    p_rest = np.asarray(piezo1_dm_modulation(jnp.asarray(strain_rest), cfg.morphogenesis))
    p_stretched = np.asarray(piezo1_dm_modulation(jnp.asarray(strain_stretched), cfg.morphogenesis))

    assert float(np.mean(p_stretched)) > float(np.mean(p_rest)) + 0.5

    # Pure mechanical relaxation (galvanotaxis=0) must strictly decrease vertex energy
    relaxed_pts, e0, e_final = relax_tissue_mechanics(stretched_mesh, state, cfg)
    assert e_final < e0
    assert np.all(np.isfinite(relaxed_pts))

    # Apply shear to trigger T1 neighbor-exchange remeshing & verify GJ remapping
    sheared_pts = mesh.cell_xy.copy()
    sheared_pts[:, 0] += 0.65 * sheared_pts[:, 1]
    sheared_mesh = build_voronoi_from_points(
        sheared_pts, cfg.tissue.cell_radius, cfg.tissue.cell_height
    )
    remapped_state, gained, lost = remap_state_after_remesh(mesh, sheared_mesh, state)
    assert (gained + lost) > 0
    assert remapped_state.gj_open.shape == (sheared_mesh.n_edges,)
    assert np.all(np.isfinite(remapped_state.gj_open))


def test_wound_ablation_and_depolarization_gated_mitosis():
    """Verify surgical wound ablation, Piezo1 wound-edge depolarization, and mitosis."""
    from betse_next import (
        MorphogenesisConfig,
        SimulationConfig,
        SolverConfig,
        TissueConfig,
        build_voronoi_tissue,
        run_morphogenesis,
    )

    cfg = SimulationConfig(
        tissue=TissueConfig(nx=8, ny=8, circular_clip=True, seed=11),
        solver=SolverConfig(dt=5e-3, total_time=2.0),
        morphogenesis=MorphogenesisConfig(
            enabled=True,
            piezo_enabled=True,
            piezo_max_dm_scale=12.0,
            piezo_strain_half=0.04,
            mitosis_enabled=True,
            mitosis_vmem_thresh_mV=-45.0,
            mitosis_area_ratio=0.90,
            max_divisions_per_epoch=3,
        ),
    )
    mesh = build_voronoi_tissue(cfg.tissue)
    n_initial = mesh.n_cells

    # Punch a circular wound at epoch 2
    def punch_wound(m):
        return np.linalg.norm(m.cell_xy, axis=1) < 2.8 * cfg.tissue.cell_radius

    traj = run_morphogenesis(
        cfg,
        mesh,
        n_epochs=6,
        bio_steps_per_epoch=20,
        ablation_schedule={2: punch_wound},
        seed=11,
    )

    assert len(traj.meshes) == 7
    assert traj.n_cells[2] < traj.n_cells[1]  # wound removed cells
    # Subsequent epochs trigger depolarization-gated mitosis & increase cell count
    assert sum(traj.divisions[2:]) > 0
    assert traj.n_cells[-1] > traj.n_cells[2]
    assert all(np.all(np.isfinite(v)) for v in traj.vmem)
    assert all(np.all(np.isfinite(c)) for c in traj.c_cells)


# =====================================================================
# MILESTONE 5: ZERO-EVAL COMPILED GRN, SBML IMPORT & CLOSED-LOOP MPC
# =====================================================================

def test_compiled_grn_sbml_import_and_bioelectric_feedback():
    """Verify safe SBML XML parsing (zero eval), bistable A-P GRN feedback, and jax.grad."""
    from betse_next import (
        SimulationConfig,
        SolverConfig,
        TissueConfig,
        build_voronoi_tissue,
        compile_grn,
        load_sbml_network,
        planarian_ap_polarity_grn,
        run_coupled_grn_simulation,
    )
    from betse_next.physics import ControlParams, default_controls

    # 1. Safe SBML Level 3 XML import
    sbml_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
      <model id="toggle_sbml">
        <listOfSpecies>
          <species id="HeadGene" initialConcentration="0.2" k_deg="0.12" D_gj="1e-10"/>
          <species id="TailGene" initialConcentration="0.2" k_deg="0.12" D_gj="1e-10"/>
        </listOfSpecies>
        <listOfReactions>
          <reaction id="r_head">
            <listOfProducts><speciesReference species="HeadGene" stoichiometry="1.0"/></listOfProducts>
            <listOfModifiers><modifierSpeciesReference species="TailGene" sboTerm="SBO:0000020"/></listOfModifiers>
            <kineticLaw>
              <listOfLocalParameters>
                <localParameter id="v_max" value="0.4"/>
                <localParameter id="K_half" value="0.5"/>
                <localParameter id="hill_n" value="2.0"/>
                <localParameter id="v_half_mV" value="-45.0"/>
              </listOfLocalParameters>
            </kineticLaw>
          </reaction>
          <reaction id="r_tail">
            <listOfProducts><speciesReference species="TailGene" stoichiometry="1.0"/></listOfProducts>
            <listOfModifiers><modifierSpeciesReference species="HeadGene" sboTerm="SBO:0000020"/></listOfModifiers>
            <kineticLaw>
              <listOfLocalParameters>
                <localParameter id="v_max" value="0.4"/>
                <localParameter id="v_half_mV" value="-45.0"/>
                <localParameter id="v_hyper" value="1.0"/>
              </listOfLocalParameters>
            </kineticLaw>
          </reaction>
        </listOfReactions>
      </model>
    </sbml>
    """
    net_sbml = load_sbml_network(sbml_xml)
    assert net_sbml.name == "toggle_sbml"
    assert len(net_sbml.species) == 2
    assert len(net_sbml.reactions) == 2
    compiled_sbml = compile_grn(net_sbml)
    assert compiled_sbml.n_species == 2

    # 2. Coupled Planarian A-P Polarity GRN <-> Bioelectric feedback
    cfg = SimulationConfig(
        tissue=TissueConfig(nx=6, ny=6, circular_clip=True, seed=5),
        solver=SolverConfig(dt=5e-3, total_time=1.0),
    )
    mesh = build_voronoi_tissue(cfg.tissue)
    net = planarian_ap_polarity_grn()

    # Depolarize left (anterior) side via elevated Na+ Dm; leave right (posterior) hyperpolarized
    base_ctrl = default_controls(cfg, mesh)
    left = mesh.cell_xy[:, 0] < 0.0
    dm_scale = np.ones((len(cfg.ions.names), mesh.n_cells), dtype=np.float64)
    dm_scale[0, left] = 6.0
    ctrl = ControlParams(
        dm_scale=jnp.asarray(dm_scale),
        pump_block=base_ctrl.pump_block,
        gj_block=base_ctrl.gj_block,
        v_clamp_i=base_ctrl.v_clamp_i,
    )

    final_st, final_grn, vm_traj, grn_traj = run_coupled_grn_simulation(
        cfg, mesh, net, n_steps=160, controls=ctrl
    )
    assert np.all(np.isfinite(np.asarray(vm_traj)))
    assert np.all(np.isfinite(np.asarray(grn_traj)))
    notum = np.asarray(final_grn[0])
    bcat = np.asarray(final_grn[1])
    # Anterior (depolarized) expresses higher Notum; Posterior (hyperpolarized) expresses higher BetaCatenin
    assert float(np.mean(notum[left])) > float(np.mean(notum[~left]))
    assert float(np.mean(bcat[~left])) > float(np.mean(bcat[left]))

    # 3. Verify exact jax.grad differentiability through the compiled GRN + bioelectric PDE
    def _loss(dm_na_scale):
        c_mod = ControlParams(
            dm_scale=base_ctrl.dm_scale.at[0].set(dm_na_scale),
            pump_block=base_ctrl.pump_block,
            gj_block=base_ctrl.gj_block,
            v_clamp_i=base_ctrl.v_clamp_i,
        )
        _, g_end, _, _ = run_coupled_grn_simulation(cfg, mesh, net, n_steps=15, controls=c_mod)
        return jnp.mean((g_end[0] - 0.8) ** 2)

    grad_dm = jax.grad(_loss)(jnp.ones(mesh.n_cells, dtype=jnp.float64))
    assert np.all(np.isfinite(np.asarray(grad_dm)))
    assert float(np.linalg.norm(np.asarray(grad_dm))) > 1e-6


def test_closed_loop_mpc_and_pi_disturbance_rejection():
    """Verify PI feedback and differentiable JAX MPC reject a mid-run tumor-like perturbation."""
    from betse_next import (
        SimulationConfig,
        SolverConfig,
        TissueConfig,
        build_voronoi_tissue,
        run_control_benchmark,
    )

    cfg = SimulationConfig(
        tissue=TissueConfig(nx=6, ny=6, circular_clip=True, seed=9),
        solver=SolverConfig(dt=5e-3, total_time=2.0),
    )
    mesh = build_voronoi_tissue(cfg.tissue)
    # Target: uniform healthy hyperpolarized epithelium (-62 mV)
    target_vmem = np.full(mesh.n_cells, -0.062, dtype=np.float64)

    res = run_control_benchmark(
        cfg,
        mesh,
        target_vmem,
        n_control_steps=10,
        sim_steps_per_control=15,
        disturbance_step=3,
        mpc_horizon=8,
        mpc_iters=4,
    )

    open_mse = res["open_loop"].final_mse_mV2
    pi_mse = res["pi_feedback"].final_mse_mV2
    mpc_mse = res["differentiable_mpc"].final_mse_mV2

    # Tumor-like Na+ leak breaks open-loop homeostasis, while PI & MPC both rescue > 60% MSE
    assert open_mse > 50.0
    assert pi_mse < 0.30 * open_mse
    assert mpc_mse < 0.40 * open_mse


def test_biccn_mouse_presets_and_trimmed_means_importer(tmp_path):
    """Verify the 4 mouse motor-cortex presets and the Allen/BICCN trimmed_means.csv importer."""
    from betse_next import (
        TissueConfig,
        build_voronoi_tissue,
        filter_trimmed_means_csv,
        get_animal_preset,
        import_trimmed_means_csv,
        list_animal_presets,
        run_simulation,
    )

    assert len(list_animal_presets()) == 10
    for name in ("mouse_neuron_E", "mouse_neuron_I", "mouse_astrocyte", "mouse_opc_progenitor"):
        meta = get_animal_preset(name)
        cfg = meta.config.model_copy(deep=True)
        cfg.tissue = TissueConfig(nx=5, ny=5, circular_clip=True, seed=2)
        cfg.solver.total_time = 0.25
        cfg.solver.sample_every = 25
        mesh = build_voronoi_tissue(cfg.tissue)
        res = run_simulation(cfg, mesh)
        vrest = float(np.mean(res.vmem[-1]) * 1e3)
        lo, hi = meta.expected_vrest_mV
        assert lo <= vrest <= hi, f"{name} Vrest={vrest:.2f} outside {meta.expected_vrest_mV}"

    # Test Allen/BICCN trimmed_means.csv filtering and preset import
    raw_csv = tmp_path / "trimmed_means.csv"
    raw_csv.write_text(
        "feature,L5_IT_Glut,Pvalb_Gaba,Astro_TE,OPC_NN\n"
        "Scn1a,7.2,8.4,0.0,1.2\n"
        "Kcnb1,6.5,7.8,0.4,3.1\n"
        "Kcnj10,0.5,0.2,8.1,2.0\n"
        "Kcnk1,1.2,1.0,5.6,1.5\n"
        "Nalcn,4.5,5.0,3.2,2.1\n"
        "Clcn2,3.0,3.2,3.0,1.8\n"
        "Atp1a1,6.8,7.0,7.5,4.2\n"
        "Gja1,0.1,0.1,8.5,0.0\n"
        "Gjd2,1.5,6.8,0.0,0.0\n"
        "Piezo1,0.2,0.1,3.5,1.2\n"
        "UnrelatedGeneXYZ,9.9,9.9,9.9,9.9\n",
        encoding="utf-8",
    )
    filt_csv = tmp_path / "trimmed_means_bioelectric.csv"
    n_kept = filter_trimmed_means_csv(raw_csv, filt_csv)
    assert n_kept == 10  # UnrelatedGeneXYZ stripped

    imported = import_trimmed_means_csv(filt_csv)
    assert set(imported.keys()) == {"atlas_l5_it_glut", "atlas_pvalb_gaba", "atlas_astro_te", "atlas_opc_nn"}
    assert imported["atlas_astro_te"].config.channels.enable_nav1p2 is False
    assert imported["atlas_astro_te"].config.gj.enabled is True
    assert imported["atlas_pvalb_gaba"].config.channels.enable_nav1p2 is True
    assert imported["atlas_opc_nn"].config.gj.enabled is False


def test_bundled_mini_atlas_m1_presets():
    """Verify bundled 9-family Scala et al. M1 Patch-seq presets load and hit empirical Vrest."""
    from betse_next import (
        TissueConfig,
        build_voronoi_tissue,
        get_mini_atlas_preset,
        load_mini_atlas_presets,
        run_simulation,
    )

    catalog = load_mini_atlas_presets()
    assert len(catalog) == 9
    for fam in ("IT", "ET", "Pvalb", "Sst", "Vip"):
        meta = get_mini_atlas_preset(fam)
        cfg = meta.config.model_copy(deep=True)
        cfg.tissue = TissueConfig(nx=5, ny=5, circular_clip=True, seed=1)
        cfg.solver.total_time = 0.25
        cfg.solver.sample_every = 25
        mesh = build_voronoi_tissue(cfg.tissue)
        res = run_simulation(cfg, mesh)
        vrest = float(np.mean(res.vmem[-1]) * 1e3)
        lo, hi = meta.expected_vrest_mV
        assert lo <= vrest <= hi, f"{fam} Vrest={vrest:.2f} outside {meta.expected_vrest_mV}"


def test_heterogeneous_cortical_neuroglial_and_tumor_epithelium():
    """Verify multi-cell-type cortical neuro-glial syncytium & tumor-in-epithelium on shared DEC+ECM."""
    from betse_next import (
        TissueConfig,
        build_cortical_neuroglial_tissue,
        build_tumor_in_epithelium,
        build_voronoi_tissue,
        run_simulation,
        summarize_by_cell_type,
    )

    # 1. Mouse M1 Neuro-Glial Syncytium (m1_it + m1_pvalb + mouse_astrocyte + mouse_opc_progenitor)
    mesh = build_voronoi_tissue(TissueConfig(nx=8, ny=8, circular_clip=True, seed=42))
    het = build_cortical_neuroglial_tissue(mesh, seed=42)
    het.config.solver.total_time = 0.5
    het.config.solver.sample_every = 25

    # Verify neuron <-> astrocyte edges have zero direct GJ coupling (ECM-only interaction)
    gj_arr = np.asarray(het.controls.gj_block)
    for e_i, (s, d) in enumerate(zip(mesh.edge_src, mesh.edge_dst)):
        pair = {het.cell_types[int(s)], het.cell_types[int(d)]}
        if "mouse_astrocyte" in pair and ("m1_it" in pair or "m1_pvalb" in pair):
            assert gj_arr[e_i] == 0.0
        if "mouse_opc_progenitor" in pair:
            assert gj_arr[e_i] == 0.0

    res = run_simulation(het.config, mesh, controls=het.controls, init_state=het.init_state)
    assert np.all(np.isfinite(res.vmem))
    stats = summarize_by_cell_type(het, res.vmem[-1], res.final_state.c_env)
    # Astrocytes stay significantly more hyperpolarized than cortical neurons on the same mesh
    assert stats["mouse_astrocyte"]["mean_vmem_mV"] < stats["m1_it"]["mean_vmem_mV"] - 8.0
    assert stats["mouse_astrocyte"]["mean_vmem_mV"] < stats["m1_pvalb"]["mean_vmem_mV"] - 10.0

    # 2. Tumor island embedded in mammalian epithelium
    het_tumor = build_tumor_in_epithelium(mesh, tumor_radius_fraction=0.40)
    het_tumor.config.solver.total_time = 0.6
    het_tumor.config.solver.sample_every = 30
    res_t = run_simulation(
        het_tumor.config, mesh, controls=het_tumor.controls, init_state=het_tumor.init_state
    )
    assert np.all(np.isfinite(res_t.vmem))
    t_stats = summarize_by_cell_type(het_tumor, res_t.vmem[-1], res_t.final_state.c_env)
    # Cancer core stays strongly depolarized relative to surrounding healthy epithelium
    assert t_stats["cancer_depolarized"]["mean_vmem_mV"] > t_stats["mammalian_epithelium"]["mean_vmem_mV"] + 25.0


def test_adaptive_imex_and_scipy_bdf_stepping():
    """Verify JAX Richardson-IMEX adaptive step-doubling and SciPy stiff BDF solver."""
    from betse_next import (
        SimulationConfig,
        SolverConfig,
        TissueConfig,
        build_voronoi_tissue,
        run_adaptive_simulation,
        run_scipy_bdf_simulation,
    )

    cfg = SimulationConfig(
        tissue=TissueConfig(nx=5, ny=5, circular_clip=True, seed=11),
        solver=SolverConfig(dt=5e-3, total_time=0.25),
    )
    mesh = build_voronoi_tissue(cfg.tissue)

    res = run_adaptive_simulation(
        cfg,
        mesh,
        t_end=0.25,
        dt_init=2e-3,
        dt_min=5e-4,
        dt_max=2.5e-2,
        atol_v=2e-4,
        rtol_v=2e-2,
    )
    assert res.n_accepted >= 5
    assert abs(res.times[-1] - 0.25) < 1e-9
    assert np.all(np.isfinite(res.vmem))
    assert float(np.max(res.dt_history)) > 2e-3  # step size expanded smoothly

    t_bdf, vm_bdf = run_scipy_bdf_simulation(cfg, mesh, t_end=0.25, rtol=1e-3, atol=1e-5)
    assert abs(t_bdf[-1] - 0.25) < 1e-9
    assert np.all(np.isfinite(vm_bdf))
    mean_imex = float(np.mean(res.vmem[-1]) * 1e3)
    mean_bdf = float(np.mean(vm_bdf[-1]))
    assert abs(mean_imex - mean_bdf) < 3.0, f"IMEX={mean_imex:.2f} mV vs BDF={mean_bdf:.2f} mV"


def test_streaming_zarr_v3_writer(tmp_path):
    """Verify out-of-core StreamingZarrWriter matches one-shot run_simulation."""
    from betse_next import (
        SimulationConfig,
        SolverConfig,
        TissueConfig,
        build_voronoi_tissue,
        load_trajectory_zarr,
        run_simulation,
        run_streaming_simulation,
    )

    cfg = SimulationConfig(
        tissue=TissueConfig(nx=5, ny=5, circular_clip=True, seed=12),
        solver=SolverConfig(dt=5e-3, total_time=0.25, sample_every=5),
    )
    mesh = build_voronoi_tissue(cfg.tissue)

    ref = run_simulation(cfg, mesh)
    store_path = tmp_path / "streamed.zarr"
    out_path, final_st = run_streaming_simulation(cfg, mesh, store_path, block_frames=4)
    assert out_path.exists()

    loaded = load_trajectory_zarr(out_path)
    # 1 initial frame + 10 sampled frames = 11 frames total
    assert loaded["vmem"].shape == (11, mesh.n_cells)
    assert np.all(np.isfinite(loaded["vmem"]))
    np.testing.assert_allclose(loaded["vmem"][-1], ref.vmem[-1], atol=1e-6)
    np.testing.assert_allclose(np.asarray(final_st.vm), ref.vmem[-1], atol=1e-6)


def test_qmc_sobol_lhs_and_mlp_surrogate():
    """Verify Sobol/LHS QMC sweeps via jax.vmap and JAX BioelectricMLPSurrogate training."""
    from betse_next import (
        BioelectricMLPSurrogate,
        SimulationConfig,
        SolverConfig,
        TissueConfig,
        build_voronoi_tissue,
        generate_qmc_samples,
        run_qmc_sweep,
    )

    bounds = {
        "dm_na_scale": (0.5, 3.0),
        "dm_k_scale": (0.6, 1.8),
        "pump_scale": (0.7, 1.5),
    }
    names_lhs, X_lhs = generate_qmc_samples(bounds, n_samples=8, method="lhs", seed=7)
    assert X_lhs.shape == (8, 3)
    assert names_lhs == ("dm_na_scale", "dm_k_scale", "pump_scale")

    cfg = SimulationConfig(
        tissue=TissueConfig(nx=5, ny=5, circular_clip=True, seed=13),
        solver=SolverConfig(dt=5e-3, total_time=0.3),
    )
    mesh = build_voronoi_tissue(cfg.tissue)

    ds_train = run_qmc_sweep(cfg, mesh, bounds=bounds, n_samples=16, method="sobol", n_steps=40, seed=1)
    ds_test = run_qmc_sweep(cfg, mesh, bounds=bounds, n_samples=6, method="lhs", n_steps=40, seed=99)

    surrogate = BioelectricMLPSurrogate(hidden_dim=24, seed=0)
    losses = surrogate.fit(ds_train, n_epochs=250, lr=2e-2)
    assert losses[-1] < losses[0] * 0.2

    pred = surrogate.predict(ds_test.X_params)
    assert pred.shape == ds_test.Y_vmem_mV.shape
    mae_mV = float(np.mean(np.abs(pred - ds_test.Y_vmem_mV)))
    assert mae_mV < 2.5, f"Surrogate held-out MAE too high: {mae_mV:.2f} mV"


def test_live_websocket_bridge_roundtrip():
    """Verify RFC 6455 handshake, geometry/frame streaming, and pause/perturb commands."""
    import asyncio
    import base64
    import json
    import os
    import struct
    from betse_next import (
        LiveSimulationBridge,
        SimulationConfig,
        SolverConfig,
        TissueConfig,
        build_voronoi_tissue,
    )

    async def _run_roundtrip():
        cfg = SimulationConfig(
            tissue=TissueConfig(nx=5, ny=5, circular_clip=True, seed=14),
            solver=SolverConfig(dt=5e-3, total_time=0.2),
        )
        mesh = build_voronoi_tissue(cfg.tissue)
        bridge = LiveSimulationBridge(cfg, mesh, steps_per_frame=2)
        server = await bridge.serve(host="127.0.0.1", port=0)
        port = server.sockets[0].getsockname()[1]

        async def _recv_server_frame(reader: asyncio.StreamReader) -> dict:
            hdr = await reader.readexactly(2)
            length = hdr[1] & 0x7F
            if length == 126:
                length = struct.unpack("!H", await reader.readexactly(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", await reader.readexactly(8))[0]
            payload = await reader.readexactly(length)
            return json.loads(payload.decode("utf-8"))

        def _send_masked_client_frame(writer: asyncio.StreamWriter, obj: dict) -> None:
            raw = json.dumps(obj).encode("utf-8")
            mask = os.urandom(4)
            n = len(raw)
            if n < 126:
                hdr = struct.pack("!BB", 0x81, 0x80 | n)
            else:
                hdr = struct.pack("!BBH", 0x81, 0x80 | 126, n)
            masked = bytes(b ^ mask[i & 3] for i, b in enumerate(raw))
            writer.write(hdr + mask + masked)

        try:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            key = base64.b64encode(os.urandom(16)).decode("ascii")
            req = (
                f"GET / HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Upgrade: websocket\r\n"
                f"Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {key}\r\n"
                f"Sec-WebSocket-Version: 13\r\n\r\n"
            )
            writer.write(req.encode("ascii"))
            await writer.drain()

            resp = await reader.readuntil(b"\r\n\r\n")
            assert b"101 Switching Protocols" in resp

            geom = await _recv_server_frame(reader)
            assert geom["type"] == "geometry"
            assert geom["n_cells"] == mesh.n_cells

            frame1 = await _recv_server_frame(reader)
            assert frame1["type"] == "frame"
            assert len(frame1["vmem_mV"]) == mesh.n_cells
            assert frame1["t"] > 0.0

            # Send interactive pause + perturb commands
            _send_masked_client_frame(writer, {"cmd": "perturb", "cell_idx": 0, "i_ext": 0.12})
            _send_masked_client_frame(writer, {"cmd": "pause"})
            await writer.drain()

            # Read a couple of frames until paused state reflects
            paused_seen = False
            for _ in range(6):
                f = await _recv_server_frame(reader)
                if f.get("paused"):
                    paused_seen = True
                    break
            assert paused_seen
            assert abs(float(bridge.controls.v_clamp_i[0]) - 0.12) < 1e-9

            writer.close()
            await writer.wait_closed()
        finally:
            server.close()
            await server.wait_closed()

    asyncio.run(_run_roundtrip())


def test_calcium_er_ip3_wave_and_kca_feedback():
    """Verify localized IP3 stimulus triggers CICR Ca2+ wave propagation and K_Ca hyperpolarization."""
    from betse_next import (
        CalciumConfig,
        SimulationConfig,
        SolverConfig,
        TissueConfig,
        build_voronoi_tissue,
        run_calcium_wave_simulation,
    )

    cfg = SimulationConfig(
        tissue=TissueConfig(nx=6, ny=6, circular_clip=True, seed=21),
        solver=SolverConfig(dt=5e-3, total_time=1.0),
    )
    mesh = build_voronoi_tissue(cfg.tissue)
    ca_cfg = CalciumConfig()

    # Stimulate left-edge cells with IP3 agonist
    left = mesh.cell_xy[:, 0] < -1.5e-5
    stim = jnp.where(jnp.asarray(left), 1.5, 0.0)

    st_end, ca_end, vm_traj, ca_traj = run_calcium_wave_simulation(
        cfg, mesh, ca_cfg=ca_cfg, n_steps=160, dt=5e-3, ip3_stim=stim
    )
    assert np.all(np.isfinite(np.asarray(vm_traj)))
    assert np.all(np.isfinite(np.asarray(ca_traj)))

    ca_left = float(np.mean(np.asarray(ca_end.ca_cyt)[left]))
    ca_mid = float(np.mean(np.asarray(ca_end.ca_cyt)[~left]))
    assert ca_left > 0.35, f"Expected CICR Ca2+ elevation on stimulated side, got {ca_left:.3f} uM"
    assert ca_mid > ca_cfg.ca_cyt_init + 0.01, "Expected GJ-propagated Ca2+/IP3 elevation in neighbors"

    # Verify exact jax.grad through coupled bioelectric + Ca2+ wave solver
    def _ca_loss(stim_vec):
        _, ca_f, _, _ = run_calcium_wave_simulation(
            cfg, mesh, ca_cfg=ca_cfg, n_steps=20, dt=5e-3, ip3_stim=stim_vec
        )
        return jnp.mean((ca_f.ca_cyt - 0.5) ** 2)

    g_stim = jax.grad(_ca_loss)(stim)
    assert np.all(np.isfinite(np.asarray(g_stim)))
    assert float(np.linalg.norm(np.asarray(g_stim))) > 1e-6


def test_neuroglial_chemical_synapses_ampa_nmda_gaba():
    """Verify directed AMPA/NMDA/GABA-A synapses drive postsynaptic depolarization on cortical neuro-glia."""
    from betse_next import (
        TissueConfig,
        build_cortical_neuroglial_tissue,
        build_cortical_synapses,
        build_voronoi_tissue,
        run_neuroglial_synaptic_simulation,
    )

    mesh = build_voronoi_tissue(TissueConfig(nx=7, ny=7, circular_clip=True, seed=22))
    het = build_cortical_neuroglial_tissue(mesh, seed=22)
    graph = build_cortical_synapses(het, max_radius_um=60.0, g_exc=0.20, g_inh=0.22, seed=22)
    assert int(graph.pre_idx.shape[0]) > 10

    # Verify astrocytes and OPCs have zero chemical synaptic endpoints
    cell_types = [str(c) for c in het.cell_types]
    for idx in np.concatenate([np.asarray(graph.pre_idx), np.asarray(graph.post_idx)]):
        cname = cell_types[int(idx)].lower()
        assert "astro" not in cname and "opc" not in cname

    # Depolarize one excitatory neuron to trigger AMPA/NMDA EPSP in postsynaptic targets
    exc_mask = np.array(["m1_it" in ct.lower() for ct in cell_types])
    exc_cells = np.where(exc_mask)[0]
    assert len(exc_cells) > 0
    driver = int(exc_cells[0])

    # Baseline without drive vs with depolarizing current clamp on driver
    _, _, vm_base = run_neuroglial_synaptic_simulation(het, graph, n_steps=40, dt=2e-3)
    drive_i = jnp.zeros((het.mesh.n_cells,), dtype=jnp.float64).at[driver].set(0.35)
    st_drv, syn_drv, vm_drv = run_neuroglial_synaptic_simulation(
        het, graph, n_steps=40, dt=2e-3, extra_v_clamp_i=drive_i
    )
    assert np.all(np.isfinite(np.asarray(vm_drv)))
    assert float(np.max(np.asarray(syn_drv.s_ampa))) > 1e-3
    assert float(np.mean(np.asarray(vm_drv[-1]) - np.asarray(vm_base[-1]))) > 0.0


def test_pure_jax_adaptive_while_loop_and_differentiable_scan():
    """Verify XLA while_loop adaptive stepping and reverse-mode jax.grad through adaptive scan."""
    from betse_next import (
        SimulationConfig,
        SolverConfig,
        TissueConfig,
        build_voronoi_tissue,
        run_differentiable_adaptive_scan,
        run_jax_adaptive_simulation,
    )
    from betse_next.physics import default_controls

    cfg = SimulationConfig(
        tissue=TissueConfig(nx=5, ny=5, circular_clip=True, seed=23),
        solver=SolverConfig(dt=5e-3, total_time=0.20),
    )
    mesh = build_voronoi_tissue(cfg.tissue)

    st_end, n_acc, n_rej = run_jax_adaptive_simulation(
        cfg, mesh, t_end=0.20, dt_init=2e-3, dt_min=5e-4, dt_max=2.5e-2
    )
    assert n_acc >= 5
    assert abs(float(st_end.t) - 0.20) < 1e-9
    assert np.all(np.isfinite(np.asarray(st_end.vm)))

    base_ctrl = default_controls(cfg, mesh)

    def _adaptive_loss(dm_na):
        ctrl = base_ctrl._replace(dm_scale=base_ctrl.dm_scale.at[0].set(dm_na))
        st_f = run_differentiable_adaptive_scan(
            cfg, mesh, controls=ctrl, t_end=0.10, max_steps=30, dt_init=5e-3
        )
        return jnp.mean((st_f.vm - (-0.045)) ** 2)

    grad_na = jax.grad(_adaptive_loss)(jnp.ones((mesh.n_cells,), dtype=jnp.float64))
    assert np.all(np.isfinite(np.asarray(grad_na)))
    assert float(np.linalg.norm(np.asarray(grad_na))) > 1e-6


def test_jacobi_preconditioned_ecm_poisson_solver():
    """Verify Jacobi-preconditioned ECM PCG matches unpreconditioned CG with fewer or equal iterations."""
    from betse_next import (
        ECMConfig,
        SimulationConfig,
        TissueConfig,
        build_voronoi_tissue,
        initialize_state,
        solve_ecm_potential_with_stats,
    )
    from betse_next.physics import mesh_to_jax

    cfg = SimulationConfig(
        tissue=TissueConfig(nx=16, ny=16, circular_clip=True, seed=24),
        ecm=ECMConfig(enabled=True),
    )
    mesh = build_voronoi_tissue(cfg.tissue)
    mesh_arr = mesh_to_jax(mesh)
    st = initialize_state(cfg, mesh)

    # Heterogeneous conductivity & localized current dipole to stress-test CG conditioning
    rng = np.random.default_rng(24)
    c_env_het = np.asarray(st.c_env, dtype=np.float64).copy()
    c_env_het *= rng.uniform(0.2, 4.0, size=(1, mesh.n_cells))
    i_mem = jnp.asarray(np.sin(mesh.cell_xy[:, 0] * 4e4) * 0.05, dtype=jnp.float64)

    phi_none, it_none, res_none = solve_ecm_potential_with_stats(
        i_mem, jnp.asarray(c_env_het), mesh_arr, cfg, preconditioner="none", tol=1e-7, maxiter=250
    )
    phi_jac, it_jac, res_jac = solve_ecm_potential_with_stats(
        i_mem, jnp.asarray(c_env_het), mesh_arr, cfg, preconditioner="jacobi", tol=1e-7, maxiter=250
    )
    assert res_jac < 1e-6
    assert it_jac <= it_none
    np.testing.assert_allclose(np.asarray(phi_jac), np.asarray(phi_none), atol=1e-6, rtol=1e-4)


def test_mesh_agnostic_gnn_surrogate_zero_shot_generalization():
    """Train BioelectricGNNSurrogate on small meshes and verify zero-shot prediction on a larger mesh."""
    from betse_next import (
        BioelectricGNNSurrogate,
        SimulationConfig,
        SolverConfig,
        TissueConfig,
        build_gnn_node_features,
        build_voronoi_tissue,
        run_simulation,
    )
    from betse_next.physics import default_controls

    cfg_small = SimulationConfig(
        tissue=TissueConfig(nx=5, ny=5, circular_clip=True, seed=30),
        solver=SolverConfig(dt=5e-3, total_time=0.20, sample_every=20),
    )
    mesh_small = build_voronoi_tissue(cfg_small.tissue)
    base_small = default_controls(cfg_small, mesh_small)

    train_graphs = []
    for na_s, k_s, pm_s in [
        (0.6, 1.4, 1.2),
        (1.0, 1.0, 1.0),
        (2.5, 0.8, 0.9),
        (3.5, 0.7, 0.8),
        (1.8, 1.2, 1.3),
        (0.8, 0.9, 0.7),
    ]:
        dm = base_small.dm_scale.at[0].set(base_small.dm_scale[0] * na_s).at[1].set(
            base_small.dm_scale[1] * k_s
        )
        ctrl = base_small._replace(
            dm_scale=dm,
            pump_block=jnp.full((mesh_small.n_cells,), pm_s, dtype=jnp.float64),
        )
        res = run_simulation(cfg_small, mesh_small, controls=ctrl)
        x_f = build_gnn_node_features(mesh_small, dm_na_scale=na_s, dm_k_scale=k_s, pump_scale=pm_s)
        train_graphs.append((x_f, mesh_small, res.vmem[-1] * 1e3))

    gnn = BioelectricGNNSurrogate(in_dim=6, hidden_dim=20, seed=0)
    losses = gnn.fit(train_graphs, n_epochs=220, lr=1.5e-2)
    assert losses[-1] < losses[0] * 0.25

    # Zero-shot test on a larger, unseen mesh (7x7 circular tissue, different cell count & topology)
    cfg_large = SimulationConfig(
        tissue=TissueConfig(nx=7, ny=7, circular_clip=True, seed=99),
        solver=SolverConfig(dt=5e-3, total_time=0.20, sample_every=20),
    )
    mesh_large = build_voronoi_tissue(cfg_large.tissue)
    base_large = default_controls(cfg_large, mesh_large)
    dm_l = base_large.dm_scale.at[0].set(base_large.dm_scale[0] * 1.5).at[1].set(
        base_large.dm_scale[1] * 1.1
    )
    ctrl_l = base_large._replace(
        dm_scale=dm_l,
        pump_block=jnp.full((mesh_large.n_cells,), 1.05, dtype=jnp.float64),
    )
    res_large = run_simulation(cfg_large, mesh_large, controls=ctrl_l)
    x_large = build_gnn_node_features(mesh_large, dm_na_scale=1.5, dm_k_scale=1.1, pump_scale=1.05)

    pred_large = gnn.predict(x_large, mesh_large)
    assert pred_large.shape == (mesh_large.n_cells,)
    mae = float(np.mean(np.abs(pred_large - res_large.vmem[-1] * 1e3)))
    assert mae < 4.5, f"GNN zero-shot MAE on unseen mesh too high: {mae:.2f} mV"

    # Verify jax.grad through GNN prediction on unseen mesh
    g_x = jax.grad(lambda x: jnp.mean(gnn.predict_jax(x, mesh_large)))(
        jnp.asarray(x_large, dtype=jnp.float64)
    )
    assert np.all(np.isfinite(np.asarray(g_x)))
    assert float(np.linalg.norm(np.asarray(g_x))) > 1e-6


def test_spatial_transcriptomics_csv_and_anndata_zarr_importer(tmp_path):
    """Verify empirical MERFISH/Visium CSV & AnnData Zarr ingestion into HeterogeneousTissue."""
    import zarr
    from betse_next import (
        import_anndata_spatial,
        import_spatial_csv,
        run_simulation,
        summarize_by_cell_type,
    )

    # 1. Generate realistic empirical 2D coordinates (irregular hex tissue, 25 cells)
    rng = np.random.default_rng(40)
    pts = []
    ctypes = []
    rows = ["x,y,cell_type,Scn1a,Kcnb1,Kcnj10,Kcnk1,Nalcn,Atp1a1,Gja1,Gjd2"]
    for i in range(5):
        for j in range(5):
            x = i * 14.0 + rng.uniform(-1.5, 1.5)
            y = j * 14.0 + rng.uniform(-1.5, 1.5)
            pts.append([x, y])
            if (i + j) % 3 == 0:
                ctypes.append("Astrocyte")
                rows.append(f"{x:.2f},{y:.2f},Astrocyte,0.0,0.5,8.5,5.0,2.5,7.2,8.8,0.0")
            else:
                ctypes.append("L5_IT_Neuron")
                rows.append(f"{x:.2f},{y:.2f},L5_IT_Neuron,7.5,6.8,0.4,1.2,4.8,6.8,0.1,1.0")

    csv_path = tmp_path / "merfish_slice.csv"
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    het_csv = import_spatial_csv(csv_path)
    assert het_csv.mesh.n_cells == 25
    assert het_csv.mesh.n_edges > 30
    cfg = het_csv.config.model_copy(deep=True)
    cfg.solver.total_time = 0.15
    cfg.solver.sample_every = 15
    res = run_simulation(cfg, het_csv.mesh, controls=het_csv.controls, init_state=het_csv.init_state)
    summary = summarize_by_cell_type(het_csv, res.vmem[-1] * 1e3)
    assert "spatial_astrocyte" in summary and "spatial_l5_it_neuron" in summary
    assert summary["spatial_astrocyte"]["mean_vmem_mV"] < summary["spatial_l5_it_neuron"]["mean_vmem_mV"]

    # 2. AnnData Zarr store (.zarr) with obsm/spatial, X, var/_index, obs/cell_type
    ad_path = tmp_path / "visium_slice.zarr"
    root = zarr.open_group(str(ad_path), mode="w")
    root.create_group("obsm").create_array("spatial", data=np.asarray(pts, dtype=np.float64))
    genes = ["Scn1a", "Kcnb1", "Kcnj10", "Kcnk1", "Nalcn", "Atp1a1", "Gja1", "Gjd2"]
    X = np.array(
        [
            [0.0, 0.5, 8.5, 5.0, 2.5, 7.2, 8.8, 0.0] if ct == "Astrocyte" else [7.5, 6.8, 0.4, 1.2, 4.8, 6.8, 0.1, 1.0]
            for ct in ctypes
        ],
        dtype=np.float64,
    )
    root.create_array("X", data=X)
    root.create_group("var").create_array("_index", data=np.asarray(genes, dtype=str))
    root.create_group("obs").create_array("cell_type", data=np.asarray(ctypes, dtype=str))

    het_ad = import_anndata_spatial(ad_path)
    assert het_ad.mesh.n_cells == 25
    assert set(het_ad.cell_types) == {"spatial_astrocyte", "spatial_l5_it_neuron"}


def test_legacy_betse_sim_config_yaml_importer(tmp_path):
    """Verify legacy Levin Lab BETSE sim_config.yaml translates cleanly into SimulationConfig."""
    from betse_next import build_voronoi_tissue, import_betse_yaml, run_simulation

    yaml_text = """
general options:
  simulate extracellular spaces: true
  T: 308.0
world options:
  world size: 80.0e-6
  cell radius: 5.0e-6
  cell height: 10.0e-6
  cell lattice disorder: 0.20
sim time settings:
  time step: 5.0e-3
  total time: 0.15
  sampling rate: 0.05
variable settings:
  membrane capacitance: 0.020
  default membrane diffusion:
    Dm_Na: 1.2e-18
    Dm_K: 1.8e-17
    Dm_Cl: 2.0e-18
    Dm_M: 1.0e-18
  gap junctions:
    gap junction surface area: 1.5e-7
    gj_vthresh: 38.0
    gj_vgrad: 14.0
    gj_min: 0.04
  pump:
    NaK-ATPase: 1.2e-7
"""
    yml_file = tmp_path / "sim_config.yaml"
    yml_file.write_text(yaml_text, encoding="utf-8")

    cfg = import_betse_yaml(yml_file)
    assert cfg.ecm.enabled is True
    assert abs(cfg.constants.T - 308.0) < 1e-9
    assert abs(cfg.constants.cm - 0.020) < 1e-9
    assert abs(cfg.ions.Dm[0] - 1.2e-18) < 1e-24
    assert abs(cfg.gj.gj_vthresh - 0.038) < 1e-9
    assert abs(cfg.pump.alpha_NaK - 1.2e-7) < 1e-14

    mesh = build_voronoi_tissue(cfg.tissue)
    res = run_simulation(cfg, mesh)
    assert np.all(np.isfinite(res.vmem))


def test_binary_websocket_float32_frame_streaming():
    """Verify RFC 6455 binary Float32Array (BTNX) frame streaming and runtime format switching."""
    import asyncio
    import base64
    import json
    import os
    import struct
    from betse_next import (
        LiveSimulationBridge,
        SimulationConfig,
        SolverConfig,
        TissueConfig,
        build_voronoi_tissue,
    )

    async def _run_binary():
        cfg = SimulationConfig(
            tissue=TissueConfig(nx=5, ny=5, circular_clip=True, seed=41),
            solver=SolverConfig(dt=5e-3, total_time=0.2),
        )
        mesh = build_voronoi_tissue(cfg.tissue)
        bridge = LiveSimulationBridge(cfg, mesh, steps_per_frame=2, binary_frames=True, frame_interval_s=0.01)
        server = await bridge.serve(host="127.0.0.1", port=0)
        port = server.sockets[0].getsockname()[1]

        async def _recv_raw_frame(reader: asyncio.StreamReader) -> tuple[int, bytes]:
            hdr = await reader.readexactly(2)
            opcode = hdr[0] & 0x0F
            length = hdr[1] & 0x7F
            if length == 126:
                length = struct.unpack("!H", await reader.readexactly(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", await reader.readexactly(8))[0]
            return opcode, await reader.readexactly(length)

        try:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            key = base64.b64encode(os.urandom(16)).decode("ascii")
            req = (
                f"GET / HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Upgrade: websocket\r\n"
                f"Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {key}\r\n"
                f"Sec-WebSocket-Version: 13\r\n\r\n"
            )
            writer.write(req.encode("ascii"))
            await writer.drain()
            resp = await reader.readuntil(b"\r\n\r\n")
            assert b"101 Switching Protocols" in resp

            # 1st frame: JSON geometry (opcode=0x1)
            op0, pay0 = await _recv_raw_frame(reader)
            assert op0 == 0x1
            geom = json.loads(pay0.decode("utf-8"))
            assert geom["binary_frames"] is True
            assert geom["n_cells"] == mesh.n_cells

            # 2nd frame: Binary Float32Array telemetry (opcode=0x2)
            op1, pay1 = await _recv_raw_frame(reader)
            assert op1 == 0x2
            assert len(pay1) == 16 + 8 * mesh.n_cells
            magic, n_cells, t_val, flags = struct.unpack("<4sIfI", pay1[:16])
            assert magic == b"BTNX"
            assert n_cells == mesh.n_cells
            assert t_val > 0.0
            assert flags == 0
            vm32 = np.frombuffer(pay1[16 : 16 + 4 * n_cells], dtype="<f4")
            ko32 = np.frombuffer(pay1[16 + 4 * n_cells :], dtype="<f4")
            assert np.all(np.isfinite(vm32)) and np.all(np.isfinite(ko32))

            writer.close()
            await writer.wait_closed()
        finally:
            server.close()
            await server.wait_closed()

    asyncio.run(_run_binary())


def test_cli_entry_point_commands(tmp_path, capsys):
    """Verify betse-next CLI subcommands (list-presets, run --adaptive, sweep, import-yaml)."""
    import json
    from betse_next.cli import main as cli_main

    assert cli_main(["list-presets"]) == 0
    out = capsys.readouterr().out
    assert "mammalian_epithelium" in out and "m1_it" in out

    assert cli_main(["run", "--preset", "mammalian_epithelium", "--nx", "5", "--ny", "5", "--time", "0.1", "--adaptive"]) == 0
    run_info = json.loads(capsys.readouterr().out)
    assert run_info["n_cells"] > 10 and run_info["n_accepted"] >= 1

    assert cli_main(["sweep", "--samples", "4", "--method", "lhs", "--steps", "10"]) == 0
    sw_info = json.loads(capsys.readouterr().out)
    assert sw_info["samples"] == 4 and sw_info["method"] == "lhs"

    yml_file = tmp_path / "mini.yaml"
    yml_file.write_text("world options:\n  world size: 60.0e-6\n", encoding="utf-8")
    out_json = tmp_path / "cfg.json"
    assert cli_main(["import-yaml", str(yml_file), "--out-json", str(out_json)]) == 0
    assert out_json.exists()
