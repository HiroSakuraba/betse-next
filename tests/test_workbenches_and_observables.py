"""Validation tests for the upgraded Wound Bioelectric Lab, Emergence Observables, and 387-Cluster Allen Cortex Lab."""

from __future__ import annotations

import json
import threading
from urllib.request import urlopen

import numpy as np

from betse_next.neuroglial_workbench import (
    CorticalExperiment,
    NeuroglialServer,
    load_allen_bioelectric_catalog,
    run_cortical_experiment,
)
from betse_next.observables import (
    compute_kuramoto_order,
    compute_lfp_proxy,
    compute_perturbation_complexity,
    compute_vm_ca_cross_correlation,
)
from betse_next.wound_replay import WoundExperiment, run_wound_replay


def test_wound_workbench_calcium_wave_and_jax_optimized_rescue():
    """Verify multi-preset wound replay with Piezo1->Ca2+ wave and JAX inverse-design rescue."""
    exp = WoundExperiment(
        seed=11,
        preset="planarian_blastema",
        epochs=3,
        cut_epoch=1,
        cut_points_um=((-10.0, 0.0), (10.0, 0.0)),
        radius_um=6.0,
        junction_percent=20.0,
        pump_percent=80.0,
        calcium_wave=True,
        optimize_rescue=True,
        target_vmem_mV=-62.0,
    )
    replay = run_wound_replay(experiment=exp)
    assert replay["preset"] == "planarian_blastema"
    assert "calcium" in replay["fields"]
    assert "rescue_optimization" in replay
    assert len(replay["runs"]) == 3
    labels = [r["label"] for r in replay["runs"]]
    assert "JAX Optimized Rescue" in labels

    # Verify Ca2+ wound wave elevated above resting 0.08 uM after ablation
    ca_max = replay["fields"]["calcium"]["max"]
    assert ca_max > 0.15, f"Expected wound-triggered Ca2+ elevation, got max={ca_max}"

    # Verify JAX optimization reduced MSE loss
    opt = replay["rescue_optimization"]
    assert opt["final_loss_mV2"] <= opt["initial_loss_mV2"]


def test_emergence_observables_lfp_kuramoto_vmca_and_pci():
    """Verify LFP proxy, Kuramoto coherence, Vm-Ca correlation, and Lempel-Ziv PCI."""
    t = np.linspace(0.0, 2.0 * np.pi * 4.0, 80)
    # Synchronized oscillators -> Kuramoto R near 1.0
    vm_sync = np.tile(np.sin(t)[:, None], (1, 12)) * 10.0 - 65.0
    _, r_sync = compute_kuramoto_order(vm_sync)
    assert r_sync > 0.95

    # Phase-spread oscillators -> lower Kuramoto R
    phases = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    vm_desync = np.sin(t[:, None] + phases[None, :]) * 10.0 - 65.0
    _, r_desync = compute_kuramoto_order(vm_desync)
    assert r_desync < 0.35

    # Vm <-> Ca2+ correlation
    ca_corr = 0.2 + 0.05 * (vm_sync + 65.0)
    corr = compute_vm_ca_cross_correlation(vm_sync, ca_corr)
    assert corr["zero_lag_r"] > 0.95

    # LFP proxy
    xy = np.column_stack([np.linspace(-20e-6, 20e-6, 12), np.zeros(12)])
    phi = np.tile(np.sin(t)[:, None] * 1e-4, (1, 12))
    lfp = compute_lfp_proxy(phi, xy)
    assert lfp.shape == (80,) and np.ptp(lfp) > 0.05

    # PCI: zero for identical traces, > 0 for structured spatiotemporal pulse response
    pci_zero = compute_perturbation_complexity(vm_sync, vm_sync)
    assert pci_zero["pci"] == 0.0
    stim = vm_sync.copy()
    for c in range(12):
        stim[20 + c : 45 + c, c] += 4.0
    pci_stim = compute_perturbation_complexity(vm_sync, stim, threshold_mV=1.0)
    assert pci_stim["pci"] > 0.1


def test_allen_387_cluster_cortical_workbench_and_http_api():
    """Verify 387-cluster Allen CSV catalog, coupled cortical TMS/PCI run, and local HTTP API."""
    catalog = load_allen_bioelectric_catalog()
    assert len(catalog) == 387

    exp = CorticalExperiment(
        seed=42,
        nx=6,
        ny=6,
        exc_cluster="atlas_l5_it",
        inh_cluster="atlas_pvalb",
        astro_cluster="atlas_astro",
        n_steps=40,
        tms_pulse_amp=0.35,
        tms_pulse_step=12,
        enable_calcium=True,
    )
    res = run_cortical_experiment(exp)
    assert res["n_cells"] > 15
    assert res["n_synapses"] > 0
    assert np.all(np.isfinite(res["vmem_mV"]))
    assert np.all(np.isfinite(res["ca_uM"]))
    assert "pci" in res["metrics"]
    assert res["metrics"]["pci"]["active_fraction"] > 0.0
    assert 0.0 <= res["metrics"]["kuramoto_R_mean"] <= 1.0

    # Smoke-test local HTTP server /api/clusters endpoint
    srv = NeuroglialServer(port=0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urlopen(f"http://127.0.0.1:{srv.server_port}/api/clusters?q=pvalb", timeout=5) as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
            assert payload["total"] == 387
            assert len(payload["clusters"]) > 0
    finally:
        srv.shutdown()
        srv.server_close()
