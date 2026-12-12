"""Field, Synchronization & Emergence Observables for Bioelectric and Neuro-Glial Tissues.

Computes:
- Extracellular Local Field Potential (LFP) dipole proxy from Phi_env
- Instantaneous & mean Kuramoto phase-locking order parameter R(t) via analytic Hilbert phase
- Vmem <-> Ca2+ cross-correlation (zero-lag and peak-lag)
- Perturbation Complexity Index (PCI) via Lempel-Ziv complexity on TMS-like pulse responses.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import hilbert


def compute_lfp_proxy(
    phi_env_traj_V: np.ndarray,
    cell_xy_m: np.ndarray,
    probe_xy_m: tuple[float, float] = (0.0, 0.0),
    softening_m: float = 15.0e-6,
) -> np.ndarray:
    """Compute distance-weighted extracellular LFP proxy [mV] at probe_xy_m over time (T,)."""
    phi = np.asarray(phi_env_traj_V, dtype=np.float64)
    xy = np.asarray(cell_xy_m, dtype=np.float64)
    probe = np.asarray(probe_xy_m, dtype=np.float64)
    dist = np.sqrt(np.sum((xy - probe[None, :]) ** 2, axis=1) + softening_m ** 2)
    weights = (1.0 / dist)
    weights = weights / np.sum(weights)
    return (phi @ weights) * 1.0e3  # [mV]


def compute_kuramoto_order(vm_traj_mV: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute instantaneous Kuramoto order parameter R(t) in [0, 1] and its temporal mean.

    Uses the analytic Hilbert phase of each cell's mean-centered voltage trace.
    """
    vm = np.asarray(vm_traj_mV, dtype=np.float64)
    if vm.ndim != 2 or vm.shape[0] < 4:
        return np.ones((max(1, vm.shape[0]),), dtype=np.float64), 1.0
    centered = vm - np.mean(vm, axis=0, keepdims=True)
    # Guard flat signals so Hilbert phase stays well-defined
    std = np.std(centered, axis=0, keepdims=True)
    active = std > 1e-9
    normed = np.where(active, centered / np.where(active, std, 1.0), 0.0)
    analytic = hilbert(normed, axis=0)
    phases = np.angle(analytic)
    r_t = np.abs(np.mean(np.exp(1j * phases), axis=1))
    return r_t, float(np.mean(r_t))


def compute_vm_ca_cross_correlation(
    vm_traj_mV: np.ndarray,
    ca_traj_uM: np.ndarray,
) -> dict[str, float]:
    """Compute mean zero-lag and peak-lag Pearson correlation between Vmem and cytosolic Ca2+."""
    vm = np.asarray(vm_traj_mV, dtype=np.float64)
    ca = np.asarray(ca_traj_uM, dtype=np.float64)
    if vm.shape != ca.shape or vm.shape[0] < 3:
        return {"zero_lag_r": 0.0, "peak_abs_r": 0.0}

    vm_c = vm - np.mean(vm, axis=0, keepdims=True)
    ca_c = ca - np.mean(ca, axis=0, keepdims=True)
    denom = np.sqrt(np.sum(vm_c ** 2, axis=0) * np.sum(ca_c ** 2, axis=0))
    valid = denom > 1e-12
    zero_r = np.where(valid, np.sum(vm_c * ca_c, axis=0) / np.where(valid, denom, 1.0), 0.0)

    # Check small lags (-4..+4 frames) on spatial means
    vm_m = np.mean(vm_c, axis=1)
    ca_m = np.mean(ca_c, axis=1)
    best_r = float(np.mean(zero_r))
    t_len = vm.shape[0]
    for lag in range(-min(4, t_len // 3), min(4, t_len // 3) + 1):
        if lag < 0:
            a, b = vm_m[:lag], ca_m[-lag:]
        elif lag > 0:
            a, b = vm_m[lag:], ca_m[:-lag]
        else:
            a, b = vm_m, ca_m
        d = float(np.sqrt(np.sum(a ** 2) * np.sum(b ** 2)))
        if d > 1e-12:
            r = float(np.sum(a * b) / d)
            if abs(r) > abs(best_r):
                best_r = r

    return {
        "zero_lag_r": round(float(np.mean(zero_r)), 4),
        "peak_abs_r": round(float(abs(best_r)), 4),
    }


def _lempel_ziv_complexity(bits: np.ndarray) -> int:
    """Classic LZ76 complexity count on a 1D binary sequence."""
    s = "".join("1" if b else "0" for b in bits)
    n = len(s)
    if n == 0:
        return 0
    i, k, l = 0, 1, 1
    c = 1
    k_max = 1
    while True:
        if i + k - 1 < n and l + k - 1 < n and s[i + k - 1] == s[l + k - 1]:
            k += 1
            if l + k > n:
                c += 1
                break
        else:
            if k > k_max:
                k_max = k
            i += 1
            if i == l:
                c += 1
                l += k_max
                if l + 1 > n:
                    break
                i = 0
                k = 1
                k_max = 1
            else:
                k = 1
    return c


def compute_perturbation_complexity(
    vm_base_mV: np.ndarray,
    vm_stim_mV: np.ndarray,
    threshold_mV: float = 0.5,
) -> dict[str, float]:
    """Compute Perturbation Complexity Index (PCI) proxy on the spatiotemporal response matrix.

    Binarizes |V_stim(t, i) - V_base(t, i)| > threshold_mV and normalizes LZ76 complexity
    by source binary entropy H(p) * L / log2(L) (Casali et al., 2013).
    """
    diff = np.abs(np.asarray(vm_stim_mV, dtype=np.float64) - np.asarray(vm_base_mV, dtype=np.float64))
    binary = (diff > float(threshold_mV)).reshape(-1)
    n_bits = int(binary.size)
    if n_bits < 4:
        return {"pci": 0.0, "active_fraction": 0.0, "lz_count": 0.0}

    p = float(np.mean(binary))
    if p <= 1e-6 or p >= 1.0 - 1e-6:
        return {"pci": 0.0, "active_fraction": round(p, 4), "lz_count": 1.0}

    h_p = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
    c_lz = _lempel_ziv_complexity(binary)
    norm = (n_bits * h_p) / max(np.log2(n_bits), 1.0)
    pci = float(c_lz / max(norm, 1e-9))
    return {
        "pci": round(pci, 4),
        "active_fraction": round(p, 4),
        "lz_count": float(c_lz),
    }


def summarize_emergence_metrics(
    vm_traj_mV: np.ndarray,
    phi_env_traj_V: np.ndarray,
    cell_xy_m: np.ndarray,
    ca_traj_uM: np.ndarray | None = None,
    vm_base_mV: np.ndarray | None = None,
    pci_threshold_mV: float = 0.5,
) -> dict[str, object]:
    """Compute LFP, Kuramoto coherence, Vm-Ca correlation, and PCI in one summary dict."""
    lfp = compute_lfp_proxy(phi_env_traj_V, cell_xy_m)
    r_t, r_mean = compute_kuramoto_order(vm_traj_mV)
    out: dict[str, object] = {
        "lfp_mV": np.round(lfp, 5).tolist(),
        "lfp_peak_to_peak_mV": round(float(np.ptp(lfp)), 5),
        "kuramoto_R_mean": round(r_mean, 4),
        "kuramoto_R_series": np.round(r_t, 4).tolist(),
    }
    if ca_traj_uM is not None:
        out["vm_ca_correlation"] = compute_vm_ca_cross_correlation(vm_traj_mV, ca_traj_uM)
    if vm_base_mV is not None:
        out["pci"] = compute_perturbation_complexity(vm_base_mV, vm_traj_mV, threshold_mV=pci_threshold_mV)
    return out
