"""387-Cluster Allen Cortex Neuro-Glial & Emergence Workbench.

Loads the 37-gene x 387-cluster Allen `trimmed_means_bioelectric.csv`, composes custom
laminar neuro-glial tissues with AMPA/NMDA/GABA-A synapses, Cx36/Cx43 gap junctions,
astrocytic Ca2+ waves, and focal TMS-like perturbation pulses, and computes LFP,
Kuramoto phase coherence, Vmem-Ca2+ correlation, and Perturbation Complexity Index (PCI).
"""

from __future__ import annotations

from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import json
import logging
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit

import jax
import jax.numpy as jnp
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from betse_next.atlas_importer import import_trimmed_means_csv
from betse_next.calcium import CalciumConfig, compute_kca_current, init_calcium_state, step_calcium
from betse_next.config import TissueConfig
from betse_next.heterogeneous import build_heterogeneous_tissue, summarize_by_cell_type
from betse_next.mesh import build_voronoi_tissue
from betse_next.observables import summarize_emergence_metrics
from betse_next.physics import default_controls, mesh_to_jax, step_state
from betse_next.synapses import SynapticConfig, build_cortical_synapses, init_synaptic_state, step_synapses

_log = logging.getLogger(__name__)


def _default_allen_csv_path() -> Path | None:
    candidates = [
        Path.cwd() / "trimmed_means_bioelectric.csv",
        Path(__file__).resolve().parent.parent / "trimmed_means_bioelectric.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


@lru_cache(maxsize=2)
def load_allen_bioelectric_catalog(csv_path: str | None = None) -> dict[str, object]:
    """Load and cache all 387 Allen cortical bioelectric cluster presets from CSV."""
    p = Path(csv_path) if csv_path is not None else _default_allen_csv_path()
    if p is None or not p.exists():
        raise FileNotFoundError(
            "Could not find `trimmed_means_bioelectric.csv`. Pass `csv_path` explicitly."
        )
    return import_trimmed_means_csv(p)


class CorticalExperiment(BaseModel):
    """Portable settings for a 387-cluster Allen cortical neuro-glial + TMS/PCI experiment."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    seed: int = Field(42, ge=0, le=2**32 - 1)
    nx: int = Field(7, ge=5, le=12)
    ny: int = Field(7, ge=5, le=12)
    exc_cluster: str = "atlas_l5_it_ctx"
    inh_cluster: str = "atlas_pvalb"
    astro_cluster: str = "atlas_astro"
    exc_fraction: float = Field(0.50, ge=0.1, le=0.85)
    inh_fraction: float = Field(0.20, ge=0.05, le=0.50)
    n_steps: int = Field(80, ge=20, le=300)
    dt_ms: float = Field(2.0, ge=0.5, le=5.0)
    g_exc: float = Field(0.16, ge=0.0, le=1.0)
    g_inh: float = Field(0.20, ge=0.0, le=1.0)
    tms_pulse_amp: float = Field(0.30, ge=0.0, le=1.5)
    tms_pulse_step: int = Field(25, ge=5, le=200)
    enable_calcium: bool = True


def _resolve_cluster_key(catalog: dict[str, object], query: str) -> str:
    if query in catalog:
        return query
    q_low = query.lower().replace("atlas_", "")
    for key in catalog:
        if q_low in key.lower():
            return key
    return next(iter(catalog.keys()))


def run_cortical_experiment(
    experiment: CorticalExperiment | None = None,
    *,
    csv_path: str | None = None,
) -> dict:
    """Run paired baseline vs. focal TMS-pulse cortical neuro-glial simulation + emergence metrics."""
    exp = CorticalExperiment() if experiment is None else experiment
    catalog = load_allen_bioelectric_catalog(csv_path)

    exc_key = _resolve_cluster_key(catalog, exp.exc_cluster)
    inh_key = _resolve_cluster_key(catalog, exp.inh_cluster)
    astro_key = _resolve_cluster_key(catalog, exp.astro_cluster)

    mesh = build_voronoi_tissue(TissueConfig(nx=exp.nx, ny=exp.ny, circular_clip=True, seed=exp.seed))
    rng = np.random.default_rng(exp.seed)

    # Laminar-inspired assignment: distribute E, I, and Astrocyte clusters across tissue
    n = mesh.n_cells
    n_exc = max(2, int(round(n * exp.exc_fraction)))
    n_inh = max(1, int(round(n * exp.inh_fraction)))
    n_astro = max(1, n - n_exc - n_inh)
    assignments = [exc_key] * n_exc + [inh_key] * n_inh + [astro_key] * n_astro
    assignments = assignments[:n]
    while len(assignments) < n:
        assignments.append(exc_key)
    rng.shuffle(assignments)

    subset_catalog = {
        exc_key: catalog[exc_key],
        inh_key: catalog[inh_key],
        astro_key: catalog[astro_key],
    }
    het = build_heterogeneous_tissue(
        mesh=mesh,
        cell_type_assignments=assignments,
        custom_catalog=subset_catalog,
        enable_ecm=True,
        dt=exp.dt_ms * 1.0e-3,
    )

    # Wire directed E/I chemical synapses between neurons (excluding astrocytes)
    xy_um = np.asarray(mesh.cell_xy, dtype=np.float64) * 1.0e6
    pre_l, post_l, g_l, inh_l = [], [], [], []
    for i in range(n):
        if assignments[i] == astro_key:
            continue
        is_i = assignments[i] == inh_key
        for j in range(n):
            if i == j or assignments[j] == astro_key:
                continue
            d = float(np.linalg.norm(xy_um[i] - xy_um[j]))
            if d <= 55.0 and rng.random() < 0.45:
                pre_l.append(i)
                post_l.append(j)
                g_l.append((exp.g_inh if is_i else exp.g_exc) * (1.0 - 0.3 * d / 55.0))
                inh_l.append(1.0 if is_i else 0.0)

    from betse_next.synapses import SynapticGraph

    graph = SynapticGraph(
        pre_idx=jnp.asarray(pre_l, dtype=jnp.int32),
        post_idx=jnp.asarray(post_l, dtype=jnp.int32),
        g_max=jnp.asarray(g_l, dtype=jnp.float64),
        is_inhibitory=jnp.asarray(inh_l, dtype=jnp.float64),
    )

    mesh_arr = mesh_to_jax(mesh)
    base_ctrl = het.controls if het.controls is not None else default_controls(het.config, mesh)
    syn_cfg = SynapticConfig()
    ca_cfg = CalciumConfig()
    dt = exp.dt_ms * 1.0e-3

    # Focal TMS-like stimulation target: central 3 nearest cells
    center_dist = np.linalg.norm(mesh.cell_xy, axis=1)
    stim_idx = np.argsort(center_dist)[: max(2, min(4, n // 8))]
    stim_mask = jnp.zeros((n,), dtype=jnp.float64).at[stim_idx].set(1.0)
    astro_mask = jnp.asarray([1.0 if ct == astro_key else 0.0 for ct in assignments], dtype=jnp.float64)

    def _run_sim(apply_tms: bool):
        st0 = het.init_state
        syn0 = init_synaptic_state(int(graph.pre_idx.shape[0]))
        ca0 = init_calcium_state(n, ca_cfg)

        def _body(carry, step_i):
            st, syn, ca = carry
            syn_n, i_syn = step_synapses(syn, st.vm, graph, syn_cfg, dt)
            pulse_on = jnp.where(
                apply_tms & (step_i >= exp.tms_pulse_step) & (step_i < exp.tms_pulse_step + 8),
                1.0,
                0.0,
            )
            i_tms = pulse_on * exp.tms_pulse_amp * stim_mask
            i_kca = compute_kca_current(st.vm, ca.ca_cyt, ca_cfg) if exp.enable_calcium else 0.0
            ctrl_s = base_ctrl._replace(v_clamp_i=base_ctrl.v_clamp_i + i_syn + i_tms + i_kca)
            st_n = step_state(st, mesh_arr, ctrl_s, het.config, dt=dt)
            if exp.enable_calcium:
                ip3_drive = pulse_on * 1.8 * stim_mask * astro_mask
                ca_n = step_calcium(ca, st_n.vm, st_n.gj_open, mesh_arr, ca_cfg, dt=dt, ip3_stim=ip3_drive)
            else:
                ca_n = ca
            return (st_n, syn_n, ca_n), (st_n.vm * 1.0e3, st_n.phi_env, ca_n.ca_cyt)

        _, (vm_t, phi_t, ca_t) = jax.lax.scan(
            _body, (st0, syn0, ca0), jnp.arange(exp.n_steps, dtype=jnp.int32)
        )
        return np.asarray(vm_t, dtype=np.float64), np.asarray(phi_t, dtype=np.float64), np.asarray(ca_t, dtype=np.float64)

    vm_base, _, _ = _run_sim(False)
    vm_stim, phi_stim, ca_stim = _run_sim(True)

    metrics = summarize_emergence_metrics(
        vm_traj_mV=vm_stim,
        phi_env_traj_V=phi_stim,
        cell_xy_m=mesh.cell_xy,
        ca_traj_uM=ca_stim if exp.enable_calcium else None,
        vm_base_mV=vm_base,
        pci_threshold_mV=0.5,
    )
    by_type = summarize_by_cell_type(het, vm_stim[-1])

    return {
        "n_cells": n,
        "n_edges": mesh.n_edges,
        "n_synapses": int(graph.pre_idx.shape[0]),
        "clusters": {"exc": exc_key, "inh": inh_key, "astro": astro_key},
        "cell_types": assignments,
        "cell_xy_um": (mesh.cell_xy * 1.0e6).round(3).tolist(),
        "times_ms": np.round(np.arange(1, exp.n_steps + 1) * exp.dt_ms, 2).tolist(),
        "vmem_mV": np.round(vm_stim, 2).tolist(),
        "ca_uM": np.round(ca_stim, 4).tolist(),
        "metrics": metrics,
        "summary_by_type": by_type,
    }


class NeuroglialServer(ThreadingHTTPServer):
    def __init__(self, port: int, csv_path: str | None = None):
        super().__init__(("127.0.0.1", port), NeuroglialHandler)
        self.solver_lock = Lock()
        self.csv_path = csv_path
        self.page = files("betse_next").joinpath("data/neuroglial_workbench.html").read_text(encoding="utf-8")


class NeuroglialHandler(BaseHTTPRequestHandler):
    def _send(self, status: int, payload: str, content_type: str = "application/json; charset=utf-8"):
        content = payload.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
            "connect-src 'self'; img-src data:; frame-ancestors 'none'; base-uri 'none'",
        )
        self.end_headers()
        self.wfile.write(content)

    def _json(self, status: int, payload: object):
        self._send(status, json.dumps(payload, allow_nan=False, separators=(",", ":")))

    def _local(self) -> bool:
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        if host not in hosts or (origin is not None and origin != f"http://{host}"):
            self._json(403, {"error": "Open the workbench at its local address."})
            return False
        return True

    def do_GET(self):
        if not self._local():
            return
        url = urlsplit(self.path)
        if url.path == "/":
            self._send(200, self.server.page, "text/html; charset=utf-8")
        elif url.path == "/api/clusters":
            q = parse_qs(url.query).get("q", [""])[0].lower()
            cat = load_allen_bioelectric_catalog(self.server.csv_path)
            keys = sorted(k for k in cat if q in k.lower())
            self._json(200, {"total": len(cat), "clusters": keys})
        else:
            self._json(404, {"error": "Not found."})

    def do_POST(self):
        if not self._local():
            return
        if self.path != "/api/run":
            self._json(404, {"error": "Not found."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 1 <= length <= 8192:
            self._json(413, {"error": "Payload must fit in 8 KiB."})
            return
        try:
            exp = CorticalExperiment.model_validate_json(self.rfile.read(length))
        except ValidationError as err:
            self._json(422, {"error": str(err.errors()[0]["msg"])})
            return
        if not self.server.solver_lock.acquire(blocking=False):
            self._json(409, {"error": "Solver is busy."})
            return
        try:
            res = run_cortical_experiment(exp, csv_path=self.server.csv_path)
            self._json(200, res)
        except Exception:
            _log.exception("Cortical experiment failed")
            self._json(500, {"error": "Cortical simulation failed."})
        finally:
            self.server.solver_lock.release()


def serve_neuroglial_workbench(port: int = 8767, csv_path: str | None = None) -> None:
    with NeuroglialServer(port, csv_path=csv_path) as server:
        print(f"Allen Cortex Neuro-Glial Lab at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
