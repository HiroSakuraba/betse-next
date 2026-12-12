"""Track 4 tests: Portable experiment bundles, SHA-256 verification, deterministic replay,
GitHub Pages demo builder, Jupyter anywidget/_repr_html_ wrappers, and CLI commands.
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from betse_next import (
    ExperimentManifest,
    LiveBridgeWidget,
    WoundReplayWidget,
    build_pages_site,
    create_experiment_bundle,
    replay_experiment_bundle,
    verify_experiment_bundle,
)
from betse_next.cli import main as cli_main


def test_simulation_bundle_verify_tamper_and_deterministic_replay(tmp_path: Path):
    bundle_dir = tmp_path / "sim_bundle"
    manifest_path = create_experiment_bundle(
        bundle_dir,
        experiment_type="simulation",
        preset="mammalian_epithelium",
        seed=7,
        nx=5,
        ny=5,
        total_time=0.05,
    )
    assert manifest_path.exists()
    assert (bundle_dir / "config.json").exists()
    assert (bundle_dir / "trajectory.zarr").exists()
    assert (bundle_dir / "replay.html").exists()

    check = verify_experiment_bundle(manifest_path)
    assert check["valid"] is True
    assert isinstance(check["manifest"], ExperimentManifest)
    assert check["manifest"].schema_version == "1.0"

    rep = replay_experiment_bundle(manifest_path, out_html=tmp_path / "replayed.html")
    assert rep["reproduced"] is True
    assert rep["abs_diff_mV"] < 1e-6
    assert (tmp_path / "replayed.html").exists()

    # Tamper with config.json and verify SHA-256 check catches it
    cfg_file = bundle_dir / "config.json"
    cfg_file.write_text(cfg_file.read_text(encoding="utf-8") + "\n ", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_experiment_bundle(manifest_path, strict=True)


def test_wound_bundle_and_cli_replay(tmp_path: Path, capsys):
    bundle_dir = tmp_path / "wound_bundle"
    rc = cli_main(["bundle", "--out", str(bundle_dir), "--type", "wound", "--seed", "11", "--epochs", "2"])
    assert rc == 0
    out_json = json.loads(capsys.readouterr().out)
    manifest_path = Path(out_json["manifest"])
    assert manifest_path.exists()

    rc2 = cli_main(["replay", str(manifest_path)])
    assert rc2 == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["reproduced"] is True
    assert rep["abs_diff_mV"] < 1e-6


def test_build_pages_site_and_cli(tmp_path: Path, capsys):
    site_dir = tmp_path / "_site"
    rc = cli_main(["build-pages", "--out", str(site_dir), "--epochs", "2"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    index_path = Path(out["index"])
    assert index_path.exists()
    assert (site_dir / ".nojekyll").exists()
    assert (site_dir / "wound_repair_demo.html").exists()
    assert (site_dir / "betse_next_3d_viewer.html").exists()
    assert (site_dir / "betse_bridge_client.js").exists()
    html_text = index_path.read_text(encoding="utf-8")
    assert "wound_repair_demo.html" in html_text
    assert "betse_next_neuroglial_viewer.html" in html_text


def test_jupyter_widgets_repr_html_and_esm():
    w_wound = WoundReplayWidget(html_src="<html><body>Wound Demo</body></html>", height=600)
    iframe_html = w_wound._repr_html_()
    assert "<iframe" in iframe_html
    assert "height:600px" in iframe_html
    assert "Wound Demo" in iframe_html
    assert "export function render" in w_wound._esm

    w_live = LiveBridgeWidget(ws_url="ws://127.0.0.1:9999", binary=True, height=550)
    live_html = w_live._repr_html_()
    assert "<iframe" in live_html
    assert "ws://127.0.0.1:9999" in live_html
    assert "height:550px" in live_html
