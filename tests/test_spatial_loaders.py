"""Unit tests for dedicated spatial & single-cell loaders:
- import_cellxgene_h5ad (CZ CELLxGENE Census bioelectric slices)
- import_xenium_outs (10x Genomics Xenium outs/ with ROI cropping & cluster labels)
- import_abc_merfish_slice (Allen Brain Cell Atlas MERFISH streaming z-plane & region slicer)
"""

from __future__ import annotations

import csv
import gzip
from pathlib import Path
import numpy as np
import zarr

from betse_next import (
    import_abc_merfish_slice,
    import_cellxgene_h5ad,
    import_xenium_outs,
    run_simulation,
)


def test_import_cellxgene_zarr_raw_counts_and_presets(tmp_path: Path):
    """CELLxGENE loader aggregates per-cell-type bioelectric genes, log2-normalizes raw counts, and builds tissue."""
    store_path = tmp_path / "mouse_cortex_bioelectric.zarr"
    root = zarr.open_group(str(store_path), mode="w")

    genes = ["Scn1a", "Kcnb1", "Kcnj10", "Atp1a1", "Gja1", "Gjd2"]
    n_exc, n_ast = 60, 40
    rng = np.random.default_rng(0)
    # Raw UMI-like counts (> 25 triggers automatic log2(1 + mean) scaling)
    x_exc = np.tile([80.0, 60.0, 2.0, 50.0, 0.5, 4.0], (n_exc, 1)) + rng.uniform(0, 5, (n_exc, 6))
    x_ast = np.tile([0.2, 1.0, 120.0, 65.0, 140.0, 0.5], (n_ast, 1)) + rng.uniform(0, 5, (n_ast, 6))
    X = np.vstack([x_exc, x_ast])
    ctypes = ["L2/3-6 intratelencephalic projecting glutamatergic neuron"] * n_exc + ["astrocyte"] * n_ast

    root.create_array("X", data=X)
    var = root.create_group("var")
    var.create_array("feature_name", data=np.array(genes, dtype="U32"))
    obs = root.create_group("obs")
    obs.create_array("cell_type", data=np.array(ctypes, dtype="U64"))

    presets, tissue = import_cellxgene_h5ad(store_path, min_cells_per_type=10, nx=5, ny=5, seed=3)
    assert len(presets) == 2
    assert any("astrocyte" in k for k in presets)
    assert tissue.mesh.n_cells > 10
    # Verify simulation runs cleanly on the imported heterogeneous tissue
    cfg = tissue.config.model_copy(deep=True)
    cfg.solver.total_time = 0.02
    res = run_simulation(cfg, tissue.mesh, controls=tissue.controls, init_state=tissue.init_state)
    assert np.all(np.isfinite(res.vmem[-1]))


def test_import_xenium_outs_with_roi_and_clusters(tmp_path: Path):
    """Xenium loader reads cells.csv.gz, clusters.csv, and expression store with spatial ROI cropping."""
    outs = tmp_path / "xenium_demo" / "outs"
    outs.mkdir(parents=True)
    clust_dir = outs / "analysis" / "clustering" / "gene_expression_graphclust"
    clust_dir.mkdir(parents=True)

    gx, gy = np.meshgrid(np.linspace(0.0, 180.0, 8), np.linspace(0.0, 180.0, 8))
    xs, ys = gx.ravel(), gy.ravel()
    n = len(xs)
    cell_ids = [f"cell_{i:04d}" for i in range(n)]

    with gzip.open(outs / "cells.csv.gz", "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cell_id", "x_centroid", "y_centroid"])
        for cid, x, y in zip(cell_ids, xs, ys):
            w.writerow([cid, f"{x:.2f}", f"{y:.2f}"])

    with (clust_dir / "clusters.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Barcode", "Cluster"])
        for i, cid in enumerate(cell_ids):
            w.writerow([cid, "1" if xs[i] < 90.0 else "2"])

    genes = ["Scn2a", "Kcna2", "Kcnj10", "Atp1a1", "Gja1"]
    X = np.tile([30.0, 20.0, 5.0, 40.0, 2.0], (n, 1))
    X[xs >= 90.0, 2] = 90.0  # High Kir4.1 on right half
    zroot = zarr.open_group(str(outs / "cell_feature_matrix.zarr"), mode="w")
    zroot.create_array("features", data=np.array(genes, dtype="U16"))
    zroot.create_array("X", data=X)

    # Crop central ROI (30..150 um)
    tissue = import_xenium_outs(tmp_path / "xenium_demo", roi_um=(25.0, 155.0, 25.0, 155.0), max_cells=30)
    assert 10 <= tissue.mesh.n_cells <= 30
    assert len(set(tissue.cell_types)) == 2


def test_import_abc_merfish_slice_streaming_filter(tmp_path: Path):
    """ABC Atlas MERFISH loader filters by z_section and anatomical parcellation_prefix."""
    abc_dir = tmp_path / "abc_atlas"
    abc_dir.mkdir()

    gx, gy = np.meshgrid(np.linspace(1.0, 1.15, 5), np.linspace(2.0, 2.15, 5))
    xs, ys = gx.ravel(), gy.ravel()
    n_slice = len(xs)

    # Build two z-sections (z=5.0 mm in MOp and z=7.0 mm in VISp)
    rows_meta = []
    rows_coord = []
    labels = []
    for i in range(n_slice):
        lbl = f"MOp_{i:03d}"
        labels.append(lbl)
        rows_meta.append([lbl, "MOp2/3", "006 L4/5 IT CTX Glut"])
        rows_coord.append([lbl, f"{xs[i]:.5f}", f"{ys[i]:.5f}", "5.0000"])
    for i in range(n_slice):
        lbl = f"VISp_{i:03d}"
        labels.append(lbl)
        rows_meta.append([lbl, "VISp4", "319 Astro-TE NN"])
        rows_coord.append([lbl, f"{xs[i]:.5f}", f"{ys[i]:.5f}", "7.0000"])

    with (abc_dir / "cell_metadata.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cell_label", "parcellation_structure", "subclass"])
        w.writerows(rows_meta)

    with (abc_dir / "reconstructed_coordinates.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cell_label", "x_reconstructed", "y_reconstructed", "z_reconstructed"])
        w.writerows(rows_coord)

    genes = ["Scn1a", "Kcnb1", "Kcnj10", "Atp1a1", "Gja1"]
    X = np.full((len(labels), len(genes)), 4.5, dtype=np.float64)
    zroot = zarr.open_group(str(abc_dir / "C57BL6J-638850-log2.zarr"), mode="w")
    zroot.create_array("X", data=X)
    obs = zroot.create_group("obs")
    obs.create_array("_index", data=np.array(labels, dtype="U16"))
    var = zroot.create_group("var")
    var.create_array("gene_symbol", data=np.array(genes, dtype="U16"))

    tissue = import_abc_merfish_slice(abc_dir, z_section=5.0, z_tolerance_mm=0.05, parcellation_prefix="MOp")
    assert tissue.mesh.n_cells == n_slice
    assert all("glut" in ct for ct in tissue.cell_types)
