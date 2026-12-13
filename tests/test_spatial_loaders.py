"""Unit tests for dedicated spatial & single-cell loaders:
- import_cellxgene_h5ad (CZ CELLxGENE Census bioelectric slices)
- import_xenium_outs (10x Genomics Xenium outs/ with ROI cropping & cluster labels)
- import_abc_merfish_slice (Allen Brain Cell Atlas MERFISH z-plane, region & subclass slicer)
"""

from __future__ import annotations

import csv
import gzip
import math
from pathlib import Path
import numpy as np
import pytest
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


_ABC_GENES = ["Scn1a", "Kcnb1", "Kcnj10", "Atp1a1", "Gja1"]
_ABC_META_FIELDS = ["cell_label", "parcellation_structure", "subclass", "class", "x", "y", "z"]


def _preset_key(label: str) -> str:
    """Mirror spatial_importer's cell-type preset key so assertions track the real labels."""
    return "spatial_" + label.lower().replace(" ", "_").replace("/", "_").replace("-", "_")


def _write_abc_metadata(path: Path, rows: list[dict[str, str]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = fieldnames or _ABC_META_FIELDS
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _write_abc_expression(root: Path, labels: list[str]) -> None:
    zroot = zarr.open_group(str(root / "C57BL6J-638850-log2.zarr"), mode="w")
    zroot.create_array("X", data=np.full((len(labels), len(_ABC_GENES)), 4.5, dtype=np.float64))
    obs = zroot.create_group("obs")
    obs.create_array("_index", data=np.array(labels, dtype="U64"))
    var = zroot.create_group("var")
    var.create_array("gene_symbol", data=np.array(_ABC_GENES, dtype="U16"))


def _abc_cells(
    prefix: str,
    n: int,
    structure: str,
    subclass: str,
    *,
    start: int,
    z: str = "5.0",
    cell_class: str = "01 IT-ET Glut",
    x0: float = 1.0,
    y0: float = 2.0,
) -> list[dict[str, str]]:
    # Each group sits on its own circle so every trio is non-collinear (a line meets a
    # circle twice). ``start`` shifts the center so groups imported together do not overlap.
    center_x = x0 + (start % 5) * 0.6
    center_y = y0 + (start // 5) * 0.6
    rows: list[dict[str, str]] = []
    for i in range(n):
        theta = 2.0 * math.pi * i / n
        rows.append(
            {
                "cell_label": f"{prefix}_{i:03d}",
                "parcellation_structure": structure,
                "subclass": subclass,
                "class": cell_class,
                "x": f"{center_x + 0.08 * math.cos(theta):.5f}",
                "y": f"{center_y + 0.08 * math.sin(theta):.5f}",
                "z": z,
            }
        )
    return rows


def test_import_abc_merfish_prefers_parcellation_annotated_metadata(tmp_path: Path):
    """Annotated metadata wins even when a naive sorted glob would open the plain file first.

    Directory names keep the unannotated ``cell_metadata.csv`` lexicographically ahead of both
    the canonical CCF view and a non-canonical ``*parcellation*annotation*.csv``, which is the
    real failure mode when ``MERFISH-C57BL6J-638850`` and ``MERFISH-C57BL6J-638850-CCF`` share
    one root. Each file has valid region columns and a distinct subclass so the selected file
    is visible in the tissue.
    """
    root = tmp_path / "both_metadata"
    plain = root / "metadata" / "MERFISH-C57BL6J-638850" / "20241115" / "cell_metadata.csv"
    decoy = (
        root / "metadata" / "MERFISH-C57BL6J-638850" / "20241115" / "views"
        / "cell_metadata_parcellation_annotation.csv"
    )
    canonical = (
        root / "metadata" / "MERFISH-C57BL6J-638850" / "CCF" / "20231215" / "views"
        / "cell_metadata_with_parcellation_annotation.csv"
    )
    plain_rows = _abc_cells("plain", 4, "MOp", "from-plain-metadata", start=0)
    decoy_rows = _abc_cells("decoy", 4, "MOp", "from-decoy-annotation", start=10)
    canonical_rows = _abc_cells("ccf", 4, "MOp", "from-ccf-annotation", start=20)
    _write_abc_metadata(plain, plain_rows)
    _write_abc_metadata(decoy, decoy_rows)
    _write_abc_metadata(canonical, canonical_rows)
    _write_abc_expression(root, [r["cell_label"] for r in plain_rows + decoy_rows + canonical_rows])

    broad = sorted(root.rglob("*cell_metadata*.csv"))
    assert broad[0] == plain
    annotation_glob = sorted(p for p in root.rglob("*parcellation*annotation*.csv"))
    assert annotation_glob[0] == decoy
    assert canonical in annotation_glob

    tissue = import_abc_merfish_slice(root, z_section=5.0, parcellation_prefix="MOp")
    assert tissue.mesh.n_cells == 4
    assert set(tissue.cell_types) == {_preset_key("from-ccf-annotation")}

    # The same priority applies to the realistic unannotated file, which lacks the columns.
    symptom = tmp_path / "real_layout"
    bare = symptom / "metadata" / "MERFISH-C57BL6J-638850" / "20241115" / "cell_metadata.csv"
    annotated = (
        symptom / "metadata" / "MERFISH-C57BL6J-638850-CCF" / "20231215" / "views"
        / "cell_metadata_with_parcellation_annotation.csv"
    )
    bare_rows = [
        {"cell_label": f"bare_{i:03d}", "x": f"{1.0 + i * 0.05:.2f}", "y": f"{2.0 + (i // 2) * 0.05:.2f}", "z": "5.0"}
        for i in range(4)
    ]
    annotated_rows = _abc_cells("ann", 4, "MOp", "016 CA1-ProS Glut", start=0)
    _write_abc_metadata(bare, bare_rows, fieldnames=["cell_label", "x", "y", "z"])
    _write_abc_metadata(annotated, annotated_rows)
    _write_abc_expression(symptom, [r["cell_label"] for r in bare_rows + annotated_rows])

    tissue = import_abc_merfish_slice(symptom, z_section=5.0, parcellation_prefix="MOp")
    assert tissue.mesh.n_cells == 4
    assert set(tissue.cell_types) == {_preset_key("016 CA1-ProS Glut")}

    with pytest.raises(ValueError, match="parcellation_structure"):
        import_abc_merfish_slice(symptom, z_section=5.0, parcellation_prefix="MOp", metadata_csv=bare)


def test_import_abc_merfish_metadata_fallback_and_explicit_override(tmp_path: Path):
    """Plain cell_metadata.csv is used when it is the only table, and metadata_csv= forces it."""
    only_plain = tmp_path / "only_plain"
    plain_rows = _abc_cells("only", 4, "MOp2/3", "006 L4/5 IT CTX Glut", start=0)
    plain_path = only_plain / "cell_metadata.csv"
    _write_abc_metadata(plain_path, plain_rows)
    _write_abc_expression(only_plain, [r["cell_label"] for r in plain_rows])

    tissue = import_abc_merfish_slice(only_plain, z_section=5.0, parcellation_prefix="MOp")
    assert tissue.mesh.n_cells == 4
    assert set(tissue.cell_types) == {_preset_key("006 L4/5 IT CTX Glut")}

    # Non-canonical parcellation annotation still beats a plain file that sorts first.
    glob_root = tmp_path / "glob_annotation"
    plain = glob_root / "metadata" / "MERFISH-C57BL6J-638850" / "20241115" / "cell_metadata.csv"
    annotated = (
        glob_root / "metadata" / "MERFISH-C57BL6J-638850" / "CCF" / "views"
        / "cell_metadata_parcellation_annotation.csv"
    )
    plain_rows = _abc_cells("plain", 4, "MOp", "from-plain-metadata", start=0)
    annotated_rows = _abc_cells("ann", 4, "MOp", "from-parcellation-annotation", start=10)
    _write_abc_metadata(plain, plain_rows)
    _write_abc_metadata(annotated, annotated_rows)
    _write_abc_expression(glob_root, [r["cell_label"] for r in plain_rows + annotated_rows])
    assert sorted(glob_root.rglob("*cell_metadata*.csv"))[0] == plain

    tissue = import_abc_merfish_slice(glob_root, z_section=5.0, parcellation_prefix="MOp")
    assert set(tissue.cell_types) == {_preset_key("from-parcellation-annotation")}

    forced = import_abc_merfish_slice(
        glob_root, z_section=5.0, parcellation_prefix="MOp", metadata_csv=plain
    )
    assert forced.mesh.n_cells == 4
    assert set(forced.cell_types) == {_preset_key("from-plain-metadata")}


def test_import_abc_merfish_subclass_filter(tmp_path: Path):
    """Subclass queries accept one label or a collection, and compose with the region filter."""
    root = tmp_path / "subclasses"
    groups = (
        _abc_cells("ca1", 4, "CA1", "016 CA1-ProS Glut", start=0, cell_class="03 Glut"),
        _abc_cells("ca2", 4, "CA1", "160 CA2 Glut", start=5, cell_class="03 Glut"),
        _abc_cells("mop6", 4, "MOp", "006 L4/5 IT CTX Glut", start=10, cell_class="01 IT-ET Glut"),
        _abc_cells("mop7", 4, "MOp", "007 L6 IT CTX Glut", start=15, cell_class="01 IT-ET Glut"),
        _abc_cells("visp", 4, "VISp", "006 L4/5 IT CTX Glut", start=20, cell_class="01 IT-ET Glut"),
    )
    rows = [row for group in groups for row in group]
    _write_abc_metadata(root / "cell_metadata.csv", rows)
    _write_abc_expression(root, [r["cell_label"] for r in rows])

    one = import_abc_merfish_slice(root, z_section=5.0, subclasses="016 CA1-ProS Glut")
    assert one.mesh.n_cells == 4
    assert set(one.cell_types) == {_preset_key("016 CA1-ProS Glut")}

    # Id prefix and the descriptive name after the numeric id both match; mid-string tokens do not.
    by_id = import_abc_merfish_slice(root, z_section=5.0, subclasses="016")
    assert by_id.mesh.n_cells == 4
    assert set(by_id.cell_types) == {_preset_key("016 CA1-ProS Glut")}
    by_name = import_abc_merfish_slice(root, z_section=5.0, subclasses="CA1-ProS")
    assert by_name.mesh.n_cells == 4
    assert set(by_name.cell_types) == {_preset_key("016 CA1-ProS Glut")}

    exact = import_abc_merfish_slice(
        root, z_section=5.0, subclasses="016 CA1-ProS Glut", subclass_exact=True
    )
    assert exact.mesh.n_cells == 4
    with pytest.raises(ValueError, match=r"subclass_exact=True"):
        import_abc_merfish_slice(root, z_section=5.0, subclasses="016", subclass_exact=True)
    with pytest.raises(ValueError, match="ProS"):
        import_abc_merfish_slice(root, z_section=5.0, subclasses="ProS")

    cortical = import_abc_merfish_slice(
        root,
        z_section=5.0,
        parcellation_prefix="MOp",
        subclasses=["006 L4/5 IT CTX Glut", "007 L6 IT CTX Glut"],
    )
    assert cortical.mesh.n_cells == 8
    assert set(cortical.cell_types) == {
        _preset_key("006 L4/5 IT CTX Glut"),
        _preset_key("007 L6 IT CTX Glut"),
    }

    capped = import_abc_merfish_slice(
        root,
        z_section=5.0,
        parcellation_prefix="MOp",
        subclasses=["006 L4/5 IT CTX Glut", "007 L6 IT CTX Glut"],
        max_cells=3,
    )
    assert capped.mesh.n_cells == 3
    assert set(capped.cell_types) <= {
        _preset_key("006 L4/5 IT CTX Glut"),
        _preset_key("007 L6 IT CTX Glut"),
    }

    by_class = import_abc_merfish_slice(
        root, z_section=5.0, cell_type_col="class", subclasses="01"
    )
    assert by_class.mesh.n_cells == 12
    assert set(by_class.cell_types) == {_preset_key("01 IT-ET Glut")}

    with pytest.raises(ValueError, match=r"subclasses=\['not-a-subclass'\]"):
        import_abc_merfish_slice(root, z_section=5.0, parcellation_prefix="CA1", subclasses="not-a-subclass")


def test_import_abc_merfish_subclass_filter_precedes_z_and_max_cells(tmp_path: Path):
    """z-median selection and max_cells run on the already subclass-filtered cells."""
    z_root = tmp_path / "z_order"
    wanted_z = _abc_cells("wanted", 4, "CA1", "016 CA1-ProS Glut", start=0, z="5.0")
    # More cells on a distant plane would pull a global median away from the selected subclass.
    other_z = _abc_cells("other", 8, "CA1", "319 Astro-TE NN", start=5, z="9.0")
    z_rows = wanted_z + other_z
    _write_abc_metadata(z_root / "cell_metadata.csv", z_rows)
    _write_abc_expression(z_root, [r["cell_label"] for r in z_rows])

    by_z = import_abc_merfish_slice(z_root, subclasses="016 CA1-ProS Glut", z_tolerance_mm=0.05)
    assert by_z.mesh.n_cells == 4
    assert set(by_z.cell_types) == {_preset_key("016 CA1-ProS Glut")}

    cap_root = tmp_path / "cap_order"
    # Unselected subclass sits on the origin so a global max_cells cut would keep it and drop
    # the CA1-ProS cells, which lie on a circle far from that center.
    wanted = _abc_cells("wanted", 5, "MOp", "016 CA1-ProS Glut", start=0, z="5.0", x0=8.0, y0=8.0)
    other = _abc_cells("other", 8, "MOp", "319 Astro-TE NN", start=0, z="5.0", x0=0.0, y0=0.0)
    cap_rows = wanted + other
    _write_abc_metadata(cap_root / "cell_metadata.csv", cap_rows)
    _write_abc_expression(cap_root, [r["cell_label"] for r in cap_rows])

    capped = import_abc_merfish_slice(
        cap_root,
        z_section=5.0,
        subclasses="CA1-ProS",
        parcellation_prefix="MOp",
        max_cells=3,
    )
    assert capped.mesh.n_cells == 3
    assert set(capped.cell_types) == {_preset_key("016 CA1-ProS Glut")}


def test_import_abc_merfish_parcellation_exact_excludes_neighboring_areas(tmp_path: Path):
    """Prefix VISp keeps VISpor/VISpm/VISpl; exact VISp keeps only VISp. MOp prefix still matches MOp2/3."""
    root = tmp_path / "areas"
    groups = (
        _abc_cells("visp", 4, "VISp", "area-VISp", start=0),
        _abc_cells("vispor", 3, "VISpor", "area-VISpor", start=4),
        _abc_cells("vispm", 3, "VISpm", "area-VISpm", start=8),
        _abc_cells("vispl", 3, "VISpl", "area-VISpl", start=12),
        _abc_cells("mop", 4, "MOp", "area-MOp", start=16),
        _abc_cells("mop23", 4, "MOp2/3", "area-MOp23", start=20),
    )
    rows = [row for group in groups for row in group]
    _write_abc_metadata(root / "cell_metadata.csv", rows)
    _write_abc_expression(root, [r["cell_label"] for r in rows])

    prefix = import_abc_merfish_slice(root, z_section=5.0, parcellation_prefix="VISp")
    assert prefix.mesh.n_cells == 13
    assert set(prefix.cell_types) == {
        _preset_key("area-VISp"),
        _preset_key("area-VISpor"),
        _preset_key("area-VISpm"),
        _preset_key("area-VISpl"),
    }

    exact = import_abc_merfish_slice(
        root, z_section=5.0, parcellation_prefix="VISp", parcellation_exact=True
    )
    assert exact.mesh.n_cells == 4
    assert set(exact.cell_types) == {_preset_key("area-VISp")}

    mop_prefix = import_abc_merfish_slice(root, z_section=5.0, parcellation_prefix="MOp")
    assert mop_prefix.mesh.n_cells == 8
    assert set(mop_prefix.cell_types) == {_preset_key("area-MOp"), _preset_key("area-MOp23")}

    mop_exact = import_abc_merfish_slice(
        root, z_section=5.0, parcellation_prefix="MOp", parcellation_exact=True
    )
    assert mop_exact.mesh.n_cells == 4
    assert set(mop_exact.cell_types) == {_preset_key("area-MOp")}

    with pytest.raises(ValueError, match="parcellation_exact=True"):
        import_abc_merfish_slice(
            root, z_section=5.0, parcellation_prefix="AUDp", parcellation_exact=True
        )


def test_import_abc_merfish_filter_arguments_and_missing_columns(tmp_path: Path):
    """Invalid filters fail before any read; a metadata table missing the filter column says so."""
    with pytest.raises(ValueError, match="parcellation_exact=True requires"):
        import_abc_merfish_slice("unused", parcellation_exact=True)
    with pytest.raises(ValueError, match="subclass_exact=True requires"):
        import_abc_merfish_slice("unused", subclass_exact=True)
    with pytest.raises(ValueError, match="subclasses is empty"):
        import_abc_merfish_slice("unused", subclasses=[])
    with pytest.raises(ValueError, match="empty string"):
        import_abc_merfish_slice("unused", subclasses="")
    with pytest.raises(ValueError, match="empty string"):
        import_abc_merfish_slice("unused", subclasses=["006 L4/5 IT CTX Glut", "  "])
    with pytest.raises(TypeError, match="subclasses"):
        import_abc_merfish_slice("unused", subclasses=3)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="parcellation_prefix"):
        import_abc_merfish_slice("unused", parcellation_prefix=["VISp"])  # type: ignore[arg-type]

    root = tmp_path / "no_columns"
    rows = [
        {"cell_label": f"c{i:03d}", "x": f"{1.0 + (i % 2) * 0.1:.2f}", "y": f"{2.0 + (i // 2) * 0.1:.2f}", "z": "5.0"}
        for i in range(4)
    ]
    _write_abc_metadata(root / "cell_metadata.csv", rows, fieldnames=["cell_label", "x", "y", "z"])
    _write_abc_expression(root, [r["cell_label"] for r in rows])
    with pytest.raises(ValueError, match="no 'parcellation_structure' column"):
        import_abc_merfish_slice(root, parcellation_prefix="MOp")
    with pytest.raises(ValueError, match="no 'subclass' column"):
        import_abc_merfish_slice(root, subclasses="016 CA1-ProS Glut")
