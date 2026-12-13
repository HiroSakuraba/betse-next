"""Spatial Transcriptomics (.h5ad / AnnData Zarr / Xenium / ABC Atlas / CELLxGENE / CSV) Importer.

Ingests real (x, y) or (x, y, z) cell coordinates, cell-type annotations, and per-cell
ion-channel gene expression directly into empirical Voronoi TissueMesh + HeterogeneousTissue
objects, replacing synthetic lattice layouts with measured tissue architecture.

Dedicated loaders:
- `import_cellxgene_h5ad`: CZ CELLxGENE Census `.h5ad` / `.zarr` slices (e.g., 530k mouse cortex
  or 331k human colon epithelium) -> calibrated presets + proportionally sampled HeterogeneousTissue.
- `import_xenium_outs`: 10x Genomics Xenium `outs/` directory (`cells.csv.gz` +
  `cell_feature_matrix.h5`/`.zarr` + optional graphclust `clusters.csv`) with spatial ROI cropping.
- `import_abc_merfish_slice`: Allen Brain Cell (ABC) Atlas MERFISH (`cell_metadata.csv` or
  parcellation-annotated CCF metadata + `reconstructed_coordinates.csv` +
  `C57BL6J-638850-log2.h5ad`/`.zarr`) with streaming z-plane, anatomical region, and subclass
  filtering so multi-GB files never exhaust RAM.
"""

from __future__ import annotations

import csv
import gzip
import re
from pathlib import Path
from typing import Any, Sequence
import numpy as np
import zarr

from betse_next.atlas_importer import ALL_BIOELECTRIC_GENES, expression_dict_to_preset
from betse_next.config import SimulationConfig, TissueConfig
from betse_next.heterogeneous import HeterogeneousTissue, build_heterogeneous_tissue
from betse_next.mesh import TissueMesh, build_voronoi_from_points, build_voronoi_tissue
from betse_next.presets import AnimalPresetMetadata


def _decode_str_array(arr: Any) -> list[str]:
    return [
        v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else str(v)
        for v in np.asarray(arr).tolist()
    ]


def _read_h5_obs_col(obs_grp: Any, col_name: str, n_obs: int) -> list[str]:
    import h5py

    if col_name not in obs_grp:
        return ["cell"] * n_obs
    node = obs_grp[col_name]
    if isinstance(node, h5py.Group) and "categories" in node and "codes" in node:
        cats = _decode_str_array(node["categories"][:])
        codes = np.asarray(node["codes"][:], dtype=np.int64)
        return [cats[int(c)] if 0 <= int(c) < len(cats) else "unknown" for c in codes]
    return _decode_str_array(node[:])


def _read_h5_var_names(var_grp: Any, preferred_col: str | None = None) -> list[str]:
    import h5py

    candidates = []
    if preferred_col:
        candidates.append(preferred_col)
    candidates.extend(["feature_name", "gene_symbol", "_index"])
    for key in candidates:
        if key in var_grp:
            node = var_grp[key]
            if isinstance(node, h5py.Group) and "categories" in node and "codes" in node:
                cats = _decode_str_array(node["categories"][:])
                codes = np.asarray(node["codes"][:], dtype=np.int64)
                return [cats[int(c)] if 0 <= int(c) < len(cats) else "" for c in codes]
            return _decode_str_array(node[:])
    first_key = list(var_grp.keys())[0]
    return _decode_str_array(var_grp[first_key][:])


def _read_h5_matrix_rows(x_node: Any, row_indices: np.ndarray | None = None) -> np.ndarray:
    """Read full or row-sliced expression matrix from an HDF5 dense or CSR/CSC group."""
    import h5py
    from scipy.sparse import csc_matrix, csr_matrix

    if isinstance(x_node, h5py.Dataset):
        if row_indices is None:
            return np.asarray(x_node[:], dtype=np.float64)
        # h5py fancy indexing requires strictly increasing unique indices
        order = np.argsort(row_indices)
        sorted_idx = np.asarray(row_indices[order], dtype=np.int64)
        uniq_idx, inv = np.unique(sorted_idx, return_inverse=True)
        fetched = np.asarray(x_node[uniq_idx, :], dtype=np.float64)
        out = np.empty((len(row_indices), fetched.shape[1]), dtype=np.float64)
        out[order] = fetched[inv]
        return out

    shape = tuple(int(s) for s in x_node.attrs["shape"])
    enc = str(x_node.attrs.get("encoding-type", "csr_matrix"))

    if "csr" in enc and row_indices is not None:
        # Memory-safe row-by-row CSR extraction (handles 7+ GB ABC Atlas .h5ad in <50 MB RAM)
        indptr = x_node["indptr"]
        indices_ds = x_node["indices"]
        data_ds = x_node["data"]
        n_rows = len(row_indices)
        n_cols = shape[1]
        out = np.zeros((n_rows, n_cols), dtype=np.float64)
        for out_r, src_r in enumerate(np.asarray(row_indices, dtype=np.int64)):
            start = int(indptr[src_r])
            end = int(indptr[src_r + 1])
            if end > start:
                cols = indices_ds[start:end]
                vals = data_ds[start:end]
                out[out_r, cols] = vals
        return out

    data = x_node["data"][:]
    indices = x_node["indices"][:]
    indptr = x_node["indptr"][:]
    mat = csc_matrix((data, indices, indptr), shape=shape) if "csc" in enc else csr_matrix((data, indices, indptr), shape=shape)
    if row_indices is not None:
        mat = mat.tocsr()[np.asarray(row_indices, dtype=np.int64)]
    return mat.toarray().astype(np.float64)


def _extract_bioelectric_presets_by_type(
    expr_matrix: np.ndarray,
    gene_names: list[str],
    cell_types: list[str],
    species_prefix: str = "Spatial Transcriptomics",
) -> tuple[list[str], dict[str, AnimalPresetMetadata]]:
    """Aggregate per-cell gene expression by cell type and calibrate bioelectric presets."""
    gene_lookup = {g.lower(): i for i, g in enumerate(gene_names)}
    matched_genes = [(g, gene_lookup[g.lower()]) for g in ALL_BIOELECTRIC_GENES if g.lower() in gene_lookup]

    unique_types = sorted(set(cell_types))
    ct_arr = np.asarray(cell_types)
    custom_presets: dict[str, AnimalPresetMetadata] = {}

    for ct in unique_types:
        mask = ct_arr == ct
        sub = expr_matrix[mask]
        expr_dict = {
            g_name: float(np.mean(sub[:, col_idx]))
            for g_name, col_idx in matched_genes
        }
        preset_key = f"spatial_{ct.lower().replace(' ', '_').replace('/', '_').replace('-', '_')}"
        custom_presets[preset_key] = expression_dict_to_preset(
            cell_type_name=preset_key,
            gene_expr=expr_dict,
            species=f"{species_prefix} ({ct})",
        )

    mapped_cell_types = [
        f"spatial_{ct.lower().replace(' ', '_').replace('/', '_').replace('-', '_')}"
        for ct in cell_types
    ]
    return mapped_cell_types, custom_presets


def build_spatial_tissue_from_arrays(
    coords_um: np.ndarray,
    expr_matrix: np.ndarray,
    gene_names: list[str],
    cell_types: list[str],
    cell_height: float = 10.0e-6,
    base_cfg: SimulationConfig | None = None,
    species_prefix: str = "Spatial Transcriptomics",
) -> HeterogeneousTissue:
    """Build an empirical Voronoi HeterogeneousTissue from spatial coordinates & expression."""
    coords = np.asarray(coords_um, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] < 2:
        raise ValueError(f"Expected coords_um shape (N, 2) or (N, 3), got {coords.shape}")

    # Center coordinates around origin and convert microns -> meters
    xy_m = (coords[:, :2] - np.mean(coords[:, :2], axis=0, keepdims=True)) * 1.0e-6
    mesh: TissueMesh = build_voronoi_from_points(xy_m, cell_height=cell_height)

    mapped_types, custom_presets = _extract_bioelectric_presets_by_type(
        expr_matrix=np.asarray(expr_matrix, dtype=np.float64),
        gene_names=list(gene_names),
        cell_types=list(cell_types),
        species_prefix=species_prefix,
    )

    return build_heterogeneous_tissue(
        mesh=mesh,
        cell_type_assignments=mapped_types,
        custom_catalog=custom_presets,
    )


def import_spatial_csv(
    csv_path: str | Path,
    x_col: str = "x",
    y_col: str = "y",
    cell_type_col: str = "cell_type",
    coord_scale_to_um: float = 1.0,
    cell_height: float = 10.0e-6,
    max_cells: int | None = None,
) -> HeterogeneousTissue:
    """Import a MERFISH or Visium spatial transcriptomics CSV/TSV into HeterogeneousTissue.

    Expected columns: `x_col`, `y_col`, `cell_type_col` (optional), plus gene expression columns.
    """
    path = Path(csv_path)
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    coords: list[list[float]] = []
    ctypes: list[str] = []
    rows_expr: list[list[float]] = []

    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=delimiter)
        if reader.fieldnames is None:
            raise ValueError(f"Empty spatial CSV: {path}")
        meta_cols = {x_col, y_col, "z", cell_type_col, "cell_id", "barcode", ""}
        gene_cols = [c for c in reader.fieldnames if c not in meta_cols]

        for idx, row in enumerate(reader):
            if max_cells is not None and idx >= max_cells:
                break
            coords.append([float(row[x_col]) * coord_scale_to_um, float(row[y_col]) * coord_scale_to_um])
            ctypes.append(str(row.get(cell_type_col, "cell")).strip() or "cell")
            rows_expr.append([float(row[g]) if row.get(g, "") != "" else 0.0 for g in gene_cols])

    return build_spatial_tissue_from_arrays(
        coords_um=np.asarray(coords, dtype=np.float64),
        expr_matrix=np.asarray(rows_expr, dtype=np.float64),
        gene_names=gene_cols,
        cell_types=ctypes,
        cell_height=cell_height,
    )


def import_anndata_spatial(
    path: str | Path,
    spatial_key: str = "spatial",
    cell_type_col: str = "cell_type",
    coord_scale_to_um: float = 1.0,
    cell_height: float = 10.0e-6,
    max_cells: int | None = None,
) -> HeterogeneousTissue:
    """Import an AnnData `.h5ad` (HDF5) or `.zarr` spatial transcriptomics dataset.

    Reads `obsm/<spatial_key>`, `X` (dense or CSR/CSC sparse), `var/_index`, and
    `obs/<cell_type_col>` directly into an empirical HeterogeneousTissue.
    """
    p = Path(path)
    if p.suffix.lower() == ".zarr" or (p.is_dir() and (p / "zarr.json").exists()):
        root = zarr.open_group(str(p), mode="r")
        coords = np.asarray(root["obsm"][spatial_key], dtype=np.float64) * coord_scale_to_um
        X = np.asarray(root["X"], dtype=np.float64)
        var_idx = _decode_str_array(root["var"]["_index"])
        ctypes = _decode_str_array(root["obs"][cell_type_col]) if cell_type_col in root["obs"] else ["cell"] * coords.shape[0]
    else:
        try:
            import h5py
        except ImportError as exc:
            raise ImportError(
                "Reading .h5ad files requires optional dependency `h5py` "
                "(install with `pip install 'betse-next[spatial]'`), or pass a Zarr/CSV store."
            ) from exc

        with h5py.File(str(p), "r") as f:
            coords = np.asarray(f["obsm"][spatial_key][:], dtype=np.float64) * coord_scale_to_um
            n_take = min(coords.shape[0], max_cells) if max_cells is not None else coords.shape[0]
            row_sel = np.arange(n_take, dtype=np.int64) if n_take < coords.shape[0] else None
            X = _read_h5_matrix_rows(f["X"], row_indices=row_sel)
            var_idx = _read_h5_var_names(f["var"])
            ctypes = _read_h5_obs_col(f["obs"], cell_type_col, coords.shape[0])
            if row_sel is not None:
                coords = coords[:n_take]
                ctypes = ctypes[:n_take]

    if max_cells is not None and coords.shape[0] > max_cells:
        coords = coords[:max_cells]
        X = X[:max_cells]
        ctypes = ctypes[:max_cells]

    return build_spatial_tissue_from_arrays(
        coords_um=coords,
        expr_matrix=X,
        gene_names=var_idx,
        cell_types=ctypes,
        cell_height=cell_height,
    )


def import_cellxgene_h5ad(
    path: str | Path,
    *,
    cell_type_col: str = "cell_type",
    gene_name_col: str = "feature_name",
    min_cells_per_type: int = 20,
    max_cell_types: int | None = 12,
    log2_if_raw_counts: bool = True,
    mesh: TissueMesh | None = None,
    nx: int = 10,
    ny: int = 10,
    seed: int = 42,
) -> tuple[dict[str, AnimalPresetMetadata], HeterogeneousTissue]:
    """Import a CZ CELLxGENE Census `.h5ad` or `.zarr` bioelectric-gene slice.

    Aggregates per-cell-type bioelectric ion-channel/pump/connexin expression across all
    cells (e.g., 530k mouse cortex or 331k human colon epithelium), calibrates a preset
    dictionary, and returns `(presets_dict, heterogeneous_tissue)` with empirical cell-type
    proportions mapped onto a Voronoi tissue mesh.
    """
    p = Path(path)
    if p.suffix.lower() == ".zarr" or (p.is_dir() and (p / "zarr.json").exists()):
        root = zarr.open_group(str(p), mode="r")
        X = np.asarray(root["X"], dtype=np.float64)
        var_grp = root["var"]
        var_key = gene_name_col if gene_name_col in var_grp else "_index"
        gene_names = _decode_str_array(var_grp[var_key])
        ctypes = _decode_str_array(root["obs"][cell_type_col]) if cell_type_col in root["obs"] else ["cell"] * X.shape[0]
    else:
        try:
            import h5py
        except ImportError as exc:
            raise ImportError(
                "Reading CELLxGENE .h5ad files requires `h5py` (`pip install 'betse-next[spatial]'`)."
            ) from exc

        with h5py.File(str(p), "r") as f:
            gene_names = _read_h5_var_names(f["var"], preferred_col=gene_name_col)
            x_node = f["X"]
            n_obs = int(x_node.shape[0]) if isinstance(x_node, h5py.Dataset) else int(x_node.attrs["shape"][0])
            ctypes = _read_h5_obs_col(f["obs"], cell_type_col, n_obs)
            X = _read_h5_matrix_rows(x_node)

    # Aggregate mean expression per cell type
    ct_arr = np.asarray(ctypes)
    unique_ct, counts = np.unique(ct_arr, return_counts=True)
    order = np.argsort(-counts)  # Most abundant first
    selected_types = [str(unique_ct[i]) for i in order if int(counts[i]) >= min_cells_per_type]
    if not selected_types:
        selected_types = [str(unique_ct[i]) for i in order]
    if max_cell_types is not None:
        selected_types = selected_types[:max_cell_types]

    gene_lookup = {g.lower(): i for i, g in enumerate(gene_names)}
    matched_genes = [(g, gene_lookup[g.lower()]) for g in ALL_BIOELECTRIC_GENES if g.lower() in gene_lookup]

    is_raw = bool(log2_if_raw_counts and X.size > 0 and float(np.max(X)) > 25.0)
    presets: dict[str, AnimalPresetMetadata] = {}
    type_counts: list[int] = []
    preset_keys: list[str] = []

    for ct in selected_types:
        mask = ct_arr == ct
        sub = X[mask]
        type_counts.append(int(np.sum(mask)))
        expr_dict: dict[str, float] = {}
        for g_name, col_idx in matched_genes:
            val = float(np.mean(sub[:, col_idx]))
            if is_raw:
                val = float(np.log2(1.0 + max(val, 0.0)))
            expr_dict[g_name] = val
        pkey = f"cxg_{ct.lower().replace(' ', '_').replace('/', '_').replace('-', '_')}"
        presets[pkey] = expression_dict_to_preset(
            cell_type_name=pkey,
            gene_expr=expr_dict,
            species=f"CELLxGENE Census ({ct})",
        )
        preset_keys.append(pkey)

    tissue_mesh = mesh if mesh is not None else build_voronoi_tissue(TissueConfig(nx=nx, ny=ny, circular_clip=True, seed=seed))
    probs = np.asarray(type_counts, dtype=np.float64)
    probs = probs / np.sum(probs)
    rng = np.random.default_rng(seed)
    assignments = rng.choice(preset_keys, size=tissue_mesh.n_cells, p=probs).tolist()

    tissue = build_heterogeneous_tissue(
        mesh=tissue_mesh,
        cell_type_assignments=assignments,
        custom_catalog=presets,
    )
    return presets, tissue


def import_xenium_outs(
    outs_dir: str | Path,
    *,
    roi_um: tuple[float, float, float, float] | None = None,
    max_cells: int | None = 1500,
    cell_height: float = 10.0e-6,
    clusters_csv: str | Path | None = None,
    default_cell_type: str = "xenium_cell",
) -> HeterogeneousTissue:
    """Import a 10x Genomics Xenium `outs/` directory into an empirical HeterogeneousTissue.

    Reads cell centroids from `cells.csv.gz` (or `cells.csv`), optional cluster labels from
    `clusters_csv` (or `analysis/clustering/gene_expression_graphclust/clusters.csv`), and
    expression counts from `cell_feature_matrix.h5` (or `.zarr`). Applies `roi_um`
    `(x_min, x_max, y_min, y_max)` and `max_cells` before building the Voronoi tissue.
    """
    root = Path(outs_dir)
    if (root / "outs").is_dir() and not (root / "cells.csv.gz").exists() and not (root / "cells.csv").exists():
        root = root / "outs"

    cells_gz = root / "cells.csv.gz"
    cells_plain = root / "cells.csv"
    if cells_gz.exists():
        open_fn = lambda p: gzip.open(p, "rt", encoding="utf-8", newline="")
        cells_path = cells_gz
    elif cells_plain.exists():
        open_fn = lambda p: p.open("r", encoding="utf-8", newline="")
        cells_path = cells_plain
    else:
        raise FileNotFoundError(f"Could not find cells.csv.gz or cells.csv in {root}")

    # Optional cluster assignments (Barcode -> Cluster)
    cluster_map: dict[str, str] = {}
    default_clust = root / "analysis" / "clustering" / "gene_expression_graphclust" / "clusters.csv"
    cpath = Path(clusters_csv) if clusters_csv is not None else (default_clust if default_clust.exists() else None)
    if cpath is not None and cpath.exists():
        with cpath.open("r", encoding="utf-8", newline="") as cfh:
            for row in csv.DictReader(cfh):
                cid = str(row.get("Barcode") or row.get("cell_id") or "").strip()
                clab = str(row.get("Cluster") or row.get("cluster") or default_cell_type).strip()
                if cid:
                    cluster_map[cid] = f"cluster_{clab}"

    cell_ids: list[str] = []
    coords_list: list[list[float]] = []
    row_indices: list[int] = []
    with open_fn(cells_path) as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader):
            x = float(row["x_centroid"])
            y = float(row["y_centroid"])
            if roi_um is not None:
                x0, x1, y0, y1 = roi_um
                if not (x0 <= x <= x1 and y0 <= y <= y1):
                    continue
            cell_ids.append(str(row["cell_id"]).strip())
            coords_list.append([x, y])
            row_indices.append(idx)

    if not coords_list:
        raise ValueError(f"No Xenium cells matched roi_um={roi_um} in {cells_path}")

    coords_arr = np.asarray(coords_list, dtype=np.float64)
    idx_arr = np.asarray(row_indices, dtype=np.int64)
    if max_cells is not None and len(coords_arr) > max_cells:
        # Select spatially compact cells closest to ROI center
        center = np.mean(coords_arr, axis=0, keepdims=True)
        d2 = np.sum((coords_arr - center) ** 2, axis=1)
        keep = np.sort(np.argpartition(d2, max_cells)[:max_cells])
        coords_arr = coords_arr[keep]
        idx_arr = idx_arr[keep]
        cell_ids = [cell_ids[int(k)] for k in keep]

    # Load expression matrix (10x HDF5 CSC: genes x cells, or Zarr fallback: cells x genes)
    h5_path = root / "cell_feature_matrix.h5"
    zarr_path = root / "cell_feature_matrix.zarr"
    if zarr_path.exists():
        zroot = zarr.open_group(str(zarr_path), mode="r")
        gene_names = _decode_str_array(zroot["features"])
        X_full = np.asarray(zroot["X"], dtype=np.float64)
        X = X_full[idx_arr]
    elif h5_path.exists():
        try:
            import h5py
        except ImportError as exc:
            raise ImportError(
                "Reading Xenium cell_feature_matrix.h5 requires `h5py` (`pip install 'betse-next[spatial]'`)."
            ) from exc
        from scipy.sparse import csc_matrix

        with h5py.File(str(h5_path), "r") as f:
            grp = f["matrix"]
            gene_names = _decode_str_array(grp["features"]["name"][:])
            barcodes = _decode_str_array(grp["barcodes"][:])
            shape = tuple(int(s) for s in grp["shape"][:])  # (n_genes, n_cells)
            # Align by barcode if order differs
            bc_to_col = {bc: i for i, bc in enumerate(barcodes)}
            col_sel = np.array([bc_to_col[cid] for cid in cell_ids if cid in bc_to_col], dtype=np.int64)
            mat = csc_matrix((grp["data"][:], grp["indices"][:], grp["indptr"][:]), shape=shape)
            X = mat[:, col_sel].T.toarray().astype(np.float64)
            if len(col_sel) != len(cell_ids):
                valid_mask = [cid in bc_to_col for cid in cell_ids]
                coords_arr = coords_arr[valid_mask]
                cell_ids = [cid for cid in cell_ids if cid in bc_to_col]
    else:
        raise FileNotFoundError(f"Could not find cell_feature_matrix.h5 or .zarr in {root}")

    if X.size > 0 and float(np.max(X)) > 25.0:
        X = np.log2(1.0 + np.maximum(X, 0.0))

    ctypes = [cluster_map.get(cid, default_cell_type) for cid in cell_ids]
    return build_spatial_tissue_from_arrays(
        coords_um=coords_arr,
        expr_matrix=X,
        gene_names=gene_names,
        cell_types=ctypes,
        cell_height=cell_height,
        species_prefix="10x Xenium",
    )


def _find_first(root: Path, patterns: tuple[str, ...]) -> Path | None:
    for pat in patterns:
        matches = sorted(root.rglob(pat))
        if matches:
            return matches[0]
    return None


# Exact annotated filename first, then any other parcellation-annotation CSV, then the
# unannotated cell_metadata.csv that ABC Atlas roots ship beside the CCF view. A broad
# ``*cell_metadata*.csv`` search is last: sorted paths often hit the unannotated file first.
_ABC_CELL_METADATA_PATTERNS: tuple[str, ...] = (
    "cell_metadata_with_parcellation_annotation.csv",
    "*parcellation*annotation*.csv",
    "cell_metadata.csv",
    "*cell_metadata*.csv",
)

# ABC taxonomy labels look like "016 CA1-ProS Glut": a numeric id, then the descriptive name.
_ABC_LEADING_TAXON_ID = re.compile(r"^\d+\s+")


def _find_abc_cell_metadata(root: Path) -> Path | None:
    """Locate ABC cell metadata, preferring parcellation-annotated tables.

    Allen downloads such as ``MERFISH-C57BL6J-638850`` contain an unannotated
    ``cell_metadata.csv`` (no ``parcellation_structure`` or ``subclass``) next to the CCF
    view ``cell_metadata_with_parcellation_annotation.csv``. Region and subclass filters
    need the annotated file, so it wins when ``metadata_csv`` is omitted. Plain
    ``cell_metadata.csv`` is the fallback when it is the only table present.
    """
    return _find_first(root, _ABC_CELL_METADATA_PATTERNS)


def _as_string_queries(value: str | Sequence[str] | None, *, param: str) -> tuple[str, ...] | None:
    """Normalize ``None``, a string, or a sequence of strings into stripped match queries.

    ``None`` leaves the filter off. An empty string or empty sequence is a caller error so a
    typo does not silently match every cell.
    """
    if value is None:
        return None
    if isinstance(value, str):
        raw_items: tuple[object, ...] = (value,)
    elif isinstance(value, (bytes, bytearray)):
        raise TypeError(f"{param} must be a string or a sequence of strings, not {type(value).__name__}.")
    else:
        try:
            raw_items = tuple(value)
        except TypeError as exc:
            raise TypeError(
                f"{param} must be a string or a sequence of strings, not {type(value).__name__}."
            ) from exc
    if not raw_items:
        raise ValueError(f"{param} is empty; pass None to disable the filter.")
    cleaned: list[str] = []
    for item in raw_items:
        if not isinstance(item, str):
            raise TypeError(f"{param} entries must be strings, got {type(item).__name__}.")
        text = item.strip()
        if not text:
            raise ValueError(f"{param} contains an empty string; pass None to disable the filter.")
        cleaned.append(text)
    return tuple(cleaned)


def _cell_type_match_keys(label: str) -> tuple[str, ...]:
    """Return the raw label and, when present, the name after a leading ABC numeric id."""
    text = label.strip()
    name = _ABC_LEADING_TAXON_ID.sub("", text, count=1).strip()
    if name and name != text:
        return (text, name)
    return (text,)


def _matches_cell_type(label: str, queries: tuple[str, ...], *, exact: bool) -> bool:
    """Match a taxonomy label against one or more subclass queries.

    Exact mode compares the full column value. Prefix mode (the default) keeps a cell when
    the full label or its descriptive name starts with any query, so ``"016 CA1-ProS Glut"``
    matches itself, ``"016"``, and ``"CA1-ProS"``.
    """
    if exact:
        return label.strip() in queries
    return any(key.startswith(query) for key in _cell_type_match_keys(label) for query in queries)


def _metadata_display(root: Path, meta_p: Path) -> str:
    try:
        return str(meta_p.relative_to(root))
    except ValueError:
        return str(meta_p)


def _abc_no_match_message(
    *,
    z_section: float | None,
    parcellation_prefix: str | None,
    parcellation_exact: bool,
    subclasses: tuple[str, ...] | None,
    subclass_exact: bool,
    cell_type_col: str,
    metadata: str,
) -> str:
    """Build the historical no-match error, extended with any active new filters."""
    msg = (
        "No ABC Atlas MERFISH cells matched "
        f"z_section={z_section}, parcellation_prefix={parcellation_prefix}"
    )
    extra: list[str] = []
    if parcellation_exact:
        extra.append("parcellation_exact=True")
    if subclasses is not None:
        extra.append(f"subclasses={list(subclasses)}")
        if subclass_exact:
            extra.append("subclass_exact=True")
        if cell_type_col != "subclass":
            extra.append(f"cell_type_col={cell_type_col!r}")
    if extra:
        msg += ", " + ", ".join(extra)
    return msg + f" (metadata file: {metadata})"


def import_abc_merfish_slice(
    abc_dir: str | Path,
    *,
    z_section: float | None = None,
    z_tolerance_mm: float = 0.05,
    parcellation_prefix: str | None = None,
    parcellation_exact: bool = False,
    region_col: str = "parcellation_structure",
    cell_type_col: str = "subclass",
    subclasses: str | Sequence[str] | None = None,
    subclass_exact: bool = False,
    max_cells: int = 1500,
    cell_height: float = 10.0e-6,
    metadata_csv: str | Path | None = None,
    coords_csv: str | Path | None = None,
    expr_path: str | Path | None = None,
) -> HeterogeneousTissue:
    """Import a 2D coronal/anatomical slice from the Allen Brain Cell (ABC) Atlas MERFISH release.

    Streams cell metadata and ``reconstructed_coordinates.csv`` without loading all ~4M cells,
    filters by ``z_section`` (mm in CCFv3), an optional anatomical region, and an optional
    subclass, then row-slices only the selected cells from ``C57BL6J-638850-log2.h5ad`` (or
    ``.zarr``). ``max_cells`` spatially subsamples after those filters.

    When ``metadata_csv`` is omitted, discovery prefers parcellation-annotated metadata
    (``cell_metadata_with_parcellation_annotation.csv``, then any
    ``*parcellation*annotation*.csv``) over plain ``cell_metadata.csv``. The plain file is
    still used when it is the only metadata table. Pass ``metadata_csv`` to force a path.
    A typical ABC root has both ``metadata/MERFISH-C57BL6J-638850/.../cell_metadata.csv``
    (no ``parcellation_structure`` or ``subclass``) and
    ``metadata/MERFISH-C57BL6J-638850-CCF/.../cell_metadata_with_parcellation_annotation.csv``.

    ``parcellation_prefix`` matches ``region_col`` by prefix, so ``"MOp"`` matches ``"MOp"``
    and ``"MOp2/3"``, and ``"VISp"`` also matches ``"VISpor"``, ``"VISpm"``, and ``"VISpl"``.
    Set ``parcellation_exact=True`` to require equality instead (``"VISp"`` selects only
    ``VISp``). ``parcellation_exact=True`` requires a non-empty ``parcellation_prefix``.

    ``subclasses`` filters ``cell_type_col`` (default ``"subclass"``). Pass a string or a
    sequence of strings; ``None`` disables the filter. Queries are OR-ed and then AND-ed
    with the region and z filters. With ``subclass_exact=False`` (default), a query matches
    when the label starts with it, or when the descriptive name after a leading ABC numeric
    id does: ``"016 CA1-ProS Glut"`` matches ``"016 CA1-ProS Glut"``, ``"016"``, and
    ``"CA1-ProS"``. Matching is case-sensitive and is not a mid-string search, so ``"ProS"``
    or ``"Glut"`` does not match that label. With ``subclass_exact=True``, the column value
    must equal a query. A ``ValueError`` is raised when no cell matches.

    Examples::

        import_abc_merfish_slice(root, parcellation_prefix="MOp")
        import_abc_merfish_slice(root, parcellation_prefix="VISp", parcellation_exact=True)
        import_abc_merfish_slice(
            root,
            parcellation_prefix="CA1",
            parcellation_exact=True,
            subclasses="016 CA1-ProS Glut",
        )
        import_abc_merfish_slice(
            root,
            parcellation_prefix="MOp",
            subclasses=["006 L4/5 IT CTX Glut", "007 L6 IT CTX Glut"],
        )
        import_abc_merfish_slice(root, parcellation_prefix="CA1", subclasses="CA1-ProS")
    """
    if parcellation_prefix is not None and not isinstance(parcellation_prefix, str):
        raise TypeError(
            "parcellation_prefix must be a string or None, "
            f"got {type(parcellation_prefix).__name__}."
        )
    region_query = parcellation_prefix.strip() if parcellation_prefix else ""
    if parcellation_exact and not region_query:
        raise ValueError(
            "parcellation_exact=True requires a non-empty parcellation_prefix "
            "(for example parcellation_prefix='VISp', parcellation_exact=True)."
        )
    subclass_queries = _as_string_queries(subclasses, param="subclasses")
    if subclass_exact and subclass_queries is None:
        raise ValueError(
            "subclass_exact=True requires subclasses to be a non-empty string or sequence of strings."
        )

    root = Path(abc_dir)
    meta_p = Path(metadata_csv) if metadata_csv else _find_abc_cell_metadata(root)
    coord_p = Path(coords_csv) if coords_csv else _find_first(root, ("reconstructed_coordinates.csv", "*reconstructed_coordinates*.csv"))
    expr_p = Path(expr_path) if expr_path else _find_first(root, ("*log2.h5ad", "*.h5ad", "*.zarr"))

    if meta_p is None or not meta_p.exists():
        raise FileNotFoundError(f"Could not locate ABC Atlas cell_metadata.csv under {root}")
    if expr_p is None or not expr_p.exists():
        raise FileNotFoundError(f"Could not locate ABC Atlas expression .h5ad/.zarr under {root}")

    # Load optional separate reconstructed_coordinates.csv (cell_label -> (x, y, z) in mm)
    coord_map: dict[str, tuple[float, float, float]] = {}
    if coord_p is not None and coord_p.exists():
        with coord_p.open("r", encoding="utf-8", newline="") as cfh:
            reader = csv.DictReader(cfh)
            for row in reader:
                lbl = str(row.get("cell_label", "")).strip()
                if not lbl:
                    continue
                x = float(row.get("x_reconstructed", row.get("x", 0.0)))
                y = float(row.get("y_reconstructed", row.get("y", 0.0)))
                z = float(row.get("z_reconstructed", row.get("z", 0.0)))
                coord_map[lbl] = (x, y, z)

    # First pass over cell metadata to pick a target z_section if one was not provided.
    # Region and subclass filters run here, before the median-z cut and max_cells subsample.
    meta_display = _metadata_display(root, meta_p)
    candidates: list[tuple[str, float, float, float, str]] = []
    with meta_p.open("r", encoding="utf-8", newline="") as mfh:
        reader = csv.DictReader(mfh)
        fieldnames = list(reader.fieldnames or [])
        if region_query and region_col not in fieldnames:
            available = ", ".join(str(name) for name in fieldnames) or "(none)"
            raise ValueError(
                f"ABC Atlas metadata {meta_display} has no {region_col!r} column required by "
                f"parcellation_prefix={parcellation_prefix!r}. Available columns: {available}. "
                "Auto-discovery prefers cell_metadata_with_parcellation_annotation.csv; "
                "pass metadata_csv= to select a file explicitly."
            )
        if subclass_queries is not None and cell_type_col not in fieldnames:
            available = ", ".join(str(name) for name in fieldnames) or "(none)"
            raise ValueError(
                f"ABC Atlas metadata {meta_display} has no {cell_type_col!r} column required by "
                f"subclasses={list(subclass_queries)}. Available columns: {available}. "
                "Auto-discovery prefers cell_metadata_with_parcellation_annotation.csv; "
                "pass metadata_csv= to select a file explicitly."
            )
        for row in reader:
            lbl = str(row.get("cell_label", "")).strip()
            if not lbl:
                continue
            if region_query:
                reg = str(row.get(region_col, "")).strip()
                if parcellation_exact:
                    if reg != region_query:
                        continue
                elif not reg.startswith(region_query):
                    continue
            if subclass_queries is not None:
                observed = str(row.get(cell_type_col, "")).strip()
                if not _matches_cell_type(observed, subclass_queries, exact=subclass_exact):
                    continue
            if lbl in coord_map:
                x, y, z = coord_map[lbl]
            else:
                x = float(row.get("x", 0.0))
                y = float(row.get("y", 0.0))
                z = float(row.get("z", 0.0))
            ct = str(row.get(cell_type_col, row.get("class", "merfish_cell"))).strip() or "merfish_cell"
            if z_section is not None and abs(z - z_section) > z_tolerance_mm:
                continue
            candidates.append((lbl, x, y, z, ct))

    no_match = _abc_no_match_message(
        z_section=z_section,
        parcellation_prefix=parcellation_prefix,
        parcellation_exact=parcellation_exact,
        subclasses=subclass_queries,
        subclass_exact=subclass_exact,
        cell_type_col=cell_type_col,
        metadata=meta_display,
    )
    if not candidates:
        raise ValueError(no_match)

    if z_section is None:
        z_vals = np.array([c[3] for c in candidates], dtype=np.float64)
        z_med = float(np.median(z_vals))
        candidates = [c for c in candidates if abs(c[3] - z_med) <= z_tolerance_mm]
        if not candidates:
            raise ValueError(no_match)

    if len(candidates) > max_cells:
        pts = np.array([[c[1], c[2]] for c in candidates], dtype=np.float64)
        ctr = np.mean(pts, axis=0, keepdims=True)
        d2 = np.sum((pts - ctr) ** 2, axis=1)
        keep = np.sort(np.argpartition(d2, max_cells)[:max_cells])
        candidates = [candidates[int(k)] for k in keep]

    sel_labels = [c[0] for c in candidates]
    sel_set = set(sel_labels)

    # Fetch ONLY the selected rows from the expression store (.zarr or .h5ad)
    if expr_p.suffix.lower() == ".zarr" or (expr_p.is_dir() and (expr_p / "zarr.json").exists()):
        zroot = zarr.open_group(str(expr_p), mode="r")
        obs_labels = _decode_str_array(zroot["obs"]["_index"])
        lbl_to_row = {l: i for i, l in enumerate(obs_labels) if l in sel_set}
        matched = [c for c in candidates if c[0] in lbl_to_row]
        row_idx = np.array([lbl_to_row[c[0]] for c in matched], dtype=np.int64)
        X = np.asarray(zroot["X"], dtype=np.float64)[row_idx]
        var_grp = zroot["var"]
        var_key = "gene_symbol" if "gene_symbol" in var_grp else "_index"
        gene_names = _decode_str_array(var_grp[var_key])
    else:
        try:
            import h5py
        except ImportError as exc:
            raise ImportError(
                "Reading ABC Atlas .h5ad files requires `h5py` (`pip install 'betse-next[spatial]'`)."
            ) from exc

        with h5py.File(str(expr_p), "r") as f:
            obs_grp = f["obs"]
            idx_key = "cell_label" if "cell_label" in obs_grp else "_index"
            obs_labels = _decode_str_array(obs_grp[idx_key][:])
            lbl_to_row = {l: i for i, l in enumerate(obs_labels) if l in sel_set}
            matched = [c for c in candidates if c[0] in lbl_to_row]
            if not matched:
                raise ValueError("Selected ABC metadata cell_labels did not match any rows in expression .h5ad.")
            row_idx = np.array([lbl_to_row[c[0]] for c in matched], dtype=np.int64)
            X = _read_h5_matrix_rows(f["X"], row_indices=row_idx)
            gene_names = _read_h5_var_names(f["var"], preferred_col="gene_symbol")

    # ABC CCFv3 coordinates are in millimeters -> convert to microns (* 1000.0)
    coords_um = np.array([[c[1] * 1000.0, c[2] * 1000.0] for c in matched], dtype=np.float64)
    ctypes = [c[4] for c in matched]
    return build_spatial_tissue_from_arrays(
        coords_um=coords_um,
        expr_matrix=X,
        gene_names=gene_names,
        cell_types=ctypes,
        cell_height=cell_height,
        species_prefix="Allen ABC Atlas MERFISH",
    )
