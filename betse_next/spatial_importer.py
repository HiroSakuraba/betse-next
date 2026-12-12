"""Spatial Transcriptomics (.h5ad / AnnData Zarr / MERFISH / Visium CSV) Importer.

Ingests real (x, y) or (x, y, z) cell coordinates, cell-type annotations, and per-cell
ion-channel gene expression directly into empirical Voronoi TissueMesh + HeterogeneousTissue
objects, replacing synthetic lattice layouts with measured tissue architecture.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any
import numpy as np
import zarr

from betse_next.atlas_importer import ALL_BIOELECTRIC_GENES, expression_dict_to_preset
from betse_next.config import SimulationConfig, TissueConfig
from betse_next.heterogeneous import HeterogeneousTissue, build_heterogeneous_tissue
from betse_next.mesh import TissueMesh, build_voronoi_from_points


def _extract_bioelectric_presets_by_type(
    expr_matrix: np.ndarray,
    gene_names: list[str],
    cell_types: list[str],
) -> tuple[list[str], dict[str, Any]]:
    """Aggregate per-cell gene expression by cell type and calibrate bioelectric presets."""
    gene_lookup = {g.lower(): i for i, g in enumerate(gene_names)}
    matched_genes = [(g, gene_lookup[g.lower()]) for g in ALL_BIOELECTRIC_GENES if g.lower() in gene_lookup]

    unique_types = sorted(set(cell_types))
    ct_arr = np.asarray(cell_types)
    custom_presets: dict[str, Any] = {}

    for ct in unique_types:
        mask = ct_arr == ct
        sub = expr_matrix[mask]
        expr_dict = {
            g_name: float(np.mean(sub[:, col_idx]))
            for g_name, col_idx in matched_genes
        }
        preset_key = f"spatial_{ct.lower().replace(' ', '_').replace('/', '_')}"
        custom_presets[preset_key] = expression_dict_to_preset(
            cell_type_name=preset_key,
            gene_expr=expr_dict,
            species=f"Spatial Transcriptomics ({ct})",
        )

    mapped_cell_types = [
        f"spatial_{ct.lower().replace(' ', '_').replace('/', '_')}" for ct in cell_types
    ]
    return mapped_cell_types, custom_presets


def build_spatial_tissue_from_arrays(
    coords_um: np.ndarray,
    expr_matrix: np.ndarray,
    gene_names: list[str],
    cell_types: list[str],
    cell_height: float = 10.0e-6,
    base_cfg: SimulationConfig | None = None,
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
        var_idx = [
            v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else str(v)
            for v in np.asarray(root["var"]["_index"]).tolist()
        ]
        if cell_type_col in root["obs"]:
            ctypes = [
                v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else str(v)
                for v in np.asarray(root["obs"][cell_type_col]).tolist()
            ]
        else:
            ctypes = ["cell"] * coords.shape[0]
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
            x_node = f["X"]
            if isinstance(x_node, h5py.Dataset):
                X = np.asarray(x_node[:], dtype=np.float64)
            else:
                from scipy.sparse import csc_matrix, csr_matrix

                data = x_node["data"][:]
                indices = x_node["indices"][:]
                indptr = x_node["indptr"][:]
                shape = tuple(x_node.attrs["shape"])
                enc = str(x_node.attrs.get("encoding-type", "csr_matrix"))
                mat = csc_matrix((data, indices, indptr), shape=shape) if "csc" in enc else csr_matrix((data, indices, indptr), shape=shape)
                X = mat.toarray().astype(np.float64)

            var_grp = f["var"]
            idx_key = "_index" if "_index" in var_grp else list(var_grp.keys())[0]
            var_idx = [
                v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else str(v)
                for v in var_grp[idx_key][:]
            ]
            obs_grp = f["obs"]
            if cell_type_col in obs_grp:
                ct_node = obs_grp[cell_type_col]
                if isinstance(ct_node, h5py.Group) and "categories" in ct_node and "codes" in ct_node:
                    cats = [
                        v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else str(v)
                        for v in ct_node["categories"][:]
                    ]
                    ctypes = [cats[int(c)] for c in ct_node["codes"][:]]
                else:
                    ctypes = [
                        v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else str(v)
                        for v in ct_node[:]
                    ]
            else:
                ctypes = ["cell"] * coords.shape[0]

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
