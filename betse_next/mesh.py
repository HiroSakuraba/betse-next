"""Sparse Discrete Exterior Calculus (DEC) 2D Voronoi/Delaunay tissue mesh.

Replaces BETSE's dense O(N^2) matrices and O(N^3) np.linalg.pinv inversions with
O(N + E) edge-incidence arrays and scipy.sparse CSR/CSC operators.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.spatial import Delaunay, Voronoi, cKDTree
from scipy import sparse

from betse_next.config import TissueConfig


@dataclass(frozen=True)
class TissueMesh:
    """Immutable 2D Voronoi/Delaunay tissue mesh with sparse DEC operators.

    All arrays are NumPy float64/int32 and are directly convertible to JAX arrays.
    """

    cell_xy: np.ndarray          # (N, 2) cell centroids [m]
    cell_area: np.ndarray        # (N,) 2D Voronoi cell area [m^2]
    cell_vol: np.ndarray         # (N,) 3D cell volume = area * height [m^3]
    cell_sa: np.ndarray          # (N,) total cell membrane surface area [m^2]
    is_boundary: np.ndarray      # (N,) bool mask of tissue boundary cells

    # Undirected internal gap-junction edges (E = number of cell-cell interfaces)
    edge_src: np.ndarray         # (E,) int32 cell index i
    edge_dst: np.ndarray         # (E,) int32 cell index j (i < j)
    edge_len: np.ndarray         # (E,) distance between cell centers i and j [m]
    dual_len: np.ndarray         # (E,) shared Voronoi membrane interface length [m]
    edge_area: np.ndarray        # (E,) shared membrane interface area = dual_len * height [m^2]

    # Precomputed Voronoi polygons for visualization (list of (K_i, 2) float64 arrays)
    polygons: tuple[np.ndarray, ...]
    wound_sites: np.ndarray | None = None  # centers of excised cells [m]
    junction_contact: np.ndarray | None = None  # (E,) living membrane contact

    @property
    def n_cells(self) -> int:
        return int(self.cell_xy.shape[0])

    @property
    def n_edges(self) -> int:
        return int(self.edge_src.shape[0])

    @property
    def contact_mask(self) -> np.ndarray:
        if self.junction_contact is None:
            return np.ones(self.n_edges, dtype=bool)
        return self.junction_contact

    def coboundary_d0(self) -> sparse.csr_matrix:
        """Sparse DEC coboundary operator d0: 0-cochains (cells) -> 1-cochains (edges).

        (d0 @ f)[e] = f[dst[e]] - f[src[e]].
        Memory: O(E) instead of BETSE's dense O(N * E).
        """
        n, e = self.n_cells, self.n_edges
        rows = np.concatenate([np.arange(e), np.arange(e)])
        cols = np.concatenate([self.edge_dst, self.edge_src])
        data = np.concatenate([np.ones(e), -np.ones(e)])
        return sparse.csr_matrix((data, (rows, cols)), shape=(e, n))

    def graph_laplacian(self, edge_weights: np.ndarray | None = None) -> sparse.csc_matrix:
        """Sparse DEC weighted Hodge Laplacian L = d0^T * diag(w) * d0.

        Positive semi-definite, O(N + E) storage; solves in O(N log N) via splu/CG
        instead of BETSE's O(N^3) np.linalg.pinv(lapGJ).
        """
        d0 = self.coboundary_d0()
        if edge_weights is None:
            w = self.dual_len / np.maximum(self.edge_len, 1e-12)
        else:
            w = np.asarray(edge_weights, dtype=np.float64)
        return (d0.T @ sparse.diags(w) @ d0).tocsc()


def _clip_polygon_to_radius(verts: np.ndarray, center: np.ndarray, max_r: float) -> np.ndarray:
    """Clip unbounded/far Voronoi vertices radially around the cell center."""
    rel = verts - center
    dist = np.linalg.norm(rel, axis=1, keepdims=True)
    scale = np.minimum(1.0, max_r / np.maximum(dist, 1e-15))
    return center + rel * scale


def build_voronoi_from_points(
    pts: np.ndarray,
    cell_radius: float = 5.0e-6,
    cell_height: float = 10.0e-6,
    max_edge_factor: float = 3.2,
    *,
    wound_sites: np.ndarray | None = None,
) -> TissueMesh:
    """Build a 2D Voronoi/Delaunay DEC mesh from arbitrary (N, 2) cell centers.

    Used both for initial tissue construction and for dynamic remeshing after
    active vertex-model deformation, T1 neighbor exchanges, mitosis, or ablation.
    """
    pts = np.asarray(pts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 3:
        raise ValueError("pts must have shape (N, 2) with N >= 3")

    r = float(cell_radius)
    n_cells = pts.shape[0]
    tri = Delaunay(pts)

    # Extract unique Delaunay edges filtered by max physical neighbor distance
    edge_set: set[tuple[int, int]] = set()
    max_edge_len = max_edge_factor * r
    for simplex in tri.simplices:
        for a, b in ((simplex[0], simplex[1]), (simplex[1], simplex[2]), (simplex[2], simplex[0])):
            i, j = (int(a), int(b)) if a < b else (int(b), int(a))
            if np.linalg.norm(pts[j] - pts[i]) <= max_edge_len:
                edge_set.add((i, j))

    edges = sorted(edge_set)
    edge_src = np.array([e[0] for e in edges], dtype=np.int32)
    edge_dst = np.array([e[1] for e in edges], dtype=np.int32)
    edge_len = (
        np.linalg.norm(pts[edge_dst] - pts[edge_src], axis=1)
        if len(edges) > 0
        else np.zeros((0,), dtype=np.float64)
    )

    # Build Voronoi with mirror ghost ring centered at tissue centroid
    centroid = pts.mean(axis=0, keepdims=True)
    radius_bound = float(np.max(np.linalg.norm(pts - centroid, axis=1))) + 3.0 * r
    n_ghost = max(24, int(np.sqrt(n_cells) * 4))
    theta = np.linspace(0.0, 2.0 * np.pi, n_ghost, endpoint=False)
    ghosts = centroid + np.column_stack([radius_bound * np.cos(theta), radius_bound * np.sin(theta)])
    vor = Voronoi(np.vstack([pts, ghosts]))

    # Map ridge (i, j) -> shared Voronoi edge length
    ridge_len_map: dict[tuple[int, int], float] = {}
    for (p1, p2), (v1, v2) in zip(vor.ridge_points, vor.ridge_vertices):
        if p1 < n_cells and p2 < n_cells and v1 >= 0 and v2 >= 0:
            key = (int(p1), int(p2)) if p1 < p2 else (int(p2), int(p1))
            d_len = float(np.linalg.norm(vor.vertices[v2] - vor.vertices[v1]))
            ridge_len_map[key] = min(d_len, 2.5 * r)

    dual_len = np.array(
        [ridge_len_map.get((int(i), int(j)), 1.15 * r) for i, j in zip(edge_src, edge_dst)],
        dtype=np.float64,
    )
    edge_area = dual_len * float(cell_height)

    # Neighbor degree for wound/internal-cavity boundary detection
    degree = np.zeros(n_cells, dtype=np.int32)
    if len(edges) > 0:
        np.add.at(degree, edge_src, 1)
        np.add.at(degree, edge_dst, 1)

    # Compute Voronoi polygons, areas, perimeters, and boundary flags
    polygons: list[np.ndarray] = []
    cell_area = np.zeros(n_cells, dtype=np.float64)
    cell_perim = np.zeros(n_cells, dtype=np.float64)
    is_boundary = np.zeros(n_cells, dtype=bool)

    for idx in range(n_cells):
        region = vor.regions[vor.point_region[idx]]
        if not region or -1 in region:
            ang = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
            poly = pts[idx] + r * np.column_stack([np.cos(ang), np.sin(ang)])
            is_boundary[idx] = True
        else:
            raw_poly = vor.vertices[region]
            dists = np.linalg.norm(raw_poly - pts[idx], axis=1)
            if np.any(dists > 1.8 * r) or degree[idx] <= 4:
                is_boundary[idx] = True
            poly = _clip_polygon_to_radius(raw_poly, pts[idx], 1.35 * r)
            angles = np.arctan2(poly[:, 1] - pts[idx, 1], poly[:, 0] - pts[idx, 0])
            poly = poly[np.argsort(angles)]

        x, y = poly[:, 0], poly[:, 1]
        area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
        perim = float(np.sum(np.linalg.norm(np.roll(poly, -1, axis=0) - poly, axis=1)))
        cell_area[idx] = max(area, 0.25 * np.pi * r * r)
        cell_perim[idx] = max(perim, 2.0 * np.pi * 0.5 * r)
        polygons.append(poly)

    cell_vol = cell_area * float(cell_height)
    cell_sa = cell_perim * float(cell_height)

    junction_contact = None
    if wound_sites is not None and len(wound_sites):
        wound_sites = np.asarray(wound_sites, dtype=np.float64)
        wound_tree = cKDTree(wound_sites)
        is_boundary |= wound_tree.query(pts)[0] <= 2.5 * r
        junction_contact = np.ones(len(edge_src), dtype=bool)
        # Long edges can carry interstitial flow across the wound. Living membranes
        # can couple again when cells approach within one nominal cell diameter.
        for edge in np.flatnonzero(edge_len > 2.0 * r):
            start, end = pts[edge_src[edge]], pts[edge_dst[edge]]
            segment = end - start
            nearby = wound_tree.query_ball_point((start + end) / 2, edge_len[edge] / 2 + r)
            if nearby:
                offset = wound_sites[nearby] - start
                fraction = np.clip(offset @ segment / (edge_len[edge] ** 2), 0.0, 1.0)
                separation = np.linalg.norm(offset - fraction[:, None] * segment, axis=1)
                junction_contact[edge] = np.all(separation >= r)

    return TissueMesh(
        cell_xy=pts,
        cell_area=cell_area,
        cell_vol=cell_vol,
        cell_sa=cell_sa,
        is_boundary=is_boundary,
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_len=edge_len,
        dual_len=dual_len,
        edge_area=edge_area,
        polygons=tuple(polygons),
        wound_sites=wound_sites,
        junction_contact=junction_contact,
    )


def build_voronoi_tissue(cfg: TissueConfig) -> TissueMesh:
    """Construct a clean 2D Voronoi/Delaunay cellular tissue mesh."""
    rng = np.random.default_rng(cfg.seed)
    r = cfg.cell_radius
    spacing = 2.0 * r

    xs, ys = [], []
    for row in range(cfg.ny):
        for col in range(cfg.nx):
            x = col * spacing
            y = row * spacing * (np.sqrt(3.0) / 2.0 if cfg.lattice == "hex" else 1.0)
            if cfg.lattice == "hex" and (row % 2 == 1):
                x += 0.5 * spacing
            xs.append(x)
            ys.append(y)

    pts = np.column_stack([xs, ys])
    pts -= pts.mean(axis=0, keepdims=True)

    if cfg.jitter > 0.0:
        pts += rng.uniform(-cfg.jitter * r, cfg.jitter * r, size=pts.shape)

    if cfg.circular_clip:
        max_rad = 0.48 * min(cfg.nx, cfg.ny) * spacing
        keep = np.linalg.norm(pts, axis=1) <= max_rad
        if keep.sum() >= 7:
            pts = pts[keep]

    return build_voronoi_from_points(
        pts, cell_radius=cfg.cell_radius, cell_height=cfg.cell_height
    )
