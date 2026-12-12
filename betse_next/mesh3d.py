"""2.5D curved epithelial manifolds and 3D volumetric tetrahedral/Voronoi DEC meshes.

All meshes produce the same O(N + E) edge-incidence arrays consumed by betse_next's
JAX-differentiable physics, matrix-free CG ECM solver, and inverse-design optimizer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np
from scipy import sparse
from scipy.spatial import ConvexHull, Delaunay


@dataclass(frozen=True)
class TissueMesh3D:
    """2.5D curved surface manifold or 3D volumetric tissue mesh with sparse DEC operators."""

    dimension: Literal["2.5d", "3d"]
    cell_xyz: np.ndarray          # (N, 3) cell centroids in R^3 [m]
    cell_normals: np.ndarray      # (N, 3) unit outward normals (unit radial for 3D)
    cell_vol: np.ndarray          # (N,) 3D cell volume [m^3]
    cell_sa: np.ndarray           # (N,) total membrane surface area [m^2]
    is_boundary: np.ndarray       # (N,) bool mask of bath-exposed boundary cells

    # Undirected internal gap-junction / ECM edges
    edge_src: np.ndarray          # (E,) int32
    edge_dst: np.ndarray          # (E,) int32
    edge_len: np.ndarray          # (E,) 3D Euclidean distance between cell centers [m]
    dual_weight: np.ndarray       # (E,) DEC Hodge star ratio (dual_len / edge_len or dual_area / edge_len)
    edge_area: np.ndarray         # (E,) shared membrane interface area [m^2]

    # Optional triangulation (F, 3) for 2.5D surfaces or tetrahedra (T, 4) for 3D volumes
    simplices: np.ndarray

    @property
    def n_cells(self) -> int:
        return int(self.cell_xyz.shape[0])

    @property
    def n_edges(self) -> int:
        return int(self.edge_src.shape[0])

    @property
    def cell_xy(self) -> np.ndarray:
        """2D projection (N, 2) for API compatibility with 2D utilities."""
        return self.cell_xyz[:, :2]

    def coboundary_d0(self) -> sparse.csr_matrix:
        """Sparse DEC coboundary operator d0: 0-cochains (cells) -> 1-cochains (edges)."""
        n, e = self.n_cells, self.n_edges
        rows = np.concatenate([np.arange(e), np.arange(e)])
        cols = np.concatenate([self.edge_dst, self.edge_src])
        data = np.concatenate([np.ones(e), -np.ones(e)])
        return sparse.csr_matrix((data, (rows, cols)), shape=(e, n))

    def graph_laplacian(self, edge_weights: np.ndarray | None = None) -> sparse.csc_matrix:
        """Sparse DEC Hodge Laplacian L = d0^T * diag(w) * d0 (cotangent weights in 2.5D)."""
        d0 = self.coboundary_d0()
        w = self.dual_weight if edge_weights is None else np.asarray(edge_weights, dtype=np.float64)
        return (d0.T @ sparse.diags(w) @ d0).tocsc()


def _cotangent_dec_surface(
    pts: np.ndarray,
    faces: np.ndarray,
    shell_thickness: float,
    is_boundary: np.ndarray,
) -> TissueMesh3D:
    """Compute exact 2.5D cotangent DEC weights, barycentric dual areas, and normals."""
    n = pts.shape[0]
    v0 = pts[faces[:, 0]]
    v1 = pts[faces[:, 1]]
    v2 = pts[faces[:, 2]]

    e01 = v1 - v0
    e02 = v2 - v0
    cross = np.cross(e01, e02)
    tri_area = 0.5 * np.linalg.norm(cross, axis=1)

    # Accumulate vertex normals and barycentric dual Voronoi areas (1/3 of each incident triangle)
    normals = np.zeros_like(pts)
    dual_area = np.zeros(n, dtype=np.float64)
    for k in range(3):
        np.add.at(normals, faces[:, k], cross)
        np.add.at(dual_area, faces[:, k], tri_area / 3.0)

    n_norm = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(n_norm, 1.0e-15)

    # Accumulate cotangent weights for each undirected edge (i < j):
    # w_ij = 0.5 * (cot(alpha_ij) + cot(beta_ij)) = dual_voronoi_len / primal_edge_len
    cot_map: dict[tuple[int, int], float] = {}
    for tri in faces:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        p0, p1, p2 = pts[i0], pts[i1], pts[i2]
        # Opposite angles at each vertex
        for (a, b, opp) in ((i1, i2, p0), (i2, i0, p1), (i0, i1, p2)):
            u = pts[a] - opp
            v = pts[b] - opp
            cos_ang = float(np.dot(u, v))
            sin_ang = float(np.linalg.norm(np.cross(u, v)))
            cot = cos_ang / max(sin_ang, 1.0e-15)
            key = (a, b) if a < b else (b, a)
            cot_map[key] = cot_map.get(key, 0.0) + 0.5 * max(cot, 0.05)

    edges = sorted(cot_map.keys())
    edge_src = np.array([e[0] for e in edges], dtype=np.int32)
    edge_dst = np.array([e[1] for e in edges], dtype=np.int32)
    edge_len = np.linalg.norm(pts[edge_dst] - pts[edge_src], axis=1)
    dual_weight = np.array([cot_map[e] for e in edges], dtype=np.float64)
    dual_len = dual_weight * edge_len
    edge_area = dual_len * shell_thickness

    # Cell volume = dual surface area * epithelial thickness
    # Cell total membrane SA = apical + basal faces (2 * dual_area) + lateral perimeter * thickness
    lat_sa = np.zeros(n, dtype=np.float64)
    np.add.at(lat_sa, edge_src, edge_area)
    np.add.at(lat_sa, edge_dst, edge_area)
    cell_vol = np.maximum(dual_area * shell_thickness, 1.0e-18)
    cell_sa = np.maximum(2.0 * dual_area + lat_sa, 1.0e-14)

    return TissueMesh3D(
        dimension="2.5d",
        cell_xyz=pts,
        cell_normals=normals,
        cell_vol=cell_vol,
        cell_sa=cell_sa,
        is_boundary=is_boundary,
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_len=edge_len,
        dual_weight=dual_weight,
        edge_area=edge_area,
        simplices=faces.astype(np.int32),
    )


def build_organoid_sphere(
    n_cells: int = 162,
    organoid_radius: float = 45.0e-6,
    shell_thickness: float = 10.0e-6,
    open_pole_angle_deg: float = 0.0,
) -> TissueMesh3D:
    """Build a 2.5D curved spherical blastula / organoid monolayer via Fibonacci sphere + ConvexHull.

    If `open_pole_angle_deg > 0`, removes a polar cap (blastopore / cut opening) and marks
    rim cells as bath-exposed boundaries.
    """
    idx = np.arange(n_cells, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_cells)
    theta = np.pi * (1.0 + np.sqrt(5.0)) * idx

    unit_pts = np.column_stack([
        np.sin(phi) * np.cos(theta),
        np.sin(phi) * np.sin(theta),
        np.cos(phi),
    ])
    pts = unit_pts * organoid_radius

    hull = ConvexHull(unit_pts)
    faces = hull.simplices.copy()

    # Orient all triangle normals strictly outward
    centroids = pts[faces].mean(axis=1)
    nrm = np.cross(pts[faces[:, 1]] - pts[faces[:, 0]], pts[faces[:, 2]] - pts[faces[:, 0]])
    flip = np.sum(nrm * centroids, axis=1) < 0.0
    faces[flip] = faces[flip][:, [0, 2, 1]]

    if open_pole_angle_deg > 0.0:
        z_cut = np.cos(np.deg2rad(open_pole_angle_deg)) * organoid_radius
        keep_vert = pts[:, 2] <= z_cut
        old_to_new = np.full(n_cells, -1, dtype=np.int32)
        old_to_new[keep_vert] = np.arange(int(keep_vert.sum()), dtype=np.int32)
        valid_f = np.all(keep_vert[faces], axis=1)
        faces = old_to_new[faces[valid_f]]
        pts = pts[keep_vert]

        # Boundary vertices lie on edges belonging to only 1 triangle
        edge_counts: dict[tuple[int, int], int] = {}
        for tri in faces:
            for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                k = (int(a), int(b)) if a < b else (int(b), int(a))
                edge_counts[k] = edge_counts.get(k, 0) + 1
        is_boundary = np.zeros(pts.shape[0], dtype=bool)
        for (a, b), cnt in edge_counts.items():
            if cnt == 1:
                is_boundary[a] = True
                is_boundary[b] = True
    else:
        is_boundary = np.zeros(pts.shape[0], dtype=bool)

    return _cotangent_dec_surface(pts, faces, shell_thickness, is_boundary)


def build_curved_sheet(
    nx: int = 12,
    ny: int = 12,
    cell_radius: float = 5.0e-6,
    shell_thickness: float = 10.0e-6,
    fold_amplitude: float = 18.0e-6,
) -> TissueMesh3D:
    """Build a 2.5D curved epithelial sheet (e.g., neural-plate groove fold) in R^3."""
    spacing = 2.0 * cell_radius
    xs, ys = [], []
    for row in range(ny):
        for col in range(nx):
            x = col * spacing + (0.5 * spacing if row % 2 == 1 else 0.0)
            y = row * spacing * (np.sqrt(3.0) / 2.0)
            xs.append(x)
            ys.append(y)

    xy = np.column_stack([xs, ys])
    xy -= xy.mean(axis=0, keepdims=True)
    span = max(float(np.max(np.abs(xy[:, 0]))), 1.0e-6)
    # Smooth Gaussian neural groove + gentle longitudinal arch
    z = -fold_amplitude * np.exp(-((xy[:, 0] / (0.35 * span)) ** 2))
    pts = np.column_stack([xy, z])

    tri = Delaunay(xy)
    faces = tri.simplices.copy()

    # Identify boundary edges (incident to 1 triangle)
    edge_counts: dict[tuple[int, int], int] = {}
    for t in faces:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            k = (int(a), int(b)) if a < b else (int(b), int(a))
            edge_counts[k] = edge_counts.get(k, 0) + 1
    is_boundary = np.zeros(pts.shape[0], dtype=bool)
    for (a, b), cnt in edge_counts.items():
        if cnt == 1:
            is_boundary[a] = True
            is_boundary[b] = True

    return _cotangent_dec_surface(pts, faces, shell_thickness, is_boundary)


def build_3d_tissue(
    nx: int = 5,
    ny: int = 5,
    nz: int = 5,
    cell_radius: float = 5.0e-6,
    jitter: float = 0.12,
    spherical_clip: bool = True,
    seed: int = 42,
) -> TissueMesh3D:
    """Build a 3D volumetric cellular spheroid / tumor tissue using 3D Delaunay tetrahedralization."""
    rng = np.random.default_rng(seed)
    r = cell_radius
    spacing = 2.0 * r

    pts_list = []
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                # Hexagonal close-packed offset per layer for realistic 3D cell packing
                x = ix * spacing + (0.5 * spacing if (iy + iz) % 2 == 1 else 0.0)
                y = iy * spacing * (np.sqrt(3.0) / 2.0) + (0.33 * spacing if iz % 2 == 1 else 0.0)
                z = iz * spacing * np.sqrt(2.0 / 3.0)
                pts_list.append([x, y, z])

    pts = np.asarray(pts_list, dtype=np.float64)
    pts -= pts.mean(axis=0, keepdims=True)
    if jitter > 0.0:
        pts += rng.uniform(-jitter * r, jitter * r, size=pts.shape)

    if spherical_clip:
        max_rad = 0.50 * min(nx, ny, nz) * spacing
        keep = np.linalg.norm(pts, axis=1) <= max_rad
        if keep.sum() >= 10:
            pts = pts[keep]

    n = pts.shape[0]
    tet = Delaunay(pts)
    tets = tet.simplices.astype(np.int32)

    # Extract unique 3D neighbor edges within physical cell-contact cutoff
    edge_set: set[tuple[int, int]] = set()
    max_contact = 2.9 * r
    for s in tets:
        for a_i in range(4):
            for b_i in range(a_i + 1, 4):
                a, b = int(s[a_i]), int(s[b_i])
                i, j = (a, b) if a < b else (b, a)
                if np.linalg.norm(pts[j] - pts[i]) <= max_contact:
                    edge_set.add((i, j))

    edges = sorted(edge_set)
    edge_src = np.array([e[0] for e in edges], dtype=np.int32)
    edge_dst = np.array([e[1] for e in edges], dtype=np.int32)
    edge_len = np.linalg.norm(pts[edge_dst] - pts[edge_src], axis=1)

    # Estimate 3D cell volumes from incident tetrahedra (1/4 of each tet volume)
    v0 = pts[tets[:, 0]]
    v1 = pts[tets[:, 1]] - v0
    v2 = pts[tets[:, 2]] - v0
    v3 = pts[tets[:, 3]] - v0
    tet_vol = np.abs(np.einsum("ij,ij->i", v1, np.cross(v2, v3))) / 6.0

    cell_vol = np.zeros(n, dtype=np.float64)
    for k in range(4):
        np.add.at(cell_vol, tets[:, k], 0.25 * tet_vol)
    # Clamp boundary cells that have fewer incident tets to physical sphere volume floor
    sphere_vol = (4.0 / 3.0) * np.pi * (r ** 3)
    cell_vol = np.clip(cell_vol, 0.5 * sphere_vol, 2.5 * sphere_vol)

    # Equivalent spherical membrane surface area SA = (36 * pi * V^2)^(1/3)
    cell_sa = (36.0 * np.pi * (cell_vol ** 2)) ** (1.0 / 3.0)

    # Shared Voronoi contact facet area per neighbor (cell_sa / degree)
    deg = np.zeros(n, dtype=np.float64)
    np.add.at(deg, edge_src, 1.0)
    np.add.at(deg, edge_dst, 1.0)
    avg_facet = 0.5 * (cell_sa[edge_src] / np.maximum(deg[edge_src], 1.0) + cell_sa[edge_dst] / np.maximum(deg[edge_dst], 1.0))
    edge_area = avg_facet
    dual_weight = edge_area / np.maximum(edge_len, 1.0e-12)

    # Outer shell boundary cells = vertices on the 3D ConvexHull
    hull = ConvexHull(pts)
    is_boundary = np.zeros(n, dtype=bool)
    is_boundary[hull.vertices] = True

    rad = np.linalg.norm(pts, axis=1, keepdims=True)
    normals = pts / np.maximum(rad, 1.0e-15)

    return TissueMesh3D(
        dimension="3d",
        cell_xyz=pts,
        cell_normals=normals,
        cell_vol=cell_vol,
        cell_sa=cell_sa,
        is_boundary=is_boundary,
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_len=edge_len,
        dual_weight=dual_weight,
        edge_area=edge_area,
        simplices=tets,
    )
