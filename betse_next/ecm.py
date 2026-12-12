"""Sparse matrix-free Extracellular Space (ECM) Poisson & electrodiffusion solver.

Supports 2D planar tissues, 2.5D curved manifolds (closed or open), and 3D volumetric
tissues using exact Euclidean edge lengths and O(E * k) preconditioned Conjugate Gradient
(Jacobi diagonal or SPD two-level graph-Voronoi V-cycle preconditioner) with optional
mixed-precision FP32 solves.
"""

from __future__ import annotations

from typing import Literal
import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import cg

from betse_next.config import SimulationConfig
from betse_next.physics import MeshArrays, electroflux_ghk


def _build_ecm_operator(
    I_mem_total: jnp.ndarray,
    c_env: jnp.ndarray,
    mesh_arr: MeshArrays,
    cfg: SimulationConfig,
):
    c = cfg.constants
    dtype = jnp.float32 if cfg.ecm.poisson_precision == "float32" else jnp.float64
    zs = jnp.asarray(cfg.ions.valences, dtype=dtype)
    D_env = jnp.asarray(cfg.ecm.D_env, dtype=dtype)

    sigma_cell = jnp.sum(
        ((zs[:, None] ** 2) * (c.F ** 2) * c_env.astype(dtype) * D_env[:, None]) / (c.R * c.T),
        axis=0,
    )
    sigma_cell = jnp.maximum(sigma_cell, 1.0e-4)

    src = mesh_arr.edge_src
    dst = mesh_arr.edge_dst
    sigma_edge = 0.5 * (sigma_cell[src] + sigma_cell[dst])
    w_edge = sigma_edge * mesh_arr.edge_area.astype(dtype) / jnp.maximum(mesh_arr.edge_len.astype(dtype), 1.0e-7)

    # Ensure at least one grounded gauge node on closed manifolds
    has_bnd = jnp.any(mesh_arr.is_boundary)
    pin0 = jnp.zeros_like(mesh_arr.is_boundary).at[0].set(True)
    grounded = jnp.where(has_bnd, mesh_arr.is_boundary, pin0)

    interior = (~grounded).astype(dtype)
    boundary = grounded.astype(dtype)

    # Exact diagonal of the SPD discrete Laplacian for O(E) Jacobi preconditioning
    diag = jnp.zeros_like(I_mem_total, dtype=dtype)
    diag = diag.at[src].add(w_edge)
    diag = diag.at[dst].add(w_edge)
    diag_eff = jnp.maximum(diag * interior + boundary, 1.0e-18)
    inv_diag = 1.0 / diag_eff

    def matvec(phi: jnp.ndarray) -> jnp.ndarray:
        phi_int = phi * interior
        diff = w_edge * (phi_int[dst] - phi_int[src])
        out = jnp.zeros_like(phi)
        out = out.at[dst].add(diff)
        out = out.at[src].add(-diff)
        return out * interior + phi * boundary

    rhs = (-I_mem_total * mesh_arr.cell_sa).astype(dtype) * interior
    return matvec, rhs, interior, boundary, inv_diag, w_edge, src, dst


def _build_two_level_preconditioner(
    matvec,
    w_edge: jnp.ndarray,
    src: jnp.ndarray,
    dst: jnp.ndarray,
    interior: jnp.ndarray,
    inv_diag: jnp.ndarray,
    coarse_blocks: int = 16,
):
    """Build an SPD symmetric two-level V-cycle preconditioner with graph-Voronoi aggregates.

    1. Partitions the tissue graph into M spatially compact Voronoi aggregates via O(E)
       multi-source bit-packed BFS flooding (works identically on 2D, 2.5D, and 3D meshes).
    2. Assembles the exact M x M Galerkin coarse operator A_c = P^T A P.
    3. Applies a symmetric V-cycle (damped-Jacobi pre-smooth -> exact coarse solve ->
       damped-Jacobi post-smooth), which is provably SPD for PCG.
    """
    n = int(interior.shape[0])
    dtype = interior.dtype
    m = max(2, min(int(coarse_blocks), n // 4))

    # Multi-source graph BFS via bit-packed (hop_distance << 16) | aggregate_id
    seeds = ((jnp.arange(m, dtype=jnp.int32) * n) + (n // (2 * m))) // m
    shift = 16
    inf_key = jnp.int32((1 << 14) << shift)
    keys = jnp.full((n,), inf_key, dtype=jnp.int32)
    keys = keys.at[seeds].set(jnp.arange(m, dtype=jnp.int32))
    step_inc = jnp.int32(1 << shift)

    n_hops = max(6, min(24, int(2.5 * (n / max(m, 1)) ** 0.5) + 3))

    def _flood(_, cur):
        cand_dst = cur[src] + step_inc
        cand_src = cur[dst] + step_inc
        nxt = cur.at[dst].min(cand_dst)
        nxt = nxt.at[src].min(cand_src)
        return nxt

    keys = jax.lax.fori_loop(0, n_hops, _flood, keys)
    agg = jnp.bitwise_and(keys, jnp.int32((1 << shift) - 1))

    # Assemble exact Galerkin coarse matrix A_c = P^T A P (M x M)
    int_src = interior[src]
    int_dst = interior[dst]
    w_ii = w_edge * int_src * int_dst
    w_ib_src = w_edge * int_src * (1.0 - int_dst)
    w_ib_dst = w_edge * int_dst * (1.0 - int_src)

    a_src = agg[src]
    a_dst = agg[dst]

    Ac = jnp.zeros((m, m), dtype=dtype)
    Ac = Ac.at[a_src, a_src].add(w_ii + w_ib_src)
    Ac = Ac.at[a_dst, a_dst].add(w_ii + w_ib_dst)
    Ac = Ac.at[a_src, a_dst].add(-w_ii)
    Ac = Ac.at[a_dst, a_src].add(-w_ii)

    # Tiny SPD stabilization ridge for isolated or fully-boundary coarse blocks
    ridge = jnp.maximum(jnp.mean(jnp.diag(Ac)) * 1.0e-8, jnp.asarray(1.0e-18, dtype=dtype))
    Ac = Ac + ridge * jnp.eye(m, dtype=dtype)
    Ac_inv = jnp.linalg.inv(Ac)

    omega = jnp.asarray(2.0 / 3.0, dtype=dtype)

    def apply_two_level(r: jnp.ndarray) -> jnp.ndarray:
        # Pre-smooth (damped Jacobi)
        x = omega * inv_diag * r
        # Coarse-grid correction
        res1 = (r - matvec(x)) * interior
        rc = jnp.zeros((m,), dtype=dtype).at[agg].add(res1)
        ec = Ac_inv @ rc
        x = x + ec[agg] * interior
        # Post-smooth (damped Jacobi) — keeps operator strictly symmetric positive definite
        res2 = r - matvec(x)
        x = x + omega * inv_diag * res2
        return x

    return apply_two_level


def solve_ecm_potential(
    I_mem_total: jnp.ndarray,
    c_env: jnp.ndarray,
    mesh_arr: MeshArrays,
    cfg: SimulationConfig,
    preconditioner: Literal["jacobi", "two_level", "none"] = "jacobi",
    tol: float = 1.0e-6,
    maxiter: int = 80,
    coarse_blocks: int = 16,
) -> jnp.ndarray:
    """Solve div(sigma_env * grad(Phi_env)) = -I_mem_total via matrix-free PCG.

    Supports Jacobi diagonal preconditioning (`"jacobi"`), SPD two-level graph-Voronoi
    V-cycle preconditioning (`"two_level"`), or unpreconditioned CG (`"none"`).
    """
    matvec, rhs, interior, _, inv_diag, w_edge, src, dst = _build_ecm_operator(
        I_mem_total, c_env, mesh_arr, cfg
    )
    if preconditioner == "two_level" and int(interior.shape[0]) >= 16:
        M = _build_two_level_preconditioner(matvec, w_edge, src, dst, interior, inv_diag, coarse_blocks)
    elif preconditioner == "jacobi":
        M = lambda r: inv_diag * r
    else:
        M = None

    if cfg.ecm.poisson_precision == "float32":
        # Physical currents can be tiny in SI units. Rescale the linear system's
        # right-hand side to protect FP32 residual norms, then restore volts in FP64.
        scale = jnp.maximum(jnp.max(jnp.abs(rhs)), jnp.finfo(rhs.dtype).tiny)
        phi_env, _ = cg(matvec, rhs / scale, tol=tol, maxiter=maxiter, M=M)
        return (phi_env * interior).astype(jnp.float64) * scale
    phi_env, _ = cg(matvec, rhs, tol=tol, maxiter=maxiter, M=M)
    return phi_env * interior


def solve_ecm_potential_with_stats(
    I_mem_total: jnp.ndarray,
    c_env: jnp.ndarray,
    mesh_arr: MeshArrays,
    cfg: SimulationConfig,
    preconditioner: Literal["jacobi", "two_level", "none"] = "jacobi",
    tol: float = 1.0e-6,
    maxiter: int = 200,
    coarse_blocks: int = 16,
) -> tuple[jnp.ndarray, int, float]:
    """Run matrix-free PCG and return (phi_env, n_iters, rel_residual) for solver benchmarking."""
    matvec, rhs, interior, _, inv_diag, w_edge, src, dst = _build_ecm_operator(
        I_mem_total, c_env, mesh_arr, cfg
    )
    if preconditioner == "two_level" and int(interior.shape[0]) >= 16:
        apply_M = _build_two_level_preconditioner(matvec, w_edge, src, dst, interior, inv_diag, coarse_blocks)
    elif preconditioner == "jacobi":
        apply_M = lambda r: inv_diag * r
    else:
        apply_M = lambda r: r

    scale = 1.0
    if cfg.ecm.poisson_precision == "float32":
        scale = jnp.maximum(jnp.max(jnp.abs(rhs)), jnp.finfo(rhs.dtype).tiny)
        rhs = rhs / scale

    rhs_norm = jnp.maximum(jnp.linalg.norm(rhs), 1.0e-30)
    x0 = jnp.zeros_like(rhs)
    r0 = rhs - matvec(x0)
    z0 = apply_M(r0)
    p0 = z0
    rz0 = jnp.dot(r0, z0)

    def _cond(carry):
        _, r, _, _, _, k = carry
        return (k < maxiter) & (jnp.linalg.norm(r) > tol * rhs_norm)

    def _body(carry):
        x, r, z, p, rz, k = carry
        Ap = matvec(p)
        alpha = rz / jnp.maximum(jnp.dot(p, Ap), 1.0e-30)
        x_n = x + alpha * p
        r_n = r - alpha * Ap
        z_n = apply_M(r_n)
        rz_n = jnp.dot(r_n, z_n)
        beta = rz_n / jnp.maximum(rz, 1.0e-30)
        p_n = z_n + beta * p
        return (x_n, r_n, z_n, p_n, rz_n, k + 1)

    x_end, _, _, _, _, k_end = jax.lax.while_loop(
        _cond, _body, (x0, r0, z0, p0, rz0, jnp.array(0, dtype=jnp.int32))
    )
    rel_res = float(jnp.linalg.norm(rhs - matvec(x_end)) / rhs_norm)
    return (x_end * interior).astype(jnp.float64) * scale, int(k_end), rel_res


def step_ecm_concentrations(
    c_env: jnp.ndarray,
    phi_env: jnp.ndarray,
    flux_mem: jnp.ndarray,
    mesh_arr: MeshArrays,
    cfg: SimulationConfig,
    dt: float,
) -> jnp.ndarray:
    """Update extracellular ion concentrations via membrane exchange + sparse ECM electrodiffusion."""
    c = cfg.constants
    zs = jnp.asarray(cfg.ions.valences, dtype=jnp.float64)
    D_env = jnp.asarray(cfg.ecm.D_env, dtype=jnp.float64)[:, None]
    mobile = jnp.asarray(cfg.ions.mobile_mask, dtype=jnp.float64)[:, None]
    c_bath = jnp.asarray(cfg.ions.c_env_init, dtype=jnp.float64)[:, None]

    vol_env = mesh_arr.cell_vol * cfg.ecm.vol_ratio
    dc_mem_env = (-flux_mem * mesh_arr.cell_sa[None, :]) / vol_env[None, :]

    src = mesh_arr.edge_src
    dst = mesh_arr.edge_dst
    d_phi = phi_env[dst] - phi_env[src]
    f_env = electroflux_ghk(
        cA=c_env[:, src],
        cB=c_env[:, dst],
        Dc=D_env * cfg.ecm.tortuosity,
        d=jnp.maximum(mesh_arr.edge_len, 1.0e-7)[None, :],
        zc=zs[:, None],
        vBA=d_phi[None, :],
        T=c.T,
        F=c.F,
        R=c.R,
    ) * mobile

    mol_rate = f_env * (mesh_arr.edge_area * cfg.ecm.porosity)[None, :]
    dc_diff = jnp.zeros_like(c_env)
    dc_diff = dc_diff.at[:, dst].add(mol_rate)
    dc_diff = dc_diff.at[:, src].add(-mol_rate)
    dc_diff = dc_diff / vol_env[None, :]

    # Bath relaxation on exposed boundary cells (or weak uniform bath exchange on closed shells)
    has_bnd = jnp.any(mesh_arr.is_boundary)
    bath_mask = jnp.where(has_bnd, mesh_arr.is_boundary.astype(jnp.float64), 0.25)
    dc_bath = cfg.ecm.bath_relax_rate * (c_bath - c_env) * bath_mask[None, :]

    c_env_next = c_env + dt * (dc_mem_env + dc_diff + dc_bath)
    return jnp.maximum(c_env_next, cfg.solver.clamp_c_min)
