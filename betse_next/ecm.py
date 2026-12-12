"""Sparse matrix-free Extracellular Space (ECM) Poisson & electrodiffusion solver.

Supports 2D planar tissues, 2.5D curved manifolds (closed or open), and 3D volumetric
tissues using exact Euclidean edge lengths and O(E * k) matrix-free Conjugate Gradient.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax.scipy.sparse.linalg import cg

from betse_next.config import SimulationConfig
from betse_next.physics import MeshArrays, electroflux_ghk


def solve_ecm_potential(
    I_mem_total: jnp.ndarray,
    c_env: jnp.ndarray,
    mesh_arr: MeshArrays,
    cfg: SimulationConfig,
) -> jnp.ndarray:
    """Solve div(sigma_env * grad(Phi_env)) = -I_mem_total via matrix-free CG.

    Boundary cells are grounded to Phi_env = 0. On closed 2.5D manifolds with no boundary
    cells (e.g., an intact spherical organoid), node 0 is pinned as the zero-potential
    gauge reference so the discrete Laplacian stays strictly SPD.
    """
    c = cfg.constants
    zs = jnp.asarray(cfg.ions.valences, dtype=jnp.float64)
    D_env = jnp.asarray(cfg.ecm.D_env, dtype=jnp.float64)

    sigma_cell = jnp.sum(
        ((zs[:, None] ** 2) * (c.F ** 2) * c_env * D_env[:, None]) / (c.R * c.T),
        axis=0,
    )
    sigma_cell = jnp.maximum(sigma_cell, 1.0e-4)

    src = mesh_arr.edge_src
    dst = mesh_arr.edge_dst
    sigma_edge = 0.5 * (sigma_cell[src] + sigma_cell[dst])
    w_edge = sigma_edge * mesh_arr.edge_area / jnp.maximum(mesh_arr.edge_len, 1.0e-7)

    # Ensure at least one grounded gauge node on closed manifolds
    has_bnd = jnp.any(mesh_arr.is_boundary)
    pin0 = jnp.zeros_like(mesh_arr.is_boundary).at[0].set(True)
    grounded = jnp.where(has_bnd, mesh_arr.is_boundary, pin0)

    interior = (~grounded).astype(jnp.float64)
    boundary = grounded.astype(jnp.float64)

    def matvec(phi: jnp.ndarray) -> jnp.ndarray:
        phi_int = phi * interior
        diff = w_edge * (phi_int[dst] - phi_int[src])
        out = jnp.zeros_like(phi)
        out = out.at[dst].add(diff)
        out = out.at[src].add(-diff)
        return out * interior + phi * boundary

    rhs = (-I_mem_total * mesh_arr.cell_sa) * interior
    phi_env, _ = cg(matvec, rhs, tol=1.0e-6, maxiter=80)
    return phi_env * interior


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
