"""2.5D Curved Organoid & Neural-Tube Morphogenesis (Ion-Conserving Remeshing + Wound Ablation).

Extends active vertex-model morphogenesis onto 2.5D curved manifolds (`TissueMesh3D`):
- Exact survivor ion-mole conservation across 3D curved-surface ablation & vertex motion
- Differentiable `jax.grad` 3D vertex relaxation with edge-strain homeostasis and
  Vmem-coupled radial/apical curvature folding
- Coupled Piezo1 stretch-activated Na+ feedback during curved-organoid wound healing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from betse_next.channels import ChannelState
from betse_next.config import SimulationConfig
from betse_next.mesh3d import TissueMesh3D, _cotangent_dec_surface
from betse_next.morphogenesis import piezo1_dm_modulation
from betse_next.physics import (
    ControlParams,
    SimState,
    compute_vmem,
    default_controls,
    initialize_state,
    mesh_to_jax,
    step_state,
)


@dataclass
class OrganoidMorphogenesisTrajectory:
    """Multi-epoch coupled bioelectric + 2.5D curved-surface morphogenesis trajectory."""

    config: SimulationConfig
    meshes: list[TissueMesh3D]
    vmem: list[np.ndarray]
    strains: list[np.ndarray]
    times: list[float]
    removed_ions: list[np.ndarray]
    final_state: SimState


def remap_state_3d_conserving(
    old_mesh: TissueMesh3D,
    new_mesh: TissueMesh3D,
    state: SimState,
    cfg: SimulationConfig,
    survivor_idx: np.ndarray | None = None,
) -> SimState:
    """Remap SimState across a 2.5D curved-surface remesh while strictly conserving survivor ion moles."""
    idx = np.arange(old_mesh.n_cells, dtype=np.int32) if survivor_idx is None else np.asarray(survivor_idx, dtype=np.int32)
    old_vol = jnp.asarray(old_mesh.cell_vol[idx], dtype=jnp.float64)
    new_vol = jnp.asarray(new_mesh.cell_vol, dtype=jnp.float64)
    vol_ratio = old_vol / jnp.maximum(new_vol, 1.0e-30)

    c_cells_new = state.c_cells[:, idx] * vol_ratio[None, :]
    c_env_new = state.c_env[:, idx] * vol_ratio[None, :] if cfg.ecm.enabled else state.c_env[:, idx]

    zs = jnp.asarray(cfg.ions.valences, dtype=jnp.float64)
    vm_new = compute_vmem(
        c_cells_new,
        zs,
        new_vol,
        jnp.asarray(new_mesh.cell_sa, dtype=jnp.float64),
        cfg.constants.F,
        cfg.constants.cm,
    )

    ch_new = jax.tree_util.tree_map(lambda a: a[idx], state.channels)
    gj_new = jnp.full((new_mesh.n_edges,), float(jnp.mean(state.gj_open)) if state.gj_open.size else 1.0, dtype=jnp.float64)

    return SimState(
        c_cells=c_cells_new,
        c_env=c_env_new,
        vm=vm_new,
        phi_env=state.phi_env[idx],
        gj_open=gj_new,
        channels=ch_new,
        grn=state.grn[:, idx],
        t=state.t,
    )


def ablate_cells_3d(
    mesh: TissueMesh3D,
    state: SimState,
    cfg: SimulationConfig,
    remove_mask: np.ndarray,
    shell_thickness: float = 10.0e-6,
) -> tuple[TissueMesh3D, SimState, np.ndarray]:
    """Surgically ablate cells from a 2.5D curved organoid or neural groove, conserving survivor ions.

    Returns (wounded_mesh3d, remapped_state, removed_ion_moles (n_ions,)).
    """
    rm = np.asarray(remove_mask, dtype=bool)
    if mesh.dimension != "2.5d":
        raise ValueError("ablate_cells_3d requires a 2.5D curved TissueMesh3D.")
    keep = ~rm
    survivor_idx = np.flatnonzero(keep)
    if survivor_idx.size < 4:
        raise ValueError("Ablation leaves fewer than 4 cells on the 2.5D manifold.")

    # Track removed intracellular ion inventory [mol]
    removed_ions = np.asarray(state.c_cells[:, rm], dtype=np.float64) @ np.asarray(
        mesh.cell_vol[rm], dtype=np.float64
    )

    old_to_new = np.full(mesh.n_cells, -1, dtype=np.int32)
    old_to_new[survivor_idx] = np.arange(survivor_idx.size, dtype=np.int32)

    # Keep only triangles whose 3 vertices all survived
    faces = np.asarray(mesh.simplices, dtype=np.int32)
    face_keep = keep[faces[:, 0]] & keep[faces[:, 1]] & keep[faces[:, 2]]
    new_faces = old_to_new[faces[face_keep]]
    if new_faces.shape[0] < 2:
        raise ValueError("Ablation removed too many surface triangles.")

    # Any survivor vertex adjacent to a removed cell becomes an exposed wound-margin boundary
    wound_boundary = mesh.is_boundary[survivor_idx].copy()
    for s_old, d_old in zip(mesh.edge_src, mesh.edge_dst):
        if keep[s_old] and rm[d_old]:
            wound_boundary[old_to_new[s_old]] = True
        elif keep[d_old] and rm[s_old]:
            wound_boundary[old_to_new[d_old]] = True

    new_pts = mesh.cell_xyz[survivor_idx].copy()
    wounded_mesh = _cotangent_dec_surface(new_pts, new_faces, shell_thickness, wound_boundary)
    remapped = remap_state_3d_conserving(mesh, wounded_mesh, state, cfg, survivor_idx=survivor_idx)
    return wounded_mesh, remapped, removed_ions


def relax_organoid_mechanics_3d(
    mesh: TissueMesh3D,
    vm: np.ndarray,
    cfg: SimulationConfig,
    rest_edge_len: float | None = None,
    n_steps: int = 10,
    step_size: float = 2.0e-7,
    shell_thickness: float = 10.0e-6,
) -> tuple[TissueMesh3D, np.ndarray]:
    """Relax 2.5D curved-organoid vertices in R^3 via jax.grad with Vmem-coupled curvature folding.

    Depolarized cells expand/bulge along outward surface normals while hyperpolarized cells
    constrict, driving bioelectric bending and wound-margin contraction.
    """
    pts0 = jnp.asarray(mesh.cell_xyz, dtype=jnp.float64)
    normals0 = jnp.asarray(mesh.cell_normals, dtype=jnp.float64)
    src = jnp.asarray(mesh.edge_src, dtype=jnp.int32)
    dst = jnp.asarray(mesh.edge_dst, dtype=jnp.int32)
    vm_j = jnp.asarray(vm, dtype=jnp.float64)
    l0 = float(np.median(mesh.edge_len) if rest_edge_len is None else rest_edge_len)

    # Target edge length modulated by mean Vmem (depolarization -> swelling/expansion)
    vm_mV = vm_j * 1.0e3
    v_ref_mV = -60.0
    swell_gain = float(cfg.morphogenesis.vmem_swelling_gain)
    edge_vm = 0.5 * (vm_mV[src] + vm_mV[dst])
    l_target = l0 * (1.0 + swell_gain * jnp.tanh((edge_vm - v_ref_mV) / 30.0))

    # Normal-direction bioelectric buckling drive (depolarized cells protrude slightly)
    target_disp = 0.04 * l0 * jnp.tanh((vm_mV - v_ref_mV) / 30.0)
    pts_target = pts0 + normals0 * target_disp[:, None]

    def _energy(pts: jnp.ndarray) -> jnp.ndarray:
        seg = pts[dst] - pts[src]
        elen = jnp.sqrt(jnp.sum(seg ** 2, axis=1) + 1.0e-20)
        e_edge = 0.5 * jnp.mean(((elen - l_target) / max(l0, 1e-9)) ** 2)
        e_fold = 0.25 * jnp.mean(jnp.sum(((pts - pts_target) / max(l0, 1e-9)) ** 2, axis=1))
        return e_edge + e_fold

    grad_e = jax.jit(jax.grad(_energy))
    pts = pts0
    for _ in range(n_steps):
        g = grad_e(pts)
        # Normalize gradient step safely in meters
        g_norm = jnp.maximum(jnp.max(jnp.linalg.norm(g, axis=1)), 1.0e-12)
        pts = pts - (step_size / g_norm) * g

    new_pts = np.asarray(pts, dtype=np.float64)
    new_mesh = _cotangent_dec_surface(
        new_pts, np.asarray(mesh.simplices, dtype=np.int32), shell_thickness, mesh.is_boundary.copy()
    )

    # Per-cell tensile strain from mean incident edge stretch
    edge_strain = (new_mesh.edge_len - l0) / max(l0, 1e-9)
    cell_strain = np.zeros(new_mesh.n_cells, dtype=np.float64)
    deg = np.zeros(new_mesh.n_cells, dtype=np.float64)
    np.add.at(cell_strain, new_mesh.edge_src, edge_strain)
    np.add.at(cell_strain, new_mesh.edge_dst, edge_strain)
    np.add.at(deg, new_mesh.edge_src, 1.0)
    np.add.at(deg, new_mesh.edge_dst, 1.0)
    cell_strain = cell_strain / np.maximum(deg, 1.0)
    return new_mesh, cell_strain


def run_organoid_morphogenesis(
    cfg: SimulationConfig,
    mesh: TissueMesh3D,
    n_epochs: int = 4,
    bio_steps_per_epoch: int = 30,
    ablation_schedule: dict[int, Callable[[TissueMesh3D], np.ndarray]] | None = None,
    shell_thickness: float = 10.0e-6,
    init_state: SimState | None = None,
) -> OrganoidMorphogenesisTrajectory:
    """Run coupled bioelectric + Piezo1 + 2.5D curved-organoid morphogenesis with optional ablation."""
    cur_mesh = mesh
    cur_state = initialize_state(cfg, cur_mesh) if init_state is None else init_state
    rest_len = float(np.median(cur_mesh.edge_len))

    meshes = [cur_mesh]
    vmems = [np.asarray(cur_state.vm, dtype=np.float64)]
    strains = [np.zeros(cur_mesh.n_cells, dtype=np.float64)]
    times = [float(cur_state.t)]
    removed_list: list[np.ndarray] = []

    for ep in range(1, n_epochs + 1):
        rem_ions = np.zeros(len(cfg.ions.names), dtype=np.float64)
        if ablation_schedule and ep in ablation_schedule:
            rm_mask = ablation_schedule[ep](cur_mesh)
            cur_mesh, cur_state, rem_ions = ablate_cells_3d(
                cur_mesh, cur_state, cfg, rm_mask, shell_thickness=shell_thickness
            )
        removed_list.append(rem_ions)

        # Bioelectric stepping with Piezo1 strain feedback
        mesh_arr = mesh_to_jax(cur_mesh)
        ctrl = default_controls(cfg, cur_mesh)
        if cfg.morphogenesis.piezo_enabled and len(strains[-1]) == cur_mesh.n_cells:
            na_mult = piezo1_dm_modulation(strains[-1], cfg.morphogenesis)
            ctrl = ctrl._replace(dm_scale=ctrl.dm_scale.at[0].set(ctrl.dm_scale[0] * jnp.asarray(na_mult)))

        @jax.jit
        def _advance(st, c_in):
            def _body(s, _):
                return step_state(s, mesh_arr, c_in, cfg), None
            s_out, _ = jax.lax.scan(_body, st, None, length=bio_steps_per_epoch)
            return s_out

        cur_state = _advance(cur_state, ctrl)

        # 3D curved-surface vertex relaxation + ion-conserving remap
        next_mesh, strain = relax_organoid_mechanics_3d(
            cur_mesh,
            np.asarray(cur_state.vm, dtype=np.float64),
            cfg,
            rest_edge_len=rest_len,
            n_steps=cfg.morphogenesis.mech_substeps,
            shell_thickness=shell_thickness,
        )
        cur_state = remap_state_3d_conserving(cur_mesh, next_mesh, cur_state, cfg)
        cur_mesh = next_mesh

        meshes.append(cur_mesh)
        vmems.append(np.asarray(cur_state.vm, dtype=np.float64))
        strains.append(strain)
        times.append(float(cur_state.t))

    return OrganoidMorphogenesisTrajectory(
        config=cfg,
        meshes=meshes,
        vmem=vmems,
        strains=strains,
        times=times,
        removed_ions=removed_list,
        final_state=cur_state,
    )
