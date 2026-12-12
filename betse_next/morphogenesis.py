"""Milestone 4: Active Vertex-Model Morphogenesis, Piezo1 Mechanosensing & Dynamic Remeshing.

Implements bi-directional mechano-bioelectric coupling:
- Bioelectric -> Mechanical: Vmem-modulated active cell swelling/tension + galvanotaxis
- Mechanical -> Bioelectric: Piezo1 stretch-activated non-selective cation conductance
- Dynamic Topology: JAX-grad overdamped vertex/center relaxation, automatic Delaunay/Voronoi
  T1 neighbor-exchange remeshing, depolarization-gated cell division (mitosis), and surgical
  wound ablation with exact state & gap-junction remapping.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from betse_next.config import MorphogenesisConfig, SimulationConfig
from betse_next.mesh import TissueMesh, build_voronoi_from_points
from betse_next.physics import (
    ControlParams,
    SimState,
    default_controls,
    initialize_state,
    mesh_to_jax,
    step_state,
)


@dataclass
class MorphogenesisTrajectory:
    """Multi-epoch trajectory with evolving meshes, T1 transitions, and cell counts."""

    config: SimulationConfig
    times: list[float]
    meshes: list[TissueMesh]
    vmem: list[np.ndarray]          # each (N_k,) [V]
    c_cells: list[np.ndarray]       # each (n_ions, N_k) [mM]
    strains: list[np.ndarray]       # each (N_k,) mechanical strain
    piezo_scale: list[np.ndarray]   # each (N_k,) Piezo1 Na+ Dm multiplier
    t1_events: list[int]            # T1 edge flips per epoch
    divisions: list[int]            # mitoses per epoch
    n_cells: list[int]              # cell count per epoch
    mech_energy: list[float]        # vertex mechanical energy per epoch
    final_state: SimState
    extracellular: list[np.ndarray] = field(default_factory=list)  # (n_ions, N_k) [mM]
    removed_ions: list[np.ndarray] = field(default_factory=list)  # ions removed at each ablation [mol]


def compute_cell_strain(mesh: TissueMesh, ref_area: float, cell_radius: float) -> np.ndarray:
    """Compute combined area + neighbor-stretch tensile strain per cell."""
    area_strain = (mesh.cell_area - ref_area) / max(ref_area, 1e-18)

    # Also capture edge stretch (critical for wound margins where cells pull apart)
    rest_len = 2.0 * cell_radius
    edge_strain = np.zeros(mesh.n_cells, dtype=np.float64)
    deg = np.zeros(mesh.n_cells, dtype=np.float64)
    if mesh.n_edges > 0:
        contact = mesh.contact_mask
        src, dst = mesh.edge_src[contact], mesh.edge_dst[contact]
        rel_e = (mesh.edge_len[contact] - rest_len) / max(rest_len, 1e-12)
        np.add.at(edge_strain, src, rel_e)
        np.add.at(edge_strain, dst, rel_e)
        np.add.at(deg, src, 1.0)
        np.add.at(deg, dst, 1.0)
        edge_strain = edge_strain / np.maximum(deg, 1.0)

    # Boundary/wound-edge cells with missing neighbors experience cortical tension
    wound_tension = np.where(deg < 5.0, 0.08 * (5.0 - deg), 0.0)
    return 0.5 * area_strain + 0.5 * edge_strain + wound_tension


def piezo1_dm_modulation(strain: jnp.ndarray, mcfg: MorphogenesisConfig) -> jnp.ndarray:
    """Smooth Piezo1 stretch-activated Na+ permeability multiplier >= 1.0."""
    if not mcfg.piezo_enabled or mcfg.piezo_max_dm_scale <= 0.0:
        return jnp.ones_like(strain)
    z = (strain - mcfg.piezo_strain_half) / mcfg.piezo_strain_slope
    p_open = jax.nn.sigmoid(z)
    return 1.0 + mcfg.piezo_max_dm_scale * p_open


def vertex_mechanical_energy(
    pos: jnp.ndarray,
    edge_src: jnp.ndarray,
    edge_dst: jnp.ndarray,
    rest_len: float,
    vmem: jnp.ndarray,
    vmem_ref_v: float,
    swelling_gain: float,
    k_spring: float,
    k_repulsion: float,
    k_adhesion: float,
) -> jnp.ndarray:
    """Differentiable active Voronoi/vertex mechanical energy E(pos; Vmem).

    Combines:
    1. Bioelectric-modulated intercellular elastic spring energy (depolarized cells swell)
    2. Cortical line adhesion along Voronoi-Delaunay interfaces
    3. Smooth pairwise short-range steric repulsion preventing cell overlap
    """
    # 1. Edge elastic + adhesion energy
    if edge_src.shape[0] > 0:
        diff_e = pos[edge_dst] - pos[edge_src]
        dist_e = jnp.sqrt(jnp.sum(diff_e * diff_e, axis=1) + 1e-18)

        # Depolarization shifts preferred cell-cell spacing
        depol_i = jnp.tanh((vmem[edge_src] - vmem_ref_v) / 0.025)
        depol_j = jnp.tanh((vmem[edge_dst] - vmem_ref_v) / 0.025)
        l0_e = rest_len * (1.0 + swelling_gain * 0.5 * (depol_i + depol_j))

        rel_stretch = (dist_e - l0_e) / rest_len
        e_spring = 0.5 * k_spring * jnp.sum(rel_stretch * rel_stretch)
        e_adh = k_adhesion * jnp.sum(dist_e / rest_len)
    else:
        e_spring = jnp.array(0.0, dtype=jnp.float64)
        e_adh = jnp.array(0.0, dtype=jnp.float64)

    # 2. Pairwise short-range steric repulsion (smooth C^1 quadratic soft-sphere)
    r_cut = 0.85 * rest_len
    delta = pos[:, None, :] - pos[None, :, :]  # (N, N, 2)
    dist_mat = jnp.sqrt(jnp.sum(delta * delta, axis=-1) + 1e-18)
    n = pos.shape[0]
    eye_mask = 1.0 - jnp.eye(n, dtype=jnp.float64)
    overlap = jnp.maximum(0.0, 1.0 - dist_mat / r_cut) * eye_mask
    e_rep = 0.25 * k_repulsion * jnp.sum(overlap * overlap)

    return e_spring + e_adh + e_rep


def galvanotaxis_forces(
    pos: jnp.ndarray,
    edge_src: jnp.ndarray,
    edge_dst: jnp.ndarray,
    field: jnp.ndarray,
    rest_len: float,
    mobility: float,
) -> jnp.ndarray:
    """Compute directed cell migration force along local bioelectric/ECM potential gradient."""
    n = pos.shape[0]
    if edge_src.shape[0] == 0 or mobility <= 0.0:
        return jnp.zeros_like(pos)
    diff = pos[edge_dst] - pos[edge_src]  # (E, 2)
    dist = jnp.sqrt(jnp.sum(diff * diff, axis=1, keepdims=True) + 1e-18)
    unit = diff / dist
    df = (field[edge_dst] - field[edge_src])[:, None]  # [V]
    # Normalize voltage difference by 50 mV scale for dimensionless force
    f_edge = mobility * (df / 0.05) * unit
    forces = jnp.zeros((n, 2), dtype=jnp.float64)
    forces = forces.at[edge_src].add(f_edge)
    forces = forces.at[edge_dst].add(-f_edge)
    return forces


def relax_tissue_mechanics(
    mesh: TissueMesh,
    state: SimState,
    cfg: SimulationConfig,
) -> tuple[np.ndarray, float, float]:
    """Run overdamped JAX-grad active mechanical relaxation on cell centers.

    Returns (new_pts, initial_energy, final_energy).
    """
    mcfg = cfg.morphogenesis
    rest_len = 2.0 * cfg.tissue.cell_radius
    pos = jnp.asarray(mesh.cell_xy, dtype=jnp.float64)
    contact = mesh.contact_mask
    edge_src = jnp.asarray(mesh.edge_src[contact], dtype=jnp.int32)
    edge_dst = jnp.asarray(mesh.edge_dst[contact], dtype=jnp.int32)
    vmem = state.vm
    vmem_ref_v = mcfg.vmem_ref_mV * 1e-3

    # Field for galvanotaxis: use ECM Phi_env if ECM enabled, else Vmem gradient
    galv_field = state.phi_env if cfg.ecm.enabled else state.vm

    def _energy(p: jnp.ndarray) -> jnp.ndarray:
        return vertex_mechanical_energy(
            p,
            edge_src,
            edge_dst,
            rest_len,
            vmem,
            vmem_ref_v,
            mcfg.vmem_swelling_gain,
            mcfg.k_spring,
            mcfg.k_repulsion,
            mcfg.k_adhesion,
        )

    val_and_grad = jax.value_and_grad(_energy)
    e0, _ = val_and_grad(pos)
    max_step = 0.15 * cfg.tissue.cell_radius
    step_scale = mcfg.mobility * cfg.tissue.cell_radius

    e_final = e0
    for _ in range(mcfg.mech_substeps):
        e_final, grad_e = val_and_grad(pos)
        # E is dimensionless and differentiated with respect to positions in meters.
        # Convert the gradient to force in normalized coordinates before moving in meters.
        f_mech = -grad_e * rest_len
        f_galv = galvanotaxis_forces(
            pos, edge_src, edge_dst, galv_field, rest_len, mcfg.galvanotaxis_mobility
        )
        disp = step_scale * (f_mech + f_galv)
        # Clamp per-step displacement for numerical stability
        disp_norm = jnp.sqrt(jnp.sum(disp * disp, axis=1, keepdims=True) + 1e-24)
        disp = disp * jnp.minimum(1.0, max_step / disp_norm)
        pos = pos + disp

    e_final = _energy(pos)
    return np.asarray(pos, dtype=np.float64), float(e0), float(e_final)


def remap_state_after_remesh(
    old_mesh: TissueMesh,
    new_mesh: TissueMesh,
    old_state: SimState,
    gj_new_init: float = 0.5,
    *,
    ecm_enabled: bool = True,
) -> tuple[SimState, int, int]:
    """Remap edge gap-junction states across a same-N Voronoi/Delaunay remesh (T1 transitions).

    Returns (new_state, edges_gained, edges_lost).
    """
    if old_mesh.n_cells != new_mesh.n_cells:
        raise ValueError("Same-cell remeshing requires the same cells in the same order")
    return _remap_cells_and_contacts(
        old_mesh, new_mesh, old_state, np.arange(old_mesh.n_cells), gj_new_init, ecm_enabled,
    )


def _remap_cells_and_contacts(old_mesh, new_mesh, state, parent, gj_new_init, ecm_enabled):
    # Each surviving cell keeps its inventory. Daughters share the parent's
    # inventory in proportion to their new volumes, so they start equally dilute.
    combined_volume = np.bincount(parent, weights=new_mesh.cell_vol, minlength=old_mesh.n_cells)
    dilution = old_mesh.cell_vol[parent] / combined_volume[parent]
    fraction = new_mesh.cell_vol / combined_volume[parent]

    old_contact = old_mesh.contact_mask
    old_edges = dict(zip(zip(old_mesh.edge_src[old_contact], old_mesh.edge_dst[old_contact]),
                         np.asarray(state.gj_open)[old_contact], strict=True))
    retained_count = np.count_nonzero(combined_volume)
    matched_edges = set()
    new_gj = np.zeros(new_mesh.n_edges)
    for edge in np.flatnonzero(new_mesh.contact_mask):
        i, j = new_mesh.edge_src[edge], new_mesh.edge_dst[edge]
        # The appended daughter receives new contacts. The original index
        # retains surviving contacts, even if ablation compacted the indices.
        pair = (parent[i], parent[j])
        carries_contact = i < retained_count and j < retained_count
        if carries_contact and pair in old_edges:
            new_gj[edge] = old_edges[pair]
            matched_edges.add(pair)
        else:
            new_gj[edge] = gj_new_init

    phi_env = state.phi_env[parent]
    c_env = state.c_env[:, parent]
    if ecm_enabled:
        c_env = c_env * dilution
        phi_env = jnp.where(new_mesh.is_boundary, 0.0, phi_env)
    voltage = (state.vm + state.phi_env)[parent]
    voltage = voltage * (old_mesh.cell_sa[parent] * fraction / new_mesh.cell_sa) - phi_env
    mapped = state._replace(
        c_cells=state.c_cells[:, parent] * dilution,
        c_env=c_env,
        vm=voltage,
        phi_env=phi_env,
        gj_open=jnp.asarray(new_gj),
        channels=jax.tree_util.tree_map(lambda value: value[parent], state.channels),
        grn=state.grn[:, parent],
    )
    return (mapped, int(new_mesh.contact_mask.sum()) - len(matched_edges),
            len(old_edges) - len(matched_edges))


def ablate_cells(
    mesh: TissueMesh,
    state: SimState,
    remove_mask: np.ndarray,
    cell_radius: float = 5.0e-6,
    cell_height: float = 10.0e-6,
    gj_new_init: float = 0.5,
    *,
    ecm_enabled: bool = True,
) -> tuple[TissueMesh, SimState]:
    """Surgically ablate cells where remove_mask is True and rebuild Voronoi topology."""
    remove_mask = np.asarray(remove_mask, dtype=bool)
    if remove_mask.shape != (mesh.n_cells,):
        raise ValueError("Ablation mask must have one entry per cell")
    if not np.any(remove_mask):
        return mesh, state
    keep_idx = np.flatnonzero(~remove_mask)
    if keep_idx.size < 4:
        raise ValueError("Cannot ablate tissue down to fewer than 4 cells.")

    sites = mesh.cell_xy[remove_mask]
    if mesh.wound_sites is not None:
        sites = np.concatenate((mesh.wound_sites, sites))
    new_mesh = build_voronoi_from_points(
        mesh.cell_xy[keep_idx], cell_radius=cell_radius, cell_height=cell_height, wound_sites=sites,
    )
    new_state, _, _ = _remap_cells_and_contacts(
        mesh, new_mesh, state, keep_idx, gj_new_init, ecm_enabled,
    )
    return new_mesh, new_state


def divide_depolarized_cells(
    mesh: TissueMesh,
    state: SimState,
    cfg: SimulationConfig,
    ref_area: float,
    rng: np.random.Generator,
) -> tuple[TissueMesh, SimState, int]:
    """Trigger mitosis in depolarized cells exceeding area threshold; rebuild Voronoi mesh."""
    mcfg = cfg.morphogenesis
    if not mcfg.mitosis_enabled or mesh.n_cells >= mcfg.max_cells:
        return mesh, state, 0

    vm_mV = np.asarray(state.vm, dtype=np.float64) * 1e3
    area_ratio = mesh.cell_area / max(ref_area, 1e-18)
    candidates = np.where(
        (vm_mV >= mcfg.mitosis_vmem_thresh_mV) & (area_ratio >= mcfg.mitosis_area_ratio)
    )[0]
    if candidates.size == 0:
        return mesh, state, 0

    # Prioritize most depolarized cells, capped by max_divisions_per_epoch & max_cells
    order = candidates[np.argsort(-vm_mV[candidates])]
    budget = min(mcfg.max_divisions_per_epoch, mcfg.max_cells - mesh.n_cells)
    dividing = order[:budget]
    n_div = int(dividing.size)
    if n_div == 0:
        return mesh, state, 0

    r = cfg.tissue.cell_radius
    pts_list = list(mesh.cell_xy)
    daughter_parents: list[int] = []

    for idx in dividing:
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        offset = 0.38 * r * np.array([np.cos(theta), np.sin(theta)], dtype=np.float64)
        parent_xy = mesh.cell_xy[idx].copy()
        pts_list[idx] = parent_xy - offset
        pts_list.append(parent_xy + offset)
        daughter_parents.append(int(idx))

    new_mesh = build_voronoi_from_points(
        np.asarray(pts_list), cell_radius=r, cell_height=cfg.tissue.cell_height,
        wound_sites=mesh.wound_sites,
    )
    parent = np.concatenate((np.arange(mesh.n_cells), daughter_parents))
    new_state, _, _ = _remap_cells_and_contacts(
        mesh, new_mesh, state, parent, mcfg.gj_new_edge_init, cfg.ecm.enabled,
    )
    return new_mesh, new_state, n_div


def run_morphogenesis(
    cfg: SimulationConfig,
    mesh: TissueMesh,
    n_epochs: int = 12,
    bio_steps_per_epoch: int = 25,
    init_state: SimState | None = None,
    ablation_schedule: dict[int, Callable[[TissueMesh], np.ndarray]] | None = None,
    seed: int = 42,
) -> MorphogenesisTrajectory:
    """Run coupled bioelectric + active vertex-model + dynamic remeshing morphogenesis.

    Each epoch executes:
    1. Optional surgical ablation (if scheduled at this epoch)
    2. Mechanical strain & Piezo1 stretch-activated Na+ Dm modulation
    3. JIT-compiled bioelectric sub-epoch (GHK + Na/K pump + HH channels + Harris GJ + ECM)
    4. JAX-grad overdamped vertex mechanical relaxation + galvanotaxis
    5. Dynamic Voronoi/Delaunay remesh (T1 neighbor exchanges) + depolarization-gated mitosis
    """
    rng = np.random.default_rng(seed)
    cur_mesh = mesh
    cur_state = initialize_state(cfg, cur_mesh) if init_state is None else init_state
    ref_area = float(np.median(mesh.cell_area))
    ablation_schedule = ablation_schedule or {}

    times: list[float] = [float(cur_state.t)]
    meshes: list[TissueMesh] = [cur_mesh]
    vmem_hist: list[np.ndarray] = [np.asarray(cur_state.vm, dtype=np.float64)]
    c_hist: list[np.ndarray] = [np.asarray(cur_state.c_cells, dtype=np.float64)]
    init_strain = compute_cell_strain(cur_mesh, ref_area, cfg.tissue.cell_radius)
    init_piezo = np.asarray(piezo1_dm_modulation(jnp.asarray(init_strain), cfg.morphogenesis))
    strains_hist: list[np.ndarray] = [init_strain]
    piezo_hist: list[np.ndarray] = [init_piezo]
    t1_hist: list[int] = [0]
    div_hist: list[int] = [0]
    n_cells_hist: list[int] = [cur_mesh.n_cells]
    energy_hist: list[float] = [0.0]
    c_env_hist = [np.asarray(cur_state.c_env)]
    removed_hist = [np.zeros(len(cfg.ions.names))]

    @jax.jit
    def advance_electrical(state, geometry, controls):
        def advance(st, _):
            return step_state(st, geometry, controls, cfg), None

        return jax.lax.scan(advance, state, None, length=bio_steps_per_epoch)[0]

    for epoch in range(1, n_epochs + 1):
        removed = np.zeros(len(cfg.ions.names))
        # 1. Optional scheduled surgical ablation / wound
        if epoch in ablation_schedule:
            mask = np.asarray(ablation_schedule[epoch](cur_mesh), dtype=bool)
            if mask.shape != (cur_mesh.n_cells,):
                raise ValueError("Ablation mask must have one entry per cell")
            if np.any(mask):
                removed = np.asarray(cur_state.c_cells)[:, mask] @ cur_mesh.cell_vol[mask]
                if cfg.ecm.enabled:
                    env_vol = cur_mesh.cell_vol[mask] * cfg.ecm.vol_ratio
                    removed += np.asarray(cur_state.c_env)[:, mask] @ env_vol
                cur_mesh, cur_state = ablate_cells(
                    cur_mesh,
                    cur_state,
                    mask,
                    cell_radius=cfg.tissue.cell_radius,
                    cell_height=cfg.tissue.cell_height,
                    gj_new_init=cfg.morphogenesis.gj_new_edge_init,
                    ecm_enabled=cfg.ecm.enabled,
                )

        # 2. Piezo1 mechanosensitive Na+ Dm modulation from current tissue strain
        strain = compute_cell_strain(cur_mesh, ref_area, cfg.tissue.cell_radius)
        p_scale = piezo1_dm_modulation(jnp.asarray(strain, dtype=jnp.float64), cfg.morphogenesis)

        ctrl = default_controls(cfg, cur_mesh)
        dm_scale = ctrl.dm_scale.at[0].set(ctrl.dm_scale[0] * p_scale)
        ctrl = ControlParams(
            dm_scale=dm_scale,
            pump_block=ctrl.pump_block,
            gj_block=ctrl.gj_block,
            v_clamp_i=ctrl.v_clamp_i,
        )

        # 3. Bioelectric sub-epoch via jax.lax.scan
        mesh_arr = mesh_to_jax(cur_mesh)

        cur_state = advance_electrical(cur_state, mesh_arr, ctrl)

        # 4. Active vertex mechanical relaxation (JAX autodiff forces + galvanotaxis)
        new_pts, _e0, e_final = relax_tissue_mechanics(cur_mesh, cur_state, cfg)

        # 5. Dynamic Voronoi/Delaunay remeshing (captures T1 neighbor exchanges)
        remeshed = build_voronoi_from_points(
            new_pts,
            cell_radius=cfg.tissue.cell_radius,
            cell_height=cfg.tissue.cell_height,
            wound_sites=cur_mesh.wound_sites,
        )
        cur_state, gained, lost = remap_state_after_remesh(
            cur_mesh, remeshed, cur_state, gj_new_init=cfg.morphogenesis.gj_new_edge_init,
            ecm_enabled=cfg.ecm.enabled,
        )
        cur_mesh = remeshed
        t1_count = max(gained, lost)

        # 6. Depolarization-gated cell division (mitosis)
        cur_mesh, cur_state, n_div = divide_depolarized_cells(
            cur_mesh, cur_state, cfg, ref_area, rng
        )

        # Record snapshot
        post_strain = compute_cell_strain(cur_mesh, ref_area, cfg.tissue.cell_radius)
        post_piezo = np.asarray(piezo1_dm_modulation(jnp.asarray(post_strain), cfg.morphogenesis))

        times.append(float(cur_state.t))
        meshes.append(cur_mesh)
        vmem_hist.append(np.asarray(cur_state.vm, dtype=np.float64))
        c_hist.append(np.asarray(cur_state.c_cells, dtype=np.float64))
        strains_hist.append(post_strain)
        piezo_hist.append(post_piezo)
        t1_hist.append(t1_count)
        div_hist.append(n_div)
        n_cells_hist.append(cur_mesh.n_cells)
        energy_hist.append(e_final)
        c_env_hist.append(np.asarray(cur_state.c_env))
        removed_hist.append(removed)

    return MorphogenesisTrajectory(
        config=cfg,
        times=times,
        meshes=meshes,
        vmem=vmem_hist,
        c_cells=c_hist,
        strains=strains_hist,
        piezo_scale=piezo_hist,
        t1_events=t1_hist,
        divisions=div_hist,
        n_cells=n_cells_hist,
        mech_energy=energy_hist,
        final_state=cur_state,
        extracellular=c_env_hist,
        removed_ions=removed_hist,
    )
