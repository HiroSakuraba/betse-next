"""Legacy Levin Lab BETSE `sim_config.yaml` Importer.

Safely parses standard BETSE YAML configuration files via `yaml.safe_load` (zero `eval()`)
and translates world geometry, time-stepping, ion profile, membrane permeabilities,
gap junctions, Na+/K+-ATPase pumps, and ECM settings into a typed `SimulationConfig`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml

from betse_next.config import (
    ECMConfig,
    GapJunctionConfig,
    IonConfig,
    PhysicalConstants,
    PumpConfig,
    SimulationConfig,
    SolverConfig,
    TissueConfig,
)


def _dig(d: dict[str, Any], *keys: str, default: Any = None) -> Any:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def import_betse_yaml(source: str | Path) -> SimulationConfig:
    """Parse a legacy BETSE `sim_config.yaml` file path or YAML string into SimulationConfig."""
    p = Path(source) if isinstance(source, Path) or (isinstance(source, str) and "\n" not in source and Path(source).exists()) else None
    raw_text = p.read_text(encoding="utf-8") if p is not None else str(source)
    data = yaml.safe_load(raw_text)
    if not isinstance(data, dict):
        raise ValueError("BETSE YAML did not parse to a mapping.")

    # 1. World / Tissue geometry
    world_size = float(_dig(data, "world options", "world size", default=120.0e-6))
    cell_radius = float(_dig(data, "world options", "cell radius", default=5.0e-6))
    cell_height = float(_dig(data, "world options", "cell height", default=10.0e-6))
    disorder = float(_dig(data, "world options", "cell lattice disorder", default=0.15))
    spacing = max(2.0 * cell_radius, 4.0e-6)
    n_side = max(4, min(40, int(round(world_size / spacing))))

    tissue = TissueConfig(
        nx=n_side,
        ny=n_side,
        cell_spacing=spacing,
        cell_height=cell_height,
        jitter=min(0.45, max(0.0, disorder)),
        circular_clip=True,
    )

    # 2. Time settings (prefer sim time settings, fall back to init time settings)
    dt = float(
        _dig(data, "sim time settings", "time step", default=None)
        or _dig(data, "init time settings", "time step", default=5.0e-3)
    )
    total_time = float(
        _dig(data, "sim time settings", "total time", default=None)
        or _dig(data, "init time settings", "total time", default=1.0)
    )
    sampling_rate = float(
        _dig(data, "sim time settings", "sampling rate", default=None)
        or _dig(data, "init time settings", "sampling rate", default=max(dt * 10.0, 0.05))
    )
    sample_every = max(1, int(round(sampling_rate / max(dt, 1e-6))))
    solver = SolverConfig(dt=dt, total_time=total_time, sample_every=sample_every)

    # 3. Physical constants (temperature T, membrane capacitance cm)
    T_kelvin = float(_dig(data, "variable settings", "temperature", default=None) or _dig(data, "general options", "T", default=310.0))
    cm = float(_dig(data, "variable settings", "membrane capacitance", default=0.022))
    constants = PhysicalConstants(T=T_kelvin, cm=cm)

    # 4. Ion permeabilities & ion profile
    dm_na = float(_dig(data, "variable settings", "default membrane diffusion", "Dm_Na", default=1.0e-18))
    dm_k = float(_dig(data, "variable settings", "default membrane diffusion", "Dm_K", default=1.5e-17))
    dm_cl = float(_dig(data, "variable settings", "default membrane diffusion", "Dm_Cl", default=2.0e-18))
    dm_m = float(_dig(data, "variable settings", "default membrane diffusion", "Dm_M", default=1.0e-18))

    ions = IonConfig(Dm=(dm_na, dm_k, dm_cl, dm_m))

    # 5. Gap junctions
    gj_surf = float(_dig(data, "variable settings", "gap junctions", "gap junction surface area", default=1.0e-7))
    gj_vthresh = float(_dig(data, "variable settings", "gap junctions", "gj_vthresh", default=40.0)) * 1.0e-3
    gj_vgrad = float(_dig(data, "variable settings", "gap junctions", "gj_vgrad", default=15.0)) * 1.0e-3
    gj_min = float(_dig(data, "variable settings", "gap junctions", "gj_min", default=0.05))
    gj = GapJunctionConfig(
        gj_surface=gj_surf,
        gj_vthresh=gj_vthresh,
        gj_vgrad=gj_vgrad,
        gj_min=gj_min,
    )

    # 6. Na+/K+-ATPase pump
    alpha_NaK = float(_dig(data, "variable settings", "pump", "NaK-ATPase", default=1.0e-7))
    pump = PumpConfig(alpha_NaK=alpha_NaK)

    # 7. Extracellular space (ECM)
    use_ecm = bool(_dig(data, "general options", "simulate extracellular spaces", default=False))
    ecm = ECMConfig(enabled=use_ecm)

    return SimulationConfig(
        constants=constants,
        tissue=tissue,
        ions=ions,
        gj=gj,
        pump=pump,
        ecm=ecm,
        solver=solver,
    )
