"""Transcriptome-to-Bioelectric Preset Importer for Allen/BICCN trimmed_means.csv.

Maps single-cell RNA-seq expression profiles (log2 CPM+1 trimmed means) over the shared
ion-channel parts list (aligned with HiroSakuraba/proto-consciousness cell_model.py) into
validated betse_next SimulationConfig and AnimalPresetMetadata presets.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Mapping

from betse_next.config import (
    ChannelConfig,
    ECMConfig,
    GapJunctionConfig,
    IonConfig,
    MorphogenesisConfig,
    PhysicalConstants,
    PumpConfig,
    SimulationConfig,
    SolverConfig,
    TissueConfig,
)
from betse_next.presets import AnimalPresetMetadata

# Shared bioelectric gene families (aligned with cell_model.py PARTS + BETSE channels)
BIOELECTRIC_GENE_GROUPS: dict[str, tuple[str, ...]] = {
    "nav": ("Scn1a", "Scn2a", "Scn8a", "Scn3a"),
    "kdr_kv": ("Kcnb1", "Kcnc1", "Kcna2", "Kcnq2", "Kcnq3"),
    "kir": ("Kcnj2", "Kcnj10", "Kcnj12", "Kcnj4"),
    "k2p": ("Kcnk1", "Kcnk2", "Kcnk9", "Kcnk10"),
    "nalcn": ("Nalcn",),
    "clleak": ("Clcn2", "Clcn3", "Ano1"),
    "pump": ("Atp1a1", "Atp1a2", "Atp1a3"),
    "gj": ("Gjd2", "Gja1", "Gjb2", "Gjb6", "Gjc2"),
    "piezo": ("Piezo1", "Piezo2"),
    "hcn": ("Hcn1", "Hcn2"),
    "cav": ("Cacna1c", "Cacna1a"),
    "eaat": ("Slc1a2", "Slc1a3"),
}

ALL_BIOELECTRIC_GENES: frozenset[str] = frozenset(
    g for genes in BIOELECTRIC_GENE_GROUPS.values() for g in genes
)


def _norm_expr(val: float, scale: float = 8.0) -> float:
    """Convert log2(CPM+1) trimmed mean expression into a bounded [0, 2.5] relative factor."""
    return max(0.0, min(2.5, float(val) / scale))


def expression_dict_to_preset(
    cell_type_name: str,
    gene_expr: Mapping[str, float],
    species: str = "Mus musculus (BICCN Motor Cortex)",
    temperature_K: float = 310.0,
) -> AnimalPresetMetadata:
    """Convert a single cell-type gene expression dictionary into a betse_next preset."""
    # Case-insensitive lookup for mouse/human gene symbols
    expr_lower = {k.lower(): float(v) for k, v in gene_expr.items()}

    def _group_level(group: str) -> float:
        vals = [expr_lower.get(g.lower(), 0.0) for g in BIOELECTRIC_GENE_GROUPS[group]]
        return max(vals) if vals else 0.0

    nav_lvl = _norm_expr(_group_level("nav"), scale=7.0)
    kv_lvl = _norm_expr(_group_level("kdr_kv"), scale=7.0)
    kir_lvl = _norm_expr(_group_level("kir"), scale=7.0)
    k2p_lvl = _norm_expr(_group_level("k2p"), scale=6.0)
    nalcn_lvl = _norm_expr(_group_level("nalcn"), scale=6.0)
    cl_lvl = _norm_expr(_group_level("clleak"), scale=6.0)
    pump_lvl = max(0.25, _norm_expr(_group_level("pump"), scale=7.0))
    gj_lvl = _norm_expr(_group_level("gj"), scale=6.0)
    piezo_lvl = _norm_expr(_group_level("piezo"), scale=6.0)

    # Map normalized expression onto physical SI membrane diffusion & pump constants
    dm_na = 6.0e-19 * (0.4 + 1.4 * nalcn_lvl)
    dm_k = 5.0e-18 * (0.5 + 1.8 * k2p_lvl + 1.2 * kir_lvl)
    dm_cl = 1.2e-18 * (0.4 + 1.5 * cl_lvl)

    enable_nav = nav_lvl > 0.25
    enable_kv = kv_lvl > 0.25
    enable_kir = kir_lvl > 0.15

    # Gap junction coupling: astrocytes (Gja1/Cx43) and PV interneurons (Gjd2/Cx36) couple strongly
    gj_enabled = gj_lvl > 0.12
    gj_surface = 8.0e-8 * max(0.1, gj_lvl) if gj_enabled else 0.0

    # Estimate expected Vrest band from K+/Na+ ratio
    ratio_k_na = (dm_k + (kir_lvl * 5.0e-18 if enable_kir else 0.0)) / max(dm_na, 1e-20)
    if ratio_k_na > 20.0:
        vrest_band = (-92.0, -72.0)
    elif ratio_k_na > 8.0:
        vrest_band = (-78.0, -60.0)
    else:
        vrest_band = (-65.0, -35.0)

    key_ch = []
    if enable_nav:
        key_ch.append(f"Nav ({nav_lvl:.2f}x)")
    if enable_kv:
        key_ch.append(f"Kv ({kv_lvl:.2f}x)")
    if enable_kir:
        key_ch.append(f"Kir ({kir_lvl:.2f}x)")
    if gj_enabled:
        key_ch.append(f"Connexin GJ ({gj_lvl:.2f}x)")
    if piezo_lvl > 0.15:
        key_ch.append(f"Piezo ({piezo_lvl:.2f}x)")
    if not key_ch:
        key_ch.append("Passive leak + Na/K-ATPase")

    safe_id = (
        cell_type_name.strip()
        .lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("-", "_")
    )

    cfg = SimulationConfig(
        name=f"atlas_{safe_id}",
        constants=PhysicalConstants(T=temperature_K, cm=0.015),
        ions=IonConfig(
            c_cell_init=(10.0, 138.0, 10.0, 138.0),
            c_env_init=(145.0, 4.0, 140.0, 9.0),
            Dm=(dm_na, dm_k, dm_cl, 0.0),
        ),
        pump=PumpConfig(alpha_NaK=1.2e-7 * pump_lvl),
        channels=ChannelConfig(
            enable_nav1p2=enable_nav,
            nav1p2_max_Dm=2.2e-17 * nav_lvl,
            enable_kv1p2=enable_kv,
            kv1p2_max_Dm=2.0e-17 * kv_lvl,
            enable_kir2p1=enable_kir,
            kir2p1_max_Dm=6.0e-18 * kir_lvl,
        ),
        gj=GapJunctionConfig(enabled=gj_enabled, gj_surface=gj_surface),
        ecm=ECMConfig(enabled=True),
        morphogenesis=MorphogenesisConfig(
            piezo_enabled=piezo_lvl > 0.15,
            piezo_max_dm_scale=6.0 * max(0.2, piezo_lvl),
        ),
        tissue=TissueConfig(cell_radius=6.0e-6, cell_height=10.0e-6),
        solver=SolverConfig(
            dt=2.0e-3 if enable_nav else 5.0e-3,
            substeps=4 if enable_nav else 1,
            total_time=1.0,
        ),
    )

    return AnimalPresetMetadata(
        preset_id=f"atlas_{safe_id}",
        species=species,
        tissue_type=cell_type_name,
        temperature_K=temperature_K,
        expected_vrest_mV=vrest_band,
        key_channels=key_ch,
        notes="Auto-generated from single-cell RNA-seq trimmed_means expression profile.",
        config=cfg,
    )


def filter_trimmed_means_csv(
    input_csv: str | Path,
    output_csv: str | Path,
    extra_genes: set[str] | None = None,
) -> int:
    """Filter a large Allen/BICCN trimmed_means.csv down to only bioelectric ion-channel genes.

    Reduces a >45 MiB whole-transcriptome file to ~30 KB while keeping all cell-type columns.
    Returns the number of matched gene rows written.
    """
    keep = {g.lower() for g in ALL_BIOELECTRIC_GENES}
    if extra_genes:
        keep |= {g.lower() for g in extra_genes}

    n_written = 0
    with open(input_csv, "r", encoding="utf-8", errors="replace", newline="") as fin, open(
        output_csv, "w", encoding="utf-8", newline=""
    ) as fout:
        reader = csv.reader(fin)
        writer = csv.writer(fout)
        header = next(reader)
        writer.writerow(header)
        for row in reader:
            if row and row[0].strip().lower() in keep:
                writer.writerow(row)
                n_written += 1
    return n_written


def import_trimmed_means_csv(
    csv_path: str | Path,
    species: str = "Mus musculus (BICCN Motor Cortex)",
    cell_type_filter: list[str] | None = None,
) -> dict[str, AnimalPresetMetadata]:
    """Load an Allen/BICCN trimmed_means.csv (full or filtered) into betse_next presets.

    Expects column 0 = gene symbol (`feature` / `gene`) and columns 1..K = cell types.
    """
    keep = {g.lower() for g in ALL_BIOELECTRIC_GENES}
    presets: dict[str, AnimalPresetMetadata] = {}

    with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        cell_types = [h.strip() for h in header[1:]]

        if cell_type_filter is not None:
            filt_lower = {c.lower() for c in cell_type_filter}
            selected_cols = [
                (idx + 1, name)
                for idx, name in enumerate(cell_types)
                if name.lower() in filt_lower
            ]
        else:
            selected_cols = [(idx + 1, name) for idx, name in enumerate(cell_types)]

        expr_by_type: dict[str, dict[str, float]] = {name: {} for _, name in selected_cols}

        for row in reader:
            if not row:
                continue
            gene = row[0].strip()
            if gene.lower() not in keep:
                continue
            for col_idx, ct_name in selected_cols:
                if col_idx < len(row) and row[col_idx] != "":
                    expr_by_type[ct_name][gene] = float(row[col_idx])

    for ct_name, gene_dict in expr_by_type.items():
        preset = expression_dict_to_preset(ct_name, gene_dict, species=species)
        presets[preset.preset_id] = preset

    return presets


def load_mini_atlas_presets() -> dict[str, AnimalPresetMetadata]:
    """Load the bundled 9-family Scala et al. (Nature 2021) M1 Patch-seq calibrated presets."""
    import json
    data_path = Path(__file__).parent / "data" / "mini_atlas_m1_presets.json"
    raw = json.loads(data_path.read_text(encoding="utf-8"))
    return {k: AnimalPresetMetadata.model_validate(v) for k, v in raw.items()}


def get_mini_atlas_preset(family: str) -> AnimalPresetMetadata:
    """Fetch a calibrated mouse M1 Patch-seq family preset (e.g. 'Pvalb', 'm1_pvalb', 'IT', 'ET')."""
    catalog = load_mini_atlas_presets()
    key = family.strip().lower()
    if not key.startswith("m1_"):
        key = f"m1_{key}"
    if key not in catalog:
        raise ValueError(f"Unknown mini-atlas family '{family}'. Available: {sorted(catalog.keys())}")
    return catalog[key]
