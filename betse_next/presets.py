"""Animal species & tissue bioelectric presets with structured physiological metadata.

Provides ready-to-run SimulationConfig factories for 10 distinct biological systems
(6 classic developmental/epithelial/cancer models + 4 mouse motor-cortex cell types
aligned with HiroSakuraba/proto-consciousness cell_model.py) plus JSON I/O.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field

from betse_next.config import (
    ChannelConfig,
    ECMConfig,
    GRNConfig,
    GapJunctionConfig,
    IonConfig,
    PhysicalConstants,
    PumpConfig,
    SimulationConfig,
    SolverConfig,
    TissueConfig,
)

SpeciesPresetName = Literal[
    "xenopus_embryo",
    "planarian_blastema",
    "axolotl_blastema",
    "mammalian_epithelium",
    "mammalian_excitable",
    "cancer_depolarized",
    "mouse_neuron_E",
    "mouse_neuron_I",
    "mouse_astrocyte",
    "mouse_opc_progenitor",
]


class AnimalPresetMetadata(BaseModel):
    """Structured provenance & expected physiological targets for a species/tissue preset."""

    preset_id: str
    species: str
    tissue_type: str
    temperature_K: float
    expected_vrest_mV: tuple[float, float] = Field(
        description="Expected physiological resting Vmem range (min, max) [mV]"
    )
    key_channels: list[str]
    notes: str
    config: SimulationConfig


def get_animal_preset(name: SpeciesPresetName) -> AnimalPresetMetadata:
    """Return a validated, literature-grounded preset for the requested animal tissue."""
    if name == "xenopus_embryo":
        return AnimalPresetMetadata(
            preset_id="xenopus_embryo",
            species="Xenopus laevis",
            tissue_type="Early embryonic ectoderm / neural plate",
            temperature_K=295.0,
            expected_vrest_mV=(-65.0, -40.0),
            key_channels=["Kir2.1", "Nav1.2 (low)", "Cx43/Cx38 GJs", "Na/K-ATPase"],
            notes="Classic Levin Lab developmental bioelectricity model in amphibian Ringer's bath.",
            config=SimulationConfig(
                name="xenopus_embryo",
                constants=PhysicalConstants(T=295.0, cm=0.020),
                ions=IonConfig(
                    c_cell_init=(15.0, 110.0, 20.0, 105.0),
                    c_env_init=(115.0, 2.5, 110.0, 7.5),
                    Dm=(1.2e-18, 9.0e-18, 2.0e-18, 0.0),
                ),
                channels=ChannelConfig(
                    enable_kir2p1=True,
                    kir2p1_max_Dm=4.0e-18,
                    enable_nav1p2=True,
                    nav1p2_max_Dm=5.0e-19,
                ),
                gj=GapJunctionConfig(gj_surface=6.0e-8, gj_vthresh=18.0),
                grn=GRNConfig(enabled=True),
                tissue=TissueConfig(cell_radius=7.5e-6, cell_height=12.0e-6),
            ),
        )

    if name == "planarian_blastema":
        return AnimalPresetMetadata(
            preset_id="planarian_blastema",
            species="Dugesia japonica / Schmidtea mediterranea",
            tissue_type="Regenerating anterior/posterior blastema",
            temperature_K=293.0,
            expected_vrest_mV=(-70.0, -25.0),
            key_channels=["Kir2.1 (bistable)", "Innexin GJs", "H+/K+ & Na/K pumps"],
            notes="Low-ionic-strength freshwater medium with strong innexin GJ coupling for long-range polarity.",
            config=SimulationConfig(
                name="planarian_blastema",
                constants=PhysicalConstants(T=293.0, cm=0.022),
                ions=IonConfig(
                    c_cell_init=(8.0, 95.0, 12.0, 91.0),
                    c_env_init=(45.0, 1.5, 42.0, 4.5),
                    Dm=(1.5e-18, 1.0e-17, 1.8e-18, 0.0),
                ),
                channels=ChannelConfig(enable_kir2p1=True, kir2p1_max_Dm=6.0e-18),
                gj=GapJunctionConfig(gj_surface=9.0e-8, gj_vthresh=20.0, gj_min=0.12),
                grn=GRNConfig(enabled=True, v_half_mV=-38.0),
                tissue=TissueConfig(cell_radius=5.0e-6, cell_height=10.0e-6),
            ),
        )

    if name == "axolotl_blastema":
        return AnimalPresetMetadata(
            preset_id="axolotl_blastema",
            species="Ambystoma mexicanum",
            tissue_type="Limb regeneration wound epithelium & blastema",
            temperature_K=295.0,
            expected_vrest_mV=(-55.0, -25.0),
            key_channels=["Nav1.2", "Kir2.1", "Na/K-ATPase", "ECM wound current"],
            notes="High extracellular wound-current coupling driving lateral electric fields in limb blastema.",
            config=SimulationConfig(
                name="axolotl_blastema",
                constants=PhysicalConstants(T=295.0, cm=0.020),
                ions=IonConfig(
                    c_cell_init=(14.0, 115.0, 18.0, 111.0),
                    c_env_init=(120.0, 3.0, 115.0, 8.0),
                    Dm=(1.8e-18, 9.5e-18, 2.2e-18, 0.0),
                ),
                channels=ChannelConfig(
                    enable_nav1p2=True,
                    nav1p2_max_Dm=2.0e-18,
                    enable_kir2p1=True,
                    kir2p1_max_Dm=3.0e-18,
                ),
                ecm=ECMConfig(enabled=True, vol_ratio=2.2, porosity=0.30),
                gj=GapJunctionConfig(gj_surface=7.0e-8),
                tissue=TissueConfig(cell_radius=8.0e-6, cell_height=14.0e-6),
            ),
        )

    if name == "mammalian_epithelium":
        return AnimalPresetMetadata(
            preset_id="mammalian_epithelium",
            species="Homo sapiens / Mus musculus",
            tissue_type="Non-excitable polarized epithelial monolayer (MDCK / keratinocyte)",
            temperature_K=310.0,
            expected_vrest_mV=(-70.0, -45.0),
            key_channels=["Kir2.1", "Cl- leak", "Cx43 GJs", "Na/K-ATPase"],
            notes="Physiological 37 C mammalian serum bath with ECM electrodiffusion enabled.",
            config=SimulationConfig(
                name="mammalian_epithelium",
                constants=PhysicalConstants(T=310.0, cm=0.022),
                ions=IonConfig(
                    c_cell_init=(12.0, 140.0, 15.0, 137.0),
                    c_env_init=(145.0, 4.5, 140.0, 9.5),
                    Dm=(1.0e-18, 1.1e-17, 2.0e-18, 0.0),
                ),
                channels=ChannelConfig(enable_kir2p1=True, kir2p1_max_Dm=4.0e-18),
                ecm=ECMConfig(enabled=True),
                gj=GapJunctionConfig(gj_surface=5.0e-8),
            ),
        )

    if name == "mammalian_excitable":
        return AnimalPresetMetadata(
            preset_id="mammalian_excitable",
            species="Rattus norvegicus / Homo sapiens",
            tissue_type="Excitable neural/myocyte syncytium",
            temperature_K=310.0,
            expected_vrest_mV=(-85.0, -65.0),
            key_channels=["Nav1.2 (fast)", "Kv1.2 (delayed rectifier)", "Kir2.1", "Na/K-ATPase"],
            notes="Uses IMEX substeps=4 to resolve fast Hodgkin-Huxley Nav1.2/Kv1.2 action potential kinetics.",
            config=SimulationConfig(
                name="mammalian_excitable",
                constants=PhysicalConstants(T=310.0, cm=0.015),
                ions=IonConfig(
                    c_cell_init=(10.0, 140.0, 8.0, 142.0),
                    c_env_init=(145.0, 4.0, 140.0, 9.0),
                    Dm=(6.0e-19, 1.4e-17, 1.5e-18, 0.0),
                ),
                pump=PumpConfig(alpha_NaK=1.5e-7),
                channels=ChannelConfig(
                    enable_nav1p2=True,
                    nav1p2_max_Dm=2.5e-17,
                    enable_kv1p2=True,
                    kv1p2_max_Dm=2.0e-17,
                    enable_kir2p1=True,
                    kir2p1_max_Dm=3.0e-18,
                ),
                ecm=ECMConfig(enabled=True),
                gj=GapJunctionConfig(gj_surface=8.0e-8),
                solver=SolverConfig(dt=2.0e-3, total_time=1.0, substeps=4),
            ),
        )

    if name == "cancer_depolarized":
        return AnimalPresetMetadata(
            preset_id="cancer_depolarized",
            species="Homo sapiens (oncology model)",
            tissue_type="Depolarized proliferative / tumor-like epithelium",
            temperature_K=310.0,
            expected_vrest_mV=(-30.0, -10.0),
            key_channels=["Elevated Na+ leak", "Reduced Kir2.1", "Downregulated GJs"],
            notes="Models bioelectric depolarization and gap-junctional isolation hallmark of neoplastic clusters.",
            config=SimulationConfig(
                name="cancer_depolarized",
                constants=PhysicalConstants(T=310.0, cm=0.022),
                ions=IonConfig(
                    c_cell_init=(32.0, 95.0, 28.0, 99.0),
                    c_env_init=(145.0, 4.5, 140.0, 9.5),
                    Dm=(6.5e-18, 4.5e-18, 2.5e-18, 0.0),
                ),
                pump=PumpConfig(alpha_NaK=6.0e-8),
                gj=GapJunctionConfig(gj_surface=1.0e-8),
                ecm=ECMConfig(enabled=True),
            ),
        )

    # ---- Mouse Motor Cortex Cell Types (aligned with proto-consciousness cell_model.py) ----

    if name == "mouse_neuron_E":
        return AnimalPresetMetadata(
            preset_id="mouse_neuron_E",
            species="Mus musculus (BICCN Motor Cortex)",
            tissue_type="Glutamatergic excitatory cortical neuron (neuron_E)",
            temperature_K=310.0,
            expected_vrest_mV=(-76.0, -64.0),
            key_channels=["Scn1a/2a/8a (Nav)", "Kcnb1 (Kdr)", "Kcnj2 (Kir2)", "Atp1a1/3", "Gjd2 (Cx36 low)"],
            notes="Calibrated against cell_model.py NEURON_E profile (rest ~ -70.5 mV, weak Cx36 coupling).",
            config=SimulationConfig(
                name="mouse_neuron_E",
                constants=PhysicalConstants(T=310.0, cm=0.010),
                ions=IonConfig(
                    c_cell_init=(10.0, 138.0, 8.0, 140.0),
                    c_env_init=(145.0, 3.5, 140.0, 8.5),
                    Dm=(1.15e-18, 1.05e-17, 1.5e-18, 0.0),
                ),
                pump=PumpConfig(alpha_NaK=1.2e-7),
                channels=ChannelConfig(
                    enable_nav1p2=True,
                    nav1p2_max_Dm=2.2e-17,
                    enable_kv1p2=True,
                    kv1p2_max_Dm=1.8e-17,
                    enable_kir2p1=True,
                    kir2p1_max_Dm=2.5e-18,
                ),
                ecm=ECMConfig(enabled=True),
                gj=GapJunctionConfig(gj_surface=1.2e-8),
                tissue=TissueConfig(cell_radius=7.0e-6, cell_height=10.0e-6),
                solver=SolverConfig(dt=2.0e-3, total_time=1.0, substeps=4),
            ),
        )

    if name == "mouse_neuron_I":
        return AnimalPresetMetadata(
            preset_id="mouse_neuron_I",
            species="Mus musculus (BICCN Motor Cortex)",
            tissue_type="Fast-spiking GABAergic interneuron (neuron_I)",
            temperature_K=310.0,
            expected_vrest_mV=(-74.0, -62.0),
            key_channels=["Scn1a/8a (high Nav)", "Kcnc1 (Kv3)", "Kcnb1 (Kdr)", "Gjd2 (Cx36 strong)"],
            notes="Calibrated against cell_model.py NEURON_I profile (rest ~ -67.2 mV, 10x Cx36 electrical synapses).",
            config=SimulationConfig(
                name="mouse_neuron_I",
                constants=PhysicalConstants(T=310.0, cm=0.010),
                ions=IonConfig(
                    c_cell_init=(11.0, 136.0, 9.0, 138.0),
                    c_env_init=(145.0, 3.5, 140.0, 8.5),
                    Dm=(1.35e-18, 9.8e-18, 1.6e-18, 0.0),
                ),
                pump=PumpConfig(alpha_NaK=1.2e-7),
                channels=ChannelConfig(
                    enable_nav1p2=True,
                    nav1p2_max_Dm=2.8e-17,
                    enable_kv1p2=True,
                    kv1p2_max_Dm=2.8e-17,
                    enable_kir2p1=True,
                    kir2p1_max_Dm=2.0e-18,
                ),
                ecm=ECMConfig(enabled=True),
                gj=GapJunctionConfig(gj_surface=1.0e-7),
                tissue=TissueConfig(cell_radius=5.3e-6, cell_height=9.0e-6),
                solver=SolverConfig(dt=2.0e-3, total_time=1.0, substeps=4),
            ),
        )

    if name == "mouse_astrocyte":
        return AnimalPresetMetadata(
            preset_id="mouse_astrocyte",
            species="Mus musculus (BICCN Motor Cortex)",
            tissue_type="Cortical astrocyte syncytium (Kir4.1 + Cx43)",
            temperature_K=310.0,
            expected_vrest_mV=(-95.0, -78.0),
            key_channels=["Kcnj10 (Kir4.1 dominant)", "Kcnk1/2 (K2P)", "Atp1a2 (strong pump)", "Gja1 (Cx43 syncytium)"],
            notes="Calibrated against cell_model.py ASTROCYTE profile (passive, hyperpolarized near E_K, strong Cx43 K+ spatial buffering).",
            config=SimulationConfig(
                name="mouse_astrocyte",
                constants=PhysicalConstants(T=310.0, cm=0.015),
                ions=IonConfig(
                    c_cell_init=(8.0, 145.0, 8.0, 145.0),
                    c_env_init=(145.0, 3.0, 140.0, 8.0),
                    Dm=(7.5e-19, 1.5e-17, 1.2e-18, 0.0),
                ),
                pump=PumpConfig(alpha_NaK=1.6e-7),
                channels=ChannelConfig(
                    enable_nav1p2=False,
                    enable_kv1p2=False,
                    enable_kir2p1=True,
                    kir2p1_max_Dm=8.0e-18,
                ),
                ecm=ECMConfig(enabled=True),
                gj=GapJunctionConfig(gj_surface=9.0e-8, gj_vthresh=30.0),
                tissue=TissueConfig(cell_radius=10.0e-6, cell_height=10.0e-6),
                solver=SolverConfig(dt=2.5e-3, total_time=1.0, substeps=4),
            ),
        )

    if name == "mouse_opc_progenitor":
        return AnimalPresetMetadata(
            preset_id="mouse_opc_progenitor",
            species="Mus musculus (BICCN Motor Cortex)",
            tissue_type="OPC-like glial progenitor (uncoupled, high R_in)",
            temperature_K=310.0,
            expected_vrest_mV=(-92.0, -68.0),
            key_channels=["Low Nav/Kdr (sub-threshold)", "Kcnj10 (low Kir4.1)", "No gap junctions"],
            notes="Calibrated against cell_model.py PROGENITOR profile (small area, high input resistance, uncoupled).",
            config=SimulationConfig(
                name="mouse_opc_progenitor",
                constants=PhysicalConstants(T=310.0, cm=0.010),
                ions=IonConfig(
                    c_cell_init=(9.0, 140.0, 9.0, 140.0),
                    c_env_init=(145.0, 3.2, 140.0, 8.2),
                    Dm=(3.0e-19, 8.0e-18, 8.0e-19, 0.0),
                ),
                pump=PumpConfig(alpha_NaK=7.0e-8),
                channels=ChannelConfig(
                    enable_nav1p2=True,
                    nav1p2_max_Dm=1.5e-18,
                    enable_kv1p2=True,
                    kv1p2_max_Dm=8.0e-18,
                    enable_kir2p1=True,
                    kir2p1_max_Dm=1.5e-18,
                ),
                ecm=ECMConfig(enabled=True),
                gj=GapJunctionConfig(enabled=False, gj_surface=0.0),
                tissue=TissueConfig(cell_radius=3.5e-6, cell_height=6.0e-6),
            ),
        )

    raise ValueError(f"Unknown animal preset: {name}")


def list_animal_presets() -> list[str]:
    return [
        "xenopus_embryo",
        "planarian_blastema",
        "axolotl_blastema",
        "mammalian_epithelium",
        "mammalian_excitable",
        "cancer_depolarized",
        "mouse_neuron_E",
        "mouse_neuron_I",
        "mouse_astrocyte",
        "mouse_opc_progenitor",
    ]


def save_preset_json(preset: AnimalPresetMetadata, path: str | Path) -> Path:
    out = Path(path)
    out.write_text(preset.model_dump_json(indent=2), encoding="utf-8")
    return out


def load_preset_json(path: str | Path) -> AnimalPresetMetadata:
    return AnimalPresetMetadata.model_validate_json(Path(path).read_text(encoding="utf-8"))
