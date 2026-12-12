"""Typed Pydantic v2 configuration schemas replacing BETSE's 1,055-line YAML monolith."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field, PositiveFloat, PositiveInt, model_validator


class PhysicalConstants(BaseModel):
    """Physical constants matching BETSE's exact SI definitions."""

    F: PositiveFloat = Field(96485.33212, description="Faraday constant [C/mol]")
    R: PositiveFloat = Field(8.314462618, description="Ideal gas constant [J/(mol·K)]")
    T: PositiveFloat = Field(310.0, description="Temperature [K]")
    cm: PositiveFloat = Field(0.022, description="Specific membrane capacitance [F/m^2]")
    tm: PositiveFloat = Field(7.5e-9, description="Membrane thickness [m]")


class IonConfig(BaseModel):
    """Default 4-ion bioelectric profile (Na+, K+, Cl-, P-) matching BETSE basic profile."""

    names: tuple[str, ...] = ("Na", "K", "Cl", "P")
    valences: tuple[float, ...] = (1.0, 1.0, -1.0, -1.0)
    # Initial intracellular concentrations [mol/m^3 == mM]
    c_cell_init: tuple[float, ...] = (10.0, 125.0, 15.0, 120.0)
    # Extracellular bath concentrations [mol/m^3 == mM]
    c_env_init: tuple[float, ...] = (145.0, 5.0, 140.0, 10.0)
    # Membrane diffusion constants Dm [m^2/s] (P- is impermeant: 0.0)
    Dm: tuple[float, ...] = (1.0e-18, 1.0e-17, 2.0e-18, 0.0)
    # Gap-junction diffusion constants D_gj [m^2/s]
    D_gj: tuple[float, ...] = (1.33e-9, 1.96e-9, 2.03e-9, 0.0)
    # Which ions are mobile across membranes/GJs
    mobile_mask: tuple[bool, ...] = (True, True, True, False)

    @model_validator(mode="after")
    def _check_lengths(self) -> "IonConfig":
        n = len(self.names)
        for field_name in ("valences", "c_cell_init", "c_env_init", "Dm", "D_gj", "mobile_mask"):
            if len(getattr(self, field_name)) != n:
                raise ValueError(f"{field_name} length must match names length ({n})")
        return self


class PumpConfig(BaseModel):
    """Na+/K+-ATPase pump parameters matching BETSE sim_toolbox.pumpNaKATP."""

    enabled: bool = True
    alpha_NaK: float = Field(1.0e-7, ge=0.0, description="Max pump rate [mol/(m^2·s)]")
    deltaGATP: float = Field(-54000.0, description="ATP hydrolysis free energy [J/mol]")
    cATP: PositiveFloat = Field(1.5, description="Intracellular ATP [mM]")
    cADP: PositiveFloat = Field(0.15, description="Intracellular ADP [mM]")
    cPi: PositiveFloat = Field(0.5, description="Intracellular Pi [mM]")
    KmNK_Na: PositiveFloat = Field(12.0, description="Na+ half-max [mM]")
    KmNK_K: PositiveFloat = Field(0.2, description="K+ half-max [mM]")
    KmNK_ATP: PositiveFloat = Field(0.5, description="ATP half-max [mM]")


class ChannelConfig(BaseModel):
    """Hodgkin-Huxley voltage-gated ion channels (BETSE vg_na.py, vg_k.py)."""

    enable_nav1p2: bool = False
    nav1p2_max_Dm: float = Field(2.0e-17, ge=0.0, description="Peak Nav1.2 Dm [m^2/s]")
    enable_kv1p2: bool = False
    kv1p2_max_Dm: float = Field(2.0e-17, ge=0.0, description="Peak Kv1.2 Dm [m^2/s]")
    enable_kir2p1: bool = False
    kir2p1_max_Dm: float = Field(5.0e-18, ge=0.0, description="Peak Kir2.1 Dm [m^2/s]")


class ECMConfig(BaseModel):
    """Extracellular Space (ECM) finite-volume and sparse Poisson coupling."""

    enabled: bool = False
    vol_ratio: PositiveFloat = Field(2.5, description="ECM-to-cell interstitial volume ratio")
    porosity: PositiveFloat = Field(0.25, description="Interstitial cross-section fraction")
    tortuosity: PositiveFloat = Field(0.5, description="ECM diffusion tortuosity factor")
    D_env: tuple[float, ...] = (1.33e-9, 1.96e-9, 2.03e-9, 1.0e-11)
    bath_relax_rate: float = Field(0.5, ge=0.0, description="Boundary bath exchange rate [1/s]")
    poisson_precision: Literal["float64", "float32"] = Field(
        "float64", description="Working precision for the ECM Poisson solve. Ion state stays float64.",
    )


class GapJunctionConfig(BaseModel):
    """Voltage-gated gap junction parameters (Harris et al. 1983, BETSE gap_junction.py)."""

    enabled: bool = True
    voltage_sensitive: bool = True
    gj_surface: float = Field(
        5.0e-8, ge=0.0, description="Fractional GJ area per membrane (BETSE default)"
    )
    gj_len: PositiveFloat = Field(26.0e-9, description="Gap junction channel length [m]")
    gj_vthresh: float = Field(15.0, description="Voltage gating threshold [mV] (BETSE default)")
    gj_min: float = Field(
        0.10, ge=0.0, le=1.0, description="Minimum fractional conductance (BETSE default)"
    )
    lamb: PositiveFloat = Field(0.0013, description="Harris rate prefactor [1/ms]")
    A1: PositiveFloat = Field(0.077, description="Opening voltage sensitivity [1/mV]")
    A2: PositiveFloat = Field(0.14, description="Closing voltage sensitivity [1/mV]")


class GRNConfig(BaseModel):
    """Optional voltage-coupled 2-gene morphogen toggle switch (compiled, zero eval())."""

    enabled: bool = False
    k_prod: float = Field(0.08, ge=0.0)
    k_deg: float = Field(0.04, ge=0.0)
    K_half: PositiveFloat = Field(0.5)
    hill_n: PositiveFloat = Field(2.0)
    v_half_mV: float = Field(-35.0, description="Vmem threshold coupling to GRN [mV]")
    v_slope_mV: PositiveFloat = Field(10.0, description="Vmem sigmoid width [mV]")
    D_morph_gj: float = Field(1.0e-10, ge=0.0, description="Intercellular morphogen GJ diffusion")


class MorphogenesisConfig(BaseModel):
    """Active vertex-model morphogenesis, Piezo1 mechanosensing, and dynamic remeshing."""

    enabled: bool = False
    # Overdamped active Voronoi/vertex mechanics
    k_spring: PositiveFloat = Field(2.0, description="Intercellular elastic stiffness (normalized)")
    k_repulsion: PositiveFloat = Field(4.0, description="Short-range steric repulsion stiffness")
    k_adhesion: float = Field(0.25, ge=0.0, description="Cortical line tension / cohesion")
    mobility: PositiveFloat = Field(0.08, description="Overdamped mechanical mobility (1/gamma)")
    mech_substeps: PositiveInt = Field(8, description="Mechanical gradient steps per morpho epoch")

    # Bioelectric -> Mechanical coupling
    vmem_swelling_gain: float = Field(
        0.22, description="Fractional preferred spacing shift per depolarized cell (Vmem > V_ref)"
    )
    vmem_ref_mV: float = Field(-45.0, description="Reference Vmem for mechanical swelling [mV]")
    galvanotaxis_mobility: float = Field(
        0.15, ge=0.0, description="Cell migration strength along bioelectric/ECM field gradient"
    )

    # Mechanical -> Bioelectric coupling (Piezo1 mechanosensitive cation channel)
    piezo_enabled: bool = True
    piezo_max_dm_scale: float = Field(
        6.0, ge=0.0, description="Max multiplicative Na+ Dm boost under tensile stretch"
    )
    piezo_strain_half: float = Field(0.12, description="Half-activation tensile strain")
    piezo_strain_slope: PositiveFloat = Field(0.06, description="Piezo1 sigmoid slope")

    # Dynamic topology: mitosis & newly formed GJ interfaces
    mitosis_enabled: bool = True
    mitosis_vmem_thresh_mV: float = Field(
        -35.0, description="Depolarization threshold enabling cell division [mV]"
    )
    mitosis_area_ratio: PositiveFloat = Field(
        1.05, description="Minimum A / A_0 ratio required for division"
    )
    max_divisions_per_epoch: PositiveInt = Field(4, description="Cap on divisions per remesh epoch")
    max_cells: PositiveInt = Field(600, description="Safety ceiling on total cell count")
    gj_new_edge_init: float = Field(0.5, ge=0.0, le=1.0, description="Initial GJ openness on new T1/mitosis edges")


class TissueConfig(BaseModel):
    """2D Voronoi/Delaunay tissue geometry specification."""

    nx: PositiveInt = Field(12, description="Grid columns before circular/hex clipping")
    ny: PositiveInt = Field(12, description="Grid rows before circular/hex clipping")
    cell_radius: PositiveFloat = Field(5.0e-6, description="Nominal cell radius [m]")
    cell_height: PositiveFloat = Field(10.0e-6, description="2D sheet thickness [m]")
    lattice: Literal["hex", "square"] = "hex"
    jitter: float = Field(0.15, ge=0.0, le=0.45, description="Voronoi seed disorder fraction")
    circular_clip: bool = True
    seed: int = 42


class SolverConfig(BaseModel):
    """Time integration, IMEX sub-stepping, and sampling settings."""

    dt: PositiveFloat = Field(5.0e-3, description="Macro timestep [s]")
    substeps: PositiveInt = Field(
        1,
        description="IMEX internal substeps per macro dt (increase for stiff Nav/Kv spikes)",
    )
    total_time: PositiveFloat = Field(5.0, description="Total simulation duration [s]")
    sample_every: PositiveInt = Field(10, description="Save state every N macro steps")
    use_imex_gj: bool = Field(True, description="Implicit Euler update for GJ & HH gates")
    clamp_c_min: PositiveFloat = Field(1.0e-9, description="Concentration floor [mM]")


class SimulationConfig(BaseModel):
    """Top-level composable simulation configuration."""

    name: str = "default_bioelectric_tissue"
    constants: PhysicalConstants = Field(default_factory=PhysicalConstants)
    ions: IonConfig = Field(default_factory=IonConfig)
    pump: PumpConfig = Field(default_factory=PumpConfig)
    channels: ChannelConfig = Field(default_factory=ChannelConfig)
    ecm: ECMConfig = Field(default_factory=ECMConfig)
    gj: GapJunctionConfig = Field(default_factory=GapJunctionConfig)
    grn: GRNConfig = Field(default_factory=GRNConfig)
    morphogenesis: MorphogenesisConfig = Field(default_factory=MorphogenesisConfig)
    tissue: TissueConfig = Field(default_factory=TissueConfig)
    solver: SolverConfig = Field(default_factory=SolverConfig)

    @classmethod
    def preset(
        cls,
        kind: Literal[
            "homeostasis",
            "dipole",
            "tumor_patch",
            "grn_pattern",
            "xenopus_embryo",
            "planarian_blastema",
            "axolotl_blastema",
            "mammalian_epithelium",
            "mammalian_excitable",
            "cancer_depolarized",
        ] = "homeostasis",
    ) -> "SimulationConfig":
        """Factory for ready-to-run biological and species presets."""
        if kind == "homeostasis":
            return cls(name="homeostasis")
        if kind == "dipole":
            return cls(
                name="anterior_posterior_dipole",
                solver=SolverConfig(dt=5.0e-3, total_time=8.0, sample_every=16),
            )
        if kind == "tumor_patch":
            return cls(
                name="depolarized_tumor_patch",
                gj=GapJunctionConfig(gj_surface=1.0e-7),
                solver=SolverConfig(dt=5.0e-3, total_time=10.0, sample_every=20),
            )
        if kind == "grn_pattern":
            return cls(
                name="voltage_coupled_grn",
                grn=GRNConfig(enabled=True),
                solver=SolverConfig(dt=5.0e-3, total_time=10.0, sample_every=20),
            )
        from betse_next.presets import get_animal_preset
        return get_animal_preset(kind).config
