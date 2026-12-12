# betse_next

**Differentiable JAX-accelerated Discrete Exterior Calculus (DEC) bioelectric tissue simulator** validated against [betsee/betse](https://github.com/betsee/betse).

## Highlights (Milestones 1–5 + Empirical M1 Patch-seq & Heterogeneous Tissues)
- **Sparse DEC Geometry (`mesh.py`, `mesh3d.py`)**: 2D Voronoi/Delaunay sheets, 2.5D curved organoid spheres & neural-plate grooves (exact cotangent Hodge star), and 3D volumetric tetrahedral/Voronoi spheroids — $O(N+E)$ memory with zero dense `np.linalg.pinv`.
- **Differentiable Bioelectric Physics (`physics.py`, `channels.py`, `ecm.py`)**: Exact BETSE GHK electrodiffusion, $\text{Na}^+/\text{K}^+$-ATPase thermodynamic pump, Harris (1983) voltage-gated gap junctions, Hodgkin–Huxley `Nav1.2`/`Kv1.2`/`Kir2.1`, matrix-free CG ECM Poisson + electrodiffusion, and IMEX sub-stepping.
- **Active Vertex-Model Morphogenesis (`morphogenesis.py`)**: Piezo1 stretch-activated $\text{Na}^+$ mechanosensing, `jax.grad` overdamped mechanical relaxation, galvanotaxis, dynamic Delaunay/Voronoi T1 neighbor-exchange remeshing, surgical wound ablation, and depolarization-gated mitosis.
- **Zero-`eval()` Compiled GRNs & Closed-Loop MPC (`grn.py`, `control.py`)**: Safe SBML XML importer + JAX-compiled Hill/$V_{\text{mem}}$-gated reaction networks with bi-directional $V_{\text{mem}} \leftrightarrow \text{GRN}$ feedback, plus `BioelectricMPC` receding-horizon control (99.4% MSE reduction under tumor-like $\text{Na}^+$ leak disturbance).
- **19 Verified Presets & Heterogeneous Neuro-Glial Syncytia (`presets.py`, `atlas_importer.py`, `heterogeneous.py`)**: 6 developmental/epithelial/cancer models, 4 mouse motor-cortex cell types (`mouse_neuron_E`, `mouse_neuron_I`, `mouse_astrocyte`, `mouse_opc_progenitor`), 9 empirical Scala et al. (*Nature* 2021) M1 Patch-seq cortical families calibrated to within $\pm 0.18\text{ mV}$, Allen/BICCN `trimmed_means.csv` importer, and homotypic/heterotypic multi-cell-type tissues on a shared ECM.
- **Interactive HTML Viewers (`viewers/`)**: 2D Voronoi, 3D WebGL Organoid/Spheroid, Active Morphogenesis, Closed-Loop MPC/GRN Studio, Heterogeneous Neuro-Glial Syncytium, and Architecture Roadmap.

## Quick Start
```bash
pip install -e ".[dev]"
pytest -v
```

## CPU and GPU benchmarks

Benchmark the same seeded epithelial solve with synchronized JAX timings:

```bash
betse-next benchmark --device cpu --sizes 100 1000 10000 50000 --out cpu.json
```

On a Linux environment with a compatible NVIDIA driver, install the CUDA 12
extra and compare both devices:

```bash
python -m pip install -e '.[cuda12]'
betse-next benchmark --device both --sizes 100 1000 10000 50000 --out cpu-gpu.json
```

The GPU request fails explicitly if JAX cannot initialize a GPU. JAX lists
NVIDIA GPU support under WSL2 as experimental. Check the target driver and GPU
against the upstream [JAX installation matrix](https://docs.jax.dev/en/latest/installation.html).

The report separates host setup, device upload, JIT compilation, first and
warmed execution, and result download. Throughput is calculated from warmed
execution with each timing synchronized to the solver output. The mixed mode
uses FP32 in the ECM Poisson solve while keeping ion concentrations, membrane
voltage and the rest of the integration in FP64. When both modes are measured,
the report includes endpoint voltage and potassium differences against FP64.
Use mixed precision in a normal ECM-enabled run with:

```bash
betse-next run --preset mammalian_epithelium --precision mixed
```

The [CPU reference run](docs/benchmarks/cpu-reference.json) covers 100 to 50,000
cells at 20 steps and three warmed repeats per mode. GPU timing and longer
validation runs require a GPU-equipped environment and the intended parameters.

## Wound Repair Lab

Start the local workbench and open the printed address in your browser.

```bash
betse-next serve-wound
```

Drag a slit or click for a circular cut, set the cut time and junction
percentage, and run the comparison. Both conditions share the same tissue
trajectory until the cut. **Find first difference** selects the first
recorded frame where any shared cell reaches the chosen difference threshold.
The difference view shows right minus left at matched cell IDs, on a symmetric
scale fixed across the run. In a cell comparison, the chart keeps both original
measurements visible.

Use **Save replay** for an offline HTML file or **Save settings** to rerun the
exact design from its seed and intervention settings.

```bash
betse-next wound-replay --experiment wound-experiment.json --out Wound-Repair-Replay.html
```

Without a settings file, the command runs the original circular-excision
example and compares intact feedback, reduced gap-junction permeability,
and disabled coupling between electrical state and mechanics.

```bash
betse-next wound-replay --out Wound-Repair-Lab.html
```

Open the generated file in a browser. It includes all solver frames and works
offline. Scrub through the cut, change the displayed field, or select a cell
to compare its voltage, extracellular potassium, or strain in both runs.
Use `--seed` or `--epochs` to rerun the experiment with a different sheet or
observation window.

Mechanical updates carry ion amounts through each geometry change. Mitosis
partitions the inventory of the parent, and excision records the removed ions.
Across an open wound, the model allows extracellular flow on long mesh
edges while blocking direct coupling between living membranes. The open-area
readout estimates coverage from cell positions and nominal radius. The study
uses an uncalibrated wound model and keeps mitosis off in the replay so that
the same surviving cells can be tracked across conditions.


## Adaptive Stepping, Streaming Zarr, QMC Surrogates & Live WebSocket Bridge

- **Adaptive Time-Stepping (`betse_next/adaptive.py`)**: JAX Richardson step-doubling IMEX (`run_adaptive_simulation`) with automatic error-controlled `dt` expansion/contraction, plus implicit stiff SciPy BDF (`run_scipy_bdf_simulation`).
- **Out-of-Core Streaming Zarr v3 (`betse_next/storage.py`)**: `StreamingZarrWriter` and `run_streaming_simulation` flush fixed-size frame blocks directly to resizable Zarr v3 arrays with bounded RAM.
- **Sobol / LHS QMC Sweeps & Neural Surrogate (`betse_next/surrogate.py`)**: `generate_qmc_samples`, `jax.vmap`-parallel `run_qmc_sweep`, and JAX-differentiable `BioelectricMLPSurrogate`.
- **Zero-Dependency Live WebSocket Bridge (`betse_next/bridge.py`, `viewers/betse_next_live_bridge.html`)**: RFC 6455 `asyncio` server (`LiveSimulationBridge`) streaming real-time JAX `SimState` frames to the browser and accepting live `pause`, `resume`, `reset`, and `perturb` commands.


## Ca2+ Waves, Chemical Synapses, XLA Adaptive Stepping, Jacobi PCG & GNN Surrogate

- **$	ext{Ca}^{2+}$ Signaling & ER/$	ext{IP}_3	ext{R}$ Waves (`betse_next/calcium.py`)**: Differentiable Li–Rinzel ER CICR, VGCC/PMCA/SERCA dynamics, gap-junctional $	ext{IP}_3$/$	ext{Ca}^{2+}$ wave propagation, and BK/SK $	ext{K}_{	ext{Ca}}$ feedback (`run_calcium_wave_simulation`).
- **Chemical Synapses on Neuro-Glial Syncytia (`betse_next/synapses.py`)**: Sparse directed AMPA, $	ext{Mg}^{2+}$-blocked NMDA, and GABA-A synapses with Tsodyks–Markram short-term plasticity (`build_cortical_synapses`, `run_neuroglial_synaptic_simulation`), leaving astrocytes/OPCs non-synaptic.
- **Pure-JAX XLA & Differentiable Adaptive Stepping (`betse_next/adaptive.py`)**: `run_jax_adaptive_simulation` (`jax.lax.while_loop`) and `jax.checkpoint`-rematerialized `run_differentiable_adaptive_scan` for reverse-mode `jax.grad` through adaptive trajectories.
- **Jacobi-Preconditioned ECM Poisson Solver (`betse_next/ecm.py`)**: Matrix-free $O(E)$ diagonal preconditioning (`solve_ecm_potential`, `solve_ecm_potential_with_stats`).
- **Mesh-Agnostic GNN Surrogate (`betse_next/surrogate.py`)**: Pure-JAX 2-layer message-passing `BioelectricGNNSurrogate` with zero-shot generalization across unseen mesh sizes/topologies and exact `jax.grad`.


## Spatial Transcriptomics, BETSE YAML, Binary WebSocket Bridge & CLI/CI

- **Spatial Transcriptomics Importer (`betse_next/spatial_importer.py`)**: Ingest real `(x, y)` coordinates, cell-type labels, and per-cell ion-channel expression from `.h5ad` (AnnData HDF5), AnnData `.zarr`, or MERFISH/Visium CSV/TSV files directly into empirical Voronoi `HeterogeneousTissue` models (`import_anndata_spatial`, `import_spatial_csv`).
- **Legacy BETSE YAML Importer (`betse_next/betse_yaml.py`)**: Safely translates Levin Lab `sim_config.yaml` files via `yaml.safe_load` into typed `SimulationConfig` objects (`import_betse_yaml`).
- **Binary `Float32Array` WebSocket Bridge (`betse_next/bridge.py`, `viewers/betse_bridge_client.js`)**: Streams compact `BTNX` binary frames (`16 + 8*N` bytes, 60 FPS at 5,000+ cells) with runtime Binary/JSON toggling, wired into the Live Bridge, 3D, Morphogenesis, and Neuro-Glial viewers.
- **CLI & GitHub Actions CI (`betse_next/cli.py`, `.github/workflows/ci.yml`)**: `betse-next list-presets | run | sweep | serve | import-yaml` plus automated Python 3.11/3.12 CI testing.


## Expanded Bioelectric Wound Lab & 387-Cluster Allen Cortex Workbench

- **Expanded Wound Bioelectric Lab (`betse_next/wound_replay.py`, `betse_next/wound_workbench.py`)**: Multi-preset selection (`mammalian_epithelium`, `planarian_blastema`, `axolotl_blastema`, `xenopus_embryo`, `cancer_depolarized`, `mammalian_excitable`), pharmacological gap-junction & Na+/K+-ATPase pump scaling, depolarization-gated mitosis toggle, coupled mechanosensitive Piezo1 → $	ext{Ca}^{2+}$ wound waves, and one-click `jax.grad` inverse-design rescue (`optimize_rescue=True`).
- **387-Cluster Allen Cortex & Emergence Workbench (`betse_next/neuroglial_workbench.py`, `betse_next/observables.py`)**: Backed directly by `trimmed_means_bioelectric.csv` (37 genes × 387 Allen clusters), coupling AMPA/NMDA/GABA-A synapses, Cx36/Cx43 gap junctions, astrocytic $	ext{Ca}^{2+}$ waves, and focal TMS-like pulses with live LFP dipole proxy, Kuramoto phase coherence $R(t)$, $V_{	ext{mem}} \leftrightarrow 	ext{Ca}^{2+}$ cross-correlation, and Lempel-Ziv Perturbation Complexity Index (PCI). Launch via `betse-next cortex-lab --port 8767`.


## Large-Scale Solvers, 2.5D Organoid Morphogenesis & Mixed-Precision Surrogates

- **Two-Level Graph-Voronoi ECM Preconditioner (`betse_next/ecm.py`)**: SPD symmetric V-cycle preconditioner (`preconditioner="two_level"`) using $O(E)$ bit-packed multi-source BFS graph-Voronoi aggregates and exact Galerkin coarse solves, cutting PCG iterations by >2x over Jacobi on 400+ cell heterogeneous tissues while preserving FP32 mixed-precision rescaling.
- **2.5D Curved Organoid Morphogenesis (`betse_next/morphogenesis3d.py`)**: Ion-conserving curved-manifold ablation (`ablate_cells_3d`, `remap_state_3d_conserving`), differentiable `jax.grad` 3D vertex relaxation with $V_\text{mem}$-coupled apical/radial folding (`relax_organoid_mechanics_3d`), and Piezo1-coupled multi-epoch organoid wound healing (`run_organoid_morphogenesis`).
- **Mixed-Precision QMC Sweeps, Native FP32 GNN & Benchmark Comparison (`betse_next/surrogate.py`, `betse_next/benchmark.py`)**: `run_qmc_sweep(..., precision="mixed")`, native `float32` training/inference in `BioelectricGNNSurrogate(dtype="float32")`, and `compare_benchmark_reports(baseline, candidate)` for CPU-vs-GPU speedup and FP32-vs-FP64 error audits.


## Portable Experiment Bundles, GitHub Pages Demos & Jupyter Widgets

- **Portable Checksummed Bundles (`betse_next/bundles.py`)**: Create versioned (`schema_version: "1.0"`) experiment directories bundling `config.json`, `trajectory.zarr`, offline `replay.html`, and SHA-256 `manifest.json` (`betse-next bundle --out ./exp_bundle --type wound`, `betse-next replay ./exp_bundle/manifest.json`).
- **GitHub Pages Demo Gallery (`.github/workflows/pages.yml`)**: Automated static site builder (`betse-next build-pages --out _site`) publishing offline JAX wound replays alongside all interactive browser viewers.
- **Jupyter `anywidget` & `_repr_html_()` Wrappers (`betse_next/widget.py`)**: Drop-in `WoundReplayWidget` and `LiveBridgeWidget` for JupyterLab/VS Code/Colab notebooks (optional `pip install -e '.[jupyter]'` for live `anywidget` traitlet sync).
