# okrates: A Modular and Extensible Kinetic Monte Carlo Framework for Continuous-Time Stochastic Simulation

[![status](https://img.shields.io/badge/status-experimental-orange)](https://github.com/vzordillo/okrates)
[![rust](https://github.com/vzordillo/okrates/actions/workflows/rust.yml/badge.svg?branch=main)](https://github.com/vzordillo/okrates/actions/workflows/rust.yml)
[![python](https://github.com/vzordillo/okrates/actions/workflows/python.yml/badge.svg?branch=main)](https://github.com/vzordillo/okrates/actions/workflows/python.yml)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

[Documentation](https://vzordillo.github.io/okrates/) · [Build the book locally](site/reference/index.md#build-this-book) · [Implement a custom model](https://vzordillo.github.io/okrates/custom-models/switch.html)

## About this repository

`okrates` is a residence-time (rejection-free) kinetic Monte Carlo (kMC) framework written in Rust, with typed Python bindings.

`okrates` is an experiment in agentic scientific software development. Code, tests, and reviews are produced by AI coding agents working under the maintainer's direction:
- [Google Antigravity](https://antigravity.google/use-cases/science/) with Google's frontier Gemini models, through Google's free access offer for scientists;
- Anthropic Claude models through [Claude Code](https://claude.com/claude-code).

<table>
  <tr>
    <td width="50%"><img src="assets/fecr-snapshot.gif" width="100%" alt="Fe-20% Cr box: Cr atoms (orange) cluster during a Monte Carlo anneal, then a single vacancy (red ring) diffuses through the alloy"></td>
    <td width="50%"><img src="assets/fecr-ris.gif" width="100%" alt="Fe-10% Cr box under irradiation: vacancies (red rings) and self-interstitial dumbbells (green) appear in pairs, migrate, recombine or are absorbed at a sink plane (pink)"></td>
  </tr>
  <tr>
    <td>Thermal ageing of Fe–20 % Cr (Martínez et al., 2012 energetics, 432 body-centered cubic (BCC) sites, 769 K): Cr atoms cluster during 400 Kawasaki Monte Carlo sweeps (Kawasaki, 1966), then a single vacancy makes 4,000 kinetic Monte Carlo jumps through the alloy.</td>
    <td>Irradiation of Fe–10 % Cr (Senninger et al., 2016; 432 BCC sites, 573 K, accelerated damage rate of 3×10⁴ displacements per atom per second (dpa/s)): Frenkel pairs (vacancy plus self-interstitial dumbbell) are created, the dumbbells migrate quickly, and the defects recombine or are absorbed at the sink plane (pink). Over 6,000 events (1.5 dpa), 560 of 588 pairs recombine and the rest reach the sink.</td>
  </tr>
</table>

## What it does

`okrates` simulates continuous-time Markov chains (CTMCs) using the rejection-free residence-time algorithm of Bortz, Kalos, and Lebowitz (1975; BKL). A model defines states, active transitions, and event rates; the engine draws the next transition with probability proportional to its rate, advances a continuous clock by an exponential waiting time, and updates only affected rates—without hardcoding a lattice, crystal geometry, or physical domain.

- **Two event catalogs, verified parity:** `DirectCatalog` recomputes all `M` rates left to right every step (`O(M)`), whereas `SumTreeCatalog` updates only the `k` slots modified by the fired event through a pairwise binary tree (`O(k log M)`). Both implement the same CTMC transition distribution and are verified to match step-by-step across the repository's parity-checked models; in IEEE-754 `f64`, positive rates below half an ULP of a running or sibling sum (with exact half-ULP ties rounded to even) may be absorbed (making `DirectCatalog` order-dependent and `SumTreeCatalog` placement-dependent across extreme rate ratios, though grouped rare subtrees remain resolvable in `SumTreeCatalog`).
- **Independent RNG streams:** Seeded ChaCha12 streams (Bernstein, 2008) separate dynamics, initial alloy placement, and Frenkel-pair creation across threads and replicas so ensemble statistics stay invariant across thread counts.
- **Compensated time & exact provenance:** `TwoSum` (Møller, 1965; Knuth, 1997) and Neumaier (1974) compensated summation preserve clock and accumulator accuracy across multi-scale rates; v2 binary checkpoints resume bit-for-bit, and `RunManifest` records SHA-256 hashes of parameters, barrier tables, and checkpoints.

## Design

Physics and state rules sit behind core traits (`Model`, `ReversibleModel`, `TransitionTopology`, `RateModel`, `Checkpointable`), decoupled from the BKL engine, random streams, compensated clock, trajectory sampler, and Rayon replica scheduler. Built-in material models and nudged elastic band (NEB) barrier-table adapters (Henkelman et al., 2000) plug into that seam, so adding a new physical system only requires implementing local transition updates and atomic rollback.

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 16, "rankSpacing": 26, "padding": 8, "curve": "basis"}, "themeVariables": {"fontSize": "15px"}}}%%
flowchart LR
    subgraph phys["Physics · per material"]
        direction TB
        builtin("Built-in models<br/>Fe–Cr · RIS · reactions · ionic · surface")
        tables("Tabulated DFT barriers<br/>NEB adapters · balance checks")
        custom("Custom model<br/>any state space")
        builtin ~~~ tables ~~~ custom
    end
    seam("Model trait seam<br/>rates · apply · undo")
    subgraph core["Core engine · shared by every model"]
        direction TB
        direct("DirectCatalog<br/>O(M) per step")
        sumtree("SumTreeCatalog<br/>O(k log M) per step")
        engine("Transactional BKL step<br/>ChaCha12 streams · TwoSum clock")
        direct ~~~ sumtree ~~~ engine
    end
    subgraph out["Outputs"]
        direction TB
        ens("Ensembles & estimators<br/>D*, L ratios, RIS, TOF")
        ckpt("Exact checkpoints<br/>bit-for-bit resume")
        prov("RunManifest<br/>SHA-256 provenance")
        ens ~~~ ckpt ~~~ prov
    end
    api(["Rust crates &<br/>typed Python"])
    phys --> seam --> core --> out --> api
    classDef physNode fill:#1f4e79,stroke:#2a78d6,stroke-width:1.5px,color:#ffffff
    classDef seamNode fill:#8c3b1a,stroke:#d95926,stroke-width:1.8px,color:#ffffff
    classDef coreNode fill:#2b303b,stroke:#787880,stroke-width:1.5px,color:#ffffff
    classDef outNode fill:#1b5245,stroke:#2a9d7c,stroke-width:1.5px,color:#ffffff
    class builtin,tables,custom physNode
    class seam seamNode
    class direct,sumtree,engine coreNode
    class ens,ckpt,prov,api outNode
    style phys fill:none,stroke:#2a78d6,stroke-width:1.2px,stroke-dasharray: 5 3
    style core fill:none,stroke:#787880,stroke-width:1.2px,stroke-dasharray: 5 3
    style out fill:none,stroke:#2a9d7c,stroke-width:1.2px,stroke-dasharray: 5 3
```

| Crate / package | Role | Key public components |
|---|---|---|
| [`okrates-core`](crates/okrates-core) | Domain-agnostic kMC engine | `Engine`, `DirectCatalog`, `SumTreeCatalog`, `Simulation`, `IncrementalSimulation`, `KmcRng`, `StreamRole`, `Clock`, `SampleGrid`, `run_ensemble`, checkpoints |
| [`okrates-models`](crates/okrates-models) | Lattices, alloy physics, and domain templates | `BccLattice`, `PeriodicLattice`, `VacancyDiffusion`, `FeCrModel` (`Martinez2012`, `TabulatedEnergetics`), `KawasakiAnnealer`, `FeCrRis` + Onsager flux-coupling and grain-boundary radiation-induced segregation (RIS) drivers, `ReactionNetwork`, `LatticeHopping`, `LatticeGas` |
| [`okrates-schema`](crates/okrates-schema) | Provenance and DFT workflow contracts | `BarrierSet` pairwise reciprocity validator (paired with `TabulatedEnergetics` complementary-record validation and explicit cycle-consistency diagnostics in `okrates-models`), `RunManifest` SHA-256 records, `pymatgen`/VASP & `AiiDA-QuantumESPRESSO` JSON adapters |
| [`okrates-python`](crates/okrates-python) + [`okrates`](python/okrates) | Typed Python bindings (`>= 3.10`, `numpy>=2.2`) | `run_fecr_diffusion`, `run_anneal`, `import_pymatgen_vasp_barriers`, `import_aiida_qe_barriers`, `RunManifest` |

## How a step works

With rates r₁ … r_M of the possible events and total rate R = Σ rᵢ, one step draws two uniform random numbers u₁ and u₂ in (0, 1). The first selects event i as the smallest index with u₁·R < r₁ + … + rᵢ. The second gives the waiting time Δt = −ln(u₂)/R. The event is applied and only the rates it changed are updated. If R = 0, nothing can happen and the run stops without drawing. A step either completes fully or leaves the simulation exactly as it was.

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 18, "rankSpacing": 34, "padding": 8, "curve": "basis"}, "themeVariables": {"fontSize": "15px"}}}%%
flowchart LR
    prep("1 · Rates r₁ … r_M<br/>total R = Σ rᵢ")
    zero{"R = 0 ?"}
    pick("2 · Select event<br/>first i with Σ rⱼ > u₁R")
    wait("3 · Wait<br/>Δt = −ln(u₂) / R")
    apply("4 · Apply & update<br/>changed rates only")
    fired(["Step::Fired<br/>commit"])
    absorbed(["Step::Absorbed<br/>no draw"])
    rollback(["Error<br/>atomic rollback"])
    prep --> zero
    zero -->|"no"| pick --> wait --> apply
    apply -->|"ok"| fired
    fired -.->|"next step"| prep
    zero -->|"yes"| absorbed
    apply -.->|"err"| rollback
    classDef stepNode fill:#1f4e79,stroke:#2a78d6,stroke-width:1.5px,color:#ffffff
    classDef gateNode fill:#8c3b1a,stroke:#d95926,stroke-width:1.8px,color:#ffffff
    classDef okNode fill:#1b5245,stroke:#2a9d7c,stroke-width:1.5px,color:#ffffff
    classDef stopNode fill:#2b303b,stroke:#787880,stroke-width:1.5px,color:#ffffff
    class prep,pick,wait,apply stepNode
    class zero gateNode
    class fired okNode
    class absorbed,rollback stopNode
```

## Getting started

Rust 1.100.0 is pinned in `rust-toolchain.toml` (`Cargo.toml` `rust-version = "1.100"`).

```console
cargo test
cargo run --example random_walk -- 42 5
```

Python ≥ 3.10, in any virtualenv or conda environment (`numpy>=2.2` is installed as a dependency):

```console
pip install maturin==1.16.0
maturin develop
python examples/python/vacancy_diffusivity.py
```

All benchmarks and scientific cases below use release builds (`cargo run --release`, `maturin develop --release`) measured on an 18-core Linux x86_64 workstation. Random sequences are bitwise reproducible across platforms, while wall-clock timings and least-significant bits of `ln`/`exp` depend on OS math libraries.

## Test cases

Each case starts with the physical model and reference check, shows the library call pattern (`code -> command -> printed data`), and summarizes the quantitative comparison.

| Case | System & domain | Reference / check | Driver |
|---:|---|---|---|
| **1** | Single vacancy random walk in BCC | Exact diffusivity D = r a² | [`vacancy_msd.rs`](crates/okrates-models/examples/vacancy_msd.rs) |
| **2** | Vacancy diffusion in Fe–Cr alloys | Martínez et al. (2012) Table II & Fig. 4 (D<sup>∗</sup><sub>Cr</sub> / D<sup>∗</sup><sub>Fe</sub>) | [`fecr_martinez_comparison.py`](examples/python/fecr_martinez_comparison.py) |
| **3a** | Fe–Cr ⟨110⟩ dumbbell bulk transport | Senninger et al. (2016) Figs. 3–4 (H<sub>I</sub><sup>mig</sup>, D<sub>I</sub>, Onsager T<sup>∗</sup>) | [`fecr_ris_transport.rs`](crates/okrates-models/examples/fecr_ris_transport.rs) |
| **3b** | Fe–Cr grain-boundary RIS (`573–873 K`) | Senninger et al. (2016) Sec. 4.3, S<sub>Cr</sub><sup>tot</sup> & T<sup>∗</sup> crossover map | [`fecr_ris_segregation.rs`](crates/okrates-models/examples/fecr_ris_segregation.rs) |
| **4** | Well-mixed Michaelis–Menten enzyme kinetics | Gillespie (1976, 1977) mass action & moiety conservation | [`reaction_network.rs`](crates/okrates-models/examples/reaction_network.rs) |
| **5** | Multi-ion site-exclusion diffusion (simple cubic, FCC, 2D) | Exact single-ion D<sub>0</sub> = Γ a² (Haven ratio H<sub>R</sub> = 1) & finite-θ blocking | [`ionic_diffusion.rs`](crates/okrates-models/examples/ionic_diffusion.rs) |
| **6** | Surface lattice-gas CO oxidation | Langmuir–Hinshelwood CO₂ turnover frequency (TOF), coverages & detailed balance | [`surface_catalysis.rs`](crates/okrates-models/examples/surface_catalysis.rs) |

### 1. Single-vacancy random walk in BCC

**What it tests.** An uncorrelated vacancy on a BCC lattice jumping to each of its 8 nearest neighbours at rate r = ν exp(−E<sub>m</sub> / k<sub>B</sub>T) (illustrative values ν = 10¹³ s⁻¹, E<sub>m</sub> = 0.65 eV, T = 800 K, a = 2.8665 Å) has exact diffusivity D<sub>theory</sub> = ⟨R²⟩ / (6t) = r a².

**Code, command, and output:**

```rust
let rate = jump_rate(1e13, 0.65, 800.0)?;
let t_end = 1000.0 / (8.0 * rate);
let lattice = BccLattice::new([4, 4, 4])?;
let replicas = run_ensemble(20261117, 2000, |ctx| {
    let model = VacancyDiffusion::new(lattice.clone(), rate);
    let state = model.initial_state(0).expect("site 0 is valid");
    let mut sim = Simulation::with_rng(model, state, ctx.rng(StreamRole::Dynamics));
    // Advance across uniform sample times up to t_end and fit R^2 / (6 * t).
});
```

```bash
cargo run --release -p okrates-models --example vacancy_msd
```

```text
D_theory = 6.605171778304e-11 m^2/s
d_hat = 6.602991299584e-11 m^2/s
se = 1.018090093031e-12 m^2/s
z_score_vs_theory = -0.021417345428
runs = 2000
```

**Result.** Across `2,000` independent runs (~`1,000` jumps each), `d_hat` agrees with `r a²` within `0.02` standard errors.

<table>
  <tr>
    <td width="50%"><img src="assets/vacancy-walk.gif" width="100%" alt="4x4x4 BCC single vacancy (red ring) taking 90 jumps at 800 K with a fading 12-hop trail"></td>
    <td width="50%"><img src="assets/vacancy-msd.svg" width="100%" alt="Mean squared displacement of one vacancy against time, 200 runs, following the exact line 6 r a squared t"></td>
  </tr>
  <tr>
    <td>Single vacancy (red) walking <code>90</code> jumps (<code>14.16 ns</code>, <code>R² / a² = 70.0</code>) on a <code>4×4×4</code> BCC box at <code>800 K</code> with a fading 12-hop trail (<code>VacancyDiffusion</code>).</td>
    <td>Ensemble mean squared displacement (<code>200</code> runs) tracking the exact analytic line <code>6 r a² t</code>.</td>
  </tr>
</table>

### 2. Vacancy diffusion in Fe–Cr alloys

**What it tests.** Reproduces the atomistic Fe–Cr vacancy model of Martínez et al. (*Phys. Rev. B* **86**, 224109, 2012) with concentration-dependent pair mixing Ω(x, T) from Levesque et al. (*Phys. Rev. B* **84**, 184205, 2011).

**Implementation choices** ([`fecr_martinez.rs`](crates/okrates-models/src/fecr_martinez.rs)):
- Uses the Table I pair sign (`+2H/11`) consistent with the paper's defining equation (reproducing Table II barriers to `0.005 eV`, whereas the flipped printed sign shifts them by `~0.06 eV`).
- Computes local composition around each first- and second-nearest-neighbor (1NN/2NN) bond and refits vacancy saddle terms at run temperature `T`.
- Runs pre-dynamics Kawasaki (1966) / Metropolis (1953) annealing while tracking 1NN Warren–Cowley short-range order α₁ (Cowley, 1950; Warren, 1969).
- Applies `BarrierFloorPolicy::SymmetricFloor` (ΔE<sub>act</sub> = max(ΔE<sub>raw</sub>, 0, ΔE)) so exact detailed balance holds if raw pair barriers turn slightly negative at high Cr; this rule does not fire in the dilute comparison below.

**Code, command, and output** (Python API after `maturin develop --release`):

```python
import okrates

result = okrates.run_fecr_diffusion(
    lattice=okrates.LatticeConfig(cells=(4, 4, 4), lattice_parameter_m=2.8665e-10),
    energetics=okrates.Martinez2012Config(barrier_policy="symmetric_floor"),
    cr_count=25,
    temperature_k=800.0,
    sampling=okrates.SamplingConfig(t_end=5e-8, sample_count=20, fit_method="windowed_ols"),
    anneal=okrates.AnnealConfig(sweeps=50),
    runs=16,
    seed=2026,
)
print(f"D*_Cr = {result.D_Cr:.3e} +/- {result.D_Cr_se:.1e} m^2/s")
print(f"D*_Fe = {result.D_Fe:.3e} +/- {result.D_Fe_se:.1e} m^2/s")
```

```text
D*_Cr = 1.118e-11 +/- 6.0e-13 m^2/s
D*_Fe = 2.364e-12 +/- 7.6e-14 m^2/s
```

To verify all 20 Table II migration barriers and run the full 432-site Fig. 4 tracer diffusivity sweep (~`6 min` on 18 cores for the 4 dilute points):

```bash
cargo test --locked -p okrates-models --test fecr_martinez
python examples/python/fecr_martinez_comparison.py 1e6 64 4
```

**Result.** Nineteen of 20 Table II barriers match within `0.005 eV` (H5 in Cr differs by `0.0052 eV`). In dilute alloys (`2 Cr` in `431` atoms, `64` replicas, `1e6` jumps/replica), D<sup>∗</sup><sub>Cr</sub> / D<sup>∗</sup><sub>Fe</sub> agrees with the values read from Fig. 4 (`~±7%` log-axis digitization uncertainty) within `1.2 SE` (table row deviations `0.24–1.14 SE`, using paired delete-1 jackknife standard errors `DiffusionResult.D_Cr_over_D_Fe_se` and `DiffusionResult.f_se` following Quenouille, 1949, 1956 and Tukey, 1958), and the vacancy correlation factor f<sub>kMC</sub> = N D<sup>∗</sup><sub>Fe</sub> / Γ<sub>0</sub> sits at `0.728`–`0.736` against the finite-box equal-energy factor `0.7286 ± 0.0026` (`f₀ = 0.72722` in infinite BCC; Compaan & Haven, 1956):

| 1000 / T (K⁻¹) | T (K) | f<sub>kMC</sub> | D<sup>∗</sup><sub>Cr</sub> / D<sup>∗</sup><sub>Fe</sub> (`okrates`) | D<sup>∗</sup><sub>Cr</sub> / D<sup>∗</sup><sub>Fe</sub> (Martínez Fig. 4) |
|---:|---:|---:|---:|---:|
| 1.0 | 1000.0 | 0.7277 | `1.97 ± 0.10` | 2.03 |
| 1.1 | 909.1 | 0.7365 | `2.08 ± 0.15` | 2.12 |
| 1.2 | 833.3 | 0.7347 | `2.08 ± 0.11` | 2.21 |
| 1.3 | 769.2 | 0.7302 | `2.35 ± 0.15` | 2.31 |

<p align="center"><img src="assets/fecr-arrhenius.svg" width="640" alt="Tracer diffusivities of Cr and Fe against 1000/T on a log axis; Cr is about twice Fe at every temperature"></p>

<p align="center"><em>Tracer diffusivity Arrhenius sweep in Fe–Cr (<code>6×6×6</code> BCC supercell, <code>4</code> Cr atoms, <code>a = 2.8665 Å</code>, <code>128</code> runs/point, <code>700–1100 K</code>). See <a href="#about-this-repository"><code>fecr-snapshot.gif</code></a> at the top of the README for a 3D <code>Fe–20%Cr</code> Kawasaki anneal and vacancy-walk animation.</em></p>

### 3. Self-interstitials, Onsager transport, and grain-boundary RIS in Fe–Cr

**What it tests.** Extends the Martínez (2012) vacancy alloy model to radiation-induced segregation (RIS) following Senninger et al. (*Acta Mater.* **103**, 1–11, 2016):

- **⟨110⟩ dumbbell migration:** Dumbbells migrate by Johnson's 60° rotation–translation jump (Johnson, 1964; Fu et al., 2004), splitting transition weight `0.5` across the two final orientations per jump branch.
- **Minimax parameter reconstruction (`senninger2016_r1`):** Because the original 21 dumbbell/saddle interaction coefficients are unpublished, [`fecr_ris.rs`](crates/okrates-models/src/fecr_ris.rs) reconstructs them by minimax fit to Senninger Table 2 and the pure-Fe (`0.34 eV`), mixed Fe–Cr (`0.23 eV`), Cr–Cr (`0.05 eV`), and maximum 1-Cr (`0.440 eV`) barriers. Twelve of the 14 Table 2 Fe-matrix binding energies agree within `0.0086 eV` (Table 2 itself breaks one internal linear identity by `0.069 eV`), the median of 22 single-Cr barriers is `0.336 eV` (vs `0.337–0.340 eV` read from Fig. 2), and saddle terms are refitted at run temperature `T` under `SymmetricFloor`.
- **Irradiation & planar sink:** Electron-like Frenkel pairs are created at box-average damage rate K<sub>0</sub> (dpa/s) by displacing an interstitial along a straight 10-step ⟨111⟩ chain whose 11 sites exclude sink planes (giving `0` point-defect births on the sink plane `d = 0`, `0.5×` interior birth rate on `1 ≤ |d| ≤ 10`, and `N_x / (N_x − 11)` interior renormalization on `|d| ≥ 11` for `N_x ≥ 22`), recombine spontaneously within neighbour shells 1–4, and absorb at a `(100)` sink plane using a fixed-capacity defect pool compatible with `SumTreeCatalog`.

#### 3a. Bulk single-defect transport and Onsager flux crossover

**Code, command, and output** ([`fecr_ris_transport.rs`](crates/okrates-models/examples/fecr_ris_transport.rs)):

```rust
let model = FeCrRis::new(FeCrRisParams {
    cells: [16, 16, 8],
    sink_planes: Vec::new(),
    temperature_k: 650.0,
    k0_dpa_per_s: 0.0,
    capacity: 1,
    dumbbell: DumbbellParams::senninger2016_r1(),
})?;
let cfg = RisTransportConfig::windowed(1e-8, 1e-7, 16, 2.8665e-10);
let runs = run_ris_transport(&model, DefectKind::Dumbbell, 205, 2026, 32, &cfg)?;
let summary = summarize_ris_transport(&runs, DefectKind::Dumbbell, 4096, 205)?;
```

```bash
cargo run --release -p okrates-models --example fecr_ris_transport -- --defect dumbbell --temperature 650 --cr-count 205 --runs 32 --t-equil 1e-8 --t-end 1e-7 --samples 16 --seed 2026 --cells 16 16 8
```

```text
d_defect=9.523198441686e-9
d_defect_se=3.121656791693e-9
l_cr_d_over_l_fe_d=2.936104455629e-1
l_cr_d_over_l_fe_d_se=6.602174564700e-2
d_cr_over_d_fe=5.574301727468e0
mean_jumps=262481.281250
wall_s=3.9977
```

**Result (100-point `400–1200 K` sweep, `[16, 16, 8]`, `64–96` replicas/point).** With the `0.5` final-orientation jump split (`z_eff = 4`) of Senninger Eq. (3), dilute interstitial diffusivity D<sub>I</sub> (`0.25% Cr`) matches the Senninger Fig. 3 level across `400–1200 K` (`D_I / Fig.3 = 0.91–1.24`), while the independent migration enthalpy H<sub>I</sub><sup>mig</sup> and Onsager flux-coupling ratio crossover T<sup>∗</sup> (L<sub>Cr,I</sub> / L<sub>Fe,I</sub> = L<sub>Cr,V</sub> / L<sub>Fe,V</sub>) track composition as follows:

| Composition | H<sub>I</sub><sup>mig</sup> (`okrates`, eV) | H<sub>I</sub><sup>mig</sup> (Senninger, eV) | Bulk Onsager T<sup>∗</sup> (`okrates`, K) | Onsager T<sup>∗</sup> (Senninger Fig. 4, K) |
|---:|---:|---:|---:|---:|
| `0.25% Cr` | `0.338 ± 0.005` | `0.34` | not resolved (`\|z\| < 1.7` at `400–573`; `≥ 0` to `1200`) | `555` |
| `5.0% Cr` | `0.296 ± 0.007` | `0.29` | `880–949` (`68%` CI; `\|z\| < 1` over `950–1200`, point `~914`) | `885` |
| `10.0% Cr` | `0.268 ± 0.008` | `0.27` | `768` (`68%` CI `730–910`) | `815` |
| `15.0% Cr` | `0.312 ± 0.007` | `0.25` | depletion everywhere (`< 400`) | depletion everywhere (`< 400`) |

At `15% Cr`, three model differences remain candidate contributors to the `+0.062 eV` migration-energy offset (and the `1.26–2.05×` D<sub>I</sub> elevation above Fig. 3): unpublished multi-Cr saddle interactions unconstrained beyond 1-Cr Fig. 2, dumbbell interaction parameters fitted at 0 K (only the four saddle interactions are refitted at run temperature) combined with a temperature-dependent lattice `g(T)` without defect vibrational entropy, and un-annealed random initial Cr placement without equilibrium short-range order.

<table>
  <tr>
    <td width="50%"><img src="assets/fecr-dumbbell.gif" width="100%" alt="6x6x6 BCC Fe-10% Cr box with a single <110> self-interstitial dumbbell (green) converting between Fe-Fe and Fe-Cr and dragging Cr atoms at 650 K"></td>
    <td width="50%"><img src="assets/fecr-ris-onsager.svg" width="100%" alt="Fe-10% Cr Onsager coupling ratios L_CrI/L_FeI and L_CrV/L_FeV from 400 to 1200 K crossing at T* = 768 K"></td>
  </tr>
  <tr>
    <td>Single <code>⟨110⟩</code> dumbbell (<code>FeCrRis</code>, <code>Fe–10%Cr</code>, <code>432</code> sites, <code>650 K</code>) executing <code>110</code> Johnson 60° rotation–translation jumps (<code>88</code> mixed <code>Fe–Cr</code> frames, <code>99</code> Cr moves).</td>
    <td><code>Fe–10%Cr</code> bulk Onsager flux ratios L<sub>Cr,I</sub> / L<sub>Fe,I</sub> and L<sub>Cr,V</sub> / L<sub>Fe,V</sub> across <code>400–1200 K</code>, crossing at T<sup>∗</sup> = <code>768 K</code>.</td>
  </tr>
</table>

#### 3b. Grain-boundary RIS kinetics and `573–873 K` crossover map

**Ensemble grain-boundary driver** ([`fecr_ris_segregation.rs`](crates/okrates-models/examples/fecr_ris_segregation.rs)):

```rust
let model = FeCrRis::new(FeCrRisParams {
    cells: [32, 8, 8],
    sink_planes: vec![0],
    temperature_k: 573.0,
    k0_dpa_per_s: 1e-5,
    capacity: 1024,
    dumbbell: DumbbellParams::senninger2016_r1(),
})?;
let cfg = RisSegregationConfig::uniform(205, 0.15, 30, 0.075, 24, 16, 20265100)?;
let summary = summarize_ris_segregation(&run_ris_segregation(&model, &cfg)?)?;
```

```bash
cargo run --release -p okrates-models --example fecr_ris_segregation -- --cells 32 8 8 --temperature 573 --k0 1e-5 --cr-frac 0.05 --dpa-end 0.15 --steady-start-dpa 0.075 --capacity 1024 --runs 16 --samples 30 --seed 20265100
```

```text
c_cr_gb_final=8.300781250000e-2
c_cr_bulk_final=4.153262867647e-2
s_cr_tot_nm_final=8.867585627166e-2
s_cr_tot_nm_final_se=8.469049768489e-3
phi_rel_s_cr_tot=8.023830930648e-2
wall_s=6.6566
```

**Single-replica defect-bookkeeping pilot** ([`fecr_ris_pilot.rs`](crates/okrates-models/examples/fecr_ris_pilot.rs)):

```bash
cargo run --release -p okrates-models --example fecr_ris_pilot -- --temperature 600 --k0 1e-3 --dpa-end 1e-2 --capacity 4096 --seed 1 --cells 32 8 8
```

```text
box=[32, 8, 8] sites=4096 cr=410 T=600 K0=1e-3 dpa_end=1e-2 P=4096 seed=1
final steps=91196 t=1.006787e1 dose=1.006787e-2 V=1 I=1 V_peak=1 I_peak=1 V_mean=0.0000 I_mean=0.0000 created=35 recombined=22 absorbed_V=12 absorbed_I=12 borrowed_fe=0 creation_attempts=40 floored_dumbbell=4440 floored_vacancy=2 us_per_step=8.57
```

**Result (36-point `[32, 8, 8]` `573–873 K`, `1e-7..1e-3 dpa/s` extension map to `0.15 dpa`).** Senninger's Cr/Fe concentration-ratio excess S<sub>Cr</sub><sup>tot</sup> (integrated across `(100)` planes, in nm; multiplying by bulk Fe density ρ<sub>Fe,bulk</sub> approximates Fe-referenced Gibbsian areal excess under uniform planar Fe density, whereas `ρ_site · S_Cr^lin` gives atomic-fraction-based areal excess under uniform planar atom density) captures the transition from Cr enrichment at low Cr and low `T` to net Cr depletion at higher Cr and `T`:

| Nominal Cr | S<sub>Cr</sub><sup>tot</sup> at `573 K` (nm) | S<sub>Cr</sub><sup>tot</sup> at `873 K` (nm) | GB T<sup>∗</sup> (S<sub>Cr</sub><sup>tot</sup> = 0) (`K₀ = 1e-7..1e-3 dpa/s`) | Behaviour vs. Onsager baseline |
|---:|---:|---:|---:|---|
| `5%` | `+0.0887..+0.1064` | `+0.0156..+0.0463` | `> 873 K` | Enriching across the full grid; consistent with `5% Cr` Onsager `880–949 K` |
| `9%` | `+0.1189..+0.1398` | `+0.0023..+0.0198` (`-0.0004` at `773 K, 1e-5`) | statistical zero over `773–873 K` (5-plane near-GB crossing `840–860 K`) | Consistent with `10% Cr` Onsager T<sup>∗</sup> = `768 K` |
| `12%` | `+0.0537..+0.0726` | `-0.0506..-0.0850` | `691 ± 23 K` (`1e-7`), `661 ± 18 K` (`1e-5`), `653–790 K` `68%` CI (`1e-3`, statistical zero over `673–773 K`) | Clean enrichment-to-depletion inversion between `10%` and `15% Cr` |

<p align="center"><img src="assets/fecr-ris-segregation.svg" width="640" alt="Gibbsian Cr excess S_Cr_tot versus temperature for 5, 9, and 12% Cr at 1e-7 dpa/s and 0.15 dpa showing crossover from enrichment to depletion"></p>

<p align="center"><em>See <a href="#about-this-repository"><code>fecr-ris.gif</code></a> at the top of the README for 3D <code>Fe–10%Cr</code> Frenkel-pair creation, dumbbell migration, recombination, and sink absorption.</em></p>

- **Senninger Fig. 7 reference check (`Fe–9%Cr`, `563 K`, `1e-6 dpa/s`, `0.20 dpa`):** Yields S<sub>Cr</sub><sup>tot</sup> = `+0.1291 ± 0.0121 nm` (exponential relaxation dose φ<sub>rel</sub> = `0.1474 dpa`, `24.3 s`), reproducing strong near-GB Cr enrichment at the condition where Senninger Fig. 7 observes local radiation-induced α′ precipitation (RIP) near the sink (discrete precipitate nucleation is not directly resolved here).
- **Near-GB profile shape & reservoir rule:** Because single-plane sink exchange at `d = 0` lets fast Cr–vacancy exchange transfer Cr back one plane, dumbbell-dragged Cr peaks on `|d| = 1, 2` (`0.105–0.142` at `9–12% Cr`) while `d = 0` sits at `0.050–0.088`. Integrated excess S<sub>Cr</sub><sup>tot</sup>—not `d = 0` alone—measures total segregation.
- **Production-box scaling (`[128, 32, 32]`, `673 K`, `1e-5 dpa/s`, `1e-3 dpa`, `4` replicas):** Compared to the `[32, 8, 8]` `0.15 dpa` sweep, combining `4×` wider sink spacing (`W = 36.69 nm` vs `9.17 nm`) with `16×` larger `(100)` cross-section (`32×32` vs `8×8`) lowers periodic-tube recombination (`35.6–35.9%` vs `56.2–58.8%`) and raises `v_bulk` by `19–28×` (`47.8–182.9 s` per `1e-3 dpa` across `5–12% Cr`); at fixed `8×8` area and matched `0.02 dpa` (`12% Cr`, `16` replicas), `4×` slab widening alone (`[128, 8, 8]`) raises `v_bulk` `4.5×` (`4.02e-13 → 1.82e-12`, recombination `60.9% → 84.9%`), whereas widening `W` at `32×32` area (`[128, 32, 32] → [180, 32, 32]`, `W = 36.69 → 51.60 nm`, `650 K, 1e-6 dpa/s, 1e-3 dpa`) follows `W²` sink-loss scaling (`2.03×` vs `1.98×`).
- **Literature & experimental context:** Trends match Senninger et al. (2016) and are qualitatively consistent with grain-boundary Cr measurements in proton- and Fe-ion-irradiated ferritic–martensitic steels (T91, HT9, HCM12A), where Cr enrichment gives way to depletion as temperature rises (Was et al., 2011; Wharry et al., 2012; Wharry & Was, 2014). Quantitative offsets remain expected: those are multi-component commercial steels whose measured profiles keep evolving above 1 dpa as the microstructure changes (Senninger et al., 2016), whereas this model is binary Fe–Cr with electron-like Frenkel pairs to `0.15–0.20 dpa`.

### 4. Well-mixed chemical reaction network (Michaelis–Menten kinetics)

**What it tests.** General non-spatial stochastic mass-action kinetics following Gillespie (1976, 1977), demonstrated on enzyme catalysis `E + S ⇌ ES → E + P` with exact conserved moieties (`E + ES = E₀`, `S + ES + P = S₀`) in [`reaction_network.rs`](crates/okrates-models/src/reaction_network.rs).

**Code, command, and output** ([`examples/reaction_network.rs`](crates/okrates-models/examples/reaction_network.rs)):

```rust
let channels = vec![
    ReactionChannel::new(vec![(0, 1), (1, 1)], vec![(2, 1)], 0.02).with_reverse(1),
    ReactionChannel::new(vec![(2, 1)], vec![(0, 1), (1, 1)], 0.5).with_reverse(0),
    ReactionChannel::new(vec![(2, 1)], vec![(0, 1), (3, 1)], 0.4),
];
let model = ReactionNetwork::new(4, channels)?
    .with_conservation_laws(vec![vec![1, 0, 1, 0], vec![0, 1, 1, 1]])?;
let init = model.initial_state(vec![20, 80, 0, 0])?;
```

```bash
cargo run --release -p okrates-models --example reaction_network -- --e0 20 --s0 80 --k-bind 0.02 --k-unbind 0.5 --k-cat 0.4 --t-end 15.0 --runs 64 --seed 42
```

```text
species = [E, S, ES, P]
initial = [20, 80, 0, 0] k_bind = 0.02 k_unbind = 0.5 k_cat = 0.4
t_end = 15 runs = 64 seed = 42
mean_counts = [13.656250, 18.718750, 6.343750, 54.937500]
mean_firings = [130.781250, 69.500000, 54.937500] mean_steps = 255.218750
conservation = verified
```

**Result.** Mean endpoint counts obey exact stoichiometry (`E + ES = 20.0`, `S + ES + P = 80.0`) and discrete reaction counts (`130.78 - 69.50 - 54.94 = 6.34 = ES`). Exact small-system distributions are verified against matrix-exponential CTMC solutions in `crates/okrates-models/tests/reaction_network.rs`.

<p align="center"><img src="assets/reaction-network-mm.svg" width="640" alt="Mean Michaelis-Menten species counts S, P, free E, and complex ES versus time over 64 replicas"></p>

### 5. Multi-ion site-exclusion diffusion on non-BCC crystals

**What it tests.** Multi-ion hopping with site exclusion and symmetric kinetically resolved activation (KRA) barriers on general periodic lattices (`PeriodicLattice` for simple cubic, face-centered cubic (FCC), 2D square, or arbitrary unit cells in [`lattice_hopping.rs`](crates/okrates-models/src/lattice_hopping.rs)). On FCC (`a = 4.0 Å`, jump rate `Γ = 10¹⁰ s⁻¹`), a single ion gives D<sub>0</sub> = Γ a² = `1.600 × 10⁻⁹ m²/s` and Haven ratio (tracer-to-collective mobility ratio) H<sub>R</sub> = D<sub>tracer</sub> / D<sub>collective</sub> = `1`, while crowded sublattices exhibit correlated blocking (H<sub>R</sub> < `1`).

**Code** ([`ionic_diffusion.rs`](crates/okrates-models/examples/ionic_diffusion.rs)):

```rust
let lattice = PeriodicLattice::fcc([4, 4, 4], 4.0e-10)?;
let model = LatticeHopping::homogeneous(lattice, 1e10)?;
let grid = SampleGrid::from_origin(1e-8, 1)?;
let outcomes = run_ensemble(42, runs, |ctx| {
    let mut init_rng = ctx.rng(StreamRole::InitialState);
    let init = model.random_state_with_rng(ions, &mut init_rng)?;
    let mut sim = IncrementalSimulation::with_rng(model.clone(), init, ctx.rng(StreamRole::Dynamics))?;
    sample_trajectory(&mut sim, &grid, None, AbsorptionPolicy::HoldFinal, |m, st| {
        m.check_invariants(st)?;
        Ok((st.mean_tracer_msd_m2(m.lattice()), st.collective_msd_m2(m.lattice())))
    })
});
```

**Single-ion exact limit (`ions = 1`, `runs = 256`):**

```bash
cargo run --release -p okrates-models --example ionic_diffusion -- --lattice fcc --cells 4 4 4 --ions 1 --rate 1e10 --lattice-a 4.0e-10 --t-end 1e-8 --runs 256 --seed 42
```

```text
lattice = fcc dim = 3 cells = [4, 4, 4] sites = 256 ions = 1 theta = 0.003906
D_tracer_m2_s = 1.603682291667e-9 D_collective_m2_s = 1.603682291667e-9 H_R = 1.000000 mean_steps = 1199.558594
invariants = verified
```

**Quarter-filling site exclusion (`ions = 64`, θ = 0.25, `runs = 64`):**

```bash
cargo run --release -p okrates-models --example ionic_diffusion -- --lattice fcc --cells 4 4 4 --ions 64 --rate 1e10 --lattice-a 4.0e-10 --t-end 1e-8 --runs 64 --seed 42
```

```text
lattice = fcc dim = 3 cells = [4, 4, 4] sites = 256 ions = 64 theta = 0.250000
D_tracer_m2_s = 1.149095377604e-9 D_collective_m2_s = 1.252417643229e-9 H_R = 0.917502 mean_steps = 57804.187500
invariants = verified
```

**Result.** Single-ion FCC transport recovers D<sub>0</sub> = `1.600 × 10⁻⁹ m²/s` (`1.604e-9`, H<sub>R</sub> = `1.000000`), while `θ = 0.25` lowers tracer diffusivity relative to collective diffusion (H<sub>R</sub> = `0.917502`) with all exclusion invariants verified. Across a full concentration sweep (`256` replicas/point, `N = 1..224` ions), D<sub>collective</sub> / D<sub>0</sub> closely follows `1 − θ` while H<sub>R</sub> decreases smoothly toward `~0.79` near full occupancy.

<table>
  <tr>
    <td width="50%"><img src="assets/ionic-diffusion-fcc.gif" width="100%" alt="4x4x4 FCC lattice with 64 excluded ions (63 blue, 1 highlighted orange tracer with trail) over 1200 bulk steps"></td>
    <td width="50%"><img src="assets/ionic-diffusion-fcc.svg" width="100%" alt="Normalized collective and tracer diffusivities and Haven ratio H_R versus FCC site occupancy theta from 256-run ensembles"></td>
  </tr>
  <tr>
    <td><code>64</code> excluded ions (<code>θ = 0.25</code>) diffusing on a <code>4×4×4</code> FCC lattice (<code>1,200</code> steps, <code>0.200 ns</code>) with one highlighted tracer ion (orange) and its trail (<code>R² / a² = 35.5</code>).</td>
    <td>Normalized collective and tracer diffusivities and Haven ratio H<sub>R</sub> versus FCC occupancy <code>θ</code> (<code>256</code> runs/point).</td>
  </tr>
</table>

### 6. Surface lattice-gas catalysis (Langmuir–Hinshelwood CO oxidation)

**What it tests.** Multi-species surface kMC ([`lattice_gas.rs`](crates/okrates-models/src/lattice_gas.rs)) on a 2D square surface combining unimolecular CO adsorption/desorption (`SingleSiteRule`), dissociative O₂ adsorption / associative desorption, surface diffusion, and `CO* + O* -> CO2(g) + 2*` reaction (`PairRule`) modulated by symmetric Boltzmann lateral pair interactions (`LatticeGasEnergetics`). Grand-canonical detailed balance and competitive Langmuir isotherms are verified in `crates/okrates-models/tests/lattice_gas.rs`.

**Code, command, and output** ([`surface_catalysis.rs`](crates/okrates-models/examples/surface_catalysis.rs)):

```rust
let lattice = PeriodicLattice::square_2d([8, 8], 2.8e-10)?;
let single_rules = vec![
    SingleSiteRule::adsorption(0, 1.0, 12.0)?,
    SingleSiteRule::desorption(0, 3.5)?,
];
let pair_rules = vec![
    PairRule::dissociative_adsorption(1, 1, 1.0, 18.0)?,
    PairRule::associative_desorption(1, 1, 1.5)?,
    PairRule::diffusion(0, 25.0)?,
    PairRule::diffusion(1, 8.0)?,
    PairRule::reaction((Some(0), Some(1)), (None, None), 40.0)?,
];
let ener = LatticeGasEnergetics {
    temperature_k: 550.0,
    site_energies_ev: vec![-0.05, -0.02],
    pair_interactions_ev: vec![0.04, -0.02, -0.02, 0.06],
};
let model = LatticeGas::new(lattice, 2, single_rules, pair_rules, Some(ener))?;
```

```bash
cargo run --release -p okrates-models --example surface_catalysis -- 19 32 0.5 8 8 1.0 1.0
```

```text
surface = square2d cells = [8, 8] sites = 64 T = 550 p_CO = 1 p_O2 = 1
t_end = 0.5 runs = 32 seed = 19
mean_theta_CO = 0.257324 mean_theta_O = 0.305176 mean_theta_empty = 0.437500
mean_tof_per_site_hz = 7.809570 mean_co2_events = 249.906250 mean_steps = 1151.375000
conservation = verified
```

**Result.** Over 32 replicas started from an empty `8×8` catalyst surface (p<sub>CO</sub> = p<sub>O₂</sub> = `1 bar`, `550 K`, `t_end = 0.5 s`), endpoint coverages reach θ<sub>CO</sub> = `0.2573`, θ<sub>O</sub> = `0.3052`, θ<sub>empty</sub> = `0.4375` with cumulative `[0, t_end]` CO₂ turnover frequency (TOF) `7.810 s⁻¹ site⁻¹` and exact surface stoichiometry verified at every sample. Varying p<sub>CO</sub> from `0.1` to `16 bar` at fixed p<sub>O₂</sub> = `1 bar` (`t_end = 0.5 s`) recovers the classic Langmuir–Hinshelwood reactivity peak (`10.94 s⁻¹ site⁻¹` around p<sub>CO</sub> = `5 bar`) followed by CO poisoning (θ<sub>CO</sub> = `0.839`, TOF = `4.03 s⁻¹ site⁻¹` at `16 bar`).

<table>
  <tr>
    <td width="50%"><img src="assets/surface-catalysis-co.gif" width="100%" alt="8x8 square catalyst surface at 550 K and p_CO = 5 bar showing CO* (orange), O* (cyan), and green CO2 reaction flashes"></td>
    <td width="50%"><img src="assets/surface-catalysis-co.svg" width="100%" alt="CO and O coverages and CO2 turnover frequency versus CO partial pressure at p_O2 = 1 bar and 550 K showing the Langmuir-Hinshelwood volcano peak"></td>
  </tr>
  <tr>
    <td><code>8×8</code> square catalyst surface (<code>550 K</code>, p<sub>CO</sub> = <code>5 bar</code>, p<sub>O₂</sub> = <code>1 bar</code>) showing <code>CO*</code> (orange), <code>O*</code> (cyan), and green <code>CO* + O* → CO₂(g) + 2*</code> reaction flashes (<code>120</code> reactions over <code>0.16 s</code>).</td>
    <td>Endpoint coverages (θ<sub>CO</sub>, θ<sub>O</sub>) and cumulative <code>[0, 0.5 s]</code> CO₂ turnover frequency (TOF) versus p<sub>CO</sub>, peaking at <code>10.94 s⁻¹ site⁻¹</code> at <code>5 bar</code>.</td>
  </tr>
</table>

## Performance

The direct and sum-tree catalogs satisfy identical CTMC transition laws—and match step-by-step across all parity-checked models—while scaling differently as active slot count `M` and affected-slot fanout `⟨k⟩` grow:

```bash
cargo run --release -p okrates-core --example catalog_scaling
cargo run --release -p okrates-models --example application_benchmark
```

On the synthetic 8-update ring (`catalog_scaling`), `SumTreeCatalog` stays nearly flat at `252–548 ns/step` across `M = 8 … 131,072`, reaching **738×** over `DirectCatalog` at `M = 32,768` (`524.6 ns` vs `387.4 µs`) and **2,391×** at `M = 131,072` (`547.9 ns` vs `1.31 ms`).

<p align="center"><img src="assets/catalog-scaling.svg" width="640" alt="Median time per step against catalog size on log axes: the direct catalog grows linearly, the sum tree stays nearly flat"></p>

On full physics workloads (`application_benchmark`, `[16, 16, 16]` Fe–Cr RIS at `773 K, 10% Cr`; `Parity` and `⟨k⟩` measured on a 64-step direct-vs-incremental prefix, throughput on warmed `2,000`-step runs):

| Workload | Active slots M | Mean updated ⟨k⟩ | Incremental throughput (events/s) | Incremental / Direct speedup | Parity |
|---|---:|---:|---:|---:|---|
| Fe–Cr RIS (`1` defect) | 33 | 8.12 | 142,755 | `1.29×` | `PARITY_OK` |
| Fe–Cr RIS (`4` defects) | 81 | 8.00 | 151,816 | `1.31×` | `PARITY_OK` |
| Fe–Cr RIS (`16` defects) | 273 | 11.75 | 86,247 | `6.72×` | `PARITY_OK` |
| `reaction_network` (Michaelis–Menten) | 3 | 3.00 | 7,774,810 | `0.88×` | `PARITY_OK` |
| `lattice_hopping` (FCC `4×4×4`, `32` ions) | 384 | 14.64 | 2,063,572 | `5.31×` | `PARITY_OK` |
| `lattice_gas` (CO oxidation `8×8`) | 1,408 | 43.62 | 228,245 | `3.17×` | `PARITY_OK` |

- **Catalog scaling vs. local physics cost:** At `1–4` RIS defects (`M = 33–81`), local mixed-bond/saddle evaluation dominates over tree updates (`1.29–1.31×`); at `16` defects (`M = 273`, `4.30%` affected slots), incremental updates reach `6.72×`. Likewise, `lattice_hopping` achieves `5.31×` (`2.06M events/s`), `lattice_gas` (`⟨k⟩ = 43.62`, `3.10%` of `1,408` slots via active-rule filtering) reaches `3.17×` (`228k events/s`), and 3-channel `reaction_network` favors `DirectCatalog` (`0.88×`, `7.77M events/s`).
- **Defect-pool capacity invariance:** Varying Fe–Cr RIS pool capacity across `P = 4, 8, 16, 64` (`M = 33..513`) reproduces exact `time_bits = 0x3f74c2cbd04f5933` and identical counters (`created = 2, absorbed_v = 1, absorbed_i = 2, floored_db = 61`).
- **Barrier-floor evaluations vs. fired transitions:** In the `773 K` mixed-dumbbell test (`2,000` steps), candidate floor evaluations exceed executed floored jumps under both policies (`1128` evaluations vs `287` fired for `symmetric_floor`; `4126` vs `1113` for `unfloored`).

## Testing

The fast tier runs in a few seconds; the full tier adds statistical, equivalence, and end-to-end example tests:

```bash
cargo test --locked                          # fast tier
cargo test --locked -- --include-ignored     # full tier
pip install pytest==9.2.0
pytest -q python/tests                       # Python, after maturin develop
```

Regression tests pin results bit for bit. Where platform math libraries differ in the last bit of `ln`/`exp`, values are pinned per `(arch, os)` target while shared trajectories and event counters remain identical across targets.

## References

- D. J. Bernstein, "ChaCha, a variant of Salsa20", *Workshop Record of SASC 2008: The State of the Art of Stream Ciphers*, pp. 273–278 (2008), [cr.yp.to/chacha.html](https://cr.yp.to/chacha.html)
- A. B. Bortz, M. H. Kalos, and J. L. Lebowitz, "A new algorithm for Monte Carlo simulation of Ising spin systems", *J. Comput. Phys.* **17**, 10–18 (1975), [doi:10.1016/0021-9991(75)90060-1](https://doi.org/10.1016/0021-9991(75)90060-1)
- K. Compaan and Y. Haven, "Correlation factors for diffusion in solids", *Trans. Faraday Soc.* **52**, 786–801 (1956), [doi:10.1039/TF9565200786](https://doi.org/10.1039/TF9565200786)
- J. M. Cowley, "An Approximate Theory of Order in Alloys", *Phys. Rev.* **77**, 669–675 (1950), [doi:10.1103/PhysRev.77.669](https://doi.org/10.1103/PhysRev.77.669)
- C.-C. Fu, F. Willaime, and P. Ordejón, "Stability and Mobility of Mono- and Di-Interstitials in α-Fe", *Phys. Rev. Lett.* **92**, 175503 (2004), [doi:10.1103/PhysRevLett.92.175503](https://doi.org/10.1103/PhysRevLett.92.175503)
- D. T. Gillespie, "A general method for numerically simulating the stochastic time evolution of coupled chemical reactions", *J. Comput. Phys.* **22**, 403–434 (1976), [doi:10.1016/0021-9991(76)90041-3](https://doi.org/10.1016/0021-9991(76)90041-3); and "Exact stochastic simulation of coupled chemical reactions", *J. Phys. Chem.* **81**, 2340–2361 (1977), [doi:10.1021/j100540a008](https://doi.org/10.1021/j100540a008)
- G. Henkelman, B. P. Uberuaga, and H. Jónsson, "A climbing image nudged elastic band method for finding saddle points and minimum energy paths", *J. Chem. Phys.* **113**, 9901–9904 (2000), [doi:10.1063/1.1329672](https://doi.org/10.1063/1.1329672)
- R. A. Johnson, "Interstitials and Vacancies in α Iron", *Phys. Rev.* **134**, A1329–A1336 (1964), [doi:10.1103/PhysRev.134.A1329](https://doi.org/10.1103/PhysRev.134.A1329)
- K. Kawasaki, "Diffusion Constants near the Critical Point for Time-Dependent Ising Models. I", *Phys. Rev.* **145**, 224–230 (1966), [doi:10.1103/PhysRev.145.224](https://doi.org/10.1103/PhysRev.145.224)
- D. E. Knuth, *The Art of Computer Programming, Volume 2: Seminumerical Algorithms*, 3rd ed. (Addison-Wesley, 1997), Section 4.2.2, Theorem B
- M. Levesque, E. Martínez, C.-C. Fu, M. Nastar, and F. Soisson, "Simple concentration-dependent pair interaction model for large-scale simulations of Fe-Cr alloys", *Phys. Rev. B* **84**, 184205 (2011), [doi:10.1103/PhysRevB.84.184205](https://doi.org/10.1103/PhysRevB.84.184205)
- E. Martínez, O. Senninger, C.-C. Fu, and F. Soisson, "Decomposition kinetics of Fe–Cr solid solutions during thermal aging", *Phys. Rev. B* **86**, 224109 (2012), [doi:10.1103/PhysRevB.86.224109](https://doi.org/10.1103/PhysRevB.86.224109)
- N. Metropolis, A. W. Rosenbluth, M. N. Rosenbluth, A. H. Teller, and E. Teller, "Equation of State Calculations by Fast Computing Machines", *J. Chem. Phys.* **21**, 1087–1092 (1953), [doi:10.1063/1.1699114](https://doi.org/10.1063/1.1699114)
- O. Møller, "Quasi double-precision in floating point addition", *BIT* **5**, 37–50 (1965), [doi:10.1007/BF01975722](https://doi.org/10.1007/BF01975722)
- A. Neumaier, "Rundungsfehleranalyse einiger Verfahren zur Summation endlicher Summen", *Z. Angew. Math. Mech.* **54**, 39–51 (1974), [doi:10.1002/zamm.19740540106](https://doi.org/10.1002/zamm.19740540106)
- M. H. Quenouille, "Approximate Tests of Correlation in Time-Series", *J. R. Stat. Soc. B* **11**, 68–84 (1949), [doi:10.1111/j.2517-6161.1949.tb00023.x](https://doi.org/10.1111/j.2517-6161.1949.tb00023.x); "Notes on bias in estimation", *Biometrika* **43**, 353–360 (1956), [doi:10.1093/biomet/43.3-4.353](https://doi.org/10.1093/biomet/43.3-4.353); J. W. Tukey, *Ann. Math. Stat.* **29**, 614 (1958), [doi:10.1214/aoms/1177706647](https://doi.org/10.1214/aoms/1177706647)
- O. Senninger, F. Soisson, E. Martínez, M. Nastar, C.-C. Fu, and Y. Bréchet, "Modeling radiation induced segregation in iron–chromium alloys", *Acta Mater.* **103**, 1–11 (2016), [doi:10.1016/j.actamat.2015.09.058](https://doi.org/10.1016/j.actamat.2015.09.058)
- B. E. Warren, *X-Ray Diffraction* (Addison-Wesley, 1969)
- G. S. Was, J. Wharry, B. Frisbie, B. D. Wirth, D. Morgan, J. Tucker, and T. R. Allen, "Assessment of radiation-induced segregation mechanisms in austenitic and ferritic-martensitic alloys", *J. Nucl. Mater.* **411**, 41–50 (2011), [doi:10.1016/j.jnucmat.2011.01.031](https://doi.org/10.1016/j.jnucmat.2011.01.031)
- J. Wharry, Z. Jiao, and G. S. Was, "Application of the inverse Kirkendall model of radiation-induced segregation to ferritic-martensitic alloys", *J. Nucl. Mater.* **425**, 117–124 (2012), [doi:10.1016/j.jnucmat.2011.10.035](https://doi.org/10.1016/j.jnucmat.2011.10.035)
- J. P. Wharry and G. S. Was, "The mechanism of radiation-induced segregation in ferritic-martensitic alloys", *Acta Mater.* **65**, 42–55 (2014), [doi:10.1016/j.actamat.2013.09.049](https://doi.org/10.1016/j.actamat.2013.09.049)

## License

[MIT](LICENSE)
