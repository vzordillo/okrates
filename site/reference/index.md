# API reference

## Rust

Three crates, each with full rustdoc. The tables point from a task to
the items that do it and to the chapter that explains them.

### okrates-core: engine, statistics and tests

```{raw} html
<p><a href="../rust/okrates_core/index.html">Crate documentation for okrates-core</a></p>
```

```{raw} html
<div class="pst-scrollable-table-container"><table class="table">
<thead><tr><th>Task</th><th>Items</th><th>Explained in</th></tr></thead>
<tbody>
<tr><td>Define a model: state, events, rates, apply</td><td><a href="../rust/okrates_core/model/trait.Model.html"><code>Model</code></a>, <a href="../rust/okrates_core/model/trait.ReversibleModel.html"><code>ReversibleModel</code></a>, <a href="../rust/okrates_core/model/struct.CloneRollback.html"><code>CloneRollback</code></a></td><td><a href="../working-with-okrates/model-contract.html">Model contract</a></td></tr>
<tr><td>Run it: one step or up to a time</td><td><a href="../rust/okrates_core/simulation/struct.Simulation.html"><code>Simulation</code></a>, <a href="../rust/okrates_core/simulation/enum.Step.html"><code>Step</code></a>, <a href="../rust/okrates_core/simulation/struct.RunSummary.html"><code>RunSummary</code></a></td><td><a href="../working-with-okrates/engine-step.html">Engine step</a></td></tr>
<tr><td>Choose how events are stored and selected</td><td><a href="../rust/okrates_core/catalog/struct.Engine.html"><code>Engine</code></a>, <a href="../rust/okrates_core/catalog/struct.DirectCatalog.html"><code>DirectCatalog</code></a>, <a href="../rust/okrates_core/catalog/struct.SumTreeCatalog.html"><code>SumTreeCatalog</code></a></td><td><a href="../algorithms/index.html">algorithms</a></td></tr>
<tr><td>Local rate updates for large lattices</td><td><a href="../rust/okrates_core/incremental/trait.IncrementalModel.html"><code>IncrementalModel</code></a>, <a href="../rust/okrates_core/topology/trait.SlottedTopology.html"><code>SlottedTopology</code></a>, <a href="../rust/okrates_core/topology/trait.RateDependencies.html"><code>RateDependencies</code></a></td><td><a href="../working-with-okrates/engine-step.html">Engine step</a></td></tr>
<tr><td>Time and random numbers</td><td><a href="../rust/okrates_core/clock/struct.Clock.html"><code>Clock</code></a>, <a href="../rust/okrates_core/rng/struct.KmcRng.html"><code>KmcRng</code></a>, <a href="../rust/okrates_core/rng/enum.StreamRole.html"><code>StreamRole</code></a></td><td><a href="../working-with-okrates/clock-and-rng.html">Clock and RNG</a></td></tr>
<tr><td>Record observables on a time grid</td><td><a href="../rust/okrates_core/sampler/struct.SampleGrid.html"><code>SampleGrid</code></a>, <a href="../rust/okrates_core/sampler/trait.Observe.html"><code>Observe</code></a>, <a href="../rust/okrates_core/sampler/fn.sample_trajectory.html"><code>sample_trajectory</code></a></td><td><a href="../working-with-okrates/sampling.html">Sampling</a></td></tr>
<tr><td>Run independent replicas in parallel</td><td><a href="../rust/okrates_core/ensemble/fn.run_ensemble.html"><code>run_ensemble</code></a>, <a href="../rust/okrates_core/ensemble/fn.run_replicas.html"><code>run_replicas</code></a> (deprecated)</td><td><a href="../statistics/estimators.html">Estimators</a></td></tr>
<tr><td>Save and resume</td><td><a href="../rust/okrates_core/checkpoint/trait.Checkpointable.html"><code>Checkpointable</code></a></td><td><a href="../working-with-okrates/checkpoints.html">Checkpoints</a></td></tr>
<tr><td>Derivatives of results with respect to barriers</td><td><a href="../rust/okrates_core/sensitivity/struct.SensitivityRun.html"><code>SensitivityRun</code></a>, <a href="../rust/okrates_core/sensitivity/struct.StationarySensitivity.html"><code>StationarySensitivity</code></a></td><td><a href="../statistics/sensitivity.html">Sensitivity</a></td></tr>
<tr><td>Propagate parameter uncertainty</td><td><a href="../rust/okrates_core/uncertainty/fn.first_order.html"><code>first_order</code></a>, <a href="../rust/okrates_core/uncertainty/fn.propagate.html"><code>propagate</code></a></td><td><a href="../statistics/uncertainty.html">Uncertainty</a></td></tr>
<tr><td>Exact answers to test against</td><td><a href="../rust/okrates_core/testing/fn.solve_stationary_ctmc.html"><code>solve_stationary_ctmc</code></a>, <a href="../rust/okrates_core/testing/fn.absorbing_escape_cdf.html"><code>absorbing_escape_cdf</code></a>, <a href="../rust/okrates_core/reference/struct.GraphRandomWalk.html"><code>GraphRandomWalk</code></a></td><td><a href="../fundamentals/markov.html">Markov processes</a></td></tr>
</tbody>
</table></div>
```

### okrates-models: lattices and physical models

```{raw} html
<p><a href="../rust/okrates_models/index.html">Crate documentation for okrates-models</a></p>
```

```{raw} html
<div class="pst-scrollable-table-container"><table class="table">
<thead><tr><th>Task</th><th>Items</th><th>Explained in</th></tr></thead>
<tbody>
<tr><td>BCC lattice geometry</td><td><a href="../rust/okrates_models/bcc/struct.BccLattice.html"><code>BccLattice</code></a></td><td><a href="../applications/fecr-model.html">Fe–Cr models</a></td></tr>
<tr><td>Vacancy diffusion, one or many vacancies</td><td><a href="../rust/okrates_models/vacancy/struct.VacancyDiffusion.html"><code>VacancyDiffusion</code></a>, <a href="../rust/okrates_models/multi_vacancy/struct.MultiVacancyDiffusion.html"><code>MultiVacancyDiffusion</code></a></td><td><a href="../getting-started/first-simulation.html">first simulation</a></td></tr>
<tr><td>Lattice gas with site and pair energies</td><td><a href="../rust/okrates_models/lattice_gas/struct.LatticeGas.html"><code>LatticeGas</code></a></td><td><a href="../examples/index.html">examples</a></td></tr>
<tr><td>Hopping on a lattice with a basis</td><td><a href="../rust/okrates_models/lattice_hopping/struct.LatticeHopping.html"><code>LatticeHopping</code></a></td><td><a href="../examples/index.html">examples</a></td></tr>
<tr><td>Well-mixed reaction networks</td><td><a href="../rust/okrates_models/reaction_network/struct.ReactionNetwork.html"><code>ReactionNetwork</code></a></td><td><a href="../examples/index.html">examples</a></td></tr>
<tr><td>Fe–Cr vacancy model, Martínez 2012 energetics</td><td><a href="../rust/okrates_models/fecr/struct.FeCrModel.html"><code>FeCrModel</code></a>, <a href="../rust/okrates_models/fecr_martinez/struct.Martinez2012.html"><code>Martinez2012</code></a>, <a href="../rust/okrates_models/tabulated/struct.TabulatedEnergetics.html"><code>TabulatedEnergetics</code></a></td><td><a href="../applications/fecr-model.html">Fe–Cr models</a></td></tr>
<tr><td>Fe–Cr Kawasaki annealing and short-range order</td><td><a href="../rust/okrates_models/fecr_anneal/struct.KawasakiAnnealer.html"><code>KawasakiAnnealer</code></a>, <a href="../rust/okrates_models/fecr_anneal/fn.warren_cowley_alpha1.html"><code>warren_cowley_alpha1</code></a></td><td><a href="../applications/fecr.html">Fe–Cr results</a></td></tr>
<tr><td>Martínez 2012 finite-difference sensitivity</td><td><a href="../rust/okrates_models/fecr_martinez_fd/fn.fd_sensitivity.html"><code>fd_sensitivity</code></a>, <a href="../rust/okrates_models/fecr_martinez_fd/struct.FdConfig.html"><code>FdConfig</code></a></td><td><a href="../statistics/sensitivity.html">Sensitivity</a></td></tr>
<tr><td>Fe–Cr with dumbbells, irradiation and a sink</td><td><a href="../rust/okrates_models/fecr_ris/struct.FeCrRis.html"><code>FeCrRis</code></a>, <a href="../rust/okrates_models/fecr_ris_transport/fn.run_ris_transport.html"><code>run_ris_transport</code></a>, <a href="../rust/okrates_models/fecr_ris_segregation/fn.run_ris_segregation.html"><code>run_ris_segregation</code></a></td><td><a href="../applications/fecr.html">Fe–Cr results</a></td></tr>
<tr><td>Diffusion estimators and ratio errors</td><td><a href="../rust/okrates_models/fecr_diffusion/fn.mean_se.html"><code>mean_se</code></a>, <a href="../rust/okrates_models/fecr_diffusion/fn.jackknife_ratio_mean_se.html"><code>jackknife_ratio_mean_se</code></a></td><td><a href="../statistics/estimators.html">Estimators</a></td></tr>
</tbody>
</table></div>
```

### okrates-schema: barrier records and manifests

```{raw} html
<p><a href="../rust/okrates_schema/index.html">Crate documentation for okrates-schema</a></p>
```

```{raw} html
<div class="pst-scrollable-table-container"><table class="table">
<thead><tr><th>Task</th><th>Items</th><th>Explained in</th></tr></thead>
<tbody>
<tr><td>Barrier tables and their checks</td><td><a href="../rust/okrates_schema/barrier/struct.BarrierSet.html"><code>BarrierSet</code></a>, <a href="../rust/okrates_schema/barrier/struct.BarrierRecord.html"><code>BarrierRecord</code></a></td><td><a href="#barrier-tables-and-manifests">below</a></td></tr>
<tr><td>Import NEB results</td><td><a href="../rust/okrates_schema/adapters/fn.import_aiida_qe_json.html"><code>import_aiida_qe_json</code></a>, <a href="../rust/okrates_schema/adapters/fn.import_pymatgen_vasp_json.html"><code>import_pymatgen_vasp_json</code></a></td><td><a href="#barrier-tables-and-manifests">below</a></td></tr>
<tr><td>Record how a run was made</td><td><a href="../rust/okrates_schema/manifest/struct.RunManifest.html"><code>RunManifest</code></a>, <a href="../rust/okrates_schema/digest/fn.sha256_hex.html"><code>sha256_hex</code></a></td><td><a href="#barrier-tables-and-manifests">below</a></td></tr>
</tbody>
</table></div>
```

A new model usually goes: implement `Model` ({ref}`model-contract`), run
it with `Simulation` ({ref}`engine-step`), record it on a grid
({ref}`sampling`), average replicas from `run_ensemble`
({ref}`estimators`), and make it resumable with `Checkpointable`
({ref}`checkpoints`). The [custom models](../custom-models/index.md) part
works through two complete examples. Generate the same documentation
locally with `cargo doc --locked --workspace --no-deps`.

## Python

```{toctree}
:maxdepth: 1

python
glossary
```

Consult the [language comparison](../getting-started/index.md) before
choosing an implementation. The bindings expose selected calculations:
the single-vacancy trajectory and `jump_rate`, Fe–Cr annealing and
diffusion (`run_anneal`, `run_fecr_diffusion`, `fecr_diffusion`), the
Martínez 2012 sensitivity run and `first_order_variance`, barrier-table
import and validation, and `RunManifest`. Defining new models, the
catalogs, checkpoints, the sampler, the RIS model and the general
sensitivity and uncertainty tools are Rust only.

## Configuration and units

| Quantity | Convention |
|---|---|
| State | All information required to compute the next event distribution |
| Event | A transition the model can apply to the current state |
| $r_i$, $R$ | Individual and total rates in inverse time |
| $\Delta t$ | Time spent in the state before the event |
| $T$, $E_m$, $\nu$ | Temperature in K, migration barrier in eV, attempt frequency in Hz |
| $a$, $D$ | Lattice parameter in m and diffusivity in m²/s in the diffusion examples |

The core accepts consistent time units. Physical models add their own
unit conventions. Specify the observation window, sampling grid, seed
and replica count along with physical parameters.

## Barrier tables and manifests

A `BarrierSet` v1 stores records keyed by transition information. Use
`import_aiida_qe_barriers` or `import_pymatgen_vasp_barriers` for supported
NEB exports, then `validate_barrier_set` on the JSON. The convention is
$\Delta E=E_{\rm final}-E_{\rm initial}$. Check that forward minus reverse
barrier equals $\Delta E$ within tolerance. Pairwise agreement cannot
establish consistency around every closed cycle. Check prefactors as well.

`validate_barrier_set` returns the table's canonical SHA-256: the digest
of a fixed binary encoding of every field in record order
(`BarrierSet::canonical_sha256`), so it does not change when a JSON library
formats numbers differently. Tabulated manifests and checkpoints record this
digest. Checkpoints written by earlier versions, which recorded a digest of
the JSON text, still resume.

`RunManifest` records parameters and provenance for supported workflows.
`RunManifest::canonical_sha256` validates the manifest and hashes a fixed
binary encoding (`RunManifest::canonical_bytes`);
`RunManifest::manifest_sha256`, which skipped validation and hashed
`serde_json` text, is deprecated and kept only to check earlier digests.
Keep the original inputs with the hashes. Use a checkpoint to continue a
trajectory and a manifest to identify how it was produced.

## Troubleshooting

- **Unexpected absorption** — inspect all outgoing rates for disabled
  events, underflow or a unit mismatch.
- **Invalid rate** — check negative values, nonfinite barriers and overflow
  in the total. Preserve the failing state for a small regression test.
- **Resume rejected** — check model identifier, encoded parameters and
  checkpoint version before decoding.
- **Python import fails** — activate the environment used to build the
  wheel and confirm `python -c 'import okrates; print(okrates.__file__)'`.

## Build this book

Use Python 3.14 as in documentation CI. From the repository root in a
fresh shell with Rust installed, run

```bash
python3.14 -m venv site/.venv
source site/.venv/bin/activate
python -m pip install -r site/requirements.txt maturin==1.16.0
maturin build --release --locked --interpreter python --out site/_build/wheels
python -m pip install --force-reinstall site/_build/wheels/*.whl
bash site/build.sh
```

The entry point is `site/_build/html/index.html`. Rebuild and reinstall
the wheel after changing bindings or Rust code.

See the [bibliography](../bibliography.md)
and [revision history](https://github.com/vzordillo/okrates/commits/main/).
