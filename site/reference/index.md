# API reference

## Rust

```{raw} html
<ul>
  <li><a href="../rust/okrates_core/index.html">okrates-core</a> · Model contracts, simulation, sampling, ensembles and uncertainty</li>
  <li><a href="../rust/okrates_models/index.html">okrates-models</a> · Lattices, hopping, reactions and physical models</li>
  <li><a href="../rust/okrates_schema/index.html">okrates-schema</a> · Barrier records, import adapters and simulation manifests</li>
</ul>
```

Generate the same interfaces locally with `cargo doc --locked --workspace --no-deps`.
For a new model start with `Model`, `Simulation` and `Step`.

## Python

```{toctree}
:maxdepth: 1

python
```

Consult the [language comparison](../getting-started/index.md) before
choosing an implementation. The bindings expose selected calculations.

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

`RunManifest` records parameters and provenance for supported workflows.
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

See the [bibliography](https://github.com/vzordillo/okrates#references)
and [revision history](https://github.com/vzordillo/okrates/commits/main/).
