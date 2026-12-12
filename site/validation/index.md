# Verification and validation

**Verification** asks whether the code samples the specified process.
**Validation** asks whether the process describes the system of interest.
A correct random walk can still have the wrong activation energy.

## Build a chain of checks

| Claim | Independent check | Failure to investigate |
|---|---|---|
| Event selection and clock | [Frequencies and mean wait](../fundamentals/event-selection.md) | Wrong normalization or time units |
| Legal transitions | [Switch alternation and forbidden move](../custom-models/switch.md) | Partial mutation after an error |
| Diffusion | [Exact vacancy coefficient](../getting-started/first-simulation.md) | Wrapped displacement or incorrect coordination |
| Conservation | [Enzyme totals](../examples/index.md) | Stoichiometry or missing product |
| Equilibrium | Compare $\pi_x k_{xy}$ with $\pi_y k_{yx}$ on every edge | Wrong reverse rate or inconsistent energies |
| Incremental updates | Recompute all rates after each event on a small state space | Stale slots |
| Restart | Compare state, time and future events with an uninterrupted run | Missing history or RNG state |

Use identical random streams and compatible event order for stepwise
comparisons. When catalogs enumerate differently, compare distributions
and uncertainties. Define statistical tolerances before running tests.
A seed makes a discrepancy reproducible. It cannot establish generality.

## Reproduce the checks

Run from the repository root with the [build dependencies](../reference/index.md)
installed for the first command and pytest for the Python suite.

```bash
bash site/build.sh
cargo test --locked
python -m pytest -q python/tests
cargo test --locked -- --include-ignored
```

1. **Documentation checks on pull requests** run the short examples,
   compare Rust and Python diffusion results and build with warnings as errors.
2. **Scientific regression** includes the Rust statistical, invariant,
   restart and catalog tests, plus Python parity checks. The final Cargo
   command also runs the longer tests marked ignored by default.
3. **Release studies** require separate [benchmark runs](../algorithms/index.md)
   and [literature comparisons](../applications/fecr.md). Repeat at multiple
   sizes, observation times and seeds. Keep raw measurements and uncertainty
   estimates with each release.

## Record the evidence

Save `git rev-parse HEAD`, any local changes, `rustc -Vv`, the lockfile,
hardware, thread count, exact arguments, model parameters, seeds, sample
windows and analysis scripts. Archive results under a new revision and
configuration identifier so a rerun preserves earlier measurements.

The [historical record at aaf6550](https://github.com/vzordillo/okrates/blob/aaf65508625326d426eb0eea995aa970c67a774e/README.md#test-cases)
preserves the reported configurations and results. This identifies the
report revision. The generating commit for each older figure is not
independently established. Treat digitization uncertainty, model discrepancies
and statistical error as separate contributions.
