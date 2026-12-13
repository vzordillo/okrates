# Model development

A model answers two questions: which events can fire in the current
state, at what rates, and what changes when one fires. The engine supplies
selection, waiting times, the clock, rollback and checkpoints
({ref}`model-contract`). This part shows how to write a model and, as
importantly, how to convince yourself that it is right.

```{toctree}
:maxdepth: 1

switch
birth-death
```

The [two-state gate](switch.md) introduces the `Model` trait and time
averages; the [birth–death sensor](birth-death.md) combines independent
gates and produces the trajectories analysed in the
[statistics notebook](../statistics/replicas.md).

## From contract to model

1. **Choose the smallest Markov state.** Everything that affects a future
   rate must be in the state; anything that does not can stay out. A
   history-dependent rate is a sign that the state is missing a variable.
2. **Implement `Model`.** Emit every possible event with its rate, in a
   deterministic order, and make `apply` leave the state unchanged on
   error.
3. **Add capabilities as needed.**

| Need | Interface | What to supply |
|---|---|---|
| Same geometry with several rate laws | `EnumeratedTopology`, `RateModel`, `CoupledModel` | moves and their undo; rates separately |
| Rollback after a successful jump | `ReversibleModel` or `CloneRollback` | an undo token, or a state that implements `IndependentSnapshot` |
| Large catalogs with local changes | `IncrementalModel` | stable slots, `slot_rate`, complete `affected_slots` |
| Restart of long runs | `Checkpointable` | `MODEL_ID`, deterministic parameter and state encoding, validating decoder |
| Parameter derivatives | `RateDerivatives` | $\partial\ln k/\partial\theta_j$ for each event ({ref}`sensitivity`) |

## Testing a model

The engine checks rates, slot counts and the clock; it cannot check the
physics or the bookkeeping of a model. These checks catch the common
errors, and okrates provides a tool for each.

| Check | Catches | Tool |
|---|---|---|
| Compare with an exact solution on a small system: occupation probabilities at fixed times and waiting-time distributions | wrong rates, missing events, wrong `apply` | `okrates_core::testing`: `mat_exp`, `solve_stationary_ctmc`, `absorbing_escape_cdf`, with `ks_statistic`/`ks_pvalue` and `chi2_statistic`/`chi2_upper_quantile` (as in the [master-equation example](../fundamentals/markov.md)) |
| Detailed balance: $\pi_x k_{xy} = \pi_y k_{yx}$ for every pair, for a model meant to reach equilibrium | barriers assigned inconsistently to forward and reverse jumps | evaluate both directions from the model's own rate function ([rates](../fundamentals/rates.md)) |
| Incremental parity after every step | incomplete `affected_slots`, stale slots | `verify_incremental_step_parity` ({ref}`model-contract`) |
| Same results on both catalogs | differences between `enumerate_events` and the slots | run `Simulation` and `IncrementalSimulation` from the same seed and compare event sequences |
| Apply then undo every event | `undo` that misses a field | compare all logical fields, not only the observable |
| Checkpoint round trip | missing state or parameters in the encoding | run, checkpoint, resume and compare with an uninterrupted run ({ref}`checkpoints`) |
| Statistical agreement, not bitwise | — | use $\lvert z\rvert < 5$ against standard errors from independent replicas; a fixed seed proves only repeatability |

okrates' own models are held to these checks: the conformance and
statistical tests in `crates/okrates-core/tests` and
`crates/okrates-models/tests` are worked examples of each row.

## Common mistakes

- **Rates in the wrong unit of time.** The clock has the unit of the
  rates. Mixing s⁻¹ and ps⁻¹ between events is not detected.
- **Order-dependent enumeration.** Iterating a hash map changes the event
  order between runs and breaks reproducibility.
- **Mutable shared state.** A state holding `Rc<Cell<_>>` or similar
  handles cannot be rolled back by copying; `CloneRollback` rejects it at
  compile time.
- **Model-owned randomness on the engine's stream.** A model that draws
  random numbers for its own purposes (initial placement, defect
  creation) should use a separate stream or `StreamRole`
  ({ref}`clock-and-rng`), or every change to the model's draws changes the
  dynamics.
