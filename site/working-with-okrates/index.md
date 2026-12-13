# Framework guide

The [Fundamentals](../fundamentals/index.md) describe the Markov jump
process a kMC code must sample. This part describes how okrates samples
it: the traits a model implements, the engine that runs the step, and the
numerical and bookkeeping machinery that makes long runs correct,
repeatable and restartable.

```{raw} html
<figure class="ok-figure">
```

```{raw} html
:file: ../_generated/framework-architecture.svg
```

```{raw} html
<figcaption>Components of a run. The model supplies events and rates; a
catalog selects from them; the engine owns the state, the clock, the
random-number stream and the step count, and commits each step as one
transaction. Samplers observe the trajectory, checkpoints save it, and
ensembles run independent replicas. Schematic.</figcaption></figure>
```

## What the engine guarantees

| Guarantee | Condition | Chapter |
|---|---|---|
| Each step samples {eq}`eq-select-rule` and {eq}`eq-residence` exactly, up to binary64 rounding | rates valid; model emits events in a fixed order | {ref}`engine-step` |
| A failed step changes nothing: state, clock, step count and random stream are as before | model keeps the `apply`/`undo` contract | {ref}`engine-step`, {ref}`model-contract` |
| Elapsed time does not lose small waiting times to rounding | always (compensated clock) | {ref}`clock-and-rng` |
| Same seed, same inputs, same platform: same trajectory, bit for bit | deterministic model | {ref}`clock-and-rng` |
| Replica results do not depend on the number of threads | replicas use their own `ReplicaContext` streams | {ref}`clock-and-rng` |
| Samples on a time grid see the state that was occupied at that time | sampler used | {ref}`sampling` |
| A resumed run continues the interrupted trajectory exactly | same model parameters and platform | {ref}`checkpoints` |

```{toctree}
:maxdepth: 1

model-contract
engine-step
clock-and-rng
sampling
checkpoints
```

## From a model to a running simulation

1. Define the **state** and the legal **events**, and implement `Model`
   ({ref}`model-contract`).
2. Construct `Simulation::new(model, state, seed)` for direct selection,
   or `IncrementalSimulation::new(model, state, seed)` if the model
   implements `IncrementalModel` and the catalog is large
   ([choosing a catalog](../fundamentals/algorithms.md)).
3. Call `step()`. On `Step::Fired { event, dt }` the simulation already
   holds the new state; on `Step::Absorbed` no event can fire. Errors are
   returned, never hidden ({ref}`engine-step`).
4. For a fixed number of steps without observations, use `run(n)`. For
   observations at fixed physical times, use the sampler
   ({ref}`sampling`). For independent replicas, use `run_ensemble`
   ({ref}`clock-and-rng`).

The [ring walk](../fundamentals/event-selection.md) shows the full loop
in a few lines.
