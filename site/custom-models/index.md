# Model development

A model answers two questions. Which events can fire now, and what changes
when one fires? The engine supplies the random draws, event selection and
clock. Start with the smallest state that preserves the Markov property.

Learn the trait on a two-state gate, then combine independent gates
into a sensor. The second experiment produces trajectories you can
analyze in the [statistics notebook](../statistics/replicas.md).

```{toctree}
:maxdepth: 1

switch
birth-death
```

## Extending the basic contract

| Need | Rust interface | Test before scaling up |
|---|---|---|
| Share a graph across rate laws | `EnumeratedTopology`, `RateModel`, `CoupledModel` | Change the rates and check the same candidates appear. |
| Undo a failed update | `ReversibleModel` | Apply and undo every event. Compare all logical state fields. |
| Update a local neighborhood | `IncrementalModel` | Compare every slot with full enumeration after each step. |
| Restart a long run | `Checkpointable` | Compare a resumed suffix with the uninterrupted trajectory. |

For rollback, store a small undo token or use `CloneRollback` with an
`IndependentSnapshot` state. A snapshot must own its data. A shared handle
to mutable state would change along with the original.

For incremental updates, assign a stable integer slot to every candidate,
including disabled events with rate zero. Keep `slot_count` fixed. After a
transition, `affected_slots` must report every slot whose rate might have
changed. A missing neighbor can silently bias later draws.

For checkpoints, choose a stable `MODEL_ID`, encode all parameters in a
deterministic order and validate the state on decode. Include any history
that affects the next rate. Store external accumulators separately when
you need a continuous observable across restarts.

See the [framework guide](../working-with-okrates/index.md) for the engine
lifecycle and [verification](../validation/index.md) for independent checks.
