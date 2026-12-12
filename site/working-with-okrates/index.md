# Framework guide

## From a model to a running simulation

1. Define the **state** and legal **events**. Topology specifies possible
   destinations. A rate law assigns each transition an inverse time.
2. Construct `Simulation::new(model, state, seed)` for direct selection.
   Use a fixed seed while debugging. Keep event enumeration deterministic.
3. Call `step()` for each observation. On `Step::Fired { event, dt }` the
   simulation already holds the new state. On `Step::Absorbed` there is
   no positive exit. Handle errors separately.
4. For a fixed step count without per-event observations, use `run`.
   Inspect elapsed physical time as well as the number of completed steps.

The [ring walk](../fundamentals/event-selection.md) shows the full loop.
For large local models compare [event catalogs](../algorithms/index.md)
before changing the state representation.

## Sample on a physical clock

Suppose events occur at 0.2 and 1.3 seconds. A sample at 1.0 s belongs to
the state reached at 0.2 s. Recording the state after the second event
would look into the future. Use the core sampler for a time grid, or
accumulate a time integral using the [pre-event state](../custom-models/switch.md).
For periodic diffusion, track unwrapped displacement as well as site indices.

## Replicate and resume

Use `run_replicas` with a base seed and a separate simulation per replica.
Keep initialization randomness separate from dynamics. Aggregate results
in replica order, since floating-point sums depend on order. Use
[independent replica estimates](../statistics/index.md) for uncertainty.

For a `Checkpointable` model, retain the checkpoint bytes and matching
parameters. Version 2 includes the clock compensation and random stream
state needed to resume. A seed alone would restart the sequence.
Record the code revision, initial conditions, units, stopping rule and
analysis settings alongside the [manifest](../reference/index.md).
