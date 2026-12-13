(sampling)=
# Sampling on a physical clock

A kMC trajectory is piecewise constant: the state $X(t)$ stays at
$x_n$ from the time $t_n$ of event $n$ until the next event at
$t_{n+1}$. Observations at fixed physical times therefore have to look
back: the value at a grid time $\tau$ is the state that was occupied at
$\tau$, which is known only once the first event after $\tau$ has been
drawn. Recording the state after that event instead would look into the
future and bias every time-dependent average.

## The rule

For a grid $0 \le \tau_0 \le \tau_1 \le \dots \le \tau_{K-1}$ and event times
$t_1 < t_2 < \dots$ (with $t_0 = 0$ the start), the sampled value is

```{math}
:label: eq-sample-rule
X(\tau_k) = x_n \quad\text{for}\quad t_n \le \tau_k < t_{n+1},
```

the state entered at the last event at or before $\tau_k$. In particular,
an event that lands exactly on a grid time is counted: the sample sees
the state after it. `sample_trajectory` implements {eq}`eq-sample-rule`
with the engine's `step_observing` hook. Before each jump the hook
receives the state and the proposed new clock; if the new clock is past
the next grid time, the observer is called on the state *before* the
jump, and that value fills every grid time the jump crosses. Grid times
are compared with the compensated clock $t + c$ (`Clock::cmp_f64`), not
with the rounded time, so the decision is as exact as the clock.

```{literalinclude} ../_generated/sampling_grid.summary
:language: text
```

```{raw} html
<figure class="ok-figure">
```

```{raw} html
:file: ../_generated/sampling-grid.svg
```

```{raw} html
<figcaption>Sampling a three-state walk on a time grid. The line is the
state between events; filled circles are the sampled values. Every sample
takes the state occupied at its time, including the grid time placed
exactly on an event, which sees the state after that event. Simulated
(example sampling_grid; seed and grid in its source).</figcaption></figure>
```

The example `sampling_grid` records the event times of a walk, samples a
second identical walk on a grid that includes one event time exactly, and
checks {eq}`eq-sample-rule` at every grid point. The test
`sampling_grid_example_samples_pre_event_state_and_ties` runs it.

## Grids

| Constructor | Times |
|---|---|
| `SampleGrid::from_origin(t_end, K)` | $\tau_k = k\,t_\text{end}/K$, $k = 1,\dots,K$ (time 0 excluded) |
| `SampleGrid::windowed(t_eq, t_end, K)` | $K$ equally spaced times from $t_\text{eq}$ to $t_\text{end}$ inclusive, for $t_\text{eq} > 0$ (only $t_\text{end}$ if $K = 1$); same as `from_origin` for $t_\text{eq} = 0$ |
| `SampleGrid::explicit(times)` | the given times, which must be finite, non-negative and non-decreasing |

A grid that starts before the current simulation time is rejected
(`SamplingError::GridBeforeSimTime`), since that part of the trajectory
is gone.

## Calling the sampler

```rust
let traj = sample_trajectory(
    &mut sim, &grid, Some(max_steps), AbsorptionPolicy::Error,
    |model, state| observable(model, state),
)?;
```

It works with `Simulation`, `IncrementalSimulation` and `Engine`
(the `TrajectorySource` trait). `sample_trajectory_with` takes a named
type implementing `Observe` instead of a closure, for observers that
carry their own buffers.

The result `SampledTrajectory` holds `times`, `values`, `fired_steps`
(all events fired during the call) and `steps_in_window` (events at or
before the last grid time). The last event fired is usually past the end
of the grid, because it is the event that reveals the final sample; it
is counted in `fired_steps` but not in `steps_in_window`.

**Absorption.** If the state becomes absorbing before the grid ends,
`AbsorptionPolicy::Error` returns `SamplingError::Absorbed`, and
`HoldFinal` fills the remaining grid times with the absorbing state,
which is the correct value of $X(\tau)$ for all later $\tau$.

**Step cap.** `max_steps` bounds the work. If the cap is reached before
the grid is complete and the state is not absorbing, the call returns
`SamplingError::MaxStepsExceeded` rather than a truncated trajectory.

## Time averages

A time average $\bar A = T^{-1}\int_0^T A(X(t))\,dt$ is not the mean of
the per-event values: each state must be weighted by how long it was
occupied. Accumulate $A(x_n)\,\Delta t_{n+1}$ using the state before the
jump, as the [switch](../custom-models/switch.md) example does. For
periodic systems, track unwrapped displacements alongside site indices,
or the mean-square displacement wraps around the box.

## Limitations

- The sampler observes the state; it does not store the path. Quantities
  that depend on which events fired between grid times (fluxes, jump
  counts) must be accumulated by the model or by the caller from the
  events returned by `step`.
- Bitwise ties between an event time and a grid time are rare in
  practice; the tie rule matters for grids built from event times and for
  absorbing chains, and the sampler handles it explicitly so that results
  do not depend on chance rounding.
