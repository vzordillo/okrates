(model-contract)=
# The model contract

The engine knows nothing about lattices, species or reactions. Everything
physical enters through a small set of traits. This chapter states what
each trait requires and which guarantee of the engine depends on it. The
[model development](../custom-models/index.md) part shows how to write
one step by step.

## Four traits, in layers

| Trait | Adds | Needed for |
|---|---|---|
| `Model` | `enumerate_events(state, emit)` lists every possible event with its rate; `apply(state, event)` performs it | `Simulation` (direct catalog) |
| `ReversibleModel: Model` | `apply_reversible` returns an undo token; `undo(state, token)` restores the state | rollback after a successful jump |
| `IncrementalModel: ReversibleModel` | fixed integer slots: `slot_count`, `slot_rate`, `slot_event`, `affected_slots` | `IncrementalSimulation` (sum-tree catalog) |
| `Checkpointable: Model` | `MODEL_ID`, `encode_params`, `encode_state`, `decode_state` (optional `legacy_params`) | `checkpoint` / `resume` ({ref}`checkpoints`) |

In terms of the {ref}`notation <notation>` of the Fundamentals part, the state
is $x$, an event is a transition $x \to y$, and the rates emitted for $x$
are the $k_{xy}$ that define the generator {eq}`eq-generator`.

## What each method must guarantee

**Rates.** A rate is a number of events per unit time, in whatever unit
of time the model uses; elapsed time has the same unit. Each rate is
checked by `Rate::new`: NaN, infinite and negative values are errors
(`SimError::InvalidRate`), zero disables the event and $-0$ is treated
as zero.

**Enumeration order.** The direct catalog forms cumulative prefix sums of
the rates in the order the model emits them ({eq}`eq-select-rule`). The
same state must therefore emit events in the same order every time, or the
same random numbers select different events and runs are not reproducible.
Iterate over ordered containers, not hash maps.

**Atomic `apply`.** When `apply` returns an error, every observable and
checkpointed field of the state must be as it was before the call. The
engine's rollback guarantee for the direct catalog rests on this alone
({ref}`engine-step`).

**Exact `undo`.** `apply_reversible` must also leave the state unchanged
on error, and `undo` must restore it exactly after success. The sum-tree
catalog calls `undo` when a rate read after the jump turns out to be
invalid.

**Slots.** An incremental model assigns each possible event a stable
integer slot in `0..slot_count`, including events that are currently
disabled, whose `slot_rate` is 0. `slot_count` must not change during a
run (`SimError::SlotCountChanged`). After an event, `affected_slots` must
list every slot whose rate may have changed; repeats are allowed. A slot
that is missing from this list keeps a stale rate in the tree, and later
selections are biased without any error being raised. Slots that are
listed but unchanged only cost time.

The check `verify_incremental_step_parity(model, before, after, event,
tree, tol)` evaluates every slot before and after a step, reports a slot
whose rate changed but was not listed, and compares each leaf and the
total of the tree with the fresh rates within `tol`. Run it over
many steps while developing an incremental model.

## Building a model from parts

Many models separate *where* a particle can go from *how fast* it goes.
`CoupledModel<T, R, D>` composes the two:

- `T: TransitionTopology` performs and undoes moves; `EnumeratedTopology`
  lists candidates; `SlottedTopology` adds stable slots, an
  `is_slot_active` flag (inactive slots get rate 0) and geometric
  `affected_slots`.
- `R: RateModel<T>` returns the rate of a candidate in a state.
- `D: RateDependencies<T>` lists further slots whose rate depends on the
  changed state. The default, `TopologyOnlyDependencies`, adds none,
  which is correct only when rates depend on nothing beyond what the
  topology reports.

`CoupledModel` implements `Model`, `ReversibleModel` and
`IncrementalModel`, so the same topology and rate law run on either
catalog. `CoupledGraphWalk` (a graph topology with a table of edge rates)
is the smallest example in okrates; the conformance test
`coupled_model_state_dependent_rates_match_across_backends_and_roll_back_on_error`
checks that both catalogs give the same results.

## Rollback by copying

When writing an undo token is more trouble than it is worth,
`CloneRollback(model)` makes a model reversible by copying the state
before each jump and restoring the copy on error or `undo`. The state
must implement `IndependentSnapshot`, which okrates provides for scalars,
tuples, arrays, `String`, `Vec`, `Box`, `Option`, `BTreeMap` and
`BTreeSet` of such types. The trait is deliberately not implemented for
shared handles such as `Rc<Cell<_>>`: a copy of a handle would change
along with the original, and the rollback would restore nothing. The
cost is one copy of the state per step.

## Limitations

- The engine checks rates, slot counts and the clock. It cannot check
  that `enumerate_events` lists every physical event, that the rates obey
  detailed balance, or that `affected_slots` is complete; these need the
  model's own tests (the
  [detailed-balance test](../fundamentals/rates.md) of the Fe–Cr model is
  one).
- Rates are `f64`. Ratios beyond about $10^{16}$ between the largest and
  smallest rate in one catalog run into the rounding discussed in the
  [algorithms](../fundamentals/algorithms.md) chapter.
