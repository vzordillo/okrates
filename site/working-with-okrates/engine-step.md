(engine-step)=
# The transactional step

A kMC step reads the state, draws two random numbers, moves the
clock and changes the state. If any part fails, for example because a
model returns an invalid rate after a jump, a half-finished step would
leave the simulation in a state that no trajectory of the Markov chain
can reach. This chapter describes the order of operations in
`Engine::step` and what is guaranteed when it returns an error.

## Order of operations

`Engine<M, C>` owns the model, the state, the catalog `C`, the clock, the
random-number generator and the step counter. `Simulation<M>` is
`Engine<M, DirectCatalog>` and `IncrementalSimulation<M>` is
`Engine<M, SumTreeCatalog>`. One call to `step` (through
`step_observing` with an empty hook) runs these stages in order:

| Stage | What happens | Failure | What has changed when it fails |
|---|---|---|---|
| 1. total | the catalog validates the active rates and forms $R$ (direct: enumerate and prefix-sum; sum tree: read the root) | `InvalidRate`, `TotalRateNotFinite` | nothing (direct transient buffers are cleared) |
| 2. absorbed? | if $R = 0$ the call returns `Step::Absorbed` | none | nothing; no random number is drawn |
| 3. counter | the step counter is checked for overflow | `StepCounterOverflow` | nothing |
| 4. save RNG | the stream's word position is recorded (key and stream are immutable) | none | |
| 5. select | $v$ = `open01()`, the catalog selects the event of {eq}`eq-select-rule` | none | |
| 6. wait | $u$ = `open01()`, $\Delta t = -\ln u / R$; a tentative clock is advanced | `Clock(...)` | RNG restored; state, clock, counter unchanged |
| 7. hook | `before_apply(&model, &state_before, next_clock)` | none | |
| 8. apply | the catalog applies the event and updates itself | `Model(...)`, `InvalidSlot`, `SlotCountChanged`, `InvalidRate`, `TotalRateNotFinite` | RNG restored; state rolled back (see below); clock and counter unchanged |
| 9. commit | clock and counter take their new values | none | |

The call returns `Step::Fired { event, dt }` after stage 9, so the
engine already holds the new state when the caller sees the event. The
clock and the step count change only in stage 9: a failed step leaves
them, and the random-number stream, exactly as before the call.
Side effects of the hook in stage 7 are the caller's and are not undone.

```{raw} html
<figure class="ok-figure">
```

```{raw} html
:file: ../_generated/step-transaction.svg
```

```{raw} html
<figcaption>The stages of one step. Everything left of the commit point is
tentative: an error restores the random-number stream, and the state is
rolled back by the model or the catalog. Schematic.</figcaption></figure>
```

## How the state is rolled back

The two catalogs reach the same guarantee by different means.

**Direct catalog.** Stage 8 calls `Model::apply` once. The `Model`
contract requires `apply` to leave every observable and checkpointed field
of the state unchanged when it returns an error, so there is nothing
to undo. Rates are validated before the jump, in stage 1 of the next step.

**Sum-tree catalog.** Rates of the affected slots can only be read after
the jump, so a jump that succeeds can still produce an invalid rate.
Stage 8 therefore uses `ReversibleModel::apply_reversible`, which returns an
undo token, and then:

1. checks that the slot count did not change (`SlotCountChanged`);
2. collects the affected slots, validates each slot index (`InvalidSlot`)
   and new rate with `Rate::new` (`InvalidRate`), and stages all changed
   leaves;
3. writes all changed leaves into the leaf layer before propagating their
   ancestors and checking root finiteness once, so simultaneous decreases
   and increases cannot overflow an intermediate total;
4. on overflow (`TotalRateNotFinite`), restores all staged leaves and
   their ancestors, and on any failure calls `undo` on the state.

The rollback behaviour is tested by
`direct_step_apply_error_and_step_counter_overflow_roll_back_atomically`
and `failed_incremental_steps_roll_back_state_tree_clock_and_rng_atomically`.

## Errors

| `SimError` variant | Raised when |
|---|---|
| `InvalidRate { index, source }` | a rate is NaN, infinite or negative (`Rate::new`) |
| `TotalRateNotFinite` | the sum of finite rates overflows |
| `InvalidSlot` | a selected or affected slot index is outside the catalog |
| `CatalogTooLarge` | the sum tree for the requested slot count cannot be allocated or addressed |
| `SlotCountChanged` | an incremental model changed its slot count during a jump |
| `StepCounterOverflow` | the step counter would pass `u64::MAX` |
| `Clock(ClockError)` | the clock cannot advance (see {ref}`clock-and-rng`) |
| `Model(error)` | the model's own `apply` failed |

A zero rate is not an error: the event is disabled. A state whose rates
are all zero is absorbing and gives `Step::Absorbed`, never an error.
`is_absorbed()` runs stage 1 alone and draws nothing.

## Running many steps

`run(max_steps)` calls `step` until it has fired `max_steps` events or
the state is absorbing, and returns `RunSummary { steps, time, absorbed }`,
where `steps` counts the events fired in that call. Any error ends the
run and is returned. For observations on a time grid use the sampler of
{ref}`sampling`, which uses the stage 7 hook to see the state before
the jump.

## Limitations

- The rollback guarantee holds only if the model keeps its side of the
  contract: `apply` and `apply_reversible` leave the state unchanged on
  error, and `undo` restores it exactly. `CloneRollback` provides this for
  any model whose state can be copied by value
  ({ref}`model-contract`).
- A failed step leaves the simulation consistent, not repaired: because
  the random-number stream is restored, calling `step` again on a
  deterministic model selects the same event and fails the same way.
