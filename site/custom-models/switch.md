# Implementing a custom model

A molecular gate opens twice as fast as it closes. It must alternate
between open and closed. Does that mean it spends half its time open?
Build a model using only `okrates-core` and measure both visits and time.

## Solve the two-state system first

Let the opening rate be $\alpha=2$ per second and the closing rate
$\beta=1$ per second. If $p(t)$ is the probability of being open, arrivals
and departures give

$$
\frac{dp}{dt}=\alpha(1-p)-\beta p,\qquad
p_\infty=\frac{\alpha}{\alpha+\beta}=\frac{2}{3}.
$$

Each cycle contains one closed wait of mean $1/\alpha$ and one open wait
of mean $1/\beta$. Counting visits gives equal weight to unequal waits.

## Define the state and legal events

Save the following blocks in order in `crates/okrates-core/examples/switch.rs`,
or run the version included in the checkout. The enum makes it impossible
to be open and closed simultaneously. Parameters live on the model and
remain fixed across steps.

```{literalinclude} ../../crates/okrates-core/examples/switch.rs
:language: rust
:end-before: impl Model
```

## Implement the Model trait

`enumerate_events` emits one legal action and its rate. For a larger
state space, emit each legal channel once in a stable order. Rates must
be finite and nonnegative. The engine ignores zero rates.

`apply` checks the action against the old state before assigning the new
one. An error must leave the logical state unchanged. Here a single
assignment suffices. With several fields, validate the entire update
before mutating any of them.

```{literalinclude} ../../crates/okrates-core/examples/switch.rs
:language: rust
:start-at: impl Model
:end-before: fn main
```

## Measure an observable

First try a forbidden close operation and verify that the gate stays closed.
Then run 50,000 cycles. Save the state **before** calling `step` because
the returned `dt` belongs to that state. Crediting the new state would
interchange the two residence times.

```{literalinclude} ../../crates/okrates-core/examples/switch.rs
:language: rust
:start-at: fn main
```

## Run and verify

```bash
cargo run --locked --example switch
```

```{literalinclude} ../_generated/switch.out
:language: text
```

Every step changes the state, so exactly half the visits must be open.
The time fraction fluctuates. For $n$ independent cycles the two average
waits have variances $1/(n\alpha^2)$ and $1/(n\beta^2)$. Propagating these
through the ratio of open time to total time gives an approximate standard
error $\sqrt{2/n}\,p_\infty(1-p_\infty)$, about 0.0014. The check allows
an absolute error of 0.01. It easily detects the mistake of counting visits.

## Limitations and exercises

This model assumes constant rates, independent exponential waits and a
complete cycle at the end of observation. For a fixed time horizon, count
only the part of the last wait inside the observation window.

1. Swap the rates and change the analytical check. Which count stays fixed?
2. Set the opening rate to zero. Replace the positive-rate assertion with
   a check for `Step::Absorbed` and verify that the clock stays at zero.
3. Add an inactive state reachable from the open state. Draw the transition
   graph, solve for the stationary probabilities, then test all three time
   fractions. The equal-visit assertion will need to change.

## Further reading

Review the [master equation](../fundamentals/index.md) or compare your
implementation with the [core model contracts](https://github.com/vzordillo/okrates/blob/main/crates/okrates-core/src/model.rs).
Next, [combine twelve switches into a binding sensor](birth-death.md) and
check the probability of every occupancy from zero to twelve.
