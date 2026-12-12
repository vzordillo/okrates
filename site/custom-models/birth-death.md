# A birth–death model for binding sites

A sensor has twelve identical binding sites. A molecule can attach to any
empty site and detach from any occupied site. At what rate does the
sensor fill? How often will it be completely empty once it has settled?

We can simulate the sensor with a single integer. Then we can predict
the **entire distribution** of that integer and use it to test the code.

## Choose the state

Start with the [two-state switch](switch.md). Give each of $K$ sites an
independent switch, with binding rate $a$ per empty site and release rate
$b$ per occupied site. Assume a reservoir large enough to keep $a$ constant.

A full description has $2^K$ configurations. If the only observable is
the number $n$ of occupied sites, any two configurations with the same
$n$ have the same total rates. Their futures as counts are statistically
identical. We need only $K+1$ states.

| Event | Total rate | New count |
|---|---:|---:|
| Binding (birth) | $(K-n)a$ | $n+1$ |
| Release (death) | $nb$ | $n-1$ |

With $K=12$, $a=1$ and $b=2$ in inverse seconds, consider $n=4$. Will
binding or release be more likely?

:::{dropdown} Check your prediction
Eight free sites contribute a total binding rate of 8 per second.
Four occupied sites contribute a total release rate of 8 per second.
Each event has probability 1/2 and the mean wait is 1/16 s. The next
event will still change the count even though the mean drift is zero.
:::

## Predict the signal

For one site the probability $p(t)$ of being occupied obeys

$$
\frac{dp}{dt}=a(1-p)-bp,\qquad
p(t)=\frac{a}{a+b}\left(1-e^{-(a+b)t}\right)
$$

when the sensor starts empty. The relaxation time is $1/(a+b)$.
Independence gives a binomial count at each fixed time,

$$
P(N(t)=n)=\binom{K}{n}p(t)^n[1-p(t)]^{K-n}.
$$

At equilibrium $p_\infty=1/3$. The mean count is four, but the chance
of finding the sensor empty is $(2/3)^{12}\approx0.77\%$. Even after
equilibration the sensor can lose **every** molecule.

You can check the equilibrium law a second way. Detailed balance between
neighbors requires $\pi_n(K-n)a=\pi_{n+1}(n+1)b$. Dividing adjacent
binomial probabilities gives precisely this ratio.

## Implement the two transitions

The [complete Rust example](https://github.com/vzordillo/okrates/blob/main/crates/okrates-core/examples/birth_death.rs)
uses `okrates-core`. Copy the blocks in order to reconstruct it. A count
and the event direction suffice because every eligible site has the same rate.

```{literalinclude} ../../crates/okrates-core/examples/birth_death.rs
:language: rust
:end-before: impl Model
```

The engine draws one of the two **aggregate** events. Multiplying the
per-site rate by the number of eligible sites here accounts for every
possible molecule. Emitting that aggregate once for each eligible site
would count the multiplicity twice.

```{literalinclude} ../../crates/okrates-core/examples/birth_death.rs
:language: rust
:start-at: impl Model
:end-before: fn check_boundaries
```

## Test the boundaries

At zero occupancy only binding is possible. At capacity only release
is possible. Test both the rate the model emits and the effect of an
invalid action. The state must survive a rejected update intact.

```{literalinclude} ../../crates/okrates-core/examples/birth_death.rs
:language: rust
:start-at: fn check_boundaries
:end-before: fn main
```

## Sample on the detector clock

Each replica starts empty. `run_ensemble` gives it a distinct random
stream. The detector reads at fixed times even when several events fall
between readings. Use `sample_trajectory` to obtain the state at each
grid point. At an event exactly on the grid, the sampler records the
state just after the event.

```{literalinclude} ../../crates/okrates-core/examples/birth_death.rs
:language: rust
:start-at: fn main
```

From the repository root, run

```bash
cargo run --locked --example birth_death > birth_death.csv
```

The first seven columns of the header and first three trajectories
show the initial half second.

```{literalinclude} ../_generated/birth_death.out
:language: text
```

Look at the first trajectory. Equal readings at 0.1 and 0.2 s could mean
that nothing happened, or that equal numbers of molecules arrived and
left. A detector sampled this way cannot measure turnover from the
changes in occupancy alone.

## When is one count enough?

If adjacent occupied sites attract, the binding rate at an empty site
depends on its neighbors. Two patterns with equal occupancy can have
different escape rates. Track the pattern and local neighborhoods
as in the [surface reaction example](../examples/index.md).

## Exercises

1. Set $K=1$. Connect the stationary mean to the open fraction of the
   [switch](switch.md). Which choice of rates reproduces that example?
2. Differentiate $Ka/(a+b)$ with respect to $a$. Check the result by
   evaluating the stationary mean at $a=0.99$ and $a=1.01$. What happens
   to the sensitivity when the sensor is nearly saturated?
3. Suppose there are initially $L$ free molecules in a sealed container.
   Each binding removes one. What are the largest possible count and
   the new binding rate if each molecule–vacancy pair reacts at rate $c$?

## Analyze the trajectories

Use the [executable notebook](../statistics/replicas.md) to test the predicted
distribution, compare the mean with the exact relaxation curve and estimate
uncertainty across replicas. For the general sampling rule, see
[event selection and residence time](../fundamentals/event-selection.md).
