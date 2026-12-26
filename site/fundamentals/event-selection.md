# Event selection and residence time

Suppose three exits compete at rates 1, 2 and 3 s⁻¹. Does the fastest exit
always win? How long will the system wait? Both answers follow from the
definition of a rate {eq}`eq-rate-def`, and together they are the whole of
one kMC step {cite:p}`gillespie1976,bortz1975`.

## Competing exponential clocks

In the current state let events $i=1,\dots,M$ have constant rates
$r_i\ge0$ ([notation](index.md#notation)). By {eq}`eq-rate-def`, event $i$
alone would fire in $[t,t+h)$ with probability $r_ih+o(h)$, so the
probability that it has not fired by $t$ is $e^{-r_it}$: each event is an
exponential clock. The clocks are independent, so the probability that
**none** has fired by $t$ is the product, the survival function

```{math}
:label: eq-survival
S(t) = \prod_{i=1}^{M} e^{-r_i t} = e^{-Rt}, \qquad R=\sum_{i=1}^{M} r_i .
```

The probability density that event $i$ fires first, at time $t$, is its own
density times the survival of all others:

```{math}
:label: eq-joint
f_i(t) = r_i e^{-r_i t}\prod_{j\neq i} e^{-r_j t} = \frac{r_i}{R}\;\cdot\; R\,e^{-Rt}.
```

The factorization in {eq}`eq-joint` carries the two results of this chapter.
Integrating over $t$ gives the probability that $i$ is the next event,

```{math}
:label: eq-selection
P_i = \int_0^\infty f_i(t)\,dt = \frac{r_i}{R},
```

and summing over $i$ gives the density of the waiting time,
$f(t)=Re^{-Rt}$. Because $f_i(t)$ is a product of a function of $i$ and a
function of $t$, **which event fires and when it fires are independent**
given the current state. The fastest event does not always win; it wins
with probability $r_i/R$.

## Sampling both choices

Draw two independent uniform numbers. For the event, draw $v\in[0,1)$ and
pick the first index whose cumulative rate exceeds $vR$:

```{math}
:label: eq-select-rule
i = \min\Bigl\{\, j : \sum_{l=1}^{j} r_l > vR \Bigr\}.
```

The strict inequality gives each event a right-open interval of width
$r_i$, so an event with $r_i=0$ can never be chosen. For the time, draw
$u\in(0,1)$ and invert $S(\Delta t)=u$:

```{math}
:label: eq-residence
\Delta t = -\frac{\ln u}{R}, \qquad \mathbb E[\Delta t]=\frac1R,\qquad
\operatorname{sd}[\Delta t]=\frac1R .
```

If $R=0$ the state is absorbing and there is no next event.

**In okrates.** `Engine::step` draws $v$ and $u$ from the dynamics stream
of a `KmcRng` (ChaCha12). `open01` maps 52 random bits to the open grid
$\{(j+\tfrac12)\,2^{-52}\}$, so $u$ is never 0 or 1 and $\ln u$ is always
finite. The catalog applies {eq}`eq-select-rule`: `DirectCatalog` by
accumulating prefix sums in $O(M)$ and binary-searching them in
$O(\log M)$, `SumTreeCatalog` by descending a tree of partial sums (see
[algorithms](../algorithms/index.md)). The clock adds $\Delta t$ with
compensated summation {cite:p}`moller1965,kahan1965`, so that very short
waits are not lost against a large elapsed time. A state with $R=0$
returns `Step::Absorbed` without consuming a random number.

## Experiment with the intervals

The bar below partitions $[0,1)$ into the intervals of
{eq}`eq-select-rule`, in event order. Move **Draw** to 0.50. With the
default rates this lands exactly on the start of C, and the right-open rule
selects C. The curve is $S(t)$ from {eq}`eq-survival`; the draw controls
only the event, so moving it leaves the curve unchanged.

```{raw} html
:file: ../selection.html
```

```{raw} html
<noscript><figure class="ok-figure">
```

```{raw} html
:file: ../_generated/selection-static.svg
```

```{raw} html
<figcaption>Default state of the experiment. Enable JavaScript to vary the rates.</figcaption></figure></noscript>
```

Double all three rates. Each interval keeps its width, because
{eq}`eq-selection` depends only on ratios, but the curve now reaches $1/e$
at $1/12$ s instead of $1/6$ s. Set all rates to zero to see absorption.

## Test the prediction in Rust

A walk on a ring of four sites has, from every site, offsets 1, 2 and 3
with rates 1, 2 and 3 s⁻¹. The escape rate is the same everywhere, so every
step is an independent sample of {eq}`eq-selection` and
{eq}`eq-residence`. `Simulation::step` performs the selection and advances
the clock; the chosen offset is recovered from the endpoints.

```{literalinclude} ../../crates/okrates-core/examples/event_selection.rs
:language: rust
```

```bash
cargo run --locked --example event_selection
```

```{literalinclude} ../_generated/event_selection.out
:language: text
```

For $N$ draws each frequency has standard error $\sqrt{P_i(1-P_i)/N}$, and
by {eq}`eq-residence` the mean wait has standard error $1/(R\sqrt N)$. The
example checks all four estimates against five standard errors with seed
42. Matching means alone cannot verify the whole law; the
[master-equation example](worked-example)
tests the full waiting-time distribution with a Kolmogorov–Smirnov test.

## Limitations

- **Rounding of small rates.** In binary64, a rate smaller than about
  $2^{-53}$ of the running sum does not change the sum, and its interval in
  {eq}`eq-select-rule` vanishes. Compare [direct and tree
  summation](../algorithms/index.md) before trusting a rare event.
- **Pooled waits.** If the escape rate differs between states, pooled waits
  mix exponentials with different $R$ and are not exponential. Test each
  state, or each value of $R$, separately.
- **Constant rates.** {eq}`eq-survival` assumes rates fixed during the wait.

## Exercises

1. For the default rates, predict the fraction of waits longer than 0.5 s
   from {eq}`eq-survival`. Capture `dt` in `Step::Fired`, count them, and
   compare with $e^{-3}\approx 0.0498$.
2. Change the rates at one site only. Why does pooling all waits now mix
   several distributions, and how would you test them separately?

