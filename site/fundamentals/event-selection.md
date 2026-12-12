# Event selection and residence time

Suppose three exits compete at rates 1, 2 and 3 per second. Does the fastest
exit always win? How long will we wait? We can answer both questions from
the same calculation.

## The first clock to ring

Imagine one independent exponential clock per exit. For constant rates
$r_i\ge 0$, the chance that **none** has rung by time $t$ is

$$
S(t)=\prod_{i=1}^M e^{-r_i t}=e^{-Rt},\qquad R=\sum_{i=1}^M r_i.
$$

The joint probability that exit $i$ rings first in $[t,t+dt)$ is
$r_i e^{-Rt}dt$ to first order. For $R>0$, integrating over time gives
$P_i=r_i/R$. Factoring the joint density as $P_i R e^{-Rt}$ shows that
the choice and waiting time are independent given the current state.

Draw two independent uniform numbers. For $v\in[0,1)$ choose the first
event whose cumulative rate **exceeds** $vR$. For $u\in(0,1)$ solve
$S(\Delta t)=u$ to obtain

$$
\Delta t=-\frac{\ln u}{R},\qquad
\mathbb E[\Delta t]=\int_0^\infty S(t)\,dt=\frac{1}{R}.
$$

If $R=0$, stop. There is no next event.

## Experiment with the intervals

The bar partitions the unit interval in event order. Move **Draw** to
0.50. With the default rates this lands exactly on the start of C.
The curve shows the fraction of trajectories still waiting at each time.
The draw controls only the event, so moving it leaves the curve unchanged.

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

Double all three rates. Each interval keeps its width, but the curve now
reaches $1/e$ at $1/12$ second. Set all rates to zero to see absorption.

## Test the prediction in Rust

Walk around four sites on a ring. From every site, offsets 1, 2 and 3
have rates 1, 2 and 3 per second respectively. The escape rate stays
constant, so every step gives another independent observation of the
same waiting law. `Simulation::step` performs the selection and advances
the clock. We recover the chosen offset from the endpoints.

```{literalinclude} ../../crates/okrates-core/examples/event_selection.rs
:language: rust
```

```bash
cargo run --locked --example event_selection
```

## Results and verification

```{literalinclude} ../_generated/event_selection.out
:language: text
```

For $N$ draws, each frequency has standard error $\sqrt{P_i(1-P_i)/N}$.
An exponential wait has standard deviation $1/R$, so the standard error
of its mean is $1/(R\sqrt N)$. The example checks all four estimates
against five standard errors using seed 42. This catches large scaling
errors. Matching the mean alone cannot verify the full distribution.

## Limits and exercises

With floating-point arithmetic a tiny rate added to a large partial sum
can leave it unchanged. Its selection interval then disappears. Compare
[direct and tree summation](../algorithms/index.md) before trusting a rare event.

1. For the default rates, predict the fraction of waits longer than 0.5 s.
   Capture `dt` in `Step::Fired` and count them. Compare with $e^{-3}$.
2. Change one site's rates only. Explain why pooling all waits now mixes
   several distributions. How could you test them separately?

## Further reading

[Bortz, Kalos and Lebowitz (1975)](https://doi.org/10.1016/0021-9991(75)90060-1)
developed a rejection-free algorithm for spin systems.
[Gillespie (1977)](https://doi.org/10.1021/j100540a008) derives the direct
method for chemical reactions. Next, [implement a switch](../custom-models/switch.md)
whose escape rate changes after every step.
