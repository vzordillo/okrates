# okrates

:::{div} book-intro
okrates simulates systems that jump between discrete states at random
times. Give it the events allowed in each state and their rates; it returns
trajectories in continuous time, with the statistical checks needed to
trust them. The engine is written in Rust, with typed Python bindings for
selected models.
:::

```{raw} html
<figure class="ok-figure">
```

```{raw} html
:file: _generated/trajectory.svg
```

```{raw} html
<figcaption>A five-step trajectory from <code>random_walk</code> with seed 42.
Each horizontal segment is a residence. Every site has two exits at
rate 1 s⁻¹, so the total rate is R = 2 s⁻¹ and each Δt is exponential with
mean 1/R = 0.5 s. Simulated output, not a schematic.</figcaption></figure>
```

## From rates to a trajectory

Each step has the same three parts. The engine lists the events allowed in
the current state with their rates $r_i$ and total $R=\sum_i r_i$. It
selects event $i$ with probability $r_i/R$, advances the clock by
$\Delta t=-\ln u/R$ with $u$ uniform on $(0,1)$, and applies the change.
Repeating this gives a **trajectory**, the states and the times at which
they changed.

```{raw} html
:file: selection.html
```

```{raw} html
<noscript><figure class="ok-figure">
```

```{raw} html
:file: _generated/selection-static.svg
```

```{raw} html
<figcaption>Default state of the experiment above. Enable JavaScript to vary the rates.</figcaption></figure></noscript>
```

Double all three rates. Which probabilities change, and what happens to the
mean wait? [Derive both predictions and test them](fundamentals/event-selection.md).

## Run the walk in the figure

With [Rust installed](getting-started/index.md), run this command from the
repository root. The walker starts at site 0 on a ring of eight sites and
can hop either way.

```bash
cargo run --locked -q --example random_walk -- 42 5
```

```{literalinclude} _generated/walk.out
:language: text
```

The walker visits site 1 three times. The **second** visit starts at
2.071264 and ends at 3.343817. The last visit starts just as recording
ends, so we don't know its duration. This distinction matters when
[estimating time averages](statistics/index.md).

## Contents

| Part | What it covers |
| --- | --- |
| [Getting started](getting-started/index.md) | Install from source, choose a language, estimate a diffusion coefficient against an exact result |
| [Fundamentals of kMC](fundamentals/index.md) | Competing exponential clocks, event selection, residence time |
| [Framework guide](working-with-okrates/index.md) | From a model to a running simulation, sampling on a physical clock, replicas and resuming |
| [Model development](custom-models/index.md) | A two-state switch, then twelve of them as a binding sensor |
| [Statistical analysis](statistics/index.md) | Replicas, correlated samples and error bars; executable notebook |
| [Algorithms and performance](algorithms/index.md) | Event catalogs, update costs, floating-point limits |
| [Worked examples](examples/index.md) | Vacancy diffusion, well-mixed reactions, ion transport with site exclusion, surface reactions |
| [Scientific applications](applications/index.md) | Fe–Cr alloy kinetics, from defect transport to a grain boundary |
| [Verification and validation](validation/index.md) | Numerical checks versus comparison with experiment |
| [API reference](reference/index.md) | Rust and Python interfaces, units, barrier tables, troubleshooting |

```{toctree}
:hidden:

getting-started/index
fundamentals/index
working-with-okrates/index
custom-models/index
statistics/index
algorithms/index
examples/index
applications/index
validation/index
reference/index
bibliography
```
