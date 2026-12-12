# okrates

:::{div} book-intro
**A modular framework for kinetic Monte Carlo simulation**

How long does a system stay in one state, and what happens next?
Use okrates to simulate discrete transitions in continuous time, from a
single molecular switch to a network of interacting particles. Build
models in Rust or run selected simulations through typed Python bindings.
:::

:::{div} book-links
[Get started](getting-started/index.md)
[Learn the fundamentals](fundamentals/index.md)
[Build a model](custom-models/index.md)
[API reference](reference/index.md)
:::

## From rates to a trajectory

List the events allowed in the current state and give each a rate.
The engine chooses an event, advances the clock by a random waiting time
and applies the change. Repeat to obtain a **trajectory**, a record of
states and the times at which they changed.

```{raw} html
:file: selection.html
```

Try doubling all three rates. Which probabilities change? What happens to
the mean wait? [Derive both predictions and test them](fundamentals/event-selection.md).

## Run a five-step walk

With [Rust installed](getting-started/index.md), run this command from the
repository root. The walker starts at site 0 on a ring and can hop either way.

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

## Choose a path

::::{grid} 1 1 3 3
:gutter: 2

:::{grid-item-card} Run an experiment
:link: getting-started/first-simulation
:link-type: doc

Estimate a diffusion coefficient and compare it with an exact result in Rust or Python.
:::

:::{grid-item-card} Develop a model
:link: custom-models/index
:link-type: doc

Build a two-state switch and combine twelve of them into a binding sensor.
:::

:::{grid-item-card} Explore the engine
:link: algorithms/index
:link-type: doc

Compare event catalogs, update costs and floating-point limits.
:::
::::

## Try a computational experiment

How much can a detector tell you in two seconds? [Simulate twelve binding
sites](custom-models/birth-death.md) or start directly with the
[Python notebook and sample data](statistics/replicas.md). Compare the
observed distribution with an exact prediction and measure how repeated
readings of the same sensor affect your error bars.

## Applications

::::{grid} 1 1 2 2
:gutter: 2

:::{grid-item-card} Enzyme kinetics
:link: examples/index
:link-type: doc
:img-top: ../assets/reaction-network-mm.svg

Track substrate consumption and check two conservation laws.
:::

:::{grid-item-card} Fe–Cr alloy kinetics
:link: applications/fecr
:link-type: doc
:img-top: ../assets/fecr-ris-segregation.svg

Follow migrating defects from bulk transport to a grain boundary.
:::
::::

Find [more worked examples](examples/index.md) or use the
[validation guide](validation/index.md) to distinguish numerical checks
from comparisons with experiment.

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
```
