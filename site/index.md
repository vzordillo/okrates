# okrates

**A modular framework for kinetic Monte Carlo simulation**

okrates is a general-purpose framework for simulating continuous-time stochastic systems governed by discrete transitions. Built in Rust with typed Python bindings, it provides extensible simulation components, efficient event selection, reproducible execution and statistical analysis within a unified computational framework.

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Get started
:link: getting-started/index
:link-type: doc

Install okrates and run a first simulation.
:::

:::{grid-item-card} Learn the fundamentals
:link: fundamentals/index
:link-type: doc

The kinetic Monte Carlo method, independent of any language.
:::

:::{grid-item-card} Build a model
:link: custom-models/index
:link-type: doc

Implement your own states, events and rates.
:::

:::{grid-item-card} API reference
:link: reference/index
:link-type: doc

Rust and Python interfaces, schemas and notation.
:::
::::

```{mermaid}
flowchart LR
    A["Model<br/>(states, events, rates)"] --> B["Event catalog"]
    B --> C["BKL step<br/>(select, wait, apply)"]
    C --> D["Observables and samples"]
    D --> E["Analysis"]
```

## Minimal example

::::{tab-set}
:sync-group: lang

:::{tab-item} Rust
:sync: rust

```rust
// placeholder: replaced in phase 2b
```
:::

:::{tab-item} Python
:sync: python

```python
# placeholder: replaced in phase 2b
```
:::
::::

## Same example, further down

Switching the language above switches this tab set too.

::::{tab-set}
:sync-group: lang

:::{tab-item} Rust
:sync: rust

```rust
// placeholder: replaced in phase 2b
```
:::

:::{tab-item} Python
:sync: python

```python
# placeholder: replaced in phase 2b
```
:::
::::

```{toctree}
:hidden:

getting-started/index
fundamentals/index
working-with-okrates/index
custom-models/index
statistics/index
examples/index
applications/index
algorithms/index
validation/index
reference/index
```
