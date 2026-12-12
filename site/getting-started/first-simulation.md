# Your first simulation

## Overview

[Set up Rust or Python](index.md) before starting.

This chapter runs a complete kinetic Monte Carlo calculation and checks it against an exact result. A single vacancy hops on a body-centred cubic (BCC) lattice. We estimate its diffusion coefficient from many independent trajectories and compare the estimate with the value that theory predicts.

The same calculation is shown in Rust and in Python. Both call the same engine with the same seeds, so their estimates should agree up to floating-point rounding.

## Theory

In a BCC lattice each site has $z = 8$ nearest neighbours at distance $\lambda = \sqrt{3}\,a/2$, where $a$ is the lattice parameter. The vacancy jumps to each neighbour with the same rate $\Gamma$, given by the Arrhenius law

$$
\Gamma = \nu \exp\!\left(-\frac{E_m}{k_B T}\right),
$$

with attempt frequency $\nu$, migration energy $E_m$ and temperature $T$.

Successive vacancy jumps are independent, so the vacancy performs a simple random walk. In three dimensions its mean squared displacement grows linearly with time,

$$
\langle r^2(t) \rangle = 6 D t ,
$$

and the diffusion coefficient follows from the jump rate and length:

$$
D = \frac{1}{6}\, z \Gamma \lambda^2 = \frac{1}{6} \cdot 8 \cdot \frac{3a^2}{4}\, \Gamma = \Gamma a^2 .
$$

This is our reference value. A finite sample will fluctuate around it.

## Design the experiment

The program runs $R = 200$ independent replicas, each with its own seed. Each replica makes 1000 jumps from the same starting site on a periodic box of $4 \times 4 \times 4$ cells. The box is periodic, but the displacement is tracked without wrapping, so $r^2$ is the true displacement.

From each replica it keeps the final squared displacement $s_r$ and the elapsed time $t_r$. It then estimates

$$
\hat D = \frac{\sum_r s_r}{6 \sum_r t_r}.
$$

To estimate uncertainty, we recompute the ratio 200 times, leaving one replica out each time. The delete-one jackknife converts the spread of these values into a standard error.

## Computational experiment

For this exercise we use illustrative values for iron, $\nu = 10^{13}\ \mathrm{s^{-1}}$, $E_m = 0.65$ eV, $T = 800$ K and $a = 2.8665 \times 10^{-10}$ m. The seeds are $1, \dots, 200$.

From the repository root, run the example in your chosen language.

::::{tab-set}
:sync-group: lang

:::{tab-item} Rust
:sync: rust

```bash
cargo run --locked -p okrates-models --example first_simulation
```
:::

:::{tab-item} Python
:sync: python

```bash
python examples/python/first_simulation.py
```
:::
::::

## Results

The output below is produced by running the Rust example when this page is built. The build also runs the Python example and compares the results.

```{literalinclude} ../_generated/first_simulation.out
:language: text
```

`d_exact` is $\Gamma a^2$. `d_hat` is the simulation estimate, and `se` is its jackknife standard error. `z` is the deviation from the exact value in units of the standard error.

## Inspect the implementation

Find the loop over seeds. Each iteration keeps a pair of measurements from
the same trajectory. In Rust the example steps the engine directly. In
Python the trajectory function returns arrays and the example keeps the
last entry of each.

::::{tab-set}
:sync-group: lang

:::{tab-item} Rust
:sync: rust

```{literalinclude} ../../crates/okrates-models/examples/first_simulation.rs
:language: rust
```
:::

:::{tab-item} Python
:sync: python

```{literalinclude} ../../examples/python/first_simulation.py
:language: python
```
:::
::::

## Verification

The example tests check that $|z|<3$, that the printed rate matches the
library's Arrhenius rate and that Rust and Python agree within a relative
tolerance of $10^{-12}$.

## Interpretation

The difference between the estimate and the exact prediction is only about
0.17 standard errors. Both diffusivities are in $\mathrm{m^2/s}$.
This check combines jump direction, timing and displacement tracking in a
single number. Compensating errors can still pass. To test the clock and
the event frequencies separately, run the [ring experiment](../fundamentals/event-selection.md).

## Limitations

- **This is the vacancy's own diffusion coefficient.** The diffusion of an atom carried by the vacancy is slower, because successive atom jumps are correlated.
- **The parameters are illustrative.** They demonstrate the method and are not fitted to experiment.
- **The statistical uncertainty shrinks as $1/\sqrt{R}$.** About one run in twenty is expected to fall more than two standard errors from the exact value.

## Exercises

1. Change the temperature to 600 K and 1000 K. Check that $\hat D$ follows $\Gamma a^2$, and plot $\ln \hat D$ against $1/T$ to recover $E_m$ from the slope.
2. Double the number of replicas and confirm that the standard error falls by about $\sqrt 2$.
3. Replace the jackknife with the standard error of the per-replica ratios $s_r / (6 t_r)$ and compare the two.

## Further reading

- [Event selection and residence time](../fundamentals/event-selection.md) derives the waiting law.
- [Statistical analysis](../statistics/index.md) explains the ratio estimator and jackknife.
