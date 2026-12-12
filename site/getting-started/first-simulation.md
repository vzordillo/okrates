# Your first simulation

## Overview

This chapter runs a complete kinetic Monte Carlo calculation and checks it against an exact result. A single vacancy hops on a body-centred cubic (BCC) lattice. We estimate its diffusion coefficient from many independent trajectories and compare the estimate with the value that theory predicts.

The same calculation is shown in Rust and in Python. Both call the same engine with the same seeds, so they print identical numbers. Choosing a language on one code block switches every block on the page.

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

This is the exact value our simulation must reproduce.

## Implementation

The program runs $R = 200$ independent replicas, each with its own seed. Each replica makes 1000 jumps from the same starting site on a periodic box of $4 \times 4 \times 4$ cells. The box is periodic, but the displacement is tracked without wrapping, so $r^2$ is the true displacement.

From each replica it keeps the final squared displacement $s_r$ and the elapsed time $t_r$. It then estimates

$$
\hat D = \frac{\sum_r s_r}{6 \sum_r t_r}.
$$

The uncertainty comes from the delete-one jackknife: the estimate is recomputed 200 times, each time leaving one replica out, and the spread of those values gives the standard error.

::::{tab-set}
:sync-group: lang

:::{tab-item} Rust
:sync: rust

```{literalinclude} ../../crates/okrates-models/examples/first_simulation.rs
:language: rust
```

Run it from the repository root:

```console
cargo run -p okrates-models --example first_simulation
```
:::

:::{tab-item} Python
:sync: python

```{literalinclude} ../../examples/python/first_simulation.py
:language: python
```

Run it after installing the package:

```console
python examples/python/first_simulation.py
```
:::
::::

## Computational experiment

The parameters are illustrative values for iron, not a validated parameterization: $\nu = 10^{13}\ \mathrm{s^{-1}}$, $E_m = 0.65$ eV, $T = 800$ K and $a = 2.8665 \times 10^{-10}$ m. The seeds are $1, \dots, 200$.

## Results

The output below is produced by running the Rust example when this page is built. The Python example prints the same lines.

```{literalinclude} ../_generated/first_simulation.out
:language: text
```

`d_exact` is $\Gamma a^2$. `d_hat` is the simulation estimate, and `se` is its jackknife standard error. `z` is the deviation from the exact value in units of the standard error.

## Verification

Automated tests run both examples on every change to the code. They check three things:
- $|z| < 3$;
- the printed rate equals the library's Arrhenius rate exactly;
- the Rust and Python results agree to a relative $10^{-12}$ (in practice they agree to the last bit).

Each test was also checked to fail with a deliberate error: dividing by 3 instead of 6 in $\hat D$ gives $z \approx 18$.

## Interpretation

The estimate agrees with $\Gamma a^2$ within its statistical uncertainty. This confirms the pieces the engine combines:
- the event rates;
- the selection of each jump in proportion to its rate;
- the exponentially distributed waiting time between jumps;
- the unwrapped displacement across the periodic boundary.

An error in any of them would shift $\hat D$ by far more than one standard error.

## Limitations

- **This is the vacancy's own diffusion coefficient.** The diffusion of an atom carried by the vacancy is slower, because successive atom jumps are correlated. That correlation is the subject of a later chapter.
- **The parameters are illustrative.** They demonstrate the method and are not fitted to experiment.
- **The statistical uncertainty shrinks as $1/\sqrt{R}$.** About one run in twenty is expected to fall more than two standard errors from the exact value.

## Exercises

1. Change the temperature to 600 K and 1000 K. Check that $\hat D$ follows $\Gamma a^2$, and plot $\ln \hat D$ against $1/T$ to recover $E_m$ from the slope.
2. Double the number of replicas and confirm that the standard error falls by about $\sqrt 2$.
3. Replace the jackknife with the standard error of the per-replica ratios $s_r / (6 t_r)$ and compare the two.

## Further reading

- *Fundamentals of kinetic Monte Carlo* (Part II) derives the event selection and waiting-time rules used here.
- *Statistics and scientific computing* (Part V) treats ratio estimators and the jackknife in detail.
