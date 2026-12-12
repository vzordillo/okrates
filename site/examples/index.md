# Worked examples

Each experiment changes one part of the model. Run the commands from the
repository root. The plots show archived studies, including sweeps beyond
the individual commands. See the [archived configurations and outputs](https://github.com/vzordillo/okrates/blob/aaf65508625326d426eb0eea995aa970c67a774e/README.md#test-cases)
for the original comparisons.

## Walks and vacancy diffusion

On a graph, [test the event probabilities](../fundamentals/event-selection.md)
without choosing any physical length. To predict diffusion, assign a length
to each hop. For an unbiased vacancy on a body-centred cubic lattice,
the unwrapped mean squared displacement has slope $6D=6\Gamma a^2$.
[Estimate it in Rust or Python](../getting-started/first-simulation.md).
Correlated atom hops require a different calculation.

## Well-mixed reactions

For $E+S\rightleftharpoons ES\to E+P$, binding has propensity
$k_b N_E N_S$. Unbinding and product formation compete at rates
$k_u N_{ES}$ and $k_c N_{ES}$. Assume homogeneous mixing and a fixed volume.

```bash
cargo run --release --locked --example reaction_network -- \
  --e0 20 --s0 80 --k-bind 0.02 --k-unbind 0.5 --k-cat 0.4 \
  --t-end 15 --runs 64 --seed 42
```

Look for `conservation = verified`. Every reaction preserves $N_E+N_{ES}=20$
and $N_S+N_{ES}+N_P=80$. This check would catch a missing product increment,
but would miss an incorrect binding rate.

```{raw} html
<figure class="ok-figure" aria-label="Enzyme reaction network populations over time">
```

```{raw} html
:file: ../_generated/assets/reaction-network-mm.svg
```

```{raw} html
</figure>
```

## Ion transport with site exclusion

On a face-centred cubic lattice a single ion has 12 equivalent exits with
hop length $a/\sqrt{2}$, giving $D_0=12\Gamma(a^2/2)/6=\Gamma a^2$.

```bash
cargo run --release --locked --example ionic_diffusion -- \
  --lattice fcc --cells 4 4 4 --ions 1 --rate 1e10 --lattice-a 4e-10 \
  --t-end 1e-8 --runs 256 --seed 42
```

Expect about $1.6\times10^{-9}$ m²/s. Increase `--ions` to 64.
Occupied destinations now block moves and the tracer and collective
coefficients can differ. Exclusion alone omits long-range electrostatics.

```{raw} html
<figure class="ok-figure" aria-label="Transport versus ion occupancy on the FCC lattice">
```

```{raw} html
:file: ../_generated/assets/ionic-diffusion-fcc.svg
```

```{raw} html
</figure>
```

## Surface reactions

Adsorbed CO and a neighboring oxygen atom can react, releasing one
CO₂ molecule and freeing two sites. Surface turnover is the number of
products divided by elapsed time and site count.

```bash
cargo run --release --locked --example surface_catalysis -- 19 32 0.5 8 8 1.0 1.0
```

For 32 replicas of an initially empty $8\times8$ surface, check that
CO, O and vacant fractions sum to one. The archived run gives roughly
7.8 products per site per second. This average includes initial adsorption.
Increase the measurement time to assess the transient.

```{raw} html
<figure class="ok-figure" aria-label="Surface coverages and CO₂ turnover">
```

```{raw} html
:file: ../_generated/assets/surface-catalysis-co.svg
```

```{raw} html
</figure>
```
