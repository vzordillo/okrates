# Markov jump processes and the master equation

What does a kMC trajectory actually sample, and what can it be checked
against? This chapter defines the process, derives the equation its
probabilities obey, and runs one model through okrates and through an exact
solver side by side.

## The process

A continuous-time Markov chain on a countable state space $\mathcal S$ is
fixed by its transition rates $k_{xy}\ge 0$ for $x\ne y$ ([notation](index.md#notation)).
In a short interval $h$ the chain in state $x$ jumps to $y$ with probability

```{math}
:label: eq-rate-def
\Pr\{X(t+h)=y \mid X(t)=x\} = k_{xy}\,h + o(h), \qquad y\neq x .
```

A rate is a probability per unit time, so it carries the unit s⁻¹ and may
exceed one; only $k_{xy}h$ must be small. Collect the rates in the
generator matrix

```{math}
:label: eq-generator
Q_{xy} = k_{xy}\ (x\neq y), \qquad Q_{xx} = -R_x = -\sum_{y\ne x} k_{xy},
```

whose rows sum to zero. $R_x$ is the total escape rate from $x$. A state
with $R_x=0$ is **{term}`absorbing <Absorbing state>`**: once entered, it is never left
{cite:p}`norris1997`.

## The master equation

Let $p_x(t)$ be the probability of being in $x$ at time $t$, the fraction of
an ideal ensemble of independent copies. Over $[t,t+h)$ probability flows
into $x$ from every $y$ at rate $p_y k_{yx}$ and out of $x$ at rate
$p_x R_x$. Dividing by $h$ and letting $h\to0$ gives the master equation

```{math}
:label: eq-master
\frac{dp_x}{dt} = \sum_{y\neq x}\bigl[p_y(t)\,k_{yx} - p_x(t)\,k_{xy}\bigr],
\qquad\text{or}\qquad \frac{d\mathbf p}{dt} = \mathbf p\,Q ,
```

with $\mathbf p$ a row vector. Summing {eq}`eq-master` over $x$ gives zero,
so total probability is conserved. For a finite state space the solution is
the matrix exponential

```{math}
:label: eq-master-solution
\mathbf p(t) = \mathbf p(0)\, e^{Qt}, \qquad
\bigl(e^{Qt}\bigr)_{xy} = \Pr\{X(t)=y\mid X(0)=x\}.
```

For an irreducible finite chain, $\mathbf p(t)$ converges to the unique
stationary distribution $\pi$ with

```{math}
:label: eq-stationary
\pi\,Q = 0, \qquad \sum_x \pi_x = 1 .
```

Equation {eq}`eq-stationary` is **global balance**: total inflow equals
total outflow in every state. It does not require each pair to balance.
The stronger condition of **detailed balance**,

```{math}
:label: eq-detailed-balance
\pi_x\,k_{xy} = \pi_y\,k_{yx}\qquad\text{for all } x,y ,
```

holds for systems relaxing to thermodynamic equilibrium. A driven system,
for example a material under irradiation, can reach a stationary state that
violates {eq}`eq-detailed-balance` and carries a net probability current
$J_{xy}=\pi_x k_{xy}-\pi_y k_{yx}\ne0$. For three states on a cycle,
detailed balance holds exactly when the products of rates around the cycle
in both directions are equal. (Kolmogorov's criterion generalizes this to
every cycle of the state graph.)

## Why simulate instead of solving

Equation {eq}`eq-master-solution` is exact but needs a matrix of size
$|\mathcal S|^2$. A lattice of $N$ sites with two species has $2^N$
configurations; for $N=100$ that is about $10^{30}$. kMC never forms $Q$.
It draws one trajectory at a time, needing only the rates out of the
current state, and estimates $p_x(t)$ or any observable as an average over
trajectories {cite:p}`gillespie1976,fichthorn1991`. The price is
statistical error, which shrinks as $1/\sqrt{N_\text{traj}}$ and which the
[statistics part](../statistics/index.md) quantifies.

Each trajectory alternates two random choices: how long to stay, and
where to go. Both follow from {eq}`eq-rate-def`; the
[next chapter](event-selection.md) derives them.

(worked-example)=
## A worked example with an exact answer

The model below has three states on a cycle with six directed rates. It is a
teaching example; the rates have no physical source. The products around
the cycle are $k_{01}k_{12}k_{20}=3$ and $k_{02}k_{21}k_{10}=0.025$ (in
s⁻³), so detailed balance fails and the stationary state carries a
circulating current.

```{raw} html
<figure class="ok-figure ok-figure-narrow">
```

```{raw} html
:file: ../_generated/master-graph.svg
```

```{raw} html
<figcaption>Figure 1. State graph of the example chain; arrows carry the
rates in s⁻¹. Schematic.</figcaption></figure>
```

The example `master_equation` builds the chain as a `GraphRandomWalk`,
runs 20,000 independent replicas from state 0 with `run_ensemble`, and
records the state on a fixed grid with `sample_trajectory`. It then
computes the exact $\mathbf p(t)$ from {eq}`eq-master-solution` with
`okrates_core::testing::mat_exp` and the stationary distribution from
{eq}`eq-stationary` with `solve_stationary_ctmc`, both part of okrates.

```bash
cargo run --release --locked --example master_equation
```

```{raw} html
<figure class="ok-figure">
```

```{raw} html
:file: ../_generated/master-relaxation.svg
```

```{raw} html
<figcaption>Figure 2. Occupation probabilities: exact solution of the master
equation (lines), simulated fractions of 20,000 trajectories with ±2
standard errors (circles), stationary values (dashed). Simulated, base seed
2026.</figcaption></figure>
```

The example asserts that every simulated fraction lies within five
standard errors of the exact value and that the stationary currents
through the three pairs are equal, as global balance requires for a cycle.
Its summary line, produced by the build:

```{literalinclude} ../_generated/master_equation.summary
:language: text
```

The waits in state 0 test a second, independent prediction: they should
follow an exponential law with rate $R_0=k_{01}+k_{02}$, which the
next chapter derives as {eq}`eq-survival`. A Kolmogorov–Smirnov
test from `okrates_core::testing` checks the full distribution, not just
its mean.

```{raw} html
<figure class="ok-figure">
```

```{raw} html
:file: ../_generated/master-residence.svg
```

```{raw} html
<figcaption>Figure 3. Residence times in state 0 from one long trajectory
(bars) against the exponential prediction (line). Simulated, seed 7.</figcaption></figure>
```

## Exact references available in okrates

Every model can be tested against the process it claims to sample. For
small state spaces okrates ships the exact solvers used above, in
`okrates_core::testing`:

| Function | Computes | Used by |
| --- | --- | --- |
| `mat_exp(Q t)` | $e^{Qt}$ by scaling and squaring in double-double arithmetic | {eq}`eq-master-solution` |
| `solve_stationary_ctmc(rates)` | $\pi$ of an irreducible chain by Grassmann–Taksar–Heyman reduction | {eq}`eq-stationary` |
| `absorbing_escape_cdf(...)` | distribution of the time to absorption (phase-type) | first-passage tests |
| `ks_statistic`, `ks_pvalue` | Kolmogorov–Smirnov test of a sample against a CDF | waiting-time laws |
| `chi2_statistic`, `chi2_upper_quantile` | Pearson test of counts against probabilities | selection frequencies |

The conformance tests of the engine use the same functions on stiff,
non-reversible and absorbing chains.

## Limitations

- **Non-Markov memory.** If the next event depends on how long the system
  has waited, {eq}`eq-rate-def` fails. Extend the state until it holds.
- **Time-dependent rates.** {eq}`eq-generator` assumes constant rates
  between events. A changing field requires integrating the hazard
  $\int R(t')\,dt'$ instead of {eq}`eq-master-solution`.
- **Unresolved fast events.** If some rates exceed others by many orders of
  magnitude, almost all steps are spent on the fast ones. The exact
  solution still holds; the cost does not.

