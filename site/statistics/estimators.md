(estimators)=
# Estimators and error bars

A kMC run returns a random trajectory; a result is a number computed from
many of them, with an error bar. This chapter defines the averages okrates
uses, how independent replicas give honest standard errors, and how to
estimate a ratio such as a diffusion coefficient without bias from short
runs.

## Averages over events and over time

Let a trajectory visit states $x_0, x_1, \dots$, staying in $x_i$ for
$\Delta t_{i+1}$ before jump $i+1$. For an observable $A$ the two natural
averages are

```{math}
:label: eq-event-average
\bar A_\text{event} = \frac1N \sum_{i=0}^{N-1} A(x_i),
```

```{math}
:label: eq-time-average
\bar A_\text{time} = \frac{\sum_{i=0}^{N-1} A(x_i)\,\Delta t_{i+1}}{\sum_{i=0}^{N-1} \Delta t_{i+1}}
\;\approx\; \frac1T\int_0^T A\bigl(X(t)\bigr)\,dt .
```

At stationarity the time average converges to the ensemble average
$\sum_x \pi_x A(x)$ with the stationary distribution $\pi$ of
{eq}`eq-stationary`. The event average does not: state $x$ is entered at
a rate proportional to $\pi_x R_x$, so fast states are over-counted. In
the [switch](../custom-models/switch.md) experiment the gate is open on
half the visits but two thirds of the time. Use {eq}`eq-time-average`
unless the question is about events themselves (how many jumps, which
channels fired).

For a measurement window $[t_0, T]$, clip the first and last holding times
at the window edges. The [sampler](../working-with-okrates/sampling.md)
does the equivalent for values on a grid.

## Independent replicas

Successive states of one trajectory are correlated, often over many
thousands of events, so the scatter of samples within a run understates
the uncertainty. okrates estimates errors across independent replicas
instead: replica $r = 1,\dots,m$ gives one value $y_r$ (a time average, a
final-time value, a fitted slope), and

```{math}
:label: eq-replica-mean
\bar y = \frac1m \sum_{r=1}^m y_r, \qquad
s_{\bar y} = \sqrt{\frac{1}{m(m-1)} \sum_{r=1}^m (y_r - \bar y)^2 } .
```

Independence comes from the random-number keys, not from the seed values:
use `run_ensemble`, which gives each replica its own key
({ref}`clock-and-rng`). In the Fe–Cr models, `mean_se` computes
{eq}`eq-replica-mean`.

**Equilibration.** Replicas started from the same configuration share its
memory. Discard an initial transient $t_0$, start replicas from
contrasting configurations where possible, and increase $t_0$ until early
and late windows agree within their error bars. This cannot detect a basin
the run never visits. The [replicas notebook](replicas.md) walks through
these checks on the birth–death model, where the exact answer is known.

## Ratios: the jackknife

Many transport quantities are ratios. A tracer diffusion coefficient in
three dimensions is estimated from replica displacements and times as

```{math}
:label: eq-ratio-of-means
\hat D = \frac{\sum_r s_r}{6\sum_r t_r},
```

with $s_r$ the squared displacement and $t_r$ the elapsed time of replica
$r$. Averaging the per-replica ratios $s_r/(6t_r)$ instead gives every
replica equal weight regardless of length, so short, noisy runs count as
much as long ones. The standard error of a ratio of means is not given by
{eq}`eq-replica-mean`. The delete-one jackknife
{cite:p}`tukey1958,efron1982` recomputes the estimator $m$ times, each time
without one replica in **both** sums, giving $\hat D_{(-r)}$ with mean
$\bar D_{(\cdot)}$, and

```{math}
:label: eq-jackknife
s_J = \sqrt{\frac{m-1}{m} \sum_{r=1}^{m} \bigl(\hat D_{(-r)} - \bar D_{(\cdot)}\bigr)^2 } .
```

`jackknife_ratio_mean_se(numerators, denominators, scale)` in
`okrates_models::fecr_diffusion` computes {eq}`eq-ratio-of-means` and
{eq}`eq-jackknife`; `covariance_jackknife` and
`Propagation::parameter_variance` apply the same delete-one scheme to a
covariance and a variance ({ref}`sensitivity`, {ref}`uncertainty`).

**Use exact quantities where they are known.** If a denominator is known
exactly, divide by it rather than by its noisy estimate. The correlation
factor of a single vacancy, for example, is the {term}`tracer diffusivity` divided
by the vacancy diffusivity, which for one vacancy on a lattice is fixed by
the jump rate; dividing by a sampled vacancy diffusivity adds its noise to
the result. The jackknife ratio is for denominators that are themselves
random.

For many independent replicas and a nearly normal estimator,
$\hat D \pm 1.96\, s_J$ is an approximate 95 % confidence interval. It
covers sampling error only.

## Limitations

- Error bars from replicas say nothing about systematic errors: rates,
  finite cell size, finite run length. Repeat with a larger cell and a
  longer run and compare.
- The jackknife assumes independent replicas. Replicas that share an
  initial configuration are independent only after their common
  transient has been discarded.
- With few replicas ($m < 10$) the standard errors themselves are
  uncertain; report $m$ with every error bar.
