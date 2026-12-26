(uncertainty)=
# Propagating parameter uncertainty

Rates come from barriers and prefactors with uncertainties of their own
(see the barrier sensitivity in {eq}`eq-barrier-sensitivity`). The spread
of a prediction caused by those uncertainties is often larger than its
sampling error. okrates offers two ways to estimate it: propagate samples
of the parameters through the simulation, or combine derivatives with a
covariance matrix to first order.

## Sampling the parameters

Draw parameter samples $\theta_1, \dots, \theta_K$ from their distribution
and run $N$ replicas of each. With $F_{kr}$ the result of replica $r$ of
sample $k$, the sample mean and its squared standard error are

```{math}
:label: eq-sample-mean
\begin{aligned}
m_k &= \frac1N \sum_{r=1}^N F_{kr}, \\
e_k &= \frac{s_k^2}{N} = \frac{1}{N(N-1)} \sum_{r=1}^N (F_{kr} - m_k)^2 .
\end{aligned}
```

The quantity of interest is the variance of the conditional mean
$g(\theta) = \mathbb E[F \mid \theta]$ over the parameter distribution. The
spread of the $m_k$ overestimates it, because each $m_k$ also carries
replica noise with variance $\mathbb E[e_k]$. Subtracting that noise gives
the unbiased estimate

```{math}
:label: eq-parameter-variance
\begin{aligned}
V_\theta &= \frac{1}{K-1} \sum_{k=1}^K (m_k - \bar m)^2 \;-\; \frac1K \sum_{k=1}^K e_k , \\
\bar m &= \frac1K \sum_k m_k .
\end{aligned}
```

$V_\theta$ is not clipped at zero: a negative value means the parameter
effect is smaller than the replica noise can resolve, and clipping it
would bias the estimate upward. Its standard error is the delete-one
jackknife over samples {eq}`eq-jackknife`.

In okrates, `propagate(samples, N, base_seed, run)` calls
`run(&theta_k, ctx)` for every pair and returns a `Propagation` with
`means()` ($m_k$), `squared_errors()` ($e_k$),
`parameter_variance()` ({eq}`eq-parameter-variance` with its jackknife
error), `mean()` ($\bar m$ with its error) and `quantiles()`, the 5 %,
50 % and 95 % quantiles of the $m_k$ by linear interpolation between
order statistics. Replica $r$ of sample $k$ gets the replica id $kN + r$,
so every run has its own random-number key ({ref}`clock-and-rng`), and
results do not depend on the number of threads. At least 3 samples and 2
replicas per sample are required.

## First-order propagation

For small parameter uncertainties, linearise $g$ about the nominal
parameters: with the gradient $J_j = \partial g/\partial\theta_j$ and the
parameter covariance $\Sigma$,

```{math}
:label: eq-first-order
\operatorname{Var}[g(\theta)] \approx J^{\mathsf T}\, \Sigma\, J .
```

$J$ comes from the likelihood-ratio estimator ({ref}`sensitivity`) or from
central finite differences (such as `fd_sensitivity` and
`okrates.fecr_martinez_sensitivity`), and is itself noisy, with covariance
$C = \operatorname{Cov}(\hat J)$. Plugging the
noisy $\hat J$ into {eq}`eq-first-order` overestimates on average, since

```{math}
:label: eq-first-order-bias
\mathbb E\bigl[\hat J^{\mathsf T} \Sigma \hat J\bigr]
= J^{\mathsf T} \Sigma J + \operatorname{tr}(\Sigma C) .
```

`first_order(j, sigma, j_cov)` returns both terms side by side,
$(\hat J^{\mathsf T}\Sigma\hat J,\ \operatorname{tr}(\Sigma C))$, and does
not subtract the second, so that a reader can see when the noise in $J$
matters. Both `sigma` and `j_cov` must be $p \times p$ with
$p = \text{len}(j)$, all entries of `j`, `sigma` and `j_cov` must be
finite, and `sigma` must be symmetric and positive semi-definite under a
scale-invariant per-pair symmetry and correlation check ($10^{-12}$
tolerance); violations panic in `first_order` (`try_first_order` returns
`Err(&'static str)` instead), while the Python binding
`okrates.first_order_variance` (which also requires $p \ge 1$) raises
`ValueError`.

## Example: a lognormal rate

The example `uncertainty_lognormal` propagates a lognormal rate $a$
through the stationary occupation of state 1 of a two-state chain,
$g(a) = a/(a+1)$, whose exact variance over the parameter samples is
computed in the example. It compares {eq}`eq-parameter-variance` and
{eq}`eq-first-order` with that value:

```{literalinclude} ../_generated/uncertainty.summary
:language: text
```

The test `uncertainty_lognormal_matches_exact_variance` checks that
$V_\theta$ lies within five standard errors of the exact value. The
full-tier tests `u1_small_spread_matches_lognormal_variance` and
`u2_moderate_spread_matches_lognormal_and_exceeds_first_order` do the same
for a lognormal rate with small and moderate spread, the second showing
first order falling short once the spread is no longer small.

## Limitations

- First order is accurate only while $g$ is close to linear over the
  spread of $\theta$. For rates, which are exponential in barriers, this
  fails quickly; compare with sampling before trusting it.
- Sampling needs enough samples $K$ for the quantiles to be meaningful;
  the 5 % and 95 % quantiles of 20 samples rest on one or two values.
- Both methods take the parameter distribution as given. Its choice,
  including correlations between barriers, usually dominates the result.
