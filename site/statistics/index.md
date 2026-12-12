# Statistical analysis

A trajectory can contain thousands of readings and still carry very
little information about a slow process. Start with the question you
want the data to answer, then choose which observations to average.

```{toctree}
:maxdepth: 1

replicas
```

The notebook includes the trajectories and an exact solution. You can
start with the supplied data or [generate your own in Rust](../custom-models/birth-death.md).

## Decide what you are averaging

For an observable $A$ measured in the state $x_i$ before jump $i$, compare

$$
\bar A_{\rm event}=\frac1N\sum_i A(x_i),\qquad
\bar A_{\rm time}=\frac{\sum_i A(x_i)\Delta t_i}{\sum_i\Delta t_i}.
$$

At stationarity a state with probability $\pi_x$ contributes visits at
rate $\pi_x R_x$. Counting visits overweights fast states. The
[switch experiment](../custom-models/switch.md) gives 1/2 by visits and
2/3 by time. For a measurement window, clip waits at both boundaries.

## Equilibration and independent data

Start replicas from contrasting initial states. Compare early and late
time windows, then increase the discarded transient until results agree
within uncertainty. This diagnostic cannot rule out trapping in an
unvisited basin. Adjacent time samples can be strongly correlated.
Estimate uncertainty across independent replicas or blocks much longer
than the correlation time.

## Jackknife a ratio

In [the diffusion experiment](../getting-started/first-simulation.md),
each replica supplies a pair $(s_r,t_r)$. Compute $\hat D=\sum s_r/(6\sum t_r)$.
Averaging individual ratios gives short runs more weight per unit time.
Delete replica $r$ from **both** sums to get $D_{(-r)}$. With $m$ replicas
and leave-one-out mean $\bar D_{(-)}$, the jackknife standard error is

$$
s_J=\sqrt{\frac{m-1}{m}\sum_r (D_{(-r)}-\bar D_{(-)})^2}.
$$

For many independent replicas and an approximately normal estimator,
$\hat D\pm1.96s_J$ is an approximate 95% interval. It does not account for systematic
errors in the rates. Repeat with twice the run length and a larger cell
to look for time and finite-size bias.

## Sensitivity and parameter uncertainty

Estimate a derivative by comparing nearby parameter values. Halve the
perturbation to check truncation error and monitor sampling noise.
Alternatively, for a fixed observation time and differentiable rates
with unchanged support, the path likelihood score sums derivatives of
log fired rates and subtracts the integrated derivative of the escape
rate. Include any parameter dependence of the initial distribution.

For a scalar prediction with gradient $J$ and input covariance $\Sigma$,
first-order propagation gives $J^\mathsf{T}\Sigma J$. The
[Python API](../reference/python.rst) exposes `first_order_variance`.
Strong curvature or a noisy gradient warrants a separate convergence study.
