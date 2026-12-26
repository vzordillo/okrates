---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# How many observations are independent?

A detector records the number of occupied sites every 0.1 s. We have
4,096 runs and 21 readings per run between 2 and 4 s, for a total of
86,016 readings. How precisely do we know the mean occupancy?

We will check the simulations against an exact distribution, then calculate
two different error bars for the same mean. Only one accounts for the
dependence between readings.

## Read the experiment

The [birth–death model](https://vzordillo.github.io/okrates/custom-models/birth-death.html) starts with 12 empty
sites. Each empty site binds at 1 per second and each occupied site releases
at 2 per second. Rust generated the trajectories. The Python cells below
use NumPy and Matplotlib to analyze them.

<p class="experiment-files">
<a href="replicas.ipynb" download>Download notebook</a>
<a href="birth_death.csv" download>Download trajectories (CSV)</a>
</p>

Save both files together and open `replicas.ipynb` in Jupyter with NumPy
and Matplotlib installed. Each CSV row holds a replica ID followed by the
occupied counts. The column headings give physical times in seconds.

```{code-cell} python
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
style = Path("../figures/okrates.mplstyle")  # documentation figure style
if style.exists():
    plt.style.use(style.resolve())
%config InlineBackend.figure_formats = ["svg"]

path = Path("birth_death.csv")
if not path.exists():
    path = Path("../_generated/birth_death.csv")  # documentation build

with path.open() as file:
    times = np.array(file.readline().strip().split(",")[1:], dtype=float)
    data = np.loadtxt(file, delimiter=",", dtype=int)

sites, on, off = 12, 1.0, 2.0
counts = data[:, 1:]
runs = len(counts)
assert counts.shape == (4096, 41)
np.testing.assert_array_equal(data[:, 0], np.arange(runs))
np.testing.assert_allclose(times, np.arange(41) / 10)
assert np.all(counts[:, 0] == 0)
assert np.all((counts >= 0) & (counts <= sites))
print("First run at 0.0 through 0.5 s:", counts[0, :6])
```

## Check the approach to equilibrium

A site initially empty has occupation probability
$p(t)=p_\infty(1-e^{-(a+b)t})$, where $a$ is the binding rate,
$b$ the release rate and $p_\infty=a/(a+b)$. Independent sites give
$\mathbb E[N(t)]=12p(t)$ and $\mathrm{Var}[N(t)]=12p(t)(1-p(t))$.

At each fixed time we have one observation per independent replica.
The standard error of the sample mean equals the standard deviation
of a single observation divided by $\sqrt{4096}$.

```{code-cell} python
rate = on + off
p = on / rate * (-np.expm1(-rate * times))
expected = sites * p
variance = sites * p * (1 - p)
mean = counts.mean(axis=0)
se = np.sqrt(variance / runs)

# Time zero is deterministic, so its standard error is zero.
z = (mean[1:] - expected[1:]) / se[1:]
print(f"Largest absolute deviation: {abs(z).max():.2f} standard errors")
assert abs(z).max() < 5
```

The five-standard-error threshold is a regression check over 40 correlated
times. A single point outside a two-standard-error band would be quite
plausible in this comparison.

```{code-cell} python
---
tags: [hide-input]
mystnb:
  image:
    alt: The mean approaches four occupied sites within two seconds while a single trajectory fluctuates.
---

fig, ax = plt.subplots(figsize=(6.2, 3.5), layout="constrained")
ax.plot(times, counts[0], "o", ms=4, color="#6b7280", label="One run")
ax.plot(times, expected, color="#D55E00", lw=1.2, linestyle="--", label="Exact mean")
ax.plot(times[::2], mean[::2], "o", mfc="white", mec="#0072B2",
        label="Mean of 4,096 runs")
ax.axvspan(2, 4, color="#6b7280", alpha=0.10)
ax.set(xlabel="time t [s]", ylabel="occupied sites n", xlim=(-0.03, 4.03))
ax.legend(ncols=3, loc="upper center")
ax.set_ylim(-0.4, max(7, counts[0].max() + 2))
plt.show()
```

The shaded window begins after six relaxation times. At 2 s the predicted
mean is still $4e^{-6}\approx0.010$ sites below its limiting value.
We can account for that small transient exactly.

## Check the distribution

A simulator that returned four occupied sites for every late reading
would come close to the right mean. Would it also get the fraction of
completely empty systems right? At 4 s compare all 13 outcomes against
the binomial probabilities.

```{code-cell} python
from math import comb

n = np.arange(sites + 1)
q = p[-1]
prob = np.array([comb(sites, k) * q**k * (1 - q)**(sites - k) for k in n])
observed = np.bincount(counts[:, -1], minlength=sites + 1) / runs
print(f"Empty at 4 s (measured):  {observed[0]:.3%}")
print(f"Empty at 4 s (predicted): {prob[0]:.3%}")

# Total variation distance estimates the discrepancy across all bins.
distance = abs(observed - prob).sum() / 2
print(f"Total variation distance: {distance:.4f}")
assert distance < 0.05
```

```{code-cell} python
---
tags: [hide-input]
mystnb:
  image:
    alt: Simulated occupancy frequencies follow the binomial probabilities with a peak at four sites.
---

fig, ax = plt.subplots(figsize=(6.2, 3.4), layout="constrained")
ax.bar(n, observed, width=0.7, color="#0072B2", label="Simulated")
ax.plot(n, prob, "o", color="#D55E00", markeredgecolor="white", label="Exact")
ax.set(xlabel="occupied sites n at t = 4 s", ylabel="probability", xticks=n)
ax.legend()
plt.show()
```

The distance is the largest difference in probability assigned to any
set of counts. A value of 0.05 means five percentage points. This tolerance
checks the overall fit. A rare tail with probability much smaller than
$1/4096$ needs a larger ensemble or a dedicated rare-event method.

## Estimate uncertainty across replicas

Let $Y_r$ be the mean of the 21 readings from replica $r$ in the shaded
window. Every replica has the same number of readings, so averaging
the $Y_r$ gives exactly the same estimator as pooling all readings.
The standard errors differ.

```{code-cell} python
late = times >= 2
window = counts[:, late]
per_run = window.mean(axis=1)
estimate = per_run.mean()
independent_se = window.std(ddof=1) / np.sqrt(window.size)
replica_se = per_run.std(ddof=1) / np.sqrt(runs)
half_width = 1.96 * replica_se

print(f"Mean occupancy:         {estimate:.4f}")
print(f"SE by reading:          {independent_se:.4f}")
print(f"SE by replica:          {replica_se:.4f}")
print(f"Approx. 95% CI: [{estimate-half_width:.4f}, {estimate+half_width:.4f}]")
print(f"Exact grid average:     {expected[late].mean():.4f}")
```

The target is the mean at these **discrete observation times**. An integral
over a continuous time window would instead weight each state by its
residence time. The interval uses a normal approximation across independent
runs. It quantifies sampling uncertainty for these fixed rates.

The exact grid average lies inside the replica interval. Using the smaller
standard error would put the exact value outside the interval for these
same data. Why do repeated readings of the sensor cost us this much precision?

## Verify the effect of correlation

For $t_j\ge t_i$, one site's conditional mean relaxes exponentially from
its value at $t_i$. Summing over sites, the excess above equilibrium
at $t_i$ predicts the excess at $t_j$ with multiplier
$e^{-(a+b)(t_j-t_i)}$. Consequently

$$
C_{ij}=\mathrm{Cov}(N(t_i),N(t_j))
=\mathrm{Var}(N(\min(t_i,t_j)))\,e^{-(a+b)|t_j-t_i|}.
$$

If we average $K$ readings in each of $m$ independent runs, the variance
of the grand mean is $\sum_{ij} C_{ij}/(m K^2)$. Treating readings as
independent discards every off-diagonal term.

```{code-cell} python
t = times[late]
v = variance[late]
earlier = np.minimum.outer(np.arange(len(t)), np.arange(len(t)))
lag = abs(t[:, None] - t[None, :])
covariance = v[earlier] * np.exp(-rate * lag)
exact_se = np.sqrt(covariance.mean() / runs)
print(f"Exact SE: {exact_se:.4f}")
print(f"Underestimation factor: {replica_se / independent_se:.2f}")
assert abs(replica_se / exact_se - 1) < 0.08
assert abs(estimate - expected[late].mean()) < 5 * exact_se
```

At equilibrium the correlation between readings 0.1 s apart is
$e^{-0.3}\approx0.74$. A high reading tends to be followed by another high
reading. Treating the whole row as one independent unit preserves this
dependence without requiring the covariance formula. This works even for
a new model whose exact solution is unknown.

## Exercises

1. Keep every fifth column of the late window. Recompute both standard
   errors. Why does their ratio move closer to one?
2. Use the first 256, 1,024 and 4,096 rows. Compare the standard error with
   the $1/\sqrt{m}$ prediction. The three estimates share data.
3. Double both rates in Rust and regenerate the CSV. Update `on` and `off`
   above. Predict how the equilibrium histogram and the correlation at a
   fixed lag will change before rerunning the notebook.

## Further reading

For correlated output from a single long trajectory, see
[Flyvbjerg and Petersen (1989)](https://doi.org/10.1063/1.457480) on
blocking. For a ratio of two correlated measurements, return to the
[jackknife example](https://vzordillo.github.io/okrates/statistics/estimators.html#ratios-the-jackknife).
