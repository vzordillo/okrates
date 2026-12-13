# Statistical analysis

A kMC result is an estimate from random trajectories. This part covers
how to turn trajectories into numbers with honest error bars, how to
compute derivatives of a result with respect to model parameters, and how
to carry parameter uncertainty through to the prediction.

| Chapter | Question it answers | okrates interface |
|---|---|---|
| {ref}`estimators` | Which average, and how large is its error? | `run_ensemble`, `mean_se`, `jackknife_ratio_mean_se` |
| {ref}`sensitivity` | How does a result change with a barrier or prefactor? | `RateDerivatives`, `SensitivityRun`, `StationarySensitivity`, `covariance_jackknife` |
| {ref}`uncertainty` | How uncertain is a result given uncertain parameters? | `propagate`, `Propagation`, `first_order` |
| [Replicas notebook](replicas.md) | How many observations are independent? | executable notebook with an exact solution |

```{toctree}
:maxdepth: 1

estimators
sensitivity
uncertainty
replicas
```

## Symbols used in this part

| Symbol | Meaning | Unit |
|---|---|---|
| $A$, $f$, $F$ | observable of a state, or of a trajectory | as observable |
| $\bar A_\text{event}$, $\bar A_\text{time}$ | average over events, over time | as $A$ |
| $t_0$, $T$ | start (burn-in) and end of a measurement window | time |
| $m$ | number of independent replicas | — |
| $y_r$, $\bar y$, $s_{\bar y}$ | replica value, mean, standard error of the mean | as $y$ |
| $\hat D_{(-r)}$, $s_J$ | estimate without replica $r$, jackknife standard error | as estimate |
| $\theta$, $p$ | model parameters, their number | as parameter |
| $W_T$ | score of a trajectory up to $T$ | 1/parameter |
| $K$, $N$ | parameter samples, replicas per sample | — |
| $m_k$, $e_k$ | mean and squared standard error for sample $k$ | as $F$, $F^2$ |
| $V_\theta$ | parameter-induced variance of the mean | $F^2$ |
| $J$, $\Sigma$, $C$ | gradient, parameter covariance, covariance of $\hat J$ | |

Symbols for states, rates and times follow the
{ref}`notation <notation>` of the Fundamentals part.
