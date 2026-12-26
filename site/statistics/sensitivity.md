(sensitivity)=
# Parameter sensitivities

How much does a predicted quantity change when a barrier or a prefactor
changes? Finite differences answer this with two or more runs per
parameter and suffer from the noise of subtracting two random results.
The likelihood-ratio method estimates all derivatives from the same set of
unperturbed trajectories, by weighting each trajectory with how its
probability changes with the parameter
{cite:p}`plyasunov2007`.

## The score of a trajectory

Let the rates depend on parameters $\theta = (\theta_1,\dots,\theta_p)$.
A trajectory on $[0, T]$ fires events $e_1, e_2, \dots$ at times
$t_1 < t_2 < \dots \le T$ from states $x_0, x_1, \dots$. Its probability
density is a product of the rate of each fired event and the survival
probability {eq}`eq-survival` of each wait. Differentiating its logarithm
gives the **score**

```{math}
:label: eq-score
\begin{aligned}
W_T^{(j)} &= \sum_{t_n \le T} \frac{\partial \ln k_{e_n}(x_{n-1})}{\partial\theta_j}
\;-\; \int_0^T \frac{\partial R\bigl(X(s)\bigr)}{\partial\theta_j}\,ds, \\
\frac{\partial R(x)}{\partial\theta_j} &= \sum_e k_e(x)\,\frac{\partial\ln k_e(x)}{\partial\theta_j},
\end{aligned}
```

and for any observable $F$ of the trajectory up to $T$,

```{math}
:label: eq-lr-identity
\frac{\partial}{\partial\theta_j}\,\mathbb E[F] = \mathbb E\bigl[F\, W_T^{(j)}\bigr]
= \operatorname{Cov}\bigl(F, W_T^{(j)}\bigr),
```

the second form because $\mathbb E[W_T] = 0$. Over $m$ replicas okrates
estimates the covariance and its delete-one jackknife error with
`covariance_jackknife(f, w)` ({ref}`estimators`); using the covariance
rather than the plain mean of $F W$ removes the contribution of
$\mathbb E[F]\,\mathbb E[W]$, which is zero in expectation but not in a
sample.

For an Arrhenius rate {eq}`eq-arrhenius`,
$\partial\ln k/\partial E_m = -1/k_BT$ and $\partial \ln k / \partial \ln\nu = 1$,
so the derivatives the model has to supply are usually constants.

**Assumptions.** {eq}`eq-lr-identity` holds when the rates are
differentiable in $\theta$, the set of events with nonzero rate does not
depend on $\theta$, and neither the initial state nor $F$ depends on
$\theta$.

## In okrates

A model provides the log-rate derivatives by implementing

```rust
pub trait RateDerivatives: Model {
    fn parameter_count(&self) -> usize;
    fn ln_rate_derivatives(&self, state: &Self::State, event: &Self::Event, out: &mut [f64]);
}
```

`SensitivityRun::new(model, state, rng)` wraps a direct engine; its events,
waiting times and clock are those of a plain `Simulation` with the same
random numbers. `advance_to(T, on_event)` fires every event at or before
$T$ and returns the score vector $W_T$; a later call with a larger horizon
continues the same trajectory. Scored runs cannot be checkpointed. A
derivative that is not finite is an error
(`SensitivityError::NonFiniteDerivative`).

## Example: a two-state chain

For a chain with rates $k_{01} = a$, $k_{10} = b$ started in state 0 (the
example uses $a = 2$, $b = 1$, $T = 0.5$ and 20 000 replicas), the
probability of being in state 1 at time $T$ is

```{math}
:label: eq-two-state-p1
p_1(T) = \frac{a}{a+b}\Bigl(1 - e^{-(a+b)T}\Bigr),
```

so its derivatives with respect to $\ln a$ and $\ln b$ are known exactly.
The example `sensitivity_two_state` estimates them from scored
trajectories with $F = \mathbf 1[X_T = 1]$:

```{literalinclude} ../_generated/sensitivity.summary
:language: text
```

The test `sensitivity_two_state_matches_exact_derivatives` checks that both
estimates lie within five standard errors of the exact values.

## Stationary sensitivities

For a steady-state quantity $\langle f\rangle_\pi$ the horizon grows
without bound and so does the variance of $W_T$. The windowed estimator
{cite:p}`nunez2015` uses the time average $\bar f$ over a window
$[t_0, T]$ and the score accumulated over the same window,

```{math}
:label: eq-windowed
\frac{\partial\langle f\rangle_\pi}{\partial\theta_j} \approx
\operatorname{Cov}\bigl(\bar f,\; W_T^{(j)} - W_{t_0}^{(j)}\bigr).
```

`StationarySensitivity { observable, window_start, end }.run(model, state,
rng)` returns $\bar f$, $W_{t_0}$ and $W_T$ for one replica
(`StationarySample`, with `windowed_score()` for the difference).
Using $W_T$ instead of the windowed score gives an unbiased estimate of
the derivative of the finite-window average itself, at a larger standard
error.

The windowed estimator has **two separate biases**. Starting away from
stationarity biases it; the burn-in $t_0$ removes that. A window
$T - t_0$ that is short compared with the relaxation time of the chain
biases it as well, and a longer burn-in does not help. The figure shows
this for the two-state chain, whose relaxation time is $1/(a+b)$, at a
fixed burn-in:

```{raw} html
<figure class="ok-figure">
```

```{raw} html
:file: ../_generated/sensitivity-window.svg
```

```{raw} html
<figcaption>Windowed estimate of the stationary derivative of the
occupation of state 1 with respect to ln a, against window length, with
error bars of two standard errors. The dashed line is the exact value
ab/(a+b)². The burn-in is fixed at t₀ = 5; short windows are biased low. Simulated (example sensitivity_two_state; replicas and seed in
its source).</figcaption></figure>
```

Check convergence in the window length separately from the burn-in, and
use windows of many relaxation times. The full-tier test
`s6_window_length_controls_bias_on_two_state_chain` asserts that a window
of 0.1 is biased low by more than five standard errors while a window of
200 agrees with the exact value.

## Limitations

- When an event's rate is zero for some parameter values and positive for
  others (a rate cut-off), the support changes and {eq}`eq-lr-identity`
  does not apply. Where a rate is not differentiable, for example at the
  point where a {term}`barrier floor` such as $\max(E, 0, \Delta E)$ becomes
  active, the derivative supplied by the model is one-sided.
- The variance of the fixed-time score grows with $T$ (roughly with the
  number of events), so long horizons need many replicas; the windowed
  form exists for this reason.
- The derivatives are local. For large parameter uncertainties, propagate
  samples instead ({ref}`uncertainty`).
