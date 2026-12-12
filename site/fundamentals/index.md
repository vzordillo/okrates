# Fundamentals of kMC

A **state** contains enough information to predict the distribution of the
next change. An **event** changes that state. A **rate** $k_{xy}$ gives the
probability per unit time of a transition from $x$ to $y$. In a short interval
$h$, the probability is $k_{xy}h+o(h)$. Rates can exceed one. Probabilities cannot.

## From a single trajectory to a population

In a continuous-time Markov chain the current state determines future
transition probabilities. Let $p_x(t)$ be the fraction of an ideal ensemble
in state $x$. Count arrivals and departures to obtain the master equation

$$
\frac{dp_x}{dt} = \sum_{y\ne x}\left[p_y k_{yx}-p_x k_{xy}\right].
$$

Each departure appears as an arrival elsewhere, so total probability stays
one. Instead of integrating an equation for every possible state, kMC
samples individual paths. Average over many paths to estimate $p_x(t)$.

## Choosing physical rates

For an activated hop over a barrier $E_m$, a common approximation is
$k=\nu\exp[-E_m/(k_B T)]$. The prefactor $\nu$ has units of inverse time.
Use the same energy unit for $E_m$ and $k_B T$. A barrier error of
$k_B T\ln 2$ changes the rate by a factor of two.

At equilibrium, **detailed balance** requires
$\pi_x k_{xy}=\pi_y k_{yx}$ for each pair. This condition implies
stationarity. A driven system can have stationary probabilities and still
carry a circulating current.

## When the assumptions fail

A slow exit can trap a trajectory for much longer than your observation
window. A state with no positive exit rate is absorbing. Distinguish both
from a rate rounded to zero. If the waiting history matters, augment the
state. If a field changes continuously during a wait, integrate the
time-dependent hazard instead of freezing the rates.

```{toctree}
:maxdepth: 1

event-selection
```
