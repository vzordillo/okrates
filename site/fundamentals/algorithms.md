# Rejection-free and rejection algorithms

The step derived in the [previous chapters](event-selection.md) is one of
several algorithms that sample the same Markov jump process. They differ
in cost, not in the law they sample. Which one does okrates use, and why?

## Three ways to take one step

**Direct method (rejection-free, residence-time, n-fold way, BKL).** Compute
all rates in the current state, select an event with
{eq}`eq-select-rule` and advance time with {eq}`eq-residence`. Every step
fires an event. The method was introduced for Ising spin systems by
{cite:t}`bortz1975`, and as the direct method for chemical reactions by
{cite:t}`gillespie1976`; an early kMC study of vacancy migration in alloys
is {cite:t}`young1966`.

**First-reaction method.** Draw a tentative time
$\tau_i=-\ln u_i/r_i$ for every event and fire the one with the smallest
$\tau_i$ {cite:p}`gillespie1976`. By {eq}`eq-joint` the winner is $i$ with
probability $r_i/R$ and $\min_i\tau_i$ is exponential with rate $R$, so the
law is the same as the direct method. It costs $M$ random numbers and
logarithms per step instead of two.

**Rejection kMC.** Choose a candidate $i$ uniformly among $M$ events and
accept it with probability $r_i/r_{\max}$, where $r_{\max}\ge\max_i r_i$;
otherwise do nothing. Each trial advances the clock, on average, by
$1/(M r_{\max})$. The accepted event is again $i$ with probability $r_i/R$,
but the expected number of trials per fired event is

```{math}
:label: eq-rejection-cost
\mathbb E[\text{trials per event}] = \frac{M\,r_{\max}}{R}
= \frac{r_{\max}}{\bar r}, \qquad \bar r = \frac{R}{M}.
```

With Arrhenius rates {eq}`eq-arrhenius`, a spread of barriers
$\Delta E_m$ between the fastest and an average event gives
$r_{\max}/\bar r\approx e^{\Delta E_m/k_BT}$: 0.3 eV at 573 K means about
$4\times10^{2}$ rejected trials per event. Rejection-free methods avoid
this, which is why okrates implements the direct method only.

## Cost of the direct method

The direct method needs the total rate $R$ and a way to find the event
selected by {eq}`eq-select-rule`. okrates offers two {term}`catalogs <Catalog>` that give
the same selection for the same random numbers up to rounding:

| Catalog | Selection | Update after an event that changes $k$ rates | Best for |
| --- | --- | --- | --- |
| `DirectCatalog` | binary search on cumulative prefix sums, $O(\log M)$ | re-enumerate and prefix-sum all events, $O(M)$ | small $M$, or events that change most rates |
| `SumTreeCatalog` | descent of a binary tree of partial sums, $O(\log M)$ | refresh $k$ leaves and their ancestors, $O(k\log M)$ | large $M$ with local changes, such as lattice models |

The sum tree needs a model that knows which event slots an event affects
(`IncrementalModel`); the [algorithms part](../algorithms/index.md) shows
the tree and its descent.

```{raw} html
<figure class="ok-figure">
```

```{raw} html
:file: ../_generated/assets/catalog-scaling.svg
```

```{raw} html
<figcaption>Figure 1. Median time per step against the number of event
slots M for the two catalogs on the synthetic ring benchmark
<code>catalog_scaling</code> (8 rate updates per step). Measured; the
commands and the numbers are in the README performance section.</figcaption></figure>
```

## Choosing in practice

- Few events, or events whose rates all change after each step (for
  example a global field): `DirectCatalog` is simpler and as fast.
- Many events with local changes: `SumTreeCatalog`. On the benchmark above
  it stays near constant cost while `DirectCatalog`'s prefix-sum rebuild
  grows linearly in $M$.
- Either way, test the incremental model against a fresh enumeration; the
  engine's conformance tests do this for the models shipped with okrates.

## Limitations

- **Stiffness.** None of these methods removes the cost of very fast
  events that do not change the observable, such as a particle rattling
  between two sites. They are sampled exactly, one step each.
- **Rounding.** Selection by {eq}`eq-select-rule` in floating point can
  lose events whose rate is below about $2^{-53}R$. A tree changes the
  order of additions and can lose less, depending on where small rates
  sit; neither removes the effect.

