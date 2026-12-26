# Rates from physics

A kMC simulation is only as good as its rates. Where do they come from,
which constraints must they satisfy, and how much does an error in a barrier
change the result? This chapter covers thermally activated events, the most
common source of rates in materials and surface kinetics.

## Transition-state theory

An atom vibrates in a potential-energy minimum many times before it
crosses a ridge into a neighbouring minimum. If crossings are rare compared
with vibrations (assumption 3 in the [overview](assumptions)),
the crossing rate is the equilibrium flux through the dividing surface. In
the harmonic approximation of transition-state theory this gives the
Arrhenius form {cite:p}`vineyard1957`

```{math}
:label: eq-arrhenius
k = \nu \exp\!\left(-\frac{E_m}{k_B T}\right),
\qquad
\nu = \frac{\prod_{j=1}^{3N}\nu_j^{\min}}{\prod_{j=1}^{3N-1}\nu_j^{\text{saddle}}},
```

where $E_m$ is the energy of the saddle point above the initial minimum
and $\nu$ is the attempt frequency, the ratio of the products of the normal
mode frequencies at the minimum and at the saddle, which has one unstable
mode fewer {cite:p}`vineyard1957`. When
entropic contributions are included, $E_m$ is replaced by a free energy of
activation; the [Fe–Cr models](../applications/fecr.md) do this.

**In okrates.** `okrates_models::vacancy::jump_rate(nu, e_m, t)` evaluates
{eq}`eq-arrhenius` with $\nu$ in s⁻¹, $E_m$ in eV and $T$ in K, using
$k_B = 1.380649\times10^{-23}/1.602176634\times10^{-19}$ eV K⁻¹ (exact SI
values). It requires finite $\nu > 0$, $T > 0$ and $E_m \ge 0$ (returning
$\nu$ directly at $E_m = 0$) and switches to
$\exp(\ln\nu - E_m/k_BT)$ when the Boltzmann factor alone would underflow.
Every rate passed to the engine is validated by `Rate::new`: NaN, infinite
and negative values are errors, and zero means the event is disabled.

## How sensitive is a rate to its barrier?

Differentiating {eq}`eq-arrhenius`,

```{math}
:label: eq-barrier-sensitivity
\frac{\partial \ln k}{\partial E_m} = -\frac{1}{k_BT},
```

so a barrier error $\delta E$ multiplies the rate by $e^{-\delta E/k_BT}$.
The table gives the numbers for an illustrative jump with
$\nu=10^{13}$ s⁻¹ and $E_m=0.65$ eV, computed with `okrates.jump_rate`:

| $T$ [K] | $k_BT$ [eV] | $k$ [s⁻¹] | error in $E_m$ that halves or doubles $k$, $k_BT\ln2$ [eV] |
| --- | --- | --- | --- |
| 300 | 0.025852 | 1.2036 × 10² | 0.017919 |
| 573 | 0.049377 | 1.9186 × 10⁷ | 0.034226 |
| 773 | 0.066612 | 5.7830 × 10⁸ | 0.046172 |

At 573 K an error of 0.01 eV changes the rate by a factor of 1.22. Barriers
from electronic-structure calculations rarely carry smaller uncertainties,
which is why a quantitative kMC result should report its sensitivity to
the barriers, not only its sampling error.

## Detailed balance from a common saddle

At thermal equilibrium the stationary distribution is Boltzmann,
$\pi_x\propto e^{-E_x/k_BT}$, and the rates must satisfy detailed balance
{eq}`eq-detailed-balance`. With {eq}`eq-arrhenius` for the forward jump
$x\to y$ and the reverse jump $y\to x$,

```{math}
:label: eq-db-arrhenius
\frac{k_{xy}}{k_{yx}}
= \frac{\nu_{xy}}{\nu_{yx}}\exp\!\left(-\frac{E_m^{xy}-E_m^{yx}}{k_BT}\right)
= \exp\!\left(-\frac{E_y-E_x}{k_BT}\right)
```

holds whenever both directions share the same saddle energy $E_s$, so that
$E_m^{xy}=E_s-E_x$ and $E_m^{yx}=E_s-E_y$, and the same attempt frequency.
A barrier model that assigns forward and reverse barriers independently
breaks {eq}`eq-db-arrhenius` and drives the system to the wrong equilibrium.

```{raw} html
<figure class="ok-figure">
```

```{raw} html
:file: ../_generated/rates-landscape.svg
```

```{raw} html
<figcaption>Figure 1. A jump from x to y across a saddle at energy <i>E</i><sub>s</sub>. Both
barriers are measured from the same saddle, which guarantees
detailed balance. The dashed saddle shows the floor applied when a model's
raw saddle falls below max(<i>E</i><sub>x</sub>, <i>E</i><sub>y</sub>). Schematic.</figcaption></figure>
```

## Barrier floors in okrates

A pair-interaction model can predict a saddle energy below the energy of
one of the two minima, which would give a negative barrier. The Fe–Cr
model `Martinez2012` {cite:p}`martinez2012` computes the raw barrier as
$E_s-E_x$ and offers three policies through `BarrierFloorPolicy`:

| Policy | Barrier used | Detailed balance |
| --- | --- | --- |
| `SymmetricFloor` (default) | $\max(\text{raw},\,0,\,\Delta E)$: the saddle is raised to $\max(E_x,E_y)$ for both directions | exact |
| `Unfloored` | raw value, possibly below $\max(0,\Delta E)$ | exact, but barriers can be negative |
| `Strict` | the jump is reported as an invalid rate | not applicable |

The test `floor_preserves_detailed_balance` shifts the saddles down until
the floor is active and checks {eq}`eq-db-arrhenius` on sampled
configurations. `barrier_floor_evaluations` counts the candidate barrier
evaluations in which the floor was active (not the executed jumps), so a
result can report how often the floor mattered.

## Temperature dependence must be consistent

When the energies of the minima are free energies at temperature $T$, the
saddle energies must be evaluated at the same $T$. Mixing temperature-dependent
minima with saddle energies frozen at 0 K shifts every barrier by
the difference of the two free-energy corrections. The Fe–Cr models in
okrates refit their saddle terms at the simulation temperature when they
are constructed, so that the reference pure-iron barriers they are fitted
to hold at that temperature.

## Limitations

- **Harmonic TST** fails when the barrier is comparable to $k_BT$, when
  recrossings are frequent, or when anharmonic effects at high $T$ matter.
- **Rare-event assumption.** If $E_m \lesssim k_BT$ the event is not rare,
  successive jumps are correlated and {eq}`eq-rate-def` is only an
  approximation.
- **Missing events.** kMC can only fire the events its model lists. A
  mechanism absent from the catalog never happens, however low its barrier.

