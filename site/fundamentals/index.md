# Fundamentals of kinetic Monte Carlo

Kinetic Monte Carlo (kMC) generates trajectories of a continuous-time
Markov jump process: a system that stays in a discrete state for a random
time and then jumps to another state. Each trajectory is an exact sample of
the process defined by the rates. Averages over trajectories estimate the
time-dependent probabilities that the master equation describes, without
writing down that equation for a state space that is usually far too large
to store {cite:p}`gillespie1976,fichthorn1991,voter2007`.

This part derives the method from its assumptions and connects every step
to the okrates types that carry it out.

| Chapter | Question it answers |
| --- | --- |
| [Markov jump processes and the master equation](markov.md) | What process does kMC sample, and what exact quantities can a simulation be checked against? |
| [Event selection and residence time](event-selection.md) | Which event fires next, after how long, and why are these two choices independent? |
| [Rates from physics](rates.md) | Where do the rates come from, which constraints must they obey, and how sensitive are results to them? |
| [Rejection-free and rejection algorithms](algorithms.md) | How do the BKL, Gillespie and rejection variants relate, and what does each cost? |

(assumptions)=
## Assumptions

The method rests on three assumptions. Each chapter states where it
enters and what to do when it fails.

1. **Markov property.** The current state determines the distribution of
   the future. Memory of how long the system has waited must be part of the
   state if it matters.
2. **Time-homogeneous rates within a residence.** Rates may depend on the
   state but do not change while the system waits in it. Time-dependent
   fields require a time-dependent hazard instead.
3. **Separation of time scales.** Each event is rare compared with the
   vibrations that lead to it, so that successive events are uncorrelated
   and a rate is well defined.

(notation)=
## Notation

Symbols keep the same meaning throughout the documentation. Units follow
SI except energies, which are in electronvolts.

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $x, y$ | states of the system | |
| $\mathcal S$ | state space | |
| $k_{xy}$ | transition rate from $x$ to $y \ne x$ | s⁻¹ |
| $Q$ | generator matrix, $Q_{xy}=k_{xy}$ for $x\ne y$, $Q_{xx}=-R_x$ | s⁻¹ |
| $R_x = \sum_{y\ne x} k_{xy}$ | total escape rate from $x$ | s⁻¹ |
| $M$ | number of events enabled in the current state | |
| $r_i$ | rate of event $i$ in the current state ($i=1,\dots,M$) | s⁻¹ |
| $R=\sum_i r_i$ | total rate in the current state | s⁻¹ |
| $p_x(t)$ | probability of being in $x$ at time $t$ | |
| $\pi_x$ | stationary probability of $x$ | |
| $J_{xy}=\pi_x k_{xy}-\pi_y k_{yx}$ | net stationary probability current from $x$ to $y$ | s⁻¹ |
| $\Delta t$ | residence (waiting) time before the next event | s |
| $S(t)$ | survival function, probability that no event has fired by $t$ | |
| $u, v$ | independent uniform random numbers | |
| $\nu$ | attempt frequency (prefactor) | s⁻¹ |
| $E_m$ | migration barrier | eV |
| $\Delta E = E_y - E_x$ | energy change of a transition | eV |
| $k_B$ | Boltzmann constant, $8.617333262\times10^{-5}$ | eV K⁻¹ |
| $T$ | temperature | K |

```{toctree}
:maxdepth: 1

markov
event-selection
rates
algorithms
```
