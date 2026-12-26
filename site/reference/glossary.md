# Glossary

Each entry gives a short definition and points to the chapter that
develops it. Notation follows {ref}`notation`.

```{glossary}
Absorbing state
  A state whose outgoing rates are all zero, $R_x = 0$. Once entered it is
  never left; `step` returns `Step::Absorbed` without drawing a random number. See
  [event selection](../fundamentals/event-selection.md).

Barrier floor
  The rule applied when a computed barrier falls below an end-state
  energy. The default `SymmetricFloor` uses $\max(\text{raw}, 0, \Delta E)$
  and keeps {term}`detailed balance`. See
  [rates](../fundamentals/rates.md).

BKL algorithm
  The rejection-free direct method, also called residence-time or n-fold
  way: choose an event with probability $r_i/R$ {eq}`eq-selection` and
  advance time by an exponential {term}`residence time`. See
  [algorithms](../fundamentals/algorithms.md).

Catalog
  The structure that holds the current event rates, forms the total $R$
  and selects an event. okrates has `DirectCatalog` ($O(M)$ cumulative
  prefix sums with $O(\log M)$ binary-search selection) and
  `SumTreeCatalog` (tree of partial sums). See
  [the engine step](../working-with-okrates/engine-step.md).

Checkpoint
  A byte record of the model state, clock and RNG position from which a
  run resumes exactly as if uninterrupted. See {ref}`checkpoints`.

Correlation factor
  The ratio of a tracer diffusivity to the value an uncorrelated random
  walk with the same jump rate would give. For a single vacancy the
  denominator is known exactly. See {ref}`estimators`.

Detailed balance
  The condition $\pi_x k_{xy} = \pi_y k_{yx}$ on every edge
  {eq}`eq-detailed-balance`, which makes the Boltzmann distribution
  stationary. See [rates](../fundamentals/rates.md).

dpa
  Displacements per atom, the irradiation dose. The dose rate $K_0$ is
  the number of {term}`Frenkel pairs <Frenkel pair>` created per site per
  second. See {ref}`fecr-model`.

Dumbbell
  A self-interstitial in which two atoms share one lattice site. In Fe–Cr
  it lies along ⟨110⟩ and migrates by the Johnson mechanism. See
  {ref}`fecr-model`.

Event
  A transition the model can apply to the current state, with a rate.
  See {ref}`model-contract`.

Flux coupling
  The ratio $L_{\rm Cr,d}/L_{\rm Fe,d}$ of {term}`Onsager coefficients
  <Onsager coefficient>` for a defect $d$, which says how strongly that
  defect carries Cr relative to Fe. See
  [Fe–Cr results](../applications/fecr.md).

Frenkel pair
  A vacancy and a self-interstitial created together by irradiation.
  See {ref}`fecr-model`.

Generator
  The rate matrix of a continuous-time Markov chain, whose off-diagonal
  entries are the rates {eq}`eq-generator`. See
  [Markov processes](../fundamentals/markov.md).

Jackknife
  The delete-one resampling estimate of a standard error
  {eq}`eq-jackknife`, used for ratios of means. See {ref}`estimators`.

Master equation
  The equation for the time evolution of state probabilities
  {eq}`eq-master`. See [Markov processes](../fundamentals/markov.md).

Onsager coefficient
  A transport coefficient $L_{ij}$ relating the flux of species $i$ to the
  driving force on species $j$. okrates estimates it from the growth
  of the products of total species displacements, $\Delta R_i \cdot \Delta R_j$, in
  time. See [Fe–Cr results](../applications/fecr.md).

Radiation-induced segregation
  The enrichment or depletion of an alloy element at a {term}`sink`,
  caused by the fluxes of irradiation defects toward it. See
  [Fe–Cr results](../applications/fecr.md).

Replica
  One independent trajectory of an ensemble, with its own random
  streams. Replicas give the error bars. See
  [replicas](../statistics/replicas.md).

Residence time
  The time $\Delta t$ spent in a state before the next event, exponential
  with rate $R$ {eq}`eq-residence`. See
  [event selection](../fundamentals/event-selection.md).

Saddle refit
  Re-fitting the saddle terms at the simulation temperature so that the
  defining barriers hold at that temperature, consistent with the
  temperature dependence of the lattice terms. See {ref}`fecr-model`.

Sampling grid
  The fixed times at which an observer records the state that was
  occupied then. See {ref}`sampling`.

Sink
  A plane that absorbs point defects. In the RIS model it stands for a
  grain boundary. See {ref}`fecr-model`.

Stream role
  The label (`StreamRole`) that separates a replica's random streams for
  dynamics, initial state and equilibration. See {ref}`clock-and-rng`.

Tracer diffusivity
  The diffusion coefficient of a labelled atom, estimated from its
  mean-squared displacement. See {ref}`estimators`.
```
