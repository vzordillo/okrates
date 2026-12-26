(fecr-model)=
# The Fe–Cr models

okrates implements the atomistic kMC model of Fe–Cr alloys of
{cite:t}`martinez2012` for vacancy diffusion, and its extension by
{cite:t}`senninger2016` to self-interstitials and radiation-induced
segregation (RIS). This page states the model as okrates implements it,
with the source of every parameter, and lists the places where the papers
leave a choice open and which reading okrates takes. Results are on the
[Fe–Cr results](fecr.md) page.

## Lattice and energetics

Atoms of Fe and Cr and the point defects occupy the sites of a rigid
body-centred cubic lattice with periodic boundaries. The free energy of a
configuration is a sum of pair interactions over first and second
neighbours ($z_1 = 8$, $z_2 = 6$),

```{math}
:label: eq-pair-energy
\begin{aligned}
G &= \sum_{\text{pairs } ij,\, n=1,2} g_{ij}^{(n)} - T S_\text{conf}, \\
g_{ij}^{(n)} &= h_{ij}^{(n)} - T s_{ij}^{(n)}, \qquad g_{ij}^{(2)} = g_{ij}^{(1)}/2 ,
\end{aligned}
```

{cite:p}`martinez2012` (Sec. II A and Table I). The pure-metal terms are
fitted to cohesive energies and specific heats, so they depend on
temperature. The Fe–Cr interaction depends on the local Cr concentration
$x$ around the pair and on the mixing temperature $\Theta$, through the
mixing energy of {cite:t}`levesque2011`,

```{math}
:label: eq-omega
\begin{aligned}
h_\text{FeCr}^{(1)}(x) &= \tfrac12\bigl(h_\text{FeFe}^{(1)} + h_\text{CrCr}^{(1)}\bigr) - \frac{\Omega(x)}{11}, \\
s_\text{FeCr}^{(1)}(x) &= \tfrac12\bigl(s_\text{FeFe}^{(1)} + s_\text{CrCr}^{(1)}\bigr) - \frac{\Omega(x)}{11\Theta}, \\
g_\text{FeCr}^{(1)}(x, T) &= \tfrac12\bigl(g_\text{FeFe}^{(1)} + g_\text{CrCr}^{(1)}\bigr) - \frac{1 - T/\Theta}{11}\,\Omega(x), \\
\Omega(x) &= (x - 0.070)(-2.288x^2 + 4.439x - 2.480)\ \text{eV},
\end{aligned}
```

which makes the mixing energy negative below about 10 % Cr and gives the
asymmetric miscibility gap of the alloy.

## Vacancy jumps

A vacancy exchanges with one of its eight first neighbours. The rate is

```{math}
:label: eq-fecr-vacancy-rate
\Gamma_{AV} = \nu_A \exp\!\left(\frac{\Delta S^\text{mig}_{AV}}{k_B}\right)
\exp\!\left(-\frac{\Delta H^\text{mig}_{AV}}{k_B T}\right),
```

{cite:p}`martinez2012` (Eq. 1), the Arrhenius form {eq}`eq-arrhenius`.
The migration barrier is the energy of the saddle configuration, in which
the jumping atom $A$ bonds to its six saddle neighbours through
interactions $\tilde g$, minus the energy of the initial configuration
({cite:t}`martinez2012`, Eq. 5). The four saddle interactions are fitted
so that the model reproduces four DFT barriers in the dilute limits.

| Parameter | Value | Source |
|---|---|---|
| Cohesive energy $H_0$ | Fe −4.28 eV, Cr −4.10 eV | {cite:t}`martinez2012`, Table I |
| Specific heat $c_P(T)$ | Fe: $\Theta_E = 310$ K, $6.64 \times 10^{-4}\ k_B\text{ K}^{-1}$; Cr: $\Theta_E = 360$ K, $5.0 \times 10^{-4}\ k_B\text{ K}^{-1}$ | Table I |
| Vacancy formation enthalpy $\Delta H_f^V$ | Fe 2.18 eV, Cr 2.33 eV | Table I |
| Vacancy formation entropy $\Delta S_f^V$ | 4.1 $k_B$ (Fe; same value used for Cr) | Table I |
| Migration enthalpies fitted ($\Delta H_0$, $\Delta H_2$) | Fe: 0.69, 0.57 eV; Cr: 0.78, 0.70 eV | Table I |
| Migration entropy $\Delta S^\text{mig}$ | 2.1 $k_B$ for all four | Table I |
| Attempt frequency $\nu$ | $10^{13}$ s⁻¹ | {cite:t}`senninger2016`, p. 5, quoting the vacancy model |
| Mixing temperature $\Theta$ | 1480 K | Table I |
| $\Omega(x)$ | {eq}`eq-omega` | Table I, from {cite:t}`levesque2011` |

`Martinez2012` compiles these constants in `fecr_martinez::params`,
checked against `tests/data/fecr-martinez2012.json` by
`constants_match_json`. Under the readings below it reproduces 19 of the 20
migration barriers of Table II of the paper to within 0.005 eV; the
remaining one, H5 in Cr, differs by 0.0052 eV.

## Self-interstitials

Self-interstitials are ⟨110⟩ dumbbells: two atoms sharing one lattice
site, Fe–Fe, Fe–Cr or Cr–Cr. A dumbbell migrates by the Johnson mechanism:
one of its atoms jumps to a first neighbour and forms a new dumbbell
there, rotated by 60° ({cite:t}`senninger2016`, p. 3). Of the eight first
neighbours, the four on compression sites can be reached. Rates follow the
same Arrhenius form, with $\nu = 10^{13}$ s⁻¹ and a migration entropy of
2.1 $k_B$, the value used for vacancies ({cite:t}`senninger2016`, p. 5).
The dumbbell interactions are fitted to the DFT binding energies of
Table 2 of the paper.

| Quantity | Value | Source |
|---|---|---|
| Formation enthalpy, ⟨110⟩ and ⟨111⟩ dumbbell in Fe (DFT) | 3.96 eV, 4.74 eV | {cite:t}`senninger2016`, p. 4 |
| Migration energy, Fe–Fe dumbbell in pure Fe (DFT) | 0.34 eV | p. 5 |
| Migration energy, mixed Fe–Cr dumbbell (DFT) | 0.23 eV | p. 5 |
| Migration energy, Cr–Cr dumbbell (DFT) | about 0.05 eV | p. 5 |
| Arrhenius fit of $D_I$: $H_I^\text{mig}$ at 0.25, 5, 10, 15 % Cr | 0.34, 0.29, 0.27, 0.25 eV | p. 6 |

## Radiation and the sink

The RIS simulations add three processes to the jumps
({cite:t}`senninger2016`, p. 6):

- **Frenkel-pair creation** at rate $K_0$ per site, each pair created
  along a sequence of 10 displacements in a ⟨111⟩ direction;
- **recombination** of a vacancy and an interstitial closer than a radius
  $R_c$ of four nearest-neighbour shells;
- **annihilation** of defects that reach a grain boundary, modelled as a
  planar perfect sink.

okrates draws creation events from their own random-number stream
({ref}`clock-and-rng`), keeps defects in a fixed-capacity pool, and stores
the creation generator in the checkpoint ({ref}`checkpoints`).

## Choices okrates makes where the papers are not explicit

| Question | okrates reading | Why |
|---|---|---|
| Sign of the pure-metal pair term (Table I prints $-2H/11$; Eq. 6 implies $+2H/11$) | $+2H/11$ | Only this sign reproduces Table II (largest difference 0.005 eV against 0.06 eV) |
| Local Cr concentration of a pair | Cr count on both sites and their first and second neighbours, divided by 30 | Best agreement with Table II among the readings tried |
| Temperature dependence of the vacancy saddle terms | refitted at the simulation temperature so the fitted barriers hold at every $T$ | The lattice terms depend on $T$; saddle terms frozen at 0 K would make the barriers drift with $T$ |
| Dumbbell saddle terms at temperature | refitted so four pure-Fe jumps keep their 0 K barriers: 0.340 and 0.230 eV (the DFT values above) and 0.3030 and 0.050 eV (0 K values of the fitted model for the mixed dumbbell with Fe jumping and the Cr–Cr dumbbell) | Same rule as for vacancies; frozen terms would raise the pure-Fe Fe–Fe dumbbell barrier from 0.340 to 0.592 eV at 573 K |
| Rate per dumbbell jump | each compression-site target has two equivalent 60° orientations, and each gets half the rate (4 effective jumps) | Matches the scale of $D_I$ in pure Fe in Fig. 3 of the paper |
| Barrier below the end states | floored at $\max(E, 0, \Delta E)$ (`SymmetricFloor`, default), which keeps detailed balance | See [rates](../fundamentals/rates.md) |
| Creation sequence | one straight replacement chain of 10 steps along one random ⟨111⟩ | A 10-step random walk often ends within $R_c$ and recombines at once |
| Recombination radius | shells 1–4 (50 neighbour offsets) | "4 nearest neighbors" read as shells, not as 4 times the first-neighbour distance |
| Atoms at the sink | an arriving dumbbell leaves its jumping atom on the sink plane and the displaced sink atom goes to a first-in-first-out reservoir; a vacancy arriving at the sink is filled from the reservoir | Atom bookkeeping is not described in the paper; this rule is deterministic and conserves atoms |
| Box for RIS runs | $[256, 64, 64]$ cells by default in the `fecr_ris_pilot` example (2 097 152 sites, 512 planes along $x$); the segregation runs on the results page use smaller boxes | The paper states $N = 512 \times 64 \times 64$ sites (p. 6), read as a site count as for its transport box ("N = 4096 bcc sites", p. 5) |
| Lattice parameter for lengths in nm | $a = 2.8665$ Å | Used only to convert planes to nm; rates and ratios do not depend on it |

## Limitations

- The model has no magnetism: the ferromagnetic–paramagnetic transition
  near 1043 K and its effect on diffusion are not included, as in the
  papers. {cite:t}`senninger2016` restrict their study to Cr contents up to
  about 15 % for this reason.
- Interstitial–Cr interactions are first-neighbour only. The paper reports
  differences of up to 0.4 eV from DFT for migration barriers with three
  or four Cr neighbours ({cite:t}`senninger2016`, p. 5).
- Creation of {term}`Frenkel pairs <Frenkel pair>` mimics electron irradiation, not neutron or
  heavy-ion cascades.
- The choices in the table above are okrates' readings; a different
  reading of the same papers can give different numbers.
