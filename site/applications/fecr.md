# Fe–Cr alloy kinetics

Does a chromium atom migrate toward or away from a defect sink? First
measure transport in the bulk, then add irradiation and a sink. The
[archived study](https://github.com/vzordillo/okrates/blob/aaf65508625326d426eb0eea995aa970c67a774e/README.md#test-cases)
contains the full commands, parameter sweeps, figures and comparison tables.
The results below summarize that record. The short documentation build
does not regenerate those ensembles.

## Physical model and thermal ageing

Start with Fe and Cr on a periodic body-centred cubic lattice.
[Martínez et al. (2012)](https://doi.org/10.1103/PhysRevB.86.224109)
supply composition-dependent energetics for vacancy exchange. Distinguish
these parameters from the illustrative pair model. Use Kawasaki swap
proposals to equilibrate the alloy at fixed composition. Compare the
energy and first-neighbor short-range order across successive windows.

```bash
cargo run --release --locked --example fecr_snapshot -- 86 42 400 20 4000 200 769
```

This snapshot driver uses 400 annealing sweeps followed by 4,000 vacancy
jumps at 769 K. Sweeps set up a configuration and have no physical duration
in the subsequent kMC trajectory.

## Vacancy-mediated diffusion

Compare tracer diffusivities via $D^*_{\rm Cr}/D^*_{\rm Fe}$. This ratio
probes relative mobility and cancels a common multiplicative time scale.

```bash
python examples/python/fecr_martinez_comparison.py 1e6 64 4
```

This long calculation uses the [Python bindings](../reference/python.rst).
The archived barrier comparison reproduces 19 of 20 Table II values within
0.005 eV. H5 in Cr differs by 0.0052 eV. Keep this discrepancy separate
from sampling error in the diffusivity ratio.

## Interstitial migration and Onsager transport

[Senninger et al. (2016)](https://doi.org/10.1016/j.actamat.2015.09.058)
also consider migrating interstitial dumbbells. Run a bulk point and then
change `--defect dumbbell` to `--defect vacancy` for the other carrier.

```bash
cargo run --release --locked --example fecr_ris_transport -- \
  --defect dumbbell --temperature 650 --cr-count 205 --runs 32 \
  --t-equil 1e-8 --t-end 1e-7 --samples 16 --seed 2026 --cells 16 16 8
```

Across temperatures, look for a crossing of the flux-coupling ratios
$L_{\rm Cr,I}/L_{\rm Fe,I}$ and $L_{\rm Cr,V}/L_{\rm Fe,V}$.
At 5% Cr, the archived crossover interval of 880–949 K includes the
literature value of 885 K. At 0.25% Cr the crossing was unresolved.
At 15% Cr the fitted migration enthalpy exceeds the reference by 0.062 eV.
Additional replicas alone cannot establish the cause of that offset.

```{raw} html
<figure class="ok-figure" aria-label="Bulk flux coupling across compositions and temperatures">
```

```{raw} html
:file: ../_generated/assets/fecr-ris-onsager.svg
```

```{raw} html
</figure>
```

## Radiation-induced segregation

Introduce Frenkel pairs, recombination and a planar sink. Measure the
Cr/Fe ratio relative to bulk and integrate the excess across planes.
Positive excess indicates enrichment and negative excess indicates
depletion. Check the late-dose profile for drift before interpreting it.

```bash
cargo run --release --locked --example fecr_ris_segregation -- \
  --cells 32 8 8 --temperature 573 --k0 1e-5 --cr-frac 0.05 \
  --dpa-end 0.15 --steady-start-dpa 0.075 --capacity 1024 \
  --runs 16 --samples 30 --seed 20265100
```

```{raw} html
<figure class="ok-figure" aria-label="Chromium segregation as temperature and irradiation rate change">
```

```{raw} html
:file: ../_generated/assets/fecr-ris-segregation.svg
```

```{raw} html
</figure>
```

The archived sweep shows enrichment at low temperature and low Cr content
and depletion in parts of the higher-temperature range. A bulk crossover
alone cannot predict the profile. Sink geometry, dose rate, initial order
and barrier-floor policy also matter. Vary them separately before comparing
a binary alloy with a multicomponent steel.
