# Verification and validation

**Verification** asks whether the code samples the specified process.
**Validation** asks whether the process describes the system of interest.
A correct random walk can still have the wrong activation energy.

## Verification: tests that guard each layer

Each row names the test that checks the claim. Tests marked *full* run
only with `--include-ignored`.

| Claim | Test | Oracle |
|---|---|---|
| Events are selected in proportion to their rates, with exponential waits | `okrates-core/tests/statistical.rs`: `selection_frequencies_match_rates_*`, `hub_waiting_time_ks_*`, `waiting_time_independent_of_selected_event_*` | Exact frequencies and exponential distribution (KS test) |
| Long-time occupation equals the stationary distribution | `okrates-core/tests/conformance.rs`: `nonreversible_cyclic_ctmc_matches_stationary_generator_solution`, `reversible_birth_death_ladder_obeys_detailed_balance` | Generator solved directly |
| Escape times are correct | `conformance.rs`: `phase_type_absorbing_escape_times_match_matrix_exponential_cdf` | Matrix-exponential CDF |
| Incremental catalog equals full rebuild | `okrates-core/tests/incremental.rs`: `incremental_catalog_matches_rebuild_on_star_graph`; `property_invariants.rs`: `sum_tree_property_invariants_across_sizes_and_random_mutations` | Rebuild after every event |
| A failed step leaves no trace | `incremental.rs`: `failed_incremental_steps_roll_back_state_tree_clock_and_rng_atomically` | State, clock and RNG before the step |
| Restart is exact | `okrates-core/tests/restart.rs`: `resumed_trajectory_matches_uninterrupted`, `golden_checkpoint_bytes`; `okrates-models/tests/restart.rs` | Uninterrupted run, stored bytes |
| Ensembles do not depend on thread count | `okrates-core/tests/ensemble.rs`: `run_ensemble_is_identical_for_one_and_four_threads` | One-thread run |
| Sensitivity and uncertainty estimators match exact laws | `okrates-core/tests/stationary_sensitivity.rs`: `s1_windowed_estimator_matches_stationary_value` (*full*), `s6_window_length_controls_bias_on_two_state_chain` (*full*); `uncertainty.rs`: `u1_small_spread_matches_lognormal_variance` (*full*) | Exact stationary derivative and log-normal variance |
| Lattice models sample Boltzmann equilibrium | `okrates-models/tests/lattice_gas.rs`, `lattice_hopping.rs`, `reaction_network.rs` (`t1_`/`t2_` tests) | Exact CTMC stationary and transient solutions |
| Fe–Cr rates obey detailed balance, also with the barrier floor | `okrates-models/tests/fecr.rs`: `detailed_balance_is_exact`; `fecr_martinez.rs`: `detailed_balance`, `floor_preserves_detailed_balance` | $\pi_x k_{xy} = \pi_y k_{yx}$ on every edge |
| Martínez 2012 constants and barriers | `fecr_martinez.rs`: `constants_match_json`, `table2_barriers`, `oracle_0k`, `oracle_t800` | Table I and Table II of the paper |
| Dumbbell barriers hold at temperature | `okrates-models/tests/fecr_ris.rs`: `t2_detailed_balance`, `t16_defining_barriers_hold_at_t` | The four defining pure-Fe barriers |
| Recombination and sink rules | `fecr_ris.rs`: `t10_recombination_shells_and_fill_rule`, `t11_sink_absorption`, `recombination_takes_precedence_over_sink_absorption` | Hand-built configurations |
| RIS catalog parity, conservation and restart | `fecr_ris.rs`: `t4_catalog_matches_rebuild` (*full*), `t5a_atom_conservation_without_creation` (*full*), `t5b_defect_bookkeeping_with_creation` (*full*), `t7_bitwise_restart` (*full*) | Rebuild after every event, atom and defect counts, uninterrupted run |
| Recorded outputs do not drift | `okrates-core/tests/regression.rs`, `okrates-models/tests/regression.rs` | Pinned digests from earlier runs |

Every new test is checked by injecting the bug it targets and confirming
that it fails. Statistical tolerances are fixed before the run.

## Validation: comparison with the literature

| Target | Source | okrates | Status |
|---|---|---|---|
| Vacancy migration barriers, Table II | Martínez 2012 | 19 of 20 within 0.005 eV; H5 in Cr off by 0.0052 eV | agrees |
| $D^*_{\rm Cr} > D^*_{\rm Fe}$ by vacancy exchange | Martínez 2012 | ratio 1.97–4.43 over 769–1000 K and 2–86 Cr atoms | agrees qualitatively |
| $H_I^{\rm mig}$ at 0.25, 5, 10 % Cr | Senninger 2016, p. 6 | 0.338, 0.296, 0.268 eV against 0.34, 0.29, 0.27 eV | agrees |
| $H_I^{\rm mig}$ at 15 % Cr | Senninger 2016, p. 6 | 0.312 eV against 0.25 eV | miss |
| Flux-coupling crossover $T^*$ at 5 and 10 % Cr | Senninger 2016 | 913.3 K against 884.9 K; 768.3 K against 814.6 K | within 50 K |
| $T^*$ at 0.25 and 1 % Cr | Senninger 2016 | 453.4 K against 554.7 K; no crossing against 607.1 K | miss |
| Interstitial diffusivity crossing $T_s$ | Senninger 2016, p. 6 | 749–1081 K against about 600 K | miss |
| Sign of Cr segregation | Senninger 2016 | enrichment at 650 K and low Cr, depletion at 950 K | agrees qualitatively; boxes smaller than the paper's |

Numbers and commands are on the [results page](../applications/fecr.md).
All values come from a re-run with the current code on 2026-12-13.
A comparison of segregation maps with experiments on Fe–Cr alloys was
made with an earlier code version. It is qualitative, has not been checked
against the full text of the experimental papers and is not reported here.

## Reproduce the checks

Run from the repository root with the [build dependencies](../reference/index.md)
installed for the first command and pytest for the Python suite.

```bash
bash site/build.sh
cargo test --locked
python -m pytest -q python/tests
cargo test --locked -- --include-ignored
```

1. **Documentation checks on pull requests** run the short examples,
   compare Rust and Python diffusion results and build with warnings as errors.
2. **Scientific regression** includes the Rust statistical, invariant,
   restart and catalog tests, plus Python parity checks. The final Cargo
   command also runs the longer tests marked ignored by default.
3. **Release studies** require separate [benchmark runs](../algorithms/index.md)
   and [literature comparisons](../applications/fecr.md). Repeat at multiple
   sizes, observation times and seeds. Keep raw measurements and uncertainty
   estimates with each release.

## Record the evidence

Save `git rev-parse HEAD`, any local changes, `rustc -Vv`, the lockfile,
hardware, thread count, exact arguments, model parameters, seeds, sample
windows and analysis scripts. Archive results under a new revision and
configuration identifier so a rerun preserves earlier measurements.
