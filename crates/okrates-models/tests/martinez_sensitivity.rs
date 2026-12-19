//! E4 checks of the `Martinez2012` ln-rate derivatives (`docs/e4-spec.md` section 5).

// Pinned seeds and expected values were recorded with deprecated seed-only helpers
// (`random_state`, `random_sites`, `run_replicas`); keeping them keeps those results reproducible.
#![allow(deprecated)]

use okrates_core::sensitivity::RateDerivatives;
use okrates_models::bcc::BccLattice;
use okrates_models::fecr::FeCrError;
use okrates_models::fecr::{Energetics, FeCrJump, FeCrModel, Species};
use okrates_models::fecr_martinez::params::{DH0_CR, DH0_FE, DH2_CR, DH2_FE, NU_CR, NU_FE};
use okrates_models::fecr_martinez::{MIGRATION_PARAMETER_COUNT, Martinez2012};
use okrates_models::fecr_martinez_fd::{
    DEFAULT_DELTA, FdConfig, Horizon, Theta, fd_sensitivity, paired_fd_ln_ratio,
};
use okrates_models::vacancy::BOLTZMANN_EV_PER_K;

const T_K: f64 = 909.1;
const STEP: f64 = 1e-4;
const TOL: f64 = 1e-9;

fn ln_rate(e: &Martinez2012, lattice: &BccLattice, occ: &[Species], v: usize, a: usize) -> f64 {
    let nu = e.attempt_frequency(occ[a]).unwrap();
    nu.ln() - e.barrier(lattice, occ, v, a) / (BOLTZMANN_EV_PER_K * T_K)
}

/// Energetics with every DH lowered by `offset` and θ_i shifted by `h`, built through the
/// M12 constructor and saddle fit.
fn shifted(offset: f64, i: usize, h: f64) -> Martinez2012 {
    let mut dh = [DH0_FE, DH2_CR, DH0_CR, DH2_FE].map(|x| x - offset);
    let mut nu = [NU_FE, NU_CR];
    match i {
        0..4 => dh[i] += h,
        4..MIGRATION_PARAMETER_COUNT => nu[i - 4] *= h.exp(),
        _ => {}
    }
    Martinez2012::with_attempt_frequencies(T_K, nu[0], nu[1])
        .unwrap()
        .with_migration_enthalpies(dh)
        .unwrap()
}

/// X4: analytic ∂ln k/∂θ_i against central finite differences of ln k on fixed configurations,
/// for every θ_i and every spectator count of both jumping species. The M12 enthalpies give
/// no floored jump here, so a second pass lowers every DH by 0.6 eV to reach the floor.
#[test]
fn x4_ln_rate_derivatives_match_finite_differences() {
    let (seen, floored) = x4_pass(0.0);
    assert!(
        seen.iter().flatten().all(|&s| s),
        "spectator counts not all covered: {seen:?}"
    );
    let (_, floored_low) = x4_pass(0.6);
    assert_eq!(floored, 0);
    assert!(floored_low > 0, "lowered pass reached no floored jump");
}

fn x4_pass(offset: f64) -> ([[bool; 7]; 2], usize) {
    let lattice = BccLattice::new([6, 6, 6]).unwrap();
    let base = shifted(offset, MIGRATION_PARAMETER_COUNT, 0.0);
    if offset == 0.0 {
        let default = Martinez2012::new(T_K).unwrap();
        assert_eq!(base.saddle_interactions(), default.saddle_interactions());
    }
    let plus: Vec<_> = (0..MIGRATION_PARAMETER_COUNT)
        .map(|i| shifted(offset, i, STEP))
        .collect();
    let minus: Vec<_> = (0..MIGRATION_PARAMETER_COUNT)
        .map(|i| shifted(offset, i, -STEP))
        .collect();
    let model = FeCrModel::new(lattice.clone(), base.clone(), NU_FE, T_K).unwrap();
    let kt = BOLTZMANN_EV_PER_K * T_K;
    let mut seen = [[false; 7]; 2];
    let (mut checked, mut floored) = (0, 0);
    let mut d = [0.0; MIGRATION_PARAMETER_COUNT];
    let mut via_trait = [0.0; MIGRATION_PARAMETER_COUNT];
    let n = lattice.site_count();
    let mut states = Vec::new();
    // Dilute solutes next to the vacancy cover the 0 and 6 spectator counts of each jumper.
    for (host, solute) in [(Species::Fe, Species::Cr), (Species::Cr, Species::Fe)] {
        let mut occ = vec![host; n];
        occ[0] = Species::Vacancy;
        states.push(model.state(occ.clone()).unwrap());
        occ[lattice.neighbor(0, 3)] = solute;
        states.push(model.state(occ).unwrap());
    }
    // Random alloys across the composition range, enough to reach floored jumps.
    for n_cr in [20, 60, 108, 150, 200, 215] {
        for seed in 0..15 {
            states.push(model.random_state(n_cr, 1000 * n_cr as u64 + seed).unwrap());
        }
    }
    for state in &states {
        let n_cr = state.counts()[1];
        let (occ, v) = (state.occupancy(), state.vacancy());
        for direction in 0..8 {
            let a = lattice.neighbor(v, direction);
            let is_floored = base.ln_rate_derivatives(&lattice, occ, v, a, &mut d);
            model.ln_rate_derivatives(state, &FeCrJump { direction }, &mut via_trait);
            assert_eq!(d, via_trait);
            let jumper = usize::from(occ[a] == Species::Cr);
            let raw = base.raw_barrier(&lattice, occ, v, a);
            let floor = base.exchange_delta(&lattice, occ, v, a).max(0.0);
            if is_floored {
                floored += 1;
                assert!(
                    d[..4].iter().all(|&x| x == 0.0),
                    "floored jump has DH derivative"
                );
            } else {
                // n_Fe + n_Cr = 6: the jumper's two DH derivatives sum to −1/kT.
                let (fe_sp, cr_sp) = if jumper == 0 {
                    (d[0], d[1])
                } else {
                    (d[3], d[2])
                };
                assert!((fe_sp + cr_sp + 1.0 / kt).abs() < 1e-12, "spectators != 6");
                let n_cr_spect = (cr_sp * -6.0 * kt).round() as usize;
                seen[jumper][n_cr_spect] = true;
            }
            // A shift of θ by STEP moves the raw barrier by at most STEP; skip the kink.
            if (raw - floor).abs() <= 2.0 * STEP {
                continue;
            }
            for i in 0..MIGRATION_PARAMETER_COUNT {
                let fd = (ln_rate(&plus[i], &lattice, occ, v, a)
                    - ln_rate(&minus[i], &lattice, occ, v, a))
                    / (2.0 * STEP);
                assert!(
                    (fd - d[i]).abs() < TOL,
                    "θ_{i}: analytic {} vs FD {fd} (n_cr {n_cr}, dir {direction})",
                    d[i]
                );
                checked += 1;
            }
        }
    }
    println!("X4 offset {offset}: {checked} comparisons, {floored} floored jumps, seen {seen:?}");
    (seen, floored)
}

/// Delete-one jackknife of `cov(f, w)/mean(f)`, the LR estimate of `∂ln E[f]/∂θ`.
fn ln_derivative(f: &[f64], w: &[f64]) -> (f64, f64) {
    let n = f.len();
    let estimate = |skip: Option<usize>| {
        let idx: Vec<usize> = (0..n).filter(|&i| Some(i) != skip).collect();
        let m = idx.len() as f64;
        let mf = idx.iter().map(|&i| f[i]).sum::<f64>() / m;
        let mw = idx.iter().map(|&i| w[i]).sum::<f64>() / m;
        let c = idx.iter().map(|&i| (f[i] - mf) * (w[i] - mw)).sum::<f64>() / (m - 1.0);
        c / mf
    };
    let loo: Vec<f64> = (0..n).map(|i| estimate(Some(i))).collect();
    let mean = loo.iter().sum::<f64>() / n as f64;
    let spread: f64 = loo.iter().map(|x| (x - mean).powi(2)).sum();
    (
        estimate(None),
        ((n as f64 - 1.0) / n as f64 * spread).sqrt(),
    )
}

/// X1 and X2: in pure Fe, `∂ln D*_Fe/∂DH0_FE = −1/kT` and `∂ln D*_Fe/∂ln ν_Fe = 1` exactly.
/// Horizon of 1e3 mean jumps: the P1 pilot found the SE grows with the horizon (about 0.36
/// at 1e3 jumps against 4.8 at 1e6 for `∂/∂ln ν_Fe`, 64 replicas).
#[test]
#[ignore = "full tier: statistical"]
fn x1_x2_pure_fe_tracer_diffusivity_derivatives() {
    use okrates_core::KmcRng;
    use okrates_core::sensitivity::SensitivityRun;
    const REPLICAS: u64 = 64;
    const JUMPS: f64 = 1e3;
    const Z_LIMIT: f64 = 3.0;
    let lattice = BccLattice::new([6, 6, 6]).unwrap();
    let mut occ = vec![Species::Fe; lattice.site_count()];
    occ[0] = Species::Vacancy;
    let model = FeCrModel::new(lattice, Martinez2012::new(T_K).unwrap(), NU_FE, T_K).unwrap();
    let state = model.state(occ).unwrap();
    let horizon = JUMPS / (8.0 * model.rate(&state, 0));
    let (mut f, mut w_dh, mut w_nu) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..REPLICAS {
        let mut run =
            SensitivityRun::new(model.clone(), state.clone(), KmcRng::from_seed(40_000 + r))
                .unwrap();
        let w = run.advance_to(horizon, |_, _| {}).unwrap();
        let s = run.state();
        // a = 1; displacements are in a/2 units.
        let msd = s.tracer_squared_sum(Species::Fe) / s.counts()[0] as f64 * 0.25;
        f.push(msd / (6.0 * horizon));
        w_dh.push(w[0]);
        w_nu.push(w[4]);
    }
    let kt = BOLTZMANN_EV_PER_K * T_K;
    for (name, w, target) in [("DH0_FE", &w_dh, -1.0 / kt), ("ln nu_Fe", &w_nu, 1.0)] {
        let (g, se) = ln_derivative(&f, w);
        let z = (g - target) / se;
        println!("X1/X2 dlnD*_Fe/d{name}: estimate {g}, se {se}, target {target}, z {z}");
        assert!(z.abs() <= Z_LIMIT, "{name}: |z| = {} > {Z_LIMIT}", z.abs());
    }
}

/// `with_migration_enthalpies` rejects non-finite input and, with the M12 values, leaves the
/// saddle table bit-identical.
#[test]
fn migration_enthalpies_constructor_contract() {
    let default = Martinez2012::new(T_K).unwrap();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let result = default
            .clone()
            .with_migration_enthalpies([DH0_FE, bad, DH0_CR, DH2_FE]);
        assert_eq!(result.err(), Some(FeCrError::NonFinite));
    }
    let refit = default
        .clone()
        .with_migration_enthalpies([DH0_FE, DH2_CR, DH0_CR, DH2_FE])
        .unwrap();
    assert_eq!(refit.saddle_interactions(), default.saddle_interactions());
}

/// Paired delete-1 jackknife on a case worked by hand. With n = 2 the leave-one-out values are
/// x_0 (replica 0 deleted) and x_1, and the SE is |x_0 - x_1| / 2.
/// u+ = [1, 4], u- = [2, 2], delta = 1/2: x_0 = ln(4/2) = ln 2, x_1 = ln(1/2) = -ln 2, so
/// the estimate is ln(2.5/2) and the SE is ln 2 (the divisor 2 delta is 1).
#[test]
fn paired_jackknife_hand_case() {
    let one = [1.0, 1.0];
    let fd = paired_fd_ln_ratio(&[1.0, 4.0], &one, &[2.0, 2.0], &one, 0.5);
    assert!((fd.value - 1.25_f64.ln()).abs() < 1e-15, "{}", fd.value);
    assert!((fd.se - 2.0_f64.ln()).abs() < 1e-15, "{}", fd.se);
    // Ratio of means: num/den with den = [1, 2] at + and [1, 1] at -.
    // x_0 = ln(4/2) - ln(2/1), x_1 = ln(1/1) - ln(2/1); value = ln((5/3)/2).
    let fd = paired_fd_ln_ratio(&[1.0, 4.0], &[1.0, 2.0], &[2.0, 2.0], &one, 0.5);
    assert!(
        (fd.value - (5.0_f64 / 6.0).ln()).abs() < 1e-15,
        "{}",
        fd.value
    );
    assert!((fd.se - 2.0_f64.ln() / 2.0).abs() < 1e-15, "{}", fd.se);
    // Length mismatch and a single replica give NaN.
    assert!(
        paired_fd_ln_ratio(&[1.0], &[1.0], &[1.0], &[1.0], 0.5)
            .value
            .is_nan()
    );
    assert!(
        paired_fd_ln_ratio(&one, &one, &[1.0], &one, 0.5)
            .value
            .is_nan()
    );
}

/// Non-positive or non-finite means, over all replicas or a delete-1 subset, give NaN value and SE.
#[test]
fn paired_jackknife_rejects_invalid_means() {
    let one = [1.0, 1.0];
    let invalid = |fd: okrates_models::fecr_martinez_fd::Fd| fd.value.is_nan() && fd.se.is_nan();
    // Negative mean over all replicas.
    assert!(invalid(paired_fd_ln_ratio(
        &[-1.0, -1.0],
        &one,
        &one,
        &one,
        0.5
    )));
    // Zero denominator (infinite ratio).
    assert!(invalid(paired_fd_ln_ratio(
        &one,
        &[0.0, 0.0],
        &one,
        &one,
        0.5
    )));
    // Positive full mean (sum 2) but the subset without replica 0 has mean -1.
    assert!(invalid(paired_fd_ln_ratio(
        &[3.0, -1.0],
        &one,
        &one,
        &one,
        0.5
    )));
}

/// Pure-Fe setup for F1 and F2: 8 replicas, 2e3 jumps, no anneal (nothing to anneal).
fn pure_fe_config(horizon: Horizon) -> FdConfig {
    let mut config = FdConfig::r0008(T_K, 0, 8, 2e3, 11);
    config.anneal_sweeps = 0;
    config.horizon = horizon;
    config
}

/// F1: pure Fe, jump horizon. Every rate scales by exp(-delta/kT), so the + and - runs (same
/// seeds) are one jump sequence on rescaled clocks and the FD is exactly -1/kT, with zero SE
/// up to rounding.
#[test]
fn f1_pure_fe_dh0_fe_is_minus_one_over_kt() {
    let kt = BOLTZMANN_EV_PER_K * T_K;
    let config = pure_fe_config(Horizon::Jumps);
    let result = fd_sensitivity(&config, 0, DEFAULT_DELTA[0]).unwrap();
    let fd = result.estimates[0];
    let rel = (fd.value * kt + 1.0).abs();
    println!(
        "F1: {} (target {}), relative {rel:e}, se {}",
        fd.value,
        -1.0 / kt,
        fd.se
    );
    assert!(rel < 1e-9, "relative deviation {rel:e}");
    assert!(fd.se.abs() < 1e-9 / kt, "paired SE {}", fd.se);
}

/// F2: pure Fe, the Cr-related enthalpies change no rate, so the FD is exactly zero.
#[test]
fn f2_pure_fe_cr_enthalpies_have_zero_derivative() {
    let config = pure_fe_config(Horizon::BaseSeconds);
    for i in [1, 2, 3] {
        let fd = fd_sensitivity(&config, i, DEFAULT_DELTA[i])
            .unwrap()
            .estimates[0];
        println!("F2 theta {i}: {} se {}", fd.value, fd.se);
        assert_eq!(fd.value, 0.0, "theta {i}");
        assert_eq!(fd.se, 0.0, "theta {i}");
    }
}

/// F5: the finite-difference driver against the LR estimate of the P0 derivatives at 1e3 jumps.
/// Pure Fe (DH0_FE and ln nu_Fe of D*_Fe) and 2 Cr in 431 atoms (all six theta, D*_Fe and
/// D*_Cr), 909.1 K, no anneal on either side, independent seeds. LR: 512 replicas, base seeds
/// 50_000 (pure Fe) and 60_000 (dilute), replica r, separate InitialState and Dynamics streams.
/// FD: 512 replicas, seed bases 7_000_000 and 7_100_000, default steps. The two estimators fit
/// D* differently (origin slope over 20 samples against MSD(t_end)/(6 t_end)), which differs
/// from the other by transient terms of order 1/jumps.
#[test]
#[ignore = "full tier: statistical"]
fn f5_finite_differences_match_likelihood_ratio() {
    use okrates_core::sensitivity::SensitivityRun;
    use okrates_core::{KmcRng, StreamRole};
    const REPLICAS: u64 = 512;
    const JUMPS: f64 = 1e3;
    for (cr_count, lr_seed, fd_seed, indices, species) in [
        (
            0_usize,
            50_000_u64,
            7_000_000_u64,
            vec![0_usize, 4],
            vec![0_usize],
        ),
        (2, 60_000, 7_100_000, (0..6).collect(), vec![0, 1]),
    ] {
        let lattice = BccLattice::new([6, 6, 6]).unwrap();
        let model = FeCrModel::new(lattice, Martinez2012::new(T_K).unwrap(), NU_FE, T_K).unwrap();
        let horizon = JUMPS / (8.0 * Theta::m12().gamma0(T_K));
        // LR: per replica D*_X(t_end) and the score vector.
        let mut f = vec![Vec::new(); 2];
        let mut w = vec![Vec::new(); MIGRATION_PARAMETER_COUNT];
        for r in 0..REPLICAS {
            let state = model
                .random_state_with_rng(
                    cr_count,
                    &mut KmcRng::for_replica(lr_seed, r, StreamRole::InitialState),
                )
                .unwrap();
            let mut run = SensitivityRun::new(
                model.clone(),
                state,
                KmcRng::for_replica(lr_seed, r, StreamRole::Dynamics),
            )
            .unwrap();
            let score = run.advance_to(horizon, |_, _| {}).unwrap();
            let s = run.state();
            for (x, f_x) in f.iter_mut().enumerate() {
                let sp = if x == 0 { Species::Fe } else { Species::Cr };
                let count = s.counts()[x] as f64;
                f_x.push(if count > 0.0 {
                    s.tracer_squared_sum(sp) / count * 0.25 / (6.0 * horizon)
                } else {
                    0.0
                });
            }
            for (i, w_i) in w.iter_mut().enumerate() {
                w_i.push(score[i]);
            }
        }
        let mut config = FdConfig::r0008(T_K, cr_count, REPLICAS, JUMPS, fd_seed);
        config.anneal_sweeps = 0;
        for &i in &indices {
            let fd = fd_sensitivity(&config, i, DEFAULT_DELTA[i]).unwrap();
            for &x in &species {
                let (lr, lr_se) = ln_derivative(&f[x], &w[i]);
                let est = fd.estimates[x];
                let z = (est.value - lr) / est.se.hypot(lr_se);
                println!(
                    "F5 cr {cr_count} theta {i} species {x}: FD {} +- {}, LR {lr} +- {lr_se}, z {z}",
                    est.value, est.se
                );
                assert!(
                    z.abs() < 3.0,
                    "cr {cr_count} theta {i} species {x}: |z| = {}",
                    z.abs()
                );
            }
        }
    }
}
