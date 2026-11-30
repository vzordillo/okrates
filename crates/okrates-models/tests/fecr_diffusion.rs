//! Validates displacement tracking and the diffusion estimators of the Fe–Cr model.

use okrates_core::ensemble::run_replicas;
use okrates_core::{KmcRng, Simulation, Step};
use okrates_models::bcc::{BccLattice, DISPLACEMENTS};
use okrates_models::fecr::{FeCrModel, PairEnergetics, Species};
use okrates_models::fecr_diffusion::{
    ReplicaEstimate, TransportConfig, build_fecr_manifest, estimate, jackknife_ratio_mean_se,
    mean_se, origin_slope, run_transport, sample_run, summarize,
};

const STATE_SEED_OFFSET: u64 = 1_000_000_000;
const Z_CRIT: f64 = 4.89163847569859;
const M: u64 = 2000;

fn equal_energy_model() -> FeCrModel<PairEnergetics> {
    let energetics = PairEnergetics::new([[0.0; 3]; 3], 0.0, 0.0).unwrap();
    FeCrModel::new(BccLattice::new([4, 4, 4]).unwrap(), energetics, 1.0, 1000.0).unwrap()
}

fn add(a: [i64; 3], b: [i64; 3]) -> [i64; 3] {
    std::array::from_fn(|axis| a[axis] + b[axis])
}

fn neg(a: [i64; 3]) -> [i64; 3] {
    a.map(|c| -c)
}

fn sub(a: [i64; 3], b: [i64; 3]) -> [i64; 3] {
    add(a, neg(b))
}

#[test]
fn tracking_invariants_hold_after_every_event() {
    let model = FeCrModel::new(
        BccLattice::new([3, 3, 3]).unwrap(),
        PairEnergetics::illustrative(),
        1e13,
        800.0,
    )
    .unwrap();
    let state = model.random_state(11, 9).unwrap();
    let sites = model.lattice().site_count();
    let mut sim = Simulation::new(model, state, 9);
    for _ in 0..5000 {
        let before: Vec<[i64; 3]> = (0..sites)
            .map(|s| sim.state().displacement_of_site(s))
            .collect();
        let old_vacancy = sim.state().vacancy();
        let event = match sim.step().unwrap() {
            Step::Fired { event, .. } => event,
            Step::Absorbed => panic!("unexpectedly absorbed"),
        };
        let state = sim.state();
        assert_eq!(sim.model().check_invariants(state), Ok(()));
        let shift = DISPLACEMENTS[event.direction];
        let new_vacancy = state.vacancy();
        assert_eq!(
            sub(state.vacancy_displacement(), before[old_vacancy]),
            shift
        );
        assert_eq!(
            sub(state.displacement_of_site(old_vacancy), before[new_vacancy]),
            neg(shift)
        );
        for (site, &d) in before.iter().enumerate() {
            if site != old_vacancy && site != new_vacancy {
                assert_eq!(state.displacement_of_site(site), d);
            }
        }
        let vac = state.vacancy_displacement();
        let total = state
            .atom_displacements()
            .fold([0; 3], |acc, (_, d)| add(acc, d));
        assert_eq!(total, neg(vac));
        let vac_wide = vac.map(i128::from);
        let c_fe = state.collective_displacement(Species::Fe);
        let c_cr = state.collective_displacement(Species::Cr);
        assert_eq!(
            std::array::from_fn::<i128, 3, _>(|axis| c_fe[axis] + c_cr[axis]),
            vac_wide.map(|c| -c)
        );
    }
}

fn gate(name: &str, values: &[f64]) {
    let (mean, se) = mean_se(values);
    let z = mean / se;
    assert!(z.abs() <= Z_CRIT, "{name}: z = {z}, threshold = {Z_CRIT}");
}

fn equal_energy_estimates(base_seed: u64, m: u64, t_end: f64) -> Vec<ReplicaEstimate> {
    let model = equal_energy_model();
    let estimates: Vec<ReplicaEstimate> = run_replicas(base_seed, m, |_, seed| {
        let state = model.random_state(63, seed + STATE_SEED_OFFSET).unwrap();
        let (times, samples, _) = sample_run(model.clone(), state, seed, t_end, 10, 1.0).unwrap();
        estimate(&times, &samples, origin_slope)
    })
    .unwrap()
    .into_iter()
    .map(|r| r.value)
    .collect();

    let g1: Vec<f64> = estimates.iter().map(|e| e.vacancy - 1.0).collect();
    gate("G1 D_v - 1", &g1);
    let g2: Vec<f64> = estimates
        .iter()
        .map(|e| e.tracer[0] - e.tracer[1])
        .collect();
    gate("G2 D*_Fe - D*_Cr", &g2);
    for e in &estimates {
        let sum = e.collective[0] + 2.0 * e.collective[1] + e.collective[2];
        assert!(
            (sum - e.vacancy).abs() <= 1e-9 * e.vacancy.max(1.0),
            "sum rule violated: {sum} vs {}",
            e.vacancy
        );
    }
    estimates
}

#[test]
fn equal_energy_limit_smoke() {
    equal_energy_estimates(30_000_000, 100, 25.0);
}

#[test]
#[ignore = "full tier: statistical"]
fn equal_energy_limit_gates() {
    let estimates = equal_energy_estimates(20261118, M, 125.0);

    let (n_a, n_fe, n_cr) = (127.0, 64.0, 63.0);
    let p = |e: &ReplicaEstimate| e.vacancy - e.s;

    let g3: Vec<f64> = estimates
        .iter()
        .map(|e| e.collective[1] - (n_fe * n_cr) / (n_a * (n_a - 1.0)) * p(e))
        .collect();
    gate("G3 L_FeCr", &g3);
    let g4: Vec<f64> = estimates
        .iter()
        .map(|e| {
            e.collective[2]
                - (n_cr / n_a) * e.s
                - (n_cr * (n_cr - 1.0)) / (n_a * (n_a - 1.0)) * p(e)
        })
        .collect();
    gate("G4 L_CrCr", &g4);

    let mean = |f: &dyn Fn(&ReplicaEstimate) -> f64| {
        estimates.iter().map(f).sum::<f64>() / estimates.len() as f64
    };
    let (ff, fc, cc) = (
        mean(&|e| e.collective[0]),
        mean(&|e| e.collective[1]),
        mean(&|e| e.collective[2]),
    );
    let trace = ff + cc;
    let det = ff * cc - fc * fc;
    assert!(ff >= 0.0 && cc >= 0.0, "negative diagonal");
    assert!(det >= -1e-9 * trace * trace, "det = {det}, trace = {trace}");
}

fn pure_fe_vacancy(base_seed: u64, m: u64, hops: f64) {
    let model = FeCrModel::new(
        BccLattice::new([4, 4, 4]).unwrap(),
        PairEnergetics::illustrative(),
        1.0,
        1000.0,
    )
    .unwrap();
    let probe = model.random_state(0, 0).unwrap();
    let r = model.rate(&probe, 0);
    for d in 0..8 {
        let rd = model.rate(&probe, d);
        assert!(
            ((rd - r) / r).abs() <= 1e-12,
            "rate {d} = {rd}, rate 0 = {r}"
        );
    }
    let t_end = hops / (8.0 * r);
    let estimates: Vec<ReplicaEstimate> = run_replicas(base_seed, m, |_, seed| {
        let state = model.random_state(0, seed + STATE_SEED_OFFSET).unwrap();
        let (times, samples, _) = sample_run(model.clone(), state, seed, t_end, 10, 1.0).unwrap();
        estimate(&times, &samples, origin_slope)
    })
    .unwrap()
    .into_iter()
    .map(|r| r.value)
    .collect();
    for e in &estimates {
        assert!(
            (e.collective[0] - e.vacancy).abs() <= 1e-9 * e.vacancy.abs(),
            "pure Fe: {} vs {}",
            e.collective[0],
            e.vacancy
        );
    }
    let values: Vec<f64> = estimates.iter().map(|e| e.vacancy - r).collect();
    gate("G5 D_v - r", &values);
}

#[test]
fn pure_fe_vacancy_smoke() {
    pure_fe_vacancy(31_000_000, 100, 200.0);
}

#[test]
#[ignore = "full tier: statistical"]
fn pure_fe_vacancy_gate() {
    pure_fe_vacancy(20261119, M, 1000.0);
}

#[test]
fn jackknife_ratio_eliminates_per_replica_jensen_bias() {
    // True E[u] = 0.727, E[v] = 1.0 with independent exponential draws:
    // per-replica u_i / v_i has divergent/huge positive Jensen bias from 1/v_i,
    // whereas ratio-of-means + jackknife SE concentrates cleanly around 0.727.
    let mut rng = KmcRng::from_seed(12345);
    let n = 2000;
    let mut u = Vec::with_capacity(n);
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        u.push(-0.727 * rng.open01().ln());
        v.push(-rng.open01().ln());
    }
    let (ratio, se) = jackknife_ratio_mean_se(&u, &v, 1.0);
    assert!(((ratio - 0.727) / se).abs() <= 4.0, "ratio={ratio} se={se}");

    let naive_per_replica: Vec<f64> = u.iter().zip(&v).map(|(a, b)| a / b).collect();
    let (naive_mean, _) = mean_se(&naive_per_replica);
    assert!(
        naive_mean > 1.5,
        "naive mean {naive_mean} should exhibit Jensen bias"
    );

    // Single zero-displacement replica does not poison the ensemble ratio.
    let (r_zero, se_zero) = jackknife_ratio_mean_se(&[0.0, 0.7, 0.8], &[0.0, 1.0, 1.0], 1.0);
    assert!((r_zero - 0.75).abs() < 1e-12);
    assert!(se_zero.is_finite() && se_zero > 0.0);
}

#[test]
fn windowed_ols_transport_handles_u64_max_seed_and_builds_manifest() {
    let model = equal_energy_model();
    let cfg = TransportConfig::windowed(5.0, 25.0, 8, 1.0);
    let runs = run_transport(&model, 32, u64::MAX, 4, &cfg, 2).unwrap();
    assert_eq!(runs.len(), 4);
    assert!(runs.iter().all(|r| r.final_sro_alpha1.is_some()));
    let summary = summarize(&runs, 32, 127);
    assert!(summary.f.0.is_finite() && summary.f.1.is_finite());
    assert!(summary.window_drift_ratio.is_finite());

    let manifest = build_fecr_manifest(&model, [4, 4, 4], 32, 1000.0, u64::MAX, 4, &cfg, 2, None);
    let json = manifest.to_json_pretty().unwrap();
    let decoded = okrates_schema::RunManifest::from_json(&json).unwrap();
    assert_eq!(decoded, manifest);
}

#[test]
fn transport_rejects_oversized_cr_count_and_handles_extreme_displacements() {
    use okrates_core::Checkpointable;
    use okrates_models::fecr::FeCrError;
    use okrates_models::fecr_diffusion::{ReplicaRun, TransportError, observables, ols_slope};

    let model = equal_energy_model();
    let cfg = TransportConfig::windowed(5.0, 25.0, 8, 1.0);
    assert!(matches!(
        run_transport(&model, usize::MAX, 1, 2, &cfg, 0),
        Err(TransportError::Model(FeCrError::TooManyAtoms))
    ));
    assert!(origin_slope(&[], &[]).is_nan());
    assert!(ols_slope(&[1.0], &[2.0]).is_nan());
    assert!(mean_se(&[]).0.is_nan());
    let single = mean_se(&[3.5]);
    assert_eq!(single.0, 3.5);
    assert!(single.1.is_nan());

    let init = model.random_state(0, 7).unwrap();
    let mut raw = Vec::new();
    model.encode_state(&init, &mut raw);
    let n = model.lattice().site_count();
    let disp_offset = 16 + n + 8 * n + 8 * n;
    let mult8 = i64::MAX - (i64::MAX % 8);
    raw[disp_offset..disp_offset + 8].copy_from_slice(&mult8.to_le_bytes());
    raw[disp_offset + 24..disp_offset + 32].copy_from_slice(&(-mult8).to_le_bytes());
    let extreme = model.decode_state(&raw).unwrap();
    let obs = observables(&extreme, 1.0);
    assert!(obs.tracer[0].is_finite() && obs.collective[0].is_finite() && obs.vacancy.is_finite());

    let dummy_est = ReplicaEstimate {
        tracer: [1.0, 1.0],
        tracer_all: 1.0,
        collective: [1.0, 0.0, 1.0],
        s: 1.0,
        vacancy: 1.0,
    };
    let big_runs = vec![
        ReplicaRun {
            estimate: dummy_est,
            early_tracer_all: None,
            late_tracer_all: None,
            fired: u64::MAX,
            anneal_energy: Vec::new(),
            final_sro_alpha1: None,
        },
        ReplicaRun {
            estimate: dummy_est,
            early_tracer_all: None,
            late_tracer_all: None,
            fired: u64::MAX,
            anneal_energy: Vec::new(),
            final_sro_alpha1: None,
        },
    ];
    let s = summarize(&big_runs, 1, 2);
    assert!((s.mean_jumps - u64::MAX as f64).abs() <= 4096.0);
}

#[test]
fn ols_slope_preserves_accuracy_on_one_ulp_timestamps_and_omits_flat_halves() {
    use okrates_models::fecr::FeCrError;
    use okrates_models::fecr_diffusion::{TransportError, ols_slope};

    for ys in [&[0.0, f64::EPSILON][..], &[1.0, 1.0 + f64::EPSILON][..]] {
        let slope = ols_slope(&[1.0, 1.0 + f64::EPSILON], ys);
        assert!((slope - 1.0).abs() <= 1e-12, "slope = {slope}");
    }

    let model = equal_energy_model();
    let cfg_five = TransportConfig::windowed(1.0, 1.0 + f64::EPSILON, 5, 1.0);
    let runs_five = run_transport(&model, 8, 5, 2, &cfg_five, 0).unwrap();
    assert!(runs_five.iter().all(|r| r.early_tracer_all.is_none()));
    assert!(
        runs_five
            .iter()
            .all(|r| r.late_tracer_all.is_some_and(f64::is_finite))
    );

    let cfg_four = TransportConfig::windowed(1.0, 1.0 + f64::EPSILON, 4, 1.0);
    let runs_four = run_transport(&model, 8, 5, 2, &cfg_four, 0).unwrap();
    assert!(
        runs_four
            .iter()
            .all(|r| r.early_tracer_all.is_none() && r.late_tracer_all.is_none())
    );

    let cfg_ok = TransportConfig::windowed(5.0, 25.0, 8, 1.0);
    assert!(matches!(
        run_transport(&model, 8, 5, 2, &cfg_ok, u64::MAX),
        Err(TransportError::Model(FeCrError::SweepAllocation(u64::MAX)))
    ));
}

#[test]
fn transport_validates_extreme_lattice_parameters_allocations_and_slope_scales() {
    use okrates_core::SampleGrid;
    use okrates_models::fecr::FeCrError;
    use okrates_models::fecr_diffusion::{TransportError, ols_slope, sample_fecr_run};

    let model = equal_energy_model();
    let grid = SampleGrid::from_origin(5.0, 4).unwrap();
    for bad_a in [1.0e-200, 1.0e200] {
        let state = model.random_state(8, 1).unwrap();
        let mut sim = Simulation::new(model.clone(), state, 1);
        assert!(matches!(
            sample_fecr_run(&mut sim, &grid, bad_a, None),
            Err(TransportError::InvalidLatticeParameter(a)) if a == bad_a
        ));
        let cfg = TransportConfig::windowed(1.0, 5.0, 4, bad_a);
        assert!(matches!(
            run_transport(&model, 8, 1, 2, &cfg, 0),
            Err(TransportError::InvalidLatticeParameter(a)) if a == bad_a
        ));
    }

    let huge_samples = TransportConfig::windowed(1.0, 5.0, usize::MAX, 1.0);
    assert!(matches!(
        run_transport(&model, 8, 1, 2, &huge_samples, 0),
        Err(TransportError::Model(FeCrError::SampleAllocation(
            usize::MAX
        )))
    ));

    let tiny_t = [1.0e-170, 2.0e-170, 3.0e-170];
    let tiny_v = [2.0e-170, 4.0e-170, 6.0e-170];
    assert!((origin_slope(&tiny_t, &tiny_v) - 2.0).abs() <= 1e-12);
    assert!((ols_slope(&tiny_t, &tiny_v) - 2.0).abs() <= 1e-12);

    let huge_t = [1.0e190, 2.0e190, 3.0e190];
    let mod_v = [10.0, 20.0, 30.0];
    assert!(((origin_slope(&huge_t, &mod_v) - 1.0e-189) / 1.0e-189).abs() <= 1e-12);
    assert!(((ols_slope(&huge_t, &mod_v) - 1.0e-189) / 1.0e-189).abs() <= 1e-12);

    assert!(ols_slope(&[5.0, 5.0], &[1.0, 2.0]).is_nan());
    assert!(origin_slope(&[0.0, 0.0], &[0.0, 0.0]).is_nan());
}

#[test]
fn slope_estimators_recover_representable_ratios_across_extreme_regimes() {
    use okrates_models::fecr_diffusion::ols_slope;

    // 1. Subnormal denominator (`1.4e-319`) and underflowed `t * v == 0.0` recover `1e-10`.
    let sub_t = [1.0e-160, 2.0e-160, 3.0e-160];
    let sub_v = [1.0e-170, 2.0e-170, 3.0e-170];
    assert!(
        ((origin_slope(&sub_t, &sub_v) - 1.0e-10) / 1.0e-10).abs() <= 1e-12,
        "origin_slope got {}",
        origin_slope(&sub_t, &sub_v)
    );
    assert!(
        ((ols_slope(&sub_t, &sub_v) - 1.0e-10) / 1.0e-10).abs() <= 1e-12,
        "ols_slope got {}",
        ols_slope(&sub_t, &sub_v)
    );

    // Normal `den` (`1.4e-279 >= 1e-290`) with underflowed `t * v == 0.0` also recovers `1e-50`.
    let norm_t = [1.0e-140, 2.0e-140, 3.0e-140];
    let tiny_v = [1.0e-190, 2.0e-190, 3.0e-190];
    assert!(((origin_slope(&norm_t, &tiny_v) - 1.0e-50) / 1.0e-50).abs() <= 1e-12);
    assert!(((ols_slope(&norm_t, &tiny_v) - 1.0e-50) / 1.0e-50).abs() <= 1e-12);

    // 2. Opposite-sign `[-1e308, 1e308]` on `[0.0, 1e200]` avoids intermediate `+inf` (`2e108`).
    let t_200 = [0.0, 1.0e200];
    let v_opp = [-1.0e308, 1.0e308];
    assert!(
        ((ols_slope(&t_200, &v_opp) - 2.0e108) / 2.0e108).abs() <= 1e-12,
        "ols_slope got {}",
        ols_slope(&t_200, &v_opp)
    );
    assert!(
        ((origin_slope(&t_200, &v_opp) - 1.0e108) / 1.0e108).abs() <= 1e-12,
        "origin_slope got {}",
        origin_slope(&t_200, &v_opp)
    );

    // 3. Large-offset 1-ULP step `[1e308, 1.0000000000000002e308]` on `[0.0, 1e200]` preserves centering.
    let v_ulp = [1.0e308, 1.000_000_000_000_000_2e308];
    let expected_92 = (v_ulp[1] - v_ulp[0]) / 1.0e200;
    assert!(
        ((ols_slope(&t_200, &v_ulp) - expected_92) / expected_92).abs() <= 1e-12,
        "ols_slope got {}, expected {expected_92}",
        ols_slope(&t_200, &v_ulp)
    );

    // 4. Large-offset 1-ULP step on `[0.0, 1e308]` avoids intermediate `(raw / t_scale) == 0.0` underflow.
    let t_308 = [0.0, 1.0e308];
    let expected_m16 = (v_ulp[1] - v_ulp[0]) / 1.0e308;
    assert!(
        ((ols_slope(&t_308, &v_ulp) - expected_m16) / expected_m16).abs() <= 1e-12,
        "ols_slope got {}, expected {expected_m16}",
        ols_slope(&t_308, &v_ulp)
    );
    assert!(
        ((origin_slope(&t_308, &[0.0, v_ulp[1] - v_ulp[0]]) - expected_m16) / expected_m16).abs()
            <= 1e-12
    );
    assert!(
        ((origin_slope(&[1.0e292, 1.0e308], &[1.0e308, 0.0]) - 1.0e-16) / 1.0e-16).abs() <= 1e-12
    );
    let sym_t = [0.0, -1.0e308, -1.0e290, 1.0e290, 1.0e308];
    let sym_v = [0.0, 0.0, -1.0e308, 1.0e308, 0.0];
    assert!(((ols_slope(&sym_t, &sym_v) - 1.0e-18) / 1.0e-18).abs() <= 1e-12);
    assert!((ols_slope(&t_308, &v_opp) - 2.0).abs() <= 1e-12);

    // 5. Zero-leverage outlier (`t_i == 0` in origin_slope, `t_i == mean(t)` in ols_slope)
    // and >200-decade intra-slice dynamic range do not crush finite slopes to 0.0.
    assert!(((origin_slope(&[0.0, 1.0e-200], &[1.0e308, 2.0e-200]) - 2.0) / 2.0).abs() <= 1e-12);
    assert!(
        ((origin_slope(&[1.0e-200, 1.0e200], &[1.0e300, 0.0]) - 1.0e-300) / 1.0e-300).abs()
            <= 1e-12
    );
    assert!(
        ((ols_slope(&[-1.0, 0.0, 1.0], &[-1.0e-20, 1.0e308, 1.0e-20]) - 1.0e-20) / 1.0e-20).abs()
            <= 1e-12
    );
    assert!(
        ((ols_slope(&[-3.0, -2.0, 0.0, 1.0, 4.0], &[0.0, 0.0, 1.0e100, 0.0, 4.0]) - (8.0 / 15.0))
            / (8.0 / 15.0))
            .abs()
            <= 1e-12
    );
    assert!(
        ((ols_slope(
            &[-1.0e200, -1.0e-200, 1.0e-200, 1.0e200],
            &[0.0, -1.0e300, 1.0e300, 0.0]
        ) - 1.0e-300)
            / 1.0e-300)
            .abs()
            <= 1e-12
    );

    // Wide-gap time residuals (> 108 bits) must not be dropped during OLS covariance formation.
    let big_t = 2.0_f64.powi(120);
    let big_v = 2.0_f64.powi(250);
    let residual_slope_1 = ols_slope(&[0.0, big_t, 3.0 * big_t, 1.0], &[0.0, big_v, 0.0, 0.0]);
    let expected_1 = -1024.0 / 24.0;
    assert!(
        ((residual_slope_1 - expected_1) / expected_1).abs() <= 1e-12,
        "residual_slope_1={residual_slope_1}"
    );
    let residual_slope_2 = ols_slope(&[big_t, -big_t, 1.0, 0.0], &[big_v, big_v, 0.0, 0.0]);
    assert!(
        ((residual_slope_2 - (-256.0)) / (-256.0)).abs() <= 1e-12,
        "residual_slope_2={residual_slope_2}"
    );

    // Subnormal slopes must round once with exact remainder (avoiding double-rounding to 0.0).
    let sub_above = origin_slope(
        &[2.0_f64.powi(600), 2.0_f64.powi(600)],
        &[2.0_f64.powi(-474), 2.0_f64.powi(-527)],
    );
    assert_eq!(sub_above.to_bits(), 1, "sub_above={sub_above:e}");
    let sub_mid = origin_slope(
        &[2.0_f64.powi(600), 2.0_f64.powi(600)],
        &[2.0_f64.powi(-474), 0.0],
    );
    assert_eq!(sub_mid, 0.0, "sub_mid={sub_mid:e}");
    let sub_fast_guard = origin_slope(
        &[2.0_f64.powi(500), 2.0_f64.powi(500)],
        &[2.0_f64.powi(-574), 2.0_f64.powi(-627)],
    );
    assert_eq!(
        sub_fast_guard.to_bits(),
        1,
        "sub_fast_guard={sub_fast_guard:e}"
    );
}

#[test]
fn summarize_reports_nan_for_pure_cr_d_fe_and_paired_jackknife_tracer_ratio() {
    use okrates_models::fecr_diffusion::ReplicaRun;

    // Pure Cr (`n_cr == n_atoms`) leaves D*_Fe and D*_Cr/D*_Fe undefined (`NaN`), matching pure Fe for D*_Cr.
    let pure_cr_model = FeCrModel::new(
        BccLattice::new([2, 2, 2]).unwrap(),
        PairEnergetics::illustrative(),
        1.0e13,
        800.0,
    )
    .unwrap();
    let cfg = TransportConfig::from_origin(1.0e-6, 4, 2.855e-10);
    let pure_cr_runs = run_transport(&pure_cr_model, 15, 42, 4, &cfg, 0).unwrap();
    let pure_cr_sum = summarize(&pure_cr_runs, 15, 15);
    assert!(pure_cr_sum.tracer[0].0.is_nan() && pure_cr_sum.tracer[0].1.is_nan());
    assert!(pure_cr_sum.tracer[1].0.is_finite() && pure_cr_sum.tracer[1].1.is_finite());
    assert!(pure_cr_sum.tracer_ratio.0.is_nan() && pure_cr_sum.tracer_ratio.1.is_nan());

    let make_run = |d_fe: f64, d_cr: f64| ReplicaRun {
        estimate: ReplicaEstimate {
            tracer: [d_fe, d_cr],
            tracer_all: 0.5 * (d_fe + d_cr),
            collective: [d_fe, 0.0, d_cr],
            s: d_fe + d_cr,
            vacancy: d_fe,
        },
        early_tracer_all: None,
        late_tracer_all: None,
        fired: 10,
        anneal_energy: Vec::new(),
        final_sro_alpha1: None,
    };

    // Proportional pairs yield exact ratio 2.0 and zero delete-1 jackknife SE.
    let correlated: Vec<ReplicaRun> = [1.0, 2.0, 3.0, 4.0]
        .into_iter()
        .map(|s| make_run(s, 2.0 * s))
        .collect();
    let corr_sum = summarize(&correlated, 1, 2);
    assert!((corr_sum.tracer_ratio.0 - 2.0).abs() <= 1e-15);
    assert!(
        corr_sum.tracer_ratio.1 <= 1e-15,
        "got {}",
        corr_sum.tracer_ratio.1
    );

    // Non-proportional mixed pairs yield an exact nonzero delete-1 jackknife SE.
    let mixed_pairs = [(1.0_f64, 2.0_f64), (2.0, 3.0), (1.5, 4.5), (2.5, 5.5)];
    let mixed: Vec<ReplicaRun> = mixed_pairs
        .into_iter()
        .map(|(fe, cr)| make_run(fe, cr))
        .collect();
    let mixed_sum = summarize(&mixed, 1, 2);
    let expected_ratio = 15.0_f64 / 7.0;
    let loo = [13.0_f64 / 6.0, 12.0 / 5.0, 10.5 / 5.5, 9.5 / 4.5];
    let mean_loo = loo.iter().sum::<f64>() / 4.0;
    let expected_se = (0.75 * loo.iter().map(|&x| (x - mean_loo).powi(2)).sum::<f64>()).sqrt();
    assert!(expected_se > 0.1);
    assert!((mixed_sum.tracer_ratio.0 - expected_ratio).abs() <= 1e-14);
    assert!(
        (mixed_sum.tracer_ratio.1 - expected_se).abs() <= 1e-14,
        "got {} expected {expected_se}",
        mixed_sum.tracer_ratio.1
    );

    // Extreme scale overflow (`8 * 2^1021 > f64::MAX`) and dominant-replica cancellation
    // (`[1.0, 2^-54]`) must preserve finite paired jackknife ratios and zero SE.
    let huge = [2.0_f64.powi(1021); 8];
    let (r_huge, se_huge) = jackknife_ratio_mean_se(&huge, &huge, 1.0);
    assert!(
        (r_huge - 1.0).abs() <= 1e-15 && se_huge == 0.0,
        "({r_huge}, {se_huge})"
    );

    let (r_dom, se_dom) =
        jackknife_ratio_mean_se(&[2.0, 2.0_f64.powi(-53)], &[1.0, 2.0_f64.powi(-54)], 1.0);
    assert!(
        (r_dom - 2.0).abs() <= 1e-15 && se_dom == 0.0,
        "({r_dom}, {se_dom})"
    );

    let (r_cancel_zero_loo, se_cancel_zero_loo) = jackknife_ratio_mean_se(
        &[1.0, 2.0_f64.powi(-54), -1.0],
        &[1.0, 2.0_f64.powi(-54), -1.0],
        1.0,
    );
    assert!(
        (r_cancel_zero_loo - 1.0).abs() <= 1e-15 && se_cancel_zero_loo.is_nan(),
        "({r_cancel_zero_loo}, {se_cancel_zero_loo})"
    );

    let (r_cancel, se_cancel) = jackknife_ratio_mean_se(
        &[1.0, 2.0_f64.powi(-54), -1.0, 2.0_f64.powi(-54)],
        &[1.0, 2.0_f64.powi(-54), -1.0, 2.0_f64.powi(-54)],
        1.0,
    );
    assert!(
        (r_cancel - 1.0).abs() <= 1e-15 && se_cancel == 0.0,
        "({r_cancel}, {se_cancel})"
    );
}
