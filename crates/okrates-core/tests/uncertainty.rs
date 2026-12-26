//! Uncertainty propagation (`docs/e3-spec.md` section 4, tests U1–U5).

use std::convert::Infallible;

use okrates_core::sensitivity::{RateDerivatives, SensitivityRun, covariance_jackknife};
use okrates_core::uncertainty::{
    Propagation, UncertaintyError, first_order, propagate, try_first_order,
};
use okrates_core::{KmcRng, Model, ReplicaContext, StreamRole};

const Z_LIMIT: f64 = 3.0;
const T: f64 = 10.0;
const N: u64 = 50;

/// Simple cubic walker, unit spacing, ν = 1, k_B T = 1: six jumps of rate k = exp(−E).
#[derive(Clone, Debug)]
struct CubicWalker {
    migration_energy: f64,
}

impl CubicWalker {
    fn rate(&self) -> f64 {
        (-self.migration_energy).exp()
    }
}

impl Model for CubicWalker {
    type State = [i64; 3];
    type Event = usize;
    type Error = Infallible;

    fn enumerate_events(&self, _: &[i64; 3], emit: &mut dyn FnMut(usize, f64)) {
        for direction in 0..6 {
            emit(direction, self.rate());
        }
    }

    fn apply(&self, state: &mut [i64; 3], event: &usize) -> Result<(), Infallible> {
        state[event / 2] += if event.is_multiple_of(2) { 1 } else { -1 };
        Ok(())
    }
}

impl RateDerivatives for CubicWalker {
    fn parameter_count(&self) -> usize {
        1
    }

    fn ln_rate_derivatives(&self, _: &[i64; 3], _: &usize, out: &mut [f64]) {
        out[0] = -1.0;
    }
}

/// Runs the walker to `T` from `rng`; returns `F = |r(T)|²/(6T)` (so `E[F | E] = k`) and the score.
fn walk(energy: f64, rng: KmcRng) -> (f64, f64) {
    let model = CubicWalker {
        migration_energy: energy,
    };
    let mut run = SensitivityRun::new(model, [0; 3], rng).unwrap();
    let score = run.advance_to(T, |_, _| {}).unwrap();
    let r2: i64 = run.state().iter().map(|c| c * c).sum();
    (r2 as f64 / (6.0 * T), score[0])
}

/// `count` draws of `Normal(0, s²)`, Box–Muller on stream `for_replica(seed, k, Custom(1))`.
fn normal_draws(seed: u64, count: u64, s: f64) -> Vec<f64> {
    (0..count)
        .map(|k| {
            let mut rng = KmcRng::for_replica(seed, k, StreamRole::Custom(1));
            let (u1, u2) = (rng.open01(), rng.open01());
            s * (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        })
        .collect()
}

fn walker_propagation(energies: &[f64], replicas: u64, base_seed: u64) -> Propagation {
    propagate(energies, replicas, base_seed, |energy, ctx| {
        walk(*energy, ctx.rng(StreamRole::Dynamics)).0
    })
    .unwrap()
}

/// Exact `V_θ` for `k = exp(−E)`, `E ~ Normal(0, s²)` (lognormal).
fn exact_variance(s: f64) -> f64 {
    let v = s * s;
    v.exp() * (v.exp() - 1.0)
}

/// Prints and returns `(label, z)`; assertions follow once every z of a test is printed.
fn z_score(label: &str, estimate: f64, se: f64, target: f64) -> (String, f64) {
    let z = (estimate - target) / se;
    println!("{label}: estimate {estimate}, se {se}, target {target}, z {z}");
    (label.to_string(), z)
}

fn assert_within(scores: &[(String, f64)]) {
    for (label, z) in scores {
        assert!(z.abs() <= Z_LIMIT, "{label}: |z| = {} > {Z_LIMIT}", z.abs());
    }
}

const U1_S: f64 = 0.1;

fn u1_propagation() -> Propagation {
    walker_propagation(&normal_draws(900, 2000, U1_S), N, 100_000)
}

#[test]
#[ignore = "full tier: statistical"]
fn u1_small_spread_matches_lognormal_variance() {
    let (v, se) = u1_propagation().parameter_variance();
    assert_within(&[z_score("U1 V_θ", v, se, exact_variance(U1_S))]);
}

#[test]
#[ignore = "full tier: statistical"]
fn u2_moderate_spread_matches_lognormal_and_exceeds_first_order() {
    let s = 0.5;
    let propagation = walker_propagation(&normal_draws(901, 4000, s), N, 200_000);
    let (v, se) = propagation.parameter_variance();
    let q = propagation.quantiles();
    println!("U2 quantiles 5/50/95 %: {q:?}");
    let scores = [
        z_score("U2 V_θ", v, se, exact_variance(s)),
        z_score("U2 V_θ / s²", v / (s * s), se / (s * s), 1.0),
    ];
    assert_within(&scores[..1]);
    assert!(
        scores[1].1 > Z_LIMIT,
        "U2 V_θ / s² is not more than {Z_LIMIT} SE above first order: z = {}",
        scores[1].1
    );
}

#[test]
#[ignore = "full tier: statistical"]
fn u3_first_order_from_e1_matches_small_spread_variance() {
    const N_J: u64 = 20_000;
    let (f, w): (Vec<f64>, Vec<f64>) = (0..N_J)
        .map(|i| walk(0.0, KmcRng::from_seed(300_000 + i)))
        .unzip();
    let (j, se_j) = covariance_jackknife(&f, &w);
    let sigma = U1_S * U1_S;
    let (quadratic, bias) = first_order(&[j], &[vec![sigma]], &[vec![se_j * se_j]]);
    println!("U3 J {j} ± {se_j}, Jᵀ Σ J {quadratic}, bias term tr(Σ Cov(Ĵ)) {bias}");
    let (v, se_v) = u1_propagation().parameter_variance();
    let combined = (se_v.powi(2) + (2.0 * sigma * j.abs() * se_j).powi(2)).sqrt();
    assert_within(&[z_score("U3 Jᵀ Σ J", quadratic, combined, v)]);
}

#[test]
fn u4_first_order_arithmetic() {
    // J = (1, 2), Σ = [[2, 1], [1, 3]], C = [[1, 2], [0, 4]].
    // Jᵀ Σ J = 1·2·1 + 1·1·2 + 2·1·1 + 2·3·2 = 18.
    // tr(Σ C) = (Σ C)₀₀ + (Σ C)₁₁ = (2·1 + 1·0) + (1·2 + 3·4) = 2 + 14 = 16.
    let sigma = [vec![2.0, 1.0], vec![1.0, 3.0]];
    let cov = [vec![1.0, 2.0], vec![0.0, 4.0]];
    assert_eq!(first_order(&[1.0, 2.0], &sigma, &cov), (18.0, 16.0));
}

#[test]
#[should_panic(expected = "Σ must be symmetric")]
fn u4_asymmetric_sigma_is_rejected() {
    let sigma = [vec![2.0, 1.0], vec![0.5, 3.0]];
    let cov = [vec![1.0, 0.0], vec![0.0, 1.0]];
    first_order(&[1.0, 2.0], &sigma, &cov);
}

#[test]
fn u4_last_bit_asymmetry_is_accepted() {
    let off = 0.1_f64;
    let next = f64::from_bits(off.to_bits() + 1);
    let sigma = [vec![2.0, off], vec![next, 3.0]];
    let cov = [vec![1.0, 0.0], vec![0.0, 1.0]];
    let (q, _) = first_order(&[1.0, 2.0], &sigma, &cov);
    assert!((q - (2.0 + 0.4 + 12.0)).abs() < 1e-12);
}

#[test]
fn u5_results_do_not_depend_on_thread_count() {
    let energies = normal_draws(902, 16, 0.5);
    let in_pool = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| walker_propagation(&energies, 4, 400_000))
    };
    let (one, eight) = (in_pool(1), in_pool(8));
    let bits = |x: &[f64]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(one.means()), bits(eight.means()));
    assert_eq!(bits(one.squared_errors()), bits(eight.squared_errors()));
}

#[test]
fn u5_replica_k_r_uses_stream_id_k_n_plus_r() {
    const K: u64 = 4;
    const R: u64 = 3;
    const SEED: u64 = 7;
    let samples: Vec<u64> = (0..K).collect();
    let ids = propagate(&samples, R, SEED, |_, ctx: ReplicaContext| {
        assert_eq!(ctx.base_seed, SEED);
        ctx.id as f64
    })
    .unwrap();
    // Ids k·3 + r for r = 0, 1, 2 have mean 3k + 1.
    assert_eq!(ids.means(), &[1.0, 4.0, 7.0, 10.0]);
    let draws = propagate(&samples, R, SEED, |_, ctx| {
        ctx.rng(StreamRole::Dynamics).open01()
    })
    .unwrap();
    for k in 0..K {
        let expected = (0..R)
            .map(|r| KmcRng::for_replica(SEED, k * R + r, StreamRole::Dynamics).open01())
            .sum::<f64>()
            / R as f64;
        assert_eq!(draws.means()[k as usize].to_bits(), expected.to_bits());
    }
}

#[test]
fn u5_id_overflow_is_an_error() {
    let samples = [(), (), ()];
    let replicas = u64::MAX / 2;
    assert_eq!(
        propagate(&samples, replicas, 0, |_, _| 0.0),
        Err(UncertaintyError::IdOverflow {
            samples: 3,
            replicas
        })
    );
}

#[test]
fn u4_first_order_accepts_rank_deficient_and_zero_psd_sigma() {
    let cov = [vec![1.0, 0.0], vec![0.0, 1.0]];
    assert_eq!(
        first_order(&[1.0, 2.0], &[vec![1.0, 1.0], vec![1.0, 1.0]], &cov),
        (9.0, 2.0)
    );
    assert_eq!(
        first_order(&[3.0, 2.0], &[vec![0.0, 0.0], vec![0.0, 1.0]], &cov),
        (4.0, 1.0)
    );
    assert_eq!(
        first_order(&[3.0, 2.0], &[vec![0.0, 0.0], vec![0.0, 0.0]], &cov),
        (0.0, 0.0)
    );
    let (q, _) = first_order(
        &[1.0, -1.0],
        &[vec![1.0, 1.0], vec![1.0, 1.0 - 1e-13]],
        &cov,
    );
    assert!(q.abs() <= 1e-12);
}

#[test]
#[should_panic(expected = "Σ entries must be finite")]
fn u4_first_order_rejects_inf_diagonal_asymmetric_sigma() {
    let sigma = [vec![f64::INFINITY, 1.0], vec![0.0, 1.0]];
    let cov = [vec![0.0, 0.0], vec![0.0, 0.0]];
    first_order(&[1.0, 1.0], &sigma, &cov);
}

#[test]
#[should_panic(expected = "Σ entries must be finite")]
fn u4_first_order_rejects_nan_diagonal_sigma() {
    let sigma = [vec![f64::NAN, 0.0], vec![0.0, 1.0]];
    let cov = [vec![1.0, 0.0], vec![0.0, 1.0]];
    first_order(&[1.0, 1.0], &sigma, &cov);
}

#[test]
#[should_panic(expected = "J entries must be finite")]
fn u4_first_order_rejects_non_finite_j() {
    let sigma = [vec![1.0, 0.0], vec![0.0, 1.0]];
    let cov = [vec![0.0, 0.0], vec![0.0, 0.0]];
    first_order(&[f64::NAN, 1.0], &sigma, &cov);
}

#[test]
#[should_panic(expected = "Cov(Ĵ) entries must be finite")]
fn u4_first_order_rejects_non_finite_j_cov() {
    let sigma = [vec![1.0, 0.0], vec![0.0, 1.0]];
    let cov = [vec![f64::INFINITY, 0.0], vec![0.0, 1.0]];
    first_order(&[1.0, 1.0], &sigma, &cov);
}

#[test]
#[should_panic(expected = "Σ must be positive semi-definite")]
fn u4_first_order_rejects_indefinite_sigma() {
    let sigma = [vec![1.0, 2.0], vec![2.0, 1.0]];
    let cov = [vec![0.0, 0.0], vec![0.0, 0.0]];
    first_order(&[1.0, -1.0], &sigma, &cov);
}

#[test]
#[should_panic(expected = "Σ must be positive semi-definite")]
fn u4_first_order_rejects_zero_diagonal_indefinite_sigma() {
    let sigma = [vec![0.0, 1.0], vec![1.0, 0.0]];
    let cov = [vec![0.0, 0.0], vec![0.0, 0.0]];
    first_order(&[1.0, -1.0], &sigma, &cov);
}

#[test]
#[should_panic(expected = "Σ must be positive semi-definite")]
fn u4_first_order_rejects_rank_deficient_block_indefinite_sigma() {
    let sigma = [
        vec![1.0, 1.0, 0.0],
        vec![1.0, 1.0, 1.0],
        vec![0.0, 1.0, 1.0],
    ];
    let cov = [
        vec![0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0],
    ];
    first_order(&[1.0, -1.0, 1.0], &sigma, &cov);
}

#[test]
fn u6_quantiles_propagate_nan_and_handle_extreme_endpoints() {
    let with_nan = propagate(&[1.0, 2.0, 3.0, f64::NAN], 2, 1, |&x, _| x).unwrap();
    assert!(with_nan.quantile(0.05).is_nan());
    assert!(with_nan.quantile(0.5).is_nan());
    assert!(with_nan.quantile(0.95).is_nan());
    assert!(with_nan.quantiles().iter().all(|q| q.is_nan()));

    let extreme = propagate(&[-1e308, 1e308, 1e308], 2, 1, |&x, _| x).unwrap();
    assert_eq!(extreme.quantile(0.0), -1e308);
    assert_eq!(extreme.quantile(0.25), 0.0);
    assert_eq!(extreme.quantile(1.0), 1e308);
    let q_all = extreme.quantiles();
    assert!(q_all.iter().all(|q| q.is_finite()));
    for (got, p) in q_all.into_iter().zip([0.05, 0.5, 0.95]) {
        assert_eq!(got.to_bits(), extreme.quantile(p).to_bits());
    }

    let with_inf = propagate(&[0.0, 1.0, f64::INFINITY], 2, 1, |&x, _| x).unwrap();
    assert_eq!(with_inf.quantile(0.0), 0.0);
    assert_eq!(with_inf.quantile(0.5), 1.0);
    assert_eq!(with_inf.quantile(0.75), f64::INFINITY);
    assert_eq!(with_inf.quantile(1.0), f64::INFINITY);
}

#[test]
fn u7_centered_mean_and_parameter_variance_avoid_cancellation() {
    const K: usize = 4_000;
    // Use exact dyadic offsets around 1e-10 so `1.0 + d` is exact in IEEE-754 f64.
    let step = 2.0_f64.powi(-36);
    let offsets: Vec<f64> = (0..K)
        .map(|i| {
            let u = KmcRng::for_replica(1234, i as u64, StreamRole::Custom(1)).open01();
            ((u - 0.5) * 16.0).round() * step
        })
        .collect();
    let prop = propagate(&offsets, 2, 1, |&d, _| 1.0 + d).unwrap();
    let (mean, se) = prop.mean();

    let mean_off = offsets.iter().sum::<f64>() / K as f64;
    let var_off = offsets.iter().map(|d| (d - mean_off).powi(2)).sum::<f64>() / (K - 1) as f64;
    let exact_se = (var_off / K as f64).sqrt();
    assert!((mean - (1.0 + mean_off)).abs() < 1e-15);
    let rel = (se - exact_se).abs() / exact_se;
    assert!(
        rel < 1e-12,
        "mean SE cancellation: got={se:e}, exact={exact_se:e}, rel={rel:e}"
    );

    // Constant per-sample mean with tiny variation in squared_errors around a 1.0 baseline:
    // V_theta = -mean(e_k), so its delete-one jackknife SE equals SEM(e_k).
    let step_e = 2.0_f64.powi(-38);
    let e_offsets: Vec<f64> = (0..K)
        .map(|i| {
            let u = KmcRng::for_replica(5678, i as u64, StreamRole::Custom(1)).open01();
            ((u - 0.5) * 16.0).round() * step_e
        })
        .collect();
    let prop_e = propagate(&e_offsets, 2, 1, |&d, ctx| {
        // Two replicas ±sqrt(1 + d) have exact sample mean 0.0 and e_k = s_k^2 / 2 ≈ 1 + d.
        let amp = (1.0 + d).sqrt();
        if ctx.id.is_multiple_of(2) { amp } else { -amp }
    })
    .unwrap();
    let (v_est, v_se) = prop_e.parameter_variance();
    let actual_e = prop_e.squared_errors();
    let mean_ae = actual_e.iter().sum::<f64>() / K as f64;
    let var_ae = actual_e.iter().map(|e| (e - mean_ae).powi(2)).sum::<f64>() / (K - 1) as f64;
    let exact_v_se = (var_ae / K as f64).sqrt();
    assert!((v_est + mean_ae).abs() < 1e-14);
    let rel_v = (v_se - exact_v_se).abs() / exact_v_se;
    assert!(
        rel_v < 1e-9,
        "parameter_variance SE cancellation: got={v_se:e}, exact={exact_v_se:e}, rel={rel_v:e}"
    );
}

#[test]
fn u8_mixed_scale_arrhenius_sigma_validation() {
    // Valid mixed-scale Arrhenius covariance: nu_0 [Hz] (var 1e24) coupled with barriers [eV] (var 0.01).
    let valid_sigma = [
        vec![1e24, 1e10, 0.0],
        vec![1e10, 0.01, 0.005],
        vec![0.0, 0.005, 0.01],
    ];
    let j = [1e-12, 10.0, -5.0];
    let j_cov = [
        vec![1e-26, 0.0, 0.0],
        vec![0.0, 1.0, 0.0],
        vec![0.0, 0.0, 2.0],
    ];
    // J^T Sigma J = (1e-12)^2*1e24 + 2*(1e-12)*10*1e10 + 100*0.01 + 2*10*(-5)*0.005 + 25*0.01
    //             = 1.0 + 0.2 + 1.0 - 0.5 + 0.25 = 1.95
    // tr(Sigma C) = 1e24*1e-26 + 0.01*1.0 + 0.01*2.0 = 0.01 + 0.01 + 0.02 = 0.04
    let (q, bias) = try_first_order(&j, &valid_sigma, &j_cov).unwrap();
    assert!((q - 1.95).abs() < 1e-12, "q={q}");
    assert!((bias - 0.04).abs() < 1e-15, "bias={bias}");
    assert_eq!(first_order(&j, &valid_sigma, &j_cov), (q, bias));

    // Extreme subnormal and f64::MAX rank-1 PSD matrices remain overflow/underflow-free.
    let sub = f64::from_bits(1);
    assert!(
        try_first_order(
            &[1.0, 1.0],
            &[vec![sub, sub], vec![sub, sub]],
            &[vec![0.0, 0.0], vec![0.0, 0.0]],
        )
        .is_ok()
    );
    assert!(
        try_first_order(
            &[0.0, 0.0],
            &[vec![f64::MAX, f64::MAX], vec![f64::MAX, f64::MAX]],
            &[vec![0.0, 0.0], vec![0.0, 0.0]],
        )
        .is_ok()
    );

    // Invalid 1: mixed-scale impossible correlation rho = 2.0 on barrier block.
    let bad_corr = [
        vec![1e24, 0.0, 0.0],
        vec![0.0, 0.01, 0.02],
        vec![0.0, 0.02, 0.01],
    ];
    let zero3 = [vec![0.0; 3], vec![0.0; 3], vec![0.0; 3]];
    assert_eq!(
        try_first_order(&[1e-12, 100.0, -100.0], &bad_corr, &zero3),
        Err("Σ must be positive semi-definite")
    );

    // Invalid 2: mixed-scale negative variance on barrier.
    let bad_neg = [vec![1e24, 0.0], vec![0.0, -0.01]];
    let zero2 = [vec![0.0; 2], vec![0.0; 2]];
    assert_eq!(
        try_first_order(&[1e-12, 100.0], &bad_neg, &zero2),
        Err("Σ must be positive semi-definite")
    );

    // Invalid 3: mixed-scale skew-asymmetric barrier block (2e10 << 1e-12 * 1e24).
    let bad_asym = [
        vec![1e24, 0.0, 0.0],
        vec![0.0, 0.01, 1e10],
        vec![0.0, -1e10, 0.01],
    ];
    let j_cov_skew = [
        vec![0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0],
    ];
    assert_eq!(
        try_first_order(&[1e-12, 1.0, 1.0], &bad_asym, &j_cov_skew),
        Err("Σ must be symmetric")
    );

    // Zero diagonal with tiny nonzero off-diagonal is indefinite.
    assert_eq!(
        try_first_order(&[1.0, 1.0], &[vec![0.0, 2e-6], vec![2e-6, 1.0]], &zero2),
        Err("Σ must be positive semi-definite")
    );

    // Zero diagonal with minimum subnormal off-diagonal (`0.5 * 5e-324` underflows to 0.0)
    // must still be rejected as indefinite.
    assert_eq!(
        try_first_order(&[-1e308, 1e10], &[vec![0.0, sub], vec![sub, sub]], &zero2),
        Err("Σ must be positive semi-definite")
    );
}

#[test]
#[should_panic(expected = "Σ must be positive semi-definite")]
fn u8_first_order_panics_on_subnormal_zero_diagonal_indefinite_sigma() {
    let sub = f64::from_bits(1);
    let sigma = [vec![0.0, sub], vec![sub, sub]];
    let cov = [vec![0.0; 2], vec![0.0; 2]];
    first_order(&[-1e308, 1e10], &sigma, &cov);
}

#[test]
#[should_panic(expected = "Σ must be positive semi-definite")]
fn u8_first_order_panics_on_mixed_scale_impossible_correlation() {
    let sigma = [
        vec![1e24, 0.0, 0.0],
        vec![0.0, 0.01, 0.02],
        vec![0.0, 0.02, 0.01],
    ];
    let cov = [vec![0.0; 3], vec![0.0; 3], vec![0.0; 3]];
    first_order(&[1e-12, 100.0, -100.0], &sigma, &cov);
}

#[test]
#[should_panic(expected = "Σ must be positive semi-definite")]
fn u8_first_order_panics_on_mixed_scale_negative_variance() {
    let sigma = [vec![1e24, 0.0], vec![0.0, -0.01]];
    let cov = [vec![0.0; 2], vec![0.0; 2]];
    first_order(&[1e-12, 100.0], &sigma, &cov);
}

#[test]
#[should_panic(expected = "Σ must be symmetric")]
fn u8_first_order_panics_on_mixed_scale_asymmetry() {
    let sigma = [
        vec![1e24, 0.0, 0.0],
        vec![0.0, 0.01, 1e10],
        vec![0.0, -1e10, 0.01],
    ];
    let cov = [
        vec![0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0],
    ];
    first_order(&[1e-12, 1.0, 1.0], &sigma, &cov);
}
