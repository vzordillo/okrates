//! Uncertainty propagation (`docs/e3-spec.md` section 4, tests U1–U5).

use std::convert::Infallible;

use okrates_core::sensitivity::{RateDerivatives, SensitivityRun, covariance_jackknife};
use okrates_core::uncertainty::{Propagation, UncertaintyError, first_order, propagate};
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
