//! Steady-state sensitivities over a window (`docs/e2-spec.md` section 4, tests S1–S5).

use std::cmp::Ordering;
use std::convert::Infallible;

use okrates_core::sensitivity::{
    RateDerivatives, SensitivityRun, StationarySample, StationarySensitivity, covariance_jackknife,
};
use okrates_core::testing::solve_stationary_ctmc;
use okrates_core::{Clock, DirectCatalog, Engine, KmcRng, Model, Step};

const Z_LIMIT: f64 = 3.0;
const N: u64 = 20_000;

// E1 test graph (`tests/sensitivity.rs`): k = K0[x][s] exp(θ A[x][s]) for the edge in slot s
// of node x, which leads to DEST[x][s]; observable F_NODE; start at node 0.
const THETA: f64 = 0.3;
const F_NODE: [f64; 4] = [0.0, 1.0, 3.0, -2.0];
const K0: [[f64; 2]; 4] = [[1.0, 0.6], [0.8, 1.3], [0.5, 0.9], [1.1, 0.7]];
const A: [[f64; 2]; 4] = [[0.5, 1.2], [0.9, 0.3], [1.5, 0.7], [0.4, 1.1]];
const DEST: [[usize; 2]; 4] = [[1, 3], [2, 0], [3, 1], [0, 2]];

/// E1 graph with the rates of edges 0→1 and 1→0 multiplied by `fast`.
#[derive(Clone, Debug)]
struct Graph {
    theta: f64,
    fast: f64,
}

impl Graph {
    fn rate(&self, x: usize, s: usize) -> f64 {
        let k = K0[x][s] * (self.theta * A[x][s]).exp();
        if (x, s) == (0, 0) || (x, s) == (1, 1) {
            k * self.fast
        } else {
            k
        }
    }
}

impl Model for Graph {
    type State = usize;
    type Event = usize;
    type Error = Infallible;

    fn enumerate_events(&self, state: &usize, emit: &mut dyn FnMut(usize, f64)) {
        for s in 0..2 {
            emit(s, self.rate(*state, s));
        }
    }

    fn apply(&self, state: &mut usize, event: &usize) -> Result<(), Infallible> {
        *state = DEST[*state][*event];
        Ok(())
    }
}

impl RateDerivatives for Graph {
    fn parameter_count(&self) -> usize {
        1
    }

    fn ln_rate_derivatives(&self, state: &usize, event: &usize, out: &mut [f64]) {
        out[0] = A[*state][*event];
    }
}

fn observable(x: &usize) -> f64 {
    F_NODE[*x]
}

/// `∂E_π[f]/∂θ` by central differences of the stationary distribution, h = 1e-5.
fn stationary_derivative(fast: f64) -> f64 {
    let expectation = |theta: f64| {
        let model = Graph { theta, fast };
        let mut q = vec![vec![0.0; 4]; 4];
        for x in 0..4 {
            for s in 0..2 {
                let k = model.rate(x, s);
                q[x][DEST[x][s]] += k;
                q[x][x] -= k;
            }
        }
        let pi = solve_stationary_ctmc(&q);
        (0..4).map(|y| pi[y] * F_NODE[y]).sum::<f64>()
    };
    let h = 1e-5;
    (expectation(THETA + h) - expectation(THETA - h)) / (2.0 * h)
}

fn samples(fast: f64, window_start: f64, end: f64, seed_base: u64) -> Vec<StationarySample> {
    let model = Graph { theta: THETA, fast };
    let estimator = StationarySensitivity {
        observable,
        window_start,
        end,
    };
    (0..N)
        .map(|i| {
            estimator
                .run(model.clone(), 0, KmcRng::from_seed(seed_base + i))
                .unwrap()
        })
        .collect()
}

/// Windowed estimate and SE: `covariance_jackknife(f̄, ΔW)`.
fn windowed(samples: &[StationarySample]) -> (f64, f64) {
    let f: Vec<f64> = samples.iter().map(|s| s.mean).collect();
    let w: Vec<f64> = samples.iter().map(|s| s.windowed_score()[0]).collect();
    covariance_jackknife(&f, &w)
}

fn assert_within(label: &str, estimate: f64, se: f64, target: f64) {
    let z = (estimate - target) / se;
    println!("{label}: estimate {estimate}, se {se}, target {target}, z {z}");
    assert!(z.abs() <= Z_LIMIT, "{label}: |z| = {} > {Z_LIMIT}", z.abs());
}

#[test]
#[ignore = "full tier: statistical"]
fn s1_windowed_estimator_matches_stationary_value() {
    let (g, se) = windowed(&samples(1.0, 50.0, 100.0, 50_000));
    assert_within("S1 windowed S = 1", g, se, stationary_derivative(1.0));
}

/// E1 terminal SE: `covariance_jackknife(f(X_T), W_T)` from runs with the same seeds.
fn terminal_se(end: f64, seed_base: u64) -> f64 {
    let model = Graph {
        theta: THETA,
        fast: 1.0,
    };
    let (mut f, mut w) = (Vec::new(), Vec::new());
    for i in 0..N {
        let mut run =
            SensitivityRun::new(model.clone(), 0, KmcRng::from_seed(seed_base + i)).unwrap();
        w.push(run.advance_to(end, |_, _| {}).unwrap()[0]);
        f.push(F_NODE[*run.state()]);
    }
    covariance_jackknife(&f, &w).1
}

#[test]
#[ignore = "full tier: statistical"]
fn s2_windowed_se_stays_bounded_with_run_length() {
    let (_, se_short) = windowed(&samples(1.0, 5.0, 10.0, 60_000));
    let (_, se_long) = windowed(&samples(1.0, 50.0, 100.0, 70_000));
    let terminal_short = terminal_se(10.0, 60_000);
    let terminal_long = terminal_se(100.0, 70_000);
    println!(
        "S2 windowed se T=10 {se_short}, T=100 {se_long}, ratio {}",
        se_long / se_short
    );
    println!(
        "S2 E1 terminal se T=10 {terminal_short}, T=100 {terminal_long}, ratio {} (not asserted)",
        terminal_long / terminal_short
    );
    assert!(
        se_long <= 1.5 * se_short,
        "S2: se {se_long} at T = 100 exceeds 1.5 × {se_short} at T = 10"
    );
}

#[test]
#[ignore = "full tier: statistical"]
fn s3_fast_pair_windowed_estimator_matches_stationary_value() {
    let (g, se) = windowed(&samples(100.0, 50.0, 100.0, 80_000));
    assert_within("S3 windowed S = 100", g, se, stationary_derivative(100.0));
}

const SEED: u64 = 29;
const T0: f64 = 2.0;
const T_END: f64 = 6.0;

#[test]
fn s4_time_average_replays_plain_stepping() {
    let model = Graph {
        theta: THETA,
        fast: 1.0,
    };
    // Plain stepping: state and clock before each event, its dt, and the clock after it.
    let mut plain: Engine<Graph, DirectCatalog<usize>> =
        Engine::new(model.clone(), 0, SEED).unwrap();
    let mut history: Vec<(usize, Clock, f64)> = Vec::new();
    while plain.clock().cmp_f64(T_END) != Ordering::Greater {
        let (x, before) = (*plain.state(), plain.clock());
        let Step::Fired { dt, .. } = plain.step().unwrap() else {
            panic!("graph has no absorbing node")
        };
        history.push((x, before, dt));
    }
    // The last entry fires beyond T_END and is not applied by the runner; its state is held to T_END.
    let (final_state, _, _) = history.pop().unwrap();
    let after = |h: &(usize, Clock, f64)| {
        let mut c = h.1;
        c.advance(h.2).unwrap();
        c
    };
    let in_window: Vec<_> = history
        .iter()
        .filter(|h| after(h).cmp_f64(T0) == Ordering::Greater)
        .collect();
    assert!(in_window.len() >= 3, "too few events in the window");
    assert_eq!(in_window[0].1.cmp_f64(T0), Ordering::Less);

    let mut integral = 0.0;
    for (n, h) in in_window.iter().enumerate() {
        let held = if n == 0 {
            let c = after(h);
            (c.time() - T0) + c.compensation()
        } else {
            h.2
        };
        integral += F_NODE[h.0] * held;
    }
    let last = after(in_window[in_window.len() - 1]);
    integral += F_NODE[final_state] * ((T_END - last.time()) - last.compensation());
    let expected = integral / (T_END - T0);

    let sample = StationarySensitivity {
        observable,
        window_start: T0,
        end: T_END,
    }
    .run(model, 0, KmcRng::from_seed(SEED))
    .unwrap();
    assert_eq!(sample.mean.to_bits(), expected.to_bits());
}

#[test]
fn s5_window_scores_match_single_horizon_scores() {
    let model = Graph {
        theta: THETA,
        fast: 1.0,
    };
    let sample = StationarySensitivity {
        observable,
        window_start: T0,
        end: T_END,
    }
    .run(model.clone(), 0, KmcRng::from_seed(SEED))
    .unwrap();
    for (horizon, score) in [(T0, &sample.score_start), (T_END, &sample.score_end)] {
        let mut single = SensitivityRun::new(model.clone(), 0, KmcRng::from_seed(SEED)).unwrap();
        let alone = single.advance_to(horizon, |_, _| {}).unwrap();
        assert_eq!(alone[0].to_bits(), score[0].to_bits(), "horizon {horizon}");
    }
}

/// Two-state chain at θ = 0: forward rate `exp(θ)` from state 0, reverse rate 1; relaxation time 1/2.
struct TwoState;

impl Model for TwoState {
    type State = u8;
    type Event = u8;
    type Error = Infallible;

    fn enumerate_events(&self, _state: &u8, emit: &mut dyn FnMut(u8, f64)) {
        emit(0, 1.0);
    }

    fn apply(&self, state: &mut u8, _event: &u8) -> Result<(), Infallible> {
        *state = 1 - *state;
        Ok(())
    }
}

impl RateDerivatives for TwoState {
    fn parameter_count(&self) -> usize {
        1
    }

    fn ln_rate_derivatives(&self, state: &u8, _event: &u8, out: &mut [f64]) {
        out[0] = if *state == 0 { 1.0 } else { 0.0 };
    }
}

/// Windowed estimate of `d<f>/dθ` (f = occupancy of state 1) after a burn-in of 5.
fn two_state_windowed(window: f64, seed_base: u64) -> (f64, f64) {
    let estimator = StationarySensitivity {
        observable: |s: &u8| f64::from(*s),
        window_start: 5.0,
        end: 5.0 + window,
    };
    let samples: Vec<StationarySample> = (0..N)
        .map(|i| {
            estimator
                .run(TwoState, 0, KmcRng::from_seed(seed_base + i))
                .unwrap()
        })
        .collect();
    windowed(&samples)
}

/// The windowed estimator's bias decays with window length relative to the relaxation time,
/// not with burn-in (audit 2026-12-12, issue 1). Exact `d<f>/dθ = 1/4` at θ = 0.
#[test]
#[ignore = "full tier: statistical"]
fn s6_window_length_controls_bias_on_two_state_chain() {
    let exact = 0.25;
    let (long, long_se) = two_state_windowed(200.0, 70_000);
    assert_within("S6 window 200", long, long_se, exact);
    let (short, short_se) = two_state_windowed(0.1, 70_000);
    let z = (exact - short) / short_se;
    println!("S6 window 0.1: estimate {short}, se {short_se}, deficit z {z}");
    assert!(z > 5.0, "window 0.1 is not biased low: z = {z}");
}
