//! Likelihood-ratio sensitivities (`docs/e1-spec.md` section 4, tests T1–T7 and the
//! random-walk half of T3).

use std::cell::Cell;
use std::cmp::Ordering;
use std::convert::Infallible;
use std::error::Error;
use std::fmt;

use okrates_core::sensitivity::{
    RateDerivatives, SensitivityError, SensitivityRun, covariance_jackknife,
};
use okrates_core::testing::mat_exp;
use okrates_core::{Clock, DirectCatalog, Engine, KmcRng, Model, SimError, Step};

const Z_LIMIT: f64 = 3.0;

const THETA: f64 = 0.3;
const HORIZON: f64 = 1.5;
const N_GRAPH: u64 = 200_000;
// Observable f(X_T) for T1, T2 and T6.
const F_NODE: [f64; 4] = [0.0, 1.0, 3.0, -2.0];
// k = K0[x][s] exp(θ A[x][s]) for the edge in slot s of node x, which leads to DEST[x][s].
const K0: [[f64; 2]; 4] = [[1.0, 0.6], [0.8, 1.3], [0.5, 0.9], [1.1, 0.7]];
const A: [[f64; 2]; 4] = [[0.5, 1.2], [0.9, 0.3], [1.5, 0.7], [0.4, 1.1]];
const DEST: [[usize; 2]; 4] = [[1, 3], [2, 0], [3, 1], [0, 2]];

/// Graph walk; `absorbing` nodes have no edges; `nan_at` gives a NaN `∂ln k` for one edge.
#[derive(Clone, Debug)]
struct Graph {
    theta: f64,
    absorbing: Option<usize>,
    nan_at: Option<(usize, usize)>,
}

impl Graph {
    fn new(theta: f64) -> Self {
        Self {
            theta,
            absorbing: None,
            nan_at: None,
        }
    }

    fn rate(&self, x: usize, s: usize) -> f64 {
        K0[x][s] * (self.theta * A[x][s]).exp()
    }

    fn slots(&self, x: usize) -> usize {
        if self.absorbing == Some(x) { 0 } else { 2 }
    }
}

impl Model for Graph {
    type State = usize;
    type Event = usize;
    type Error = Infallible;

    fn enumerate_events(&self, state: &usize, emit: &mut dyn FnMut(usize, f64)) {
        for s in 0..self.slots(*state) {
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
        out[0] = if self.nan_at == Some((*state, *event)) {
            f64::NAN
        } else {
            A[*state][*event]
        };
    }
}

/// `∂E[f(X_T)]/∂θ` from `X_0 = 0` by central differences of `mat_exp`, h = 1e-5.
fn reference_derivative(absorbing: Option<usize>) -> f64 {
    let expectation = |theta: f64| {
        let model = Graph {
            theta,
            absorbing,
            nan_at: None,
        };
        let mut q = vec![vec![0.0; 4]; 4];
        for x in 0..4 {
            for s in 0..model.slots(x) {
                let k = model.rate(x, s);
                q[x][DEST[x][s]] += k * HORIZON;
                q[x][x] -= k * HORIZON;
            }
        }
        let p = mat_exp(&q);
        (0..4).map(|y| p[0][y] * F_NODE[y]).sum::<f64>()
    };
    let h = 1e-5;
    (expectation(THETA + h) - expectation(THETA - h)) / (2.0 * h)
}

fn graph_samples(model: &Graph, seed_base: u64) -> (Vec<f64>, Vec<f64>) {
    let mut f = Vec::with_capacity(N_GRAPH as usize);
    let mut w = Vec::with_capacity(N_GRAPH as usize);
    for i in 0..N_GRAPH {
        let mut run =
            SensitivityRun::new(model.clone(), 0, KmcRng::from_seed(seed_base + i)).unwrap();
        let score = run.advance_to(HORIZON, |_, _| {}).unwrap();
        f.push(F_NODE[*run.state()]);
        w.push(score[0]);
    }
    (f, w)
}

fn mean_and_se(x: &[f64]) -> (f64, f64) {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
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

#[test]
#[ignore = "full tier: statistical"]
fn t1_t2_graph_matches_matrix_exponential_and_score_has_mean_zero() {
    let (f, w) = graph_samples(&Graph::new(THETA), 10_000);
    let (g, se) = covariance_jackknife(&f, &w);
    let (mean_w, se_w) = mean_and_se(&w);
    assert_within(&[
        z_score("T1 dE[f]/dθ", g, se, reference_derivative(None)),
        z_score("T2 mean W_T", mean_w, se_w, 0.0),
    ]);
}

#[test]
#[ignore = "full tier: statistical"]
fn t6_absorbing_node_matches_reference_and_score_has_mean_zero() {
    let model = Graph {
        absorbing: Some(3),
        ..Graph::new(THETA)
    };
    let (f, w) = graph_samples(&model, 40_000);
    let (g, se) = covariance_jackknife(&f, &w);
    let (mean_w, se_w) = mean_and_se(&w);
    assert_within(&[
        z_score("T6 dE[f]/dθ", g, se, reference_derivative(Some(3))),
        z_score("T6 mean W_T", mean_w, se_w, 0.0),
    ]);
}

/// Simple cubic walker, unit spacing, six jumps of rate k = ν exp(−E_m/k_B T), θ = E_m.
#[derive(Clone, Debug)]
struct CubicWalker {
    attempt_frequency: f64,
    migration_energy: f64,
    thermal_energy: f64,
}

impl CubicWalker {
    fn rate(&self) -> f64 {
        self.attempt_frequency * (-self.migration_energy / self.thermal_energy).exp()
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
        out[0] = -1.0 / self.thermal_energy;
    }
}

#[test]
#[ignore = "full tier: statistical"]
fn t3_random_walk_diffusivity_derivative() {
    const N: u64 = 20_000;
    const T: f64 = 10.0;
    let model = CubicWalker {
        attempt_frequency: 1.0,
        migration_energy: 0.0,
        thermal_energy: 1.0,
    };
    let mut f = Vec::with_capacity(N as usize);
    let mut w = Vec::with_capacity(N as usize);
    for i in 0..N {
        let mut run =
            SensitivityRun::new(model.clone(), [0; 3], KmcRng::from_seed(20_000 + i)).unwrap();
        let score = run.advance_to(T, |_, _| {}).unwrap();
        let r2: i64 = run.state().iter().map(|c| c * c).sum();
        f.push(r2 as f64 / (6.0 * T));
        w.push(score[0]);
    }
    let (g, se) = covariance_jackknife(&f, &w);
    // D = k a² with a = 1, so ∂D/∂E_m = −D/(k_B T).
    let d = model.rate();
    assert_within(&[z_score(
        "T3 walker dD/dE_m",
        g,
        se,
        -d / model.thermal_energy,
    )]);
}

type Plain<M> = Engine<M, DirectCatalog<<M as Model>::Event>>;

/// Recomputes the score terms of an applied path with the runner's operations in its order.
fn replay_accumulated(model: &Graph, path: &[(usize, usize, f64)]) -> f64 {
    let mut acc = 0.0;
    for &(x, s, dt) in path {
        let mut total = 0.0;
        for (slot, a) in A[x].iter().enumerate().take(model.slots(x)) {
            total += model.rate(x, slot) * a;
        }
        acc += A[x][s] - total * dt;
    }
    acc
}

#[test]
fn t4_dynamics_match_plain_stepping_across_horizons() {
    const SEED: u64 = 7;
    const T1: f64 = 1.5;
    const T2: f64 = 4.0;
    let model = Graph::new(THETA);

    // Plain stepping: every fired event, with the engine before it.
    let mut plain: Plain<Graph> = Engine::new(model.clone(), 0, SEED).unwrap();
    let mut history: Vec<(usize, Clock, u64, usize, f64)> = Vec::new();
    loop {
        let (state, clock, steps) = (*plain.state(), plain.clock(), plain.steps());
        let Step::Fired { event, dt } = plain.step().unwrap() else {
            panic!("graph has no absorbing node")
        };
        history.push((state, clock, steps, event, dt));
        if plain.clock().cmp_f64(T2) == Ordering::Greater {
            break;
        }
    }
    let beyond = |t: f64| {
        history
            .iter()
            .position(|h| {
                let mut c = h.1;
                c.advance(h.4).unwrap();
                c.cmp_f64(t) == Ordering::Greater
            })
            .unwrap()
    };

    let mut run = SensitivityRun::new(model.clone(), 0, KmcRng::from_seed(SEED)).unwrap();
    let mut events = Vec::new();
    let w1 = run.advance_to(T1, |e, dt| events.push((*e, dt))).unwrap();
    let first = beyond(T1);
    assert!(first > 0);
    let (state, clock, steps, _, _) = history[first];
    assert_eq!(*run.state(), state);
    assert_eq!(run.steps(), steps);
    assert_eq!(run.clock().time().to_bits(), clock.time().to_bits());
    assert_eq!(
        run.clock().compensation().to_bits(),
        clock.compensation().to_bits()
    );

    let w2 = run.advance_to(T2, |e, dt| events.push((*e, dt))).unwrap();
    let second = beyond(T2);
    assert!(second > first);
    let expected: Vec<(usize, f64)> = history[..second].iter().map(|h| (h.3, h.4)).collect();
    assert_eq!(events.len(), expected.len());
    for (got, want) in events.iter().zip(&expected) {
        assert_eq!(got.0, want.0);
        assert_eq!(got.1.to_bits(), want.1.to_bits());
    }
    let (state, clock, steps, _, _) = history[second];
    assert_eq!(*run.state(), state);
    assert_eq!(run.steps(), steps);
    assert_eq!(run.clock(), clock);

    for (horizon, score) in [(T1, &w1), (T2, &w2)] {
        let mut single = SensitivityRun::new(model.clone(), 0, KmcRng::from_seed(SEED)).unwrap();
        let alone = single.advance_to(horizon, |_, _| {}).unwrap();
        assert_eq!(alone[0].to_bits(), score[0].to_bits(), "horizon {horizon}");
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Boom;

impl fmt::Display for Boom {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "apply failed")
    }
}

impl Error for Boom {}

/// Graph walk whose `apply` fails on call number `fail_on` (counted from 1).
#[derive(Clone, Debug)]
struct Failing {
    graph: Graph,
    calls: Cell<u32>,
    fail_on: u32,
}

impl Model for Failing {
    type State = usize;
    type Event = usize;
    type Error = Boom;

    fn enumerate_events(&self, state: &usize, emit: &mut dyn FnMut(usize, f64)) {
        self.graph.enumerate_events(state, emit);
    }

    fn apply(&self, state: &mut usize, event: &usize) -> Result<(), Boom> {
        self.calls.set(self.calls.get() + 1);
        if self.calls.get() == self.fail_on {
            return Err(Boom);
        }
        let _ = self.graph.apply(state, event);
        Ok(())
    }
}

impl RateDerivatives for Failing {
    fn parameter_count(&self) -> usize {
        1
    }

    fn ln_rate_derivatives(&self, state: &usize, event: &usize, out: &mut [f64]) {
        self.graph.ln_rate_derivatives(state, event, out);
    }
}

#[test]
fn t5_failed_apply_leaves_score_and_engine_unchanged() {
    const SEED: u64 = 11;
    const T: f64 = 5.0;
    let model = Failing {
        graph: Graph::new(THETA),
        calls: Cell::new(0),
        fail_on: 3,
    };

    let mut plain: Plain<Failing> = Engine::new(model.clone(), 0, SEED).unwrap();
    let mut applied = Vec::new();
    let failed_clock = loop {
        let x = *plain.state();
        match plain.step() {
            Ok(Step::Fired { event, dt }) => applied.push((x, event, dt)),
            Ok(Step::Absorbed) => panic!("graph has no absorbing node"),
            Err(SimError::Model(Boom)) => break plain.clock(),
            Err(other) => panic!("unexpected error {other}"),
        }
    };
    assert_eq!(applied.len(), 2);

    let mut run = SensitivityRun::new(model, 0, KmcRng::from_seed(SEED)).unwrap();
    let mut events = Vec::new();
    let err = run
        .advance_to(T, |e, dt| events.push((*e, dt)))
        .unwrap_err();
    assert!(matches!(err, SensitivityError::Sim(SimError::Model(Boom))));
    assert_eq!(run.steps(), 2);
    assert_eq!(run.clock(), failed_clock);
    assert_eq!(*run.state(), *plain.state());
    assert_eq!(
        run.accumulated()[0].to_bits(),
        replay_accumulated(&Graph::new(THETA), &applied).to_bits()
    );

    // Both continue from the failed step.
    run.advance_to(T, |e, dt| events.push((*e, dt))).unwrap();
    let mut expected: Vec<(usize, f64)> = applied.iter().map(|p| (p.1, p.2)).collect();
    loop {
        let before = plain.clock();
        let Step::Fired { event, dt } = plain.step().unwrap() else {
            panic!("graph has no absorbing node")
        };
        if plain.clock().cmp_f64(T) == Ordering::Greater {
            assert_eq!(run.clock(), before);
            break;
        }
        expected.push((event, dt));
    }
    assert!(expected.len() > 2);
    assert_eq!(events.len(), expected.len());
    for (got, want) in events.iter().zip(&expected) {
        assert_eq!(got.0, want.0);
        assert_eq!(got.1.to_bits(), want.1.to_bits());
    }
}

#[test]
fn t7_non_finite_derivative_is_an_error_before_the_step() {
    const SEED: u64 = 13;
    let model = Graph {
        nan_at: Some((2, 0)),
        ..Graph::new(THETA)
    };

    let mut plain: Plain<Graph> = Engine::new(model.clone(), 0, SEED).unwrap();
    let mut applied = Vec::new();
    while *plain.state() != 2 {
        let x = *plain.state();
        let Step::Fired { event, dt } = plain.step().unwrap() else {
            panic!("graph has no absorbing node")
        };
        applied.push((x, event, dt));
    }

    let mut run = SensitivityRun::new(model, 0, KmcRng::from_seed(SEED)).unwrap();
    let err = run.advance_to(1.0e6, |_, _| {}).unwrap_err();
    assert!(matches!(err, SensitivityError::NonFiniteDerivative));
    assert_eq!(*run.state(), 2);
    assert_eq!(run.steps(), plain.steps());
    assert_eq!(run.clock(), plain.clock());
    assert_eq!(
        run.accumulated()[0].to_bits(),
        replay_accumulated(&Graph::new(THETA), &applied).to_bits()
    );
}

#[test]
fn t8_non_finite_horizon_is_an_error_without_stepping() {
    let mut run = SensitivityRun::new(Graph::new(THETA), 0, KmcRng::from_seed(17)).unwrap();
    run.advance_to(1.0, |_, _| {}).unwrap();
    let (state, steps, clock) = (*run.state(), run.steps(), run.clock());
    let acc = run.accumulated()[0].to_bits();
    for horizon in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        let err = run.advance_to(horizon, |_, _| {}).unwrap_err();
        assert!(
            matches!(err, SensitivityError::NonFiniteHorizon(_)),
            "{horizon}"
        );
        assert_eq!(*run.state(), state);
        assert_eq!(run.steps(), steps);
        assert_eq!(run.clock(), clock);
        assert_eq!(run.accumulated()[0].to_bits(), acc);
    }
}

#[test]
fn t9_advance_to_exact_clock_does_zero_enumerations_and_handles_tiny_rates() {
    struct CountingTwoStage {
        rates: [f64; 2],
        enum_calls: Cell<usize>,
    }

    impl Model for CountingTwoStage {
        type State = usize;
        type Event = usize;
        type Error = Infallible;

        fn enumerate_events(&self, state: &usize, emit: &mut dyn FnMut(usize, f64)) {
            self.enum_calls.set(self.enum_calls.get() + 1);
            emit(0, self.rates[*state]);
        }

        fn apply(&self, state: &mut usize, _: &usize) -> Result<(), Infallible> {
            *state = 1 - *state;
            Ok(())
        }
    }

    impl RateDerivatives for CountingTwoStage {
        fn parameter_count(&self) -> usize {
            1
        }

        fn ln_rate_derivatives(&self, _: &usize, _: &usize, out: &mut [f64]) {
            out[0] = 1.0;
        }
    }

    // At t = 0 with tiny rate = 1e-308, advance_to(0.0) must return immediately without stepping.
    let tiny = CountingTwoStage {
        rates: [1e-308, 1e-308],
        enum_calls: Cell::new(0),
    };
    let mut run_tiny = SensitivityRun::new(tiny, 0, KmcRng::from_seed(19)).unwrap();
    let score0 = run_tiny.advance_to(0.0, |_, _| {}).unwrap();
    assert_eq!(score0, vec![0.0]);
    assert_eq!(run_tiny.model().enum_calls.get(), 0);
    assert_eq!(run_tiny.steps(), 0);

    // Exact event tie: first jump lands at dt1 into state 1 (rate = 1e-308).
    // Advancing to dt1 must fire event 1 and stop without enumerating state 1,
    // and re-querying advance_to(dt1) must also do zero enumerations.
    let stage = CountingTwoStage {
        rates: [1.0, 1e-308],
        enum_calls: Cell::new(0),
    };
    let mut plain: Plain<CountingTwoStage> = Engine::new(
        CountingTwoStage {
            rates: [1.0, 1e-308],
            enum_calls: Cell::new(0),
        },
        0,
        23,
    )
    .unwrap();
    let Step::Fired { dt: dt1, .. } = plain.step().unwrap() else {
        panic!("expected event");
    };

    let mut run_tie = SensitivityRun::new(stage, 0, KmcRng::from_seed(23)).unwrap();
    let score1 = run_tie.advance_to(dt1, |_, _| {}).unwrap();
    assert_eq!(run_tie.steps(), 1);
    assert_eq!(*run_tie.state(), 1);
    assert_eq!(run_tie.model().enum_calls.get(), 1);
    assert_eq!(score1, vec![1.0 - dt1]);

    let score1_repeat = run_tie.advance_to(dt1, |_, _| {}).unwrap();
    assert_eq!(score1_repeat, score1);
    assert_eq!(run_tie.model().enum_calls.get(), 1);
}

#[test]
fn t10_covariance_jackknife_avoids_large_n_cancellation() {
    // f_i in {-1, +1} with zero mean, w_i = f_i * (1 + eps_i) with mean(eps) = 0 and mean(f * eps) = 0.
    // Then f_i * w_i = 1 + eps_i, sum_f = 0, sum_w = 0, so the exact delete-one values are
    // g_i = (N - 1 - eps_i) / (N - 2) and the exact jackknife SE is sqrt((N-1)/N * sum(eps_i^2)) / (N-2).
    const N: usize = 4_000;
    let eps = 1e-11;
    let mut f = Vec::with_capacity(N);
    let mut eps_vals = Vec::with_capacity(N);
    for i in 0..N {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        f.push(sign);
        let q = (i / 2) % 2;
        eps_vals.push(if q == 0 { eps } else { -eps });
    }
    let w: Vec<f64> = f
        .iter()
        .zip(&eps_vals)
        .map(|(&fi, &e)| fi * (1.0 + e))
        .collect();
    let (cov, se) = covariance_jackknife(&f, &w);
    let expected_cov = N as f64 / (N - 1) as f64;
    let m = (N - 1) as f64;
    let spread_exact: f64 = eps_vals.iter().map(|&e| (e / (m - 1.0)).powi(2)).sum();
    let expected_se = (m / N as f64 * spread_exact).sqrt();
    assert!((cov - expected_cov).abs() < 1e-14);
    let rel = (se - expected_se).abs() / expected_se;
    assert!(
        rel < 1e-3,
        "covariance_jackknife SE cancellation: got={se:e}, exact={expected_se:e}, rel={rel:e}"
    );
}
