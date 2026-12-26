//! Fixed-time and stationary occupation sensitivities to the two log rates.

use std::convert::Infallible;

use okrates_core::sensitivity::{
    RateDerivatives, SensitivityRun, StationarySensitivity, covariance_jackknife,
};
use okrates_core::{Model, StreamRole, run_ensemble};

const A: f64 = 2.0;
const B: f64 = 1.0;
const T: f64 = 0.5;

struct TwoState;

impl Model for TwoState {
    type State = usize;
    type Event = usize;
    type Error = Infallible;

    fn enumerate_events(&self, state: &usize, emit: &mut dyn FnMut(usize, f64)) {
        emit(1 - *state, [A, B][*state]);
    }

    fn apply(&self, state: &mut usize, event: &usize) -> Result<(), Infallible> {
        *state = *event;
        Ok(())
    }
}

impl RateDerivatives for TwoState {
    fn parameter_count(&self) -> usize {
        2
    }

    fn ln_rate_derivatives(&self, state: &usize, _: &usize, out: &mut [f64]) {
        out.fill(0.0);
        out[*state] = 1.0;
    }
}

fn main() {
    if std::env::args_os().len() > 1 {
        eprintln!("usage: sensitivity_two_state");
        std::process::exit(2);
    }
    let samples = run_ensemble(2026, 20_000, |ctx| {
        let mut run = SensitivityRun::new(TwoState, 0, ctx.rng(StreamRole::Dynamics)).unwrap();
        let score = run.advance_to(T, |_, _| {}).unwrap();
        (*run.state() as f64, score)
    });
    let occupation: Vec<_> = samples.iter().map(|s| s.0).collect();

    // Differentiate p1 = (a/s)(1 - exp(-sT)) with a ∂/∂a and b ∂/∂b.
    let s = A + B;
    let decay = (-s * T).exp();
    let stationary = A * B / s.powi(2);
    let amplitude = stationary * (1.0 - decay);
    let transient = A / s * T * decay;
    let exact = [amplitude + A * transient, -amplitude + B * transient];
    let [z0, z1] = [0, 1].map(|j| {
        let scores: Vec<_> = samples.iter().map(|s| s.1[j]).collect();
        let (estimate, se) = covariance_jackknife(&occupation, &scores);
        let z = (estimate - exact[j]) / se;
        println!("fixed,{j},{estimate},{se},{},{z}", exact[j]);
        assert!(z.abs() < 5.0, "fixed j={j}, z={z}");
        z
    });

    let mut window10_z = 0.0;
    for length in [0.1, 0.5, 2.0, 10.0] {
        let estimator = StationarySensitivity {
            observable: |x: &usize| *x as f64,
            window_start: 5.0,
            end: 5.0 + length,
        };
        let (means, scores): (Vec<_>, Vec<_>) = run_ensemble(2026, 4000, |ctx| {
            let sample = estimator
                .run(TwoState, 0, ctx.rng(StreamRole::Dynamics))
                .unwrap();
            (sample.mean, sample.windowed_score()[0])
        })
        .into_iter()
        .unzip();
        let (estimate, se) = covariance_jackknife(&means, &scores);
        println!("window,{length},{estimate},{se},{stationary}");
        // Short windows bias the estimate even after burn-in.
        if length == 10.0 {
            window10_z = (estimate - stationary) / se;
            assert!(window10_z.abs() < 5.0, "window L=10, z={window10_z}");
        }
    }
    println!("summary,fixed_z0={z0},fixed_z1={z1},window10_z={window10_z}");
}
