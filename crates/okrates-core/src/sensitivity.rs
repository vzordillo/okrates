//! Likelihood-ratio parameter sensitivities at a fixed final time on the direct engine.
//!
//! The score of a trajectory on `[0, T]` is
//! `W_T = Σ_{t_n ≤ T} ∂ln k_{e_n}(x_{n−1}) − ∫_0^T ∂R(x(s)) ds` with `∂R(x) = Σ_e k_e(x) ∂ln k_e(x)`
//! (Plyasunov & Arkin, *J. Comput. Phys.* **221**, 724 (2007), eq. 31b), and
//! `∂E[F]/∂θ = E[F W_T]` (eq. 31a). Over replicas, [`covariance_jackknife`] estimates it as
//! the sample covariance of `F` and `W_T`. Rates must be differentiable in `θ`, the set of
//! events with nonzero rate must not depend on `θ`, and the initial state and `F` must not
//! depend on `θ`. Scored runs cannot be checkpointed.

use std::cell::{Cell, RefCell};
use std::cmp::Ordering;
use std::error::Error;
use std::fmt;

use crate::catalog::{DirectCatalog, Engine};
use crate::clock::Clock;
use crate::model::Model;
use crate::rng::KmcRng;
use crate::simulation::{SimError, Step};

/// Model that supplies `∂ln k/∂θ_j` for each of its events.
pub trait RateDerivatives: Model {
    fn parameter_count(&self) -> usize;
    /// Writes ∂ln k/∂θ_j of `event` in `state` to `out[j]`; `out.len() == parameter_count()`.
    fn ln_rate_derivatives(&self, state: &Self::State, event: &Self::Event, out: &mut [f64]);
}

#[derive(Debug)]
enum ScoreError<ME> {
    Model(ME),
    Stop,
    NonFinite,
}

impl<ME: Error> fmt::Display for ScoreError<ME> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Model(source) => write!(f, "model error: {source}"),
            Self::Stop => write!(f, "next event lies beyond the horizon"),
            Self::NonFinite => write!(f, "rate derivative is not finite"),
        }
    }
}

impl<ME: Error> Error for ScoreError<ME> {}

/// Passes the model's events on unchanged and records `∂R` of the listed state and
/// `∂ln k` of the fired event.
struct Scored<M> {
    inner: M,
    rate_derivative: RefCell<Vec<f64>>,
    fired: RefCell<Vec<f64>>,
    scratch: RefCell<Vec<f64>>,
    stop: Cell<bool>,
}

impl<M: RateDerivatives> Model for Scored<M> {
    type State = M::State;
    type Event = M::Event;
    type Error = ScoreError<M::Error>;

    fn enumerate_events(&self, state: &Self::State, emit: &mut dyn FnMut(Self::Event, f64)) {
        let mut total = self.rate_derivative.borrow_mut();
        let mut scratch = self.scratch.borrow_mut();
        total.fill(0.0);
        self.inner.enumerate_events(state, &mut |event, rate| {
            if rate != 0.0 {
                self.inner.ln_rate_derivatives(state, &event, &mut scratch);
                for (sum, d) in total.iter_mut().zip(scratch.iter()) {
                    *sum += rate * d;
                }
            }
            emit(event, rate);
        });
    }

    fn apply(&self, state: &mut Self::State, event: &Self::Event) -> Result<(), Self::Error> {
        if self.stop.get() {
            return Err(ScoreError::Stop);
        }
        if !self.rate_derivative.borrow().iter().all(|d| d.is_finite()) {
            return Err(ScoreError::NonFinite);
        }
        let mut fired = self.fired.borrow_mut();
        self.inner.ln_rate_derivatives(state, event, &mut fired);
        if !fired.iter().all(|d| d.is_finite()) {
            return Err(ScoreError::NonFinite);
        }
        self.inner.apply(state, event).map_err(ScoreError::Model)
    }
}

/// Error of a [`SensitivityRun`]; the engine, its RNG and the score are left as before the failed step.
#[derive(Debug)]
pub enum SensitivityError<ME> {
    Sim(SimError<ME>),
    /// A model returned a non-finite `∂ln k`, or `rate · ∂ln k` summed to a non-finite `∂R`.
    NonFiniteDerivative,
    /// The horizon lies before the current clock.
    HorizonBeforeClock {
        horizon: f64,
        time: f64,
    },
    /// The horizon is infinite or NaN.
    NonFiniteHorizon(f64),
}

impl<ME: Error> fmt::Display for SensitivityError<ME> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sim(source) => write!(f, "{source}"),
            Self::NonFiniteDerivative => write!(f, "rate derivative is not finite"),
            Self::HorizonBeforeClock { horizon, time } => {
                write!(f, "horizon {horizon} lies before the clock at {time}")
            }
            Self::NonFiniteHorizon(horizon) => write!(f, "horizon {horizon} is not finite"),
        }
    }
}

impl<ME: Error + 'static> Error for SensitivityError<ME> {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Sim(source) => Some(source),
            _ => None,
        }
    }
}

fn unwrap_sim_error<ME>(err: SimError<ScoreError<ME>>) -> SensitivityError<ME> {
    let sim = match err {
        SimError::Model(ScoreError::Model(source)) => SimError::Model(source),
        SimError::Model(ScoreError::NonFinite) => return SensitivityError::NonFiniteDerivative,
        SimError::Model(ScoreError::Stop) => unreachable!("stop is handled by the caller"),
        SimError::InvalidRate { index, source } => SimError::InvalidRate { index, source },
        SimError::TotalRateNotFinite => SimError::TotalRateNotFinite,
        SimError::InvalidSlot { slot, slot_count } => SimError::InvalidSlot { slot, slot_count },
        SimError::CatalogTooLarge { slot_count } => SimError::CatalogTooLarge { slot_count },
        SimError::SlotCountChanged { expected, found } => {
            SimError::SlotCountChanged { expected, found }
        }
        SimError::StepCounterOverflow => SimError::StepCounterOverflow,
        SimError::Clock(source) => SimError::Clock(source),
    };
    SensitivityError::Sim(sim)
}

/// One replica on the direct engine that accumulates the likelihood-ratio score.
///
/// Its events, waiting times, clock and step count are those of plain
/// `Engine<M, DirectCatalog>` stepping from the same state and RNG.
pub struct SensitivityRun<M: RateDerivatives> {
    engine: Engine<Scored<M>, DirectCatalog<M::Event>>,
    accumulated: Vec<f64>,
}

impl<M: RateDerivatives> SensitivityRun<M> {
    pub fn new(model: M, state: M::State, rng: KmcRng) -> Result<Self, SimError<M::Error>> {
        let p = model.parameter_count();
        let scored = Scored {
            inner: model,
            rate_derivative: RefCell::new(vec![0.0; p]),
            fired: RefCell::new(vec![0.0; p]),
            scratch: RefCell::new(vec![0.0; p]),
            stop: Cell::new(false),
        };
        // `DirectCatalog::build` cannot fail.
        let engine =
            Engine::with_rng(scored, state, rng).map_err(|err| match unwrap_sim_error(err) {
                SensitivityError::Sim(sim) => sim,
                _ => unreachable!("building a direct catalog lists no events"),
            })?;
        Ok(Self {
            engine,
            accumulated: vec![0.0; p],
        })
    }

    pub fn model(&self) -> &M {
        &self.engine.model().inner
    }

    pub fn state(&self) -> &M::State {
        self.engine.state()
    }

    pub fn clock(&self) -> Clock {
        self.engine.clock()
    }

    pub fn steps(&self) -> u64 {
        self.engine.steps()
    }

    /// Sum of `∂ln k_{e_n} − ∂R(x_{n−1}) dt_n` over the applied events.
    pub fn accumulated(&self) -> &[f64] {
        &self.accumulated
    }

    /// Applies every event at or before `horizon`, passing each event and its `dt` to
    /// `on_event`, and returns the score `W_T` at `T = horizon`. A later call with a larger
    /// horizon continues the same trajectory.
    pub fn advance_to<F>(
        &mut self,
        horizon: f64,
        mut on_event: F,
    ) -> Result<Vec<f64>, SensitivityError<M::Error>>
    where
        F: FnMut(&M::Event, f64),
    {
        self.advance_to_with_state(horizon, |_, event, dt| on_event(event, dt))
    }

    /// As [`advance_to`](Self::advance_to), but `on_event` also receives the state after the event.
    pub fn advance_to_with_state<F>(
        &mut self,
        horizon: f64,
        mut on_event: F,
    ) -> Result<Vec<f64>, SensitivityError<M::Error>>
    where
        F: FnMut(&M::State, &M::Event, f64),
    {
        if !horizon.is_finite() {
            return Err(SensitivityError::NonFiniteHorizon(horizon));
        }
        if self.engine.clock().cmp_f64(horizon) == Ordering::Greater {
            return Err(SensitivityError::HorizonBeforeClock {
                horizon,
                time: self.engine.time(),
            });
        }
        loop {
            if self.engine.clock().cmp_f64(horizon) == Ordering::Equal {
                return Ok(self.accumulated.clone());
            }
            let step = self.engine.step_observing(|model, _, next_clock| {
                if next_clock.cmp_f64(horizon) == Ordering::Greater {
                    model.stop.set(true);
                }
            });
            match step {
                Ok(Step::Fired { event, dt }) => {
                    let scored = self.engine.model();
                    let fired = scored.fired.borrow();
                    let total = scored.rate_derivative.borrow();
                    for ((acc, f), d) in self.accumulated.iter_mut().zip(&*fired).zip(&*total) {
                        *acc += f - d * dt;
                    }
                    on_event(self.engine.state(), &event, dt);
                }
                // The listing that found no events left `∂R` at zero.
                Ok(Step::Absorbed) => break,
                Err(SimError::Model(ScoreError::Stop)) => {
                    self.engine.model().stop.set(false);
                    break;
                }
                Err(err) => return Err(unwrap_sim_error(err)),
            }
        }
        // `∂R` now belongs to the current state: the last listing was of that state.
        let total = self.engine.model().rate_derivative.borrow();
        if !total.iter().all(|d| d.is_finite()) {
            return Err(SensitivityError::NonFiniteDerivative);
        }
        let clock = self.engine.clock();
        let remaining = (horizon - clock.time()) - clock.compensation();
        Ok(self
            .accumulated
            .iter()
            .zip(&*total)
            .map(|(acc, d)| acc - d * remaining)
            .collect())
    }
}

/// Time average `f̄ = (1/(T − t0)) ∫_{t0}^{T} f(X(s)) ds` of one replica with its scores at `t0` and `T`.
#[derive(Clone, Debug, PartialEq)]
pub struct StationarySample {
    pub mean: f64,
    /// `W_{t0}`.
    pub score_start: Vec<f64>,
    /// `W_T`.
    pub score_end: Vec<f64>,
}

impl StationarySample {
    /// Windowed score `ΔW = W_T − W_{t0}`.
    pub fn windowed_score(&self) -> Vec<f64> {
        self.score_end
            .iter()
            .zip(&self.score_start)
            .map(|(end, start)| end - start)
            .collect()
    }
}

/// Steady-state sensitivity of a time-averaged observable over the window `[t0, T]`.
///
/// Over replicas, `covariance_jackknife(f̄, ΔW)` gives the windowed estimator of
/// `∂E_π[f]/∂θ` (Núñez & Vlachos, *J. Chem. Phys.* **142**, 044108 (2015), eq. 6);
/// `covariance_jackknife(f̄, W_T)` estimates `∂E[f̄]/∂θ` of the finite window itself without
/// bias, at a higher standard error. `t0` is set by the caller.
///
/// The windowed estimator has two separate biases. Starting from a state that is not
/// stationary biases it, and `t0` (burn-in) removes that. A window `T − t0` that is short
/// compared with the relaxation time of the chain biases it as well, and a longer burn-in
/// does not reduce this: on a two-state chain with relaxation time 1/2 a window of 0.1 gives
/// about a tenth of the exact value at burn-in 5 and at burn-in 20 (`tests/stationary_sensitivity.rs`,
/// S6). The window bias falls roughly as the relaxation time over the window length. Check
/// convergence in `T − t0` independently of `t0`, and use a window of many relaxation times.
pub struct StationarySensitivity<F> {
    pub observable: F,
    pub window_start: f64,
    pub end: f64,
}

impl<F> StationarySensitivity<F> {
    /// Runs one replica from `state` and returns `f̄`, `W_{t0}` and `W_T`.
    ///
    /// Returns [`SensitivityError::HorizonBeforeClock`] with `time = t0` unless `t0 < T`,
    /// and [`SensitivityError::NonFiniteHorizon`] if either is not finite.
    pub fn run<M>(
        &self,
        model: M,
        state: M::State,
        rng: KmcRng,
    ) -> Result<StationarySample, SensitivityError<M::Error>>
    where
        M: RateDerivatives,
        F: Fn(&M::State) -> f64,
    {
        let (t0, end) = (self.window_start, self.end);
        for horizon in [t0, end] {
            if !horizon.is_finite() {
                return Err(SensitivityError::NonFiniteHorizon(horizon));
            }
        }
        if end <= t0 {
            return Err(SensitivityError::HorizonBeforeClock {
                horizon: end,
                time: t0,
            });
        }
        let mut run = SensitivityRun::new(model, state, rng).map_err(SensitivityError::Sim)?;
        let score_start = run.advance_to(t0, |_, _| {})?;
        let mut clock = run.clock();
        let mut value = (self.observable)(run.state());
        let mut crossed = false;
        let mut integral = 0.0;
        let score_end = run.advance_to_with_state(end, |state, _, dt| {
            // `advance` succeeded for the same clock and `dt` inside the engine.
            let _ = clock.advance(dt);
            let held = if crossed {
                dt
            } else {
                crossed = true;
                (clock.time() - t0) + clock.compensation()
            };
            integral += value * held;
            value = (self.observable)(state);
        })?;
        let tail = if crossed {
            (end - clock.time()) - clock.compensation()
        } else {
            end - t0
        };
        integral += value * tail;
        Ok(StationarySample {
            mean: integral / (end - t0),
            score_start,
            score_end,
        })
    }
}

/// Sample covariance `Σ (F_i − F̄)(W_i − W̄)/(N − 1)` and its delete-one jackknife standard error.
///
/// Panics unless `f` and `w` have the same length of at least 3.
pub fn covariance_jackknife(f: &[f64], w: &[f64]) -> (f64, f64) {
    assert!(f.len() == w.len() && f.len() >= 3, "need equal lengths ≥ 3");
    let n = f.len() as f64;
    let mean_f = f.iter().sum::<f64>() / n;
    let mean_w = w.iter().sum::<f64>() / n;
    let cf: Vec<f64> = f.iter().map(|x| x - mean_f).collect();
    let cw: Vec<f64> = w.iter().map(|x| x - mean_w).collect();
    let sum_f: f64 = cf.iter().sum();
    let sum_w: f64 = cw.iter().sum();
    let sum_fw: f64 = cf.iter().zip(&cw).map(|(a, b)| a * b).sum();
    let estimate = (sum_fw - sum_f * sum_w / n) / (n - 1.0);
    if !sum_fw.is_finite() {
        return (estimate, f64::NAN);
    }
    // Drop the `i`-invariant leading constant `sum_fw / (m - 1)` before centering to avoid `O(N)` cancellation.
    let m = n - 1.0;
    let deltas: Vec<f64> = cf
        .iter()
        .zip(&cw)
        .map(|(a, b)| -(a * b + (sum_f - a) * (sum_w - b) / m) / (m - 1.0))
        .collect();
    let mean_delta = deltas.iter().sum::<f64>() / n;
    let spread: f64 = deltas.iter().map(|g| (g - mean_delta).powi(2)).sum();
    (estimate, ((n - 1.0) / n * spread).sqrt())
}
