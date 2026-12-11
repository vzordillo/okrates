//! BCC-vacancy half of E1 test T3 (`docs/e1-spec.md` section 4).

use okrates_core::sensitivity::{RateDerivatives, SensitivityRun, covariance_jackknife};
use okrates_core::{KmcRng, Model};
use okrates_models::bcc::BccLattice;
use okrates_models::vacancy::{InvariantViolation, VacancyDiffusion, VacancyJump, VacancyState};

const Z_LIMIT: f64 = 3.0;
const N: u64 = 20_000;
const T: f64 = 10.0;
// Dimensionless test values; no physics claim.
const NU: f64 = 1.0;
const E_M: f64 = 0.5;
const KBT: f64 = 0.25;
const A: f64 = 1.0;

/// Test-only wrapper: θ = E_m, k = ν exp(−E_m/k_BT) for every jump.
struct EnergyScored {
    inner: VacancyDiffusion,
    kbt: f64,
}

impl Model for EnergyScored {
    type State = VacancyState;
    type Event = VacancyJump;
    type Error = InvariantViolation;

    fn enumerate_events(&self, state: &VacancyState, emit: &mut dyn FnMut(VacancyJump, f64)) {
        self.inner.enumerate_events(state, emit);
    }

    fn apply(&self, state: &mut VacancyState, event: &VacancyJump) -> Result<(), Self::Error> {
        self.inner.apply(state, event)
    }
}

impl RateDerivatives for EnergyScored {
    fn parameter_count(&self) -> usize {
        1
    }

    fn ln_rate_derivatives(&self, _: &VacancyState, _: &VacancyJump, out: &mut [f64]) {
        out[0] = -1.0 / self.kbt;
    }
}

#[test]
#[ignore = "full tier: statistical"]
fn t3_bcc_vacancy_diffusivity_derivative() {
    let rate = NU * (-E_M / KBT).exp();
    // F uses the unwrapped displacement, so the periodic box size does not enter F.
    let lattice = BccLattice::new([2, 2, 2]).unwrap();
    let mut f = Vec::with_capacity(N as usize);
    let mut w = Vec::with_capacity(N as usize);
    for i in 0..N {
        let model = EnergyScored {
            inner: VacancyDiffusion::new(lattice.clone(), rate),
            kbt: KBT,
        };
        let state = model.inner.initial_state(0).unwrap();
        let mut run = SensitivityRun::new(model, state, KmcRng::from_seed(30_000 + i)).unwrap();
        let score = run.advance_to(T, |_, _| {}).unwrap();
        f.push(run.state().squared_displacement(A) / (6.0 * T));
        w.push(score[0]);
    }
    let (g, se) = covariance_jackknife(&f, &w);
    // Each of the 8 jumps moves (±a/2, ±a/2, ±a/2), |Δr|² = 3a²/4, so
    // d⟨r²⟩/dt = 8 k (3a²/4) = 6 k a² and D = k a² (exact, not sampled).
    let d = rate * A * A;
    let target = -d / KBT;
    let z = (g - target) / se;
    println!("T3 BCC vacancy dD/dE_m: estimate {g}, se {se}, target {target}, z {z}");
    assert!(z.abs() <= Z_LIMIT, "|z| = {} > {Z_LIMIT}", z.abs());
}
