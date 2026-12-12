//! First simulation: the diffusivity of a single vacancy on a BCC lattice, with a jackknife error.
//!
//! Illustrative Fe parameters (`nu = 1e13 s^-1`, `Em = 0.65 eV`, `T = 800 K`, `a = 2.8665e-10 m`;
//! not a validated parameterization). Run: `cargo run -p okrates-models --example first_simulation`.

use okrates_core::{Simulation, Step};
use okrates_models::bcc::BccLattice;
use okrates_models::vacancy::{VacancyDiffusion, jump_rate};

const REPLICAS: u64 = 200;
const JUMPS: u64 = 1000;
const LATTICE_PARAMETER_M: f64 = 2.8665e-10;

fn main() {
    // Arrhenius jump rate per direction, from the library.
    let rate = jump_rate(1e13, 0.65, 800.0).expect("the fixed Arrhenius parameters are valid");
    // Exact vacancy diffusivity D = rate * a^2.
    let d_exact = rate * LATTICE_PARAMETER_M * LATTICE_PARAMETER_M;

    // One run per seed 1..=REPLICAS: JUMPS jumps from site 0 of a 4x4x4-cell periodic lattice.
    let mut squared = Vec::new();
    let mut times = Vec::new();
    for seed in 1..=REPLICAS {
        let lattice = BccLattice::new([4, 4, 4]).expect("the fixed cell dimensions are valid");
        let model = VacancyDiffusion::new(lattice, rate);
        let state = model.initial_state(0).expect("site zero is in the lattice");
        let mut sim = Simulation::new(model, state, seed);
        for _ in 0..JUMPS {
            match sim.step().expect("vacancy events have valid rates") {
                Step::Fired { .. } => {}
                Step::Absorbed => unreachable!("a vacancy has no absorbing state"),
            }
        }
        squared.push(sim.state().squared_displacement(LATTICE_PARAMETER_M));
        times.push(sim.time());
    }

    // Totals over replicas, summed in replica order.
    let (mut s_sum, mut t_sum) = (0.0_f64, 0.0_f64);
    for (s, t) in squared.iter().zip(&times) {
        s_sum += s;
        t_sum += t;
    }
    // Estimate D = sum(s) / (6 sum(t)).
    let d_hat = s_sum / (6.0 * t_sum);

    // Delete-one jackknife: recompute D without each replica in turn.
    let leave_one_out: Vec<f64> = squared
        .iter()
        .zip(&times)
        .map(|(s, t)| (s_sum - s) / (6.0 * (t_sum - t)))
        .collect();
    let mut d_bar = 0.0_f64;
    for d in &leave_one_out {
        d_bar += d;
    }
    d_bar /= REPLICAS as f64;
    // Jackknife standard error and the deviation from the exact value in standard errors.
    let mut spread = 0.0_f64;
    for d in &leave_one_out {
        spread += (d - d_bar) * (d - d_bar);
    }
    let r = REPLICAS as f64;
    let se = ((r - 1.0) / r * spread).sqrt();
    let z = (d_hat - d_exact) / se;

    println!("rate={rate:?}");
    println!("d_exact={d_exact:?}");
    println!("d_hat={d_hat:?}");
    println!("se={se:?}");
    println!("z={z:?}");
    println!("replicas={REPLICAS}");
    println!("jumps={JUMPS}");
}
