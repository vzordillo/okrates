//! Propagate a lognormal forward rate to the stationary occupation of state 1.

use std::f64::consts::TAU;

use okrates_core::reference::GraphRandomWalk;
use okrates_core::uncertainty::{first_order, propagate};
use okrates_core::{Simulation, StreamRole};

const K: usize = 64;
const SIGMA: f64 = 0.3;

// Bisect the normal CDF on [-3, 3], which brackets all 64 midpoint quantiles.
// (Φ(z) - 1/2) / φ(z) = z + z³/3 + z⁵/(3·5) + ...
fn normal_quantile(p: f64) -> f64 {
    let (mut lo, mut hi) = (-3.0, 3.0);
    for _ in 0..45 {
        let z: f64 = (lo + hi) / 2.0;
        let mut term = z;
        let mut sum = z;
        for i in 1..=40 {
            term *= z * z / f64::from(2 * i + 1);
            sum += term;
        }
        let cdf = 0.5 + sum * (-0.5 * z * z).exp() / TAU.sqrt();
        if cdf < p {
            lo = z;
        } else {
            hi = z;
        }
    }
    (lo + hi) / 2.0
}

fn main() {
    if std::env::args_os().len() > 1 {
        eprintln!("usage: uncertainty_lognormal");
        std::process::exit(2);
    }
    let a = 2.0_f64;
    let rates: Vec<_> = (0..K)
        .map(|k| {
            let z = normal_quantile((k as f64 + 0.5) / K as f64);
            (a.ln() + SIGMA * z).exp()
        })
        .collect();

    let result = propagate(&rates, 8, 2026, |&rate, ctx| {
        let model = GraphRandomWalk::new(vec![vec![(1, rate)], vec![(0, 1.0)]]).unwrap();
        let mut sim = Simulation::with_rng(model, 0, ctx.rng(StreamRole::Dynamics));
        let mut occupied = 0.0;
        while sim.time() < 55.0 {
            // Clip each holding interval to the observation window [5, 55].
            let start = sim.time().max(5.0);
            let state = *sim.state();
            sim.step().unwrap();
            if state == 1 {
                occupied += (sim.time().min(55.0) - start).max(0.0);
            }
        }
        occupied / 50.0
    })
    .unwrap();

    // Match the sample variance in parameter_variance on the same grid of rates.
    let g: Vec<_> = rates.iter().map(|r| r / (r + 1.0)).collect();
    let centre = g.iter().sum::<f64>() / K as f64;
    let exact = g.iter().map(|x| (x - centre).powi(2)).sum::<f64>() / (K - 1) as f64;
    let (v_theta, se) = result.parameter_variance();
    let z = (v_theta - exact) / se;
    let j = a / (a + 1.0).powi(2);
    let (linear, _) = first_order(&[j], &[vec![SIGMA.powi(2)]], &[vec![0.0]]);
    let (mean, _) = result.mean();
    let [q05, q50, q95] = result.quantiles();
    println!(
        "summary,v_theta={v_theta},se={se},exact={exact},z={z},first_order={linear},mean={mean},q05={q05},q50={q50},q95={q95}"
    );
    assert!(z.abs() < 5.0, "variance z={z}");
}
