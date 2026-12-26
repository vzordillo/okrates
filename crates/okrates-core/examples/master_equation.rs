//! Compare a three-state walk with its master equation. Rates are in s⁻¹ for this teaching example.
//! Run with: cargo run --locked -q --release --example master_equation > master_equation.csv
use okrates_core::{
    AbsorptionPolicy, SampleGrid, Simulation, Step, StreamRole,
    reference::GraphRandomWalk,
    run_ensemble, sample_trajectory,
    testing::{ks_pvalue, ks_statistic, mat_exp, solve_stationary_ctmc},
};

const REPLICAS: u64 = 20_000;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::args_os().len() > 1 {
        eprintln!("usage: master_equation");
        std::process::exit(2);
    }
    let edges = [
        (0, 1, 2.0),
        (1, 2, 1.0),
        (2, 0, 1.5),
        (1, 0, 0.5),
        (2, 1, 0.25),
        (0, 2, 0.2),
    ];
    let mut adjacency = vec![vec![]; 3];
    let mut q = vec![vec![0.0; 3]; 3];
    print!("# rates");
    for (x, y, rate) in edges {
        adjacency[x].push((y, rate));
        q[x][y] = rate;
        q[x][x] -= rate;
        print!(",k{x}{y}={rate:?}");
    }
    println!();

    let model = GraphRandomWalk::new(adjacency)?;
    let grid = SampleGrid::explicit((0..=40).map(|i| f64::from(i) / 10.0).collect())?;
    let runs = run_ensemble(2026, REPLICAS, |replica| {
        let mut sim = Simulation::with_rng(model.clone(), 0, replica.rng(StreamRole::Dynamics));
        sample_trajectory(&mut sim, &grid, None, AbsorptionPolicy::Error, |_, &x| x)
            .map(|path| path.values)
    });
    let mut counts = vec![[0_u32; 3]; grid.times().len()];
    for run in runs {
        for (row, x) in counts.iter_mut().zip(run?) {
            row[x] += 1;
        }
    }

    println!("t,p0,p1,p2,e0,e1,e2,se0,se1,se2");
    let mut max_z = 0.0_f64;
    for (&t, row) in grid.times().iter().zip(counts) {
        let qt: Vec<Vec<f64>> = q
            .iter()
            .map(|r| r.iter().map(|k| k * t).collect())
            .collect();
        let transition = mat_exp(&qt);
        for r in &transition {
            assert!((r.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
        // Row x gives the probabilities at t for a walk starting at x.
        let exact = &transition[0];
        let p = row.map(|n| f64::from(n) / REPLICAS as f64);
        let se = [0, 1, 2].map(|x| (exact[x] * (1.0 - exact[x]) / REPLICAS as f64).sqrt());
        if t > 0.0 {
            for x in 0..3 {
                max_z = max_z.max((p[x] - exact[x]).abs() / se[x]);
            }
        }
        print!("{t}");
        for value in p.iter().chain(exact).chain(&se) {
            print!(",{value}");
        }
        println!();
    }
    assert!(max_z < 5.0, "max_z = {max_z}");

    println!("\nstate,pi,flux_out_forward,flux_back");
    let pi = solve_stationary_ctmc(&q);
    let current = pi[0] * q[0][1] - pi[1] * q[1][0];
    for x in 0..3 {
        let y = (x + 1) % 3;
        let forward = pi[x] * q[x][y];
        let back = pi[y] * q[y][x];
        assert!((forward - back - current).abs() < 1e-9);
        println!("{x},{},{forward},{back}", pi[x]);
    }

    let mut sim = Simulation::new(model, 0, 7);
    let mut waits = Vec::new();
    let mut bins = [0_u32; 30];
    for _ in 0..200_000 {
        let before = *sim.state();
        let Step::Fired { dt, .. } = sim.step()? else {
            panic!("every state has outgoing edges");
        };
        if before == 0 {
            waits.push(dt);
            bins[((dt * 10.0) as usize).min(29)] += 1;
        }
    }
    let n = waits.len();
    let r0 = -q[0][0];
    let d = ks_statistic(&waits, |t| 1.0 - (-r0 * t).exp());
    let ks_p = ks_pvalue(d, n);
    assert!(ks_p > 1e-3, "ks_p = {ks_p}");

    println!("\nbin_lo,bin_hi,count,expected");
    for (i, count) in bins.iter().enumerate() {
        let lo = i as f64 / 10.0;
        let hi = if i + 1 == bins.len() {
            f64::INFINITY
        } else {
            (i + 1) as f64 / 10.0
        };
        let expected = n as f64 * ((-r0 * lo).exp() - (-r0 * hi).exp());
        println!("{lo},{hi},{count},{expected}");
    }
    println!("summary,max_z={max_z},ks_d={d},ks_p={ks_p},n_waits={n},J={current}");
    Ok(())
}
