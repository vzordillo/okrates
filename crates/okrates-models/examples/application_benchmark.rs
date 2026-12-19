//! Realistic application throughput, pool-capacity invariance, and barrier-floor sensitivity
//! benchmarks across Fe-Cr RIS, reaction-network, ionic-hopping, and lattice-gas templates.
//!
//! Usage:
//! `cargo run --release -p okrates-models --example application_benchmark -- [--steps <N>] [--reps <R>] [--max-defects <D>] [--cells <nx> <ny> <nz>] [--cr-percent <pct>] [--temperature <K>]`.
//!
//! Prints four benchmark sections (`fecr_ris_application_scaling`,
//! `fecr_ris_capacity_invariance`, `fecr_ris_floor_policy_sensitivity`,
//! `cross_template_application_throughput`; `mean_affected` and parity come from a 64-step
//! direct-vs-incremental prefix, while throughput uses warmed `--steps` timing runs) and finishes
//! with `all_parity = PARITY_OK`.

use std::env;
use std::error::Error;
use std::process::exit;
use std::time::Instant;

use okrates_core::{
    IncrementalModel, IncrementalSimulation, KmcRng, Simulation, Step, StreamRole,
    verify_incremental_step_parity,
};
use okrates_models::fecr::Species;
use okrates_models::fecr_martinez::BarrierFloorPolicy;
use okrates_models::fecr_ris::{Defect, DumbbellParams, FeCrRis, FeCrRisParams, FeCrRisState};
use okrates_models::lattice_gas::{LatticeGas, LatticeGasEnergetics, PairRule, SingleSiteRule};
use okrates_models::lattice_hopping::{LatticeHopping, PeriodicLattice};
use okrates_models::reaction_network::{ReactionChannel, ReactionNetwork};

/// Cr placement stream, separate from every engine stream (`StreamRole::InitialState`).
fn placement_rng(seed: u64) -> KmcRng {
    KmcRng::for_replica(seed, 0, StreamRole::InitialState)
}

const USAGE: &str = "usage: application_benchmark [--steps <N>] [--reps <R>] [--max-defects <D>] [--cells <nx> <ny> <nz>] [--cr-percent <pct>] [--temperature <K>]";

fn usage() -> ! {
    eprintln!("{USAGE}");
    exit(2);
}

fn fail(message: impl std::fmt::Display) -> ! {
    eprintln!("error: {message}");
    exit(1);
}

struct Args {
    steps: u64,
    reps: u64,
    max_defects: usize,
    cells: [usize; 3],
    cr_percent: f64,
    temperature_k: f64,
}

fn parse_args() -> Args {
    let argv: Vec<String> = env::args().skip(1).collect();
    let mut steps = 2000_u64;
    let mut reps = 3_u64;
    let mut max_defects = 16_usize;
    let mut cells = [16_usize, 16, 16];
    let mut cr_percent = 10.0_f64;
    let mut temperature_k = 773.0_f64;

    let mut i = 0_usize;
    let next = |i: &mut usize| -> &str {
        *i += 1;
        argv.get(*i).map(String::as_str).unwrap_or_else(|| usage())
    };

    while i < argv.len() {
        match argv[i].as_str() {
            "--steps" => steps = next(&mut i).parse::<u64>().unwrap_or_else(|_| usage()),
            "--reps" => reps = next(&mut i).parse::<u64>().unwrap_or_else(|_| usage()),
            "--max-defects" => {
                max_defects = next(&mut i).parse::<usize>().unwrap_or_else(|_| usage())
            }
            "--cells" => {
                let nx = next(&mut i).parse::<usize>().unwrap_or_else(|_| usage());
                let ny = next(&mut i).parse::<usize>().unwrap_or_else(|_| usage());
                let nz = next(&mut i).parse::<usize>().unwrap_or_else(|_| usage());
                cells = [nx, ny, nz];
            }
            "--cr-percent" => cr_percent = next(&mut i).parse::<f64>().unwrap_or_else(|_| usage()),
            "--temperature" => {
                temperature_k = next(&mut i).parse::<f64>().unwrap_or_else(|_| usage())
            }
            _ => usage(),
        }
        i += 1;
    }

    if steps == 0
        || reps == 0
        || max_defects == 0
        || cells.contains(&0)
        || !cr_percent.is_finite()
        || !(0.0..=100.0).contains(&cr_percent)
        || !temperature_k.is_finite()
        || temperature_k <= 0.0
    {
        usage();
    }

    Args {
        steps,
        reps,
        max_defects,
        cells,
        cr_percent,
        temperature_k,
    }
}

struct BenchStats {
    slots: usize,
    mean_affected: f64,
    affected_fraction: f64,
    direct_ns: [f64; 3],
    inc_ns: [f64; 3],
    inc_events_per_s: f64,
    speedup: f64,
    parity_ok: bool,
}

fn summarize_samples(mut samples: Vec<f64>) -> [f64; 3] {
    samples.sort_by(f64::total_cmp);
    [
        samples[samples.len() / 2],
        samples[0],
        samples[samples.len() - 1],
    ]
}

fn measure_direct_vs_incremental<M>(
    model: &M,
    init: &M::State,
    steps: u64,
    reps: u64,
    seed_base: u64,
) -> Result<BenchStats, Box<dyn Error>>
where
    M: IncrementalModel + Clone,
    M::State: Clone,
    M::Event: PartialEq + std::fmt::Debug,
    M::Error: Error + Send + Sync + 'static,
{
    let slots = model.slot_count(init);
    let warmup = (steps / 10).clamp(1, 100);

    // 1. Untimed Direct vs Incremental parity (`0.0`-tol SumTree slots, event identity, `dt <= 1e-12`)
    // plus affected-slot measurement.
    let parity_steps = steps.min(64);
    let mut parity_d = Simulation::new(model.clone(), init.clone(), seed_base);
    let mut parity_i = IncrementalSimulation::new(model.clone(), init.clone(), seed_base)?;
    let mut parity_ok = true;
    let mut affected_buf = Vec::new();
    let mut total_affected = 0_u64;
    let mut executed = 0_u64;
    for _ in 0..parity_steps {
        let before_i = parity_i.state().clone();
        let step_d = parity_d.step()?;
        let step_i = parity_i.step()?;
        match (step_d, step_i) {
            (
                Step::Fired {
                    event: ev_d,
                    dt: dt_d,
                },
                Step::Fired {
                    event: ev_i,
                    dt: dt_i,
                },
            ) => {
                let dt_scale = dt_i.abs().max(dt_d.abs()).max(f64::MIN_POSITIVE);
                if ev_d != ev_i || (dt_d - dt_i).abs() > 1.0e-12 * dt_scale {
                    parity_ok = false;
                }
                verify_incremental_step_parity(
                    model,
                    &before_i,
                    parity_i.state(),
                    &ev_i,
                    parity_i.tree(),
                    0.0,
                )?;
                affected_buf.clear();
                model.affected_slots(parity_i.state(), &ev_i, &mut affected_buf);
                affected_buf.sort_unstable();
                affected_buf.dedup();
                total_affected += affected_buf.len() as u64;
                executed += 1;
            }
            (Step::Absorbed, Step::Absorbed) => {
                return Err(
                    "benchmark workload absorbed unexpectedly before reaching step count".into(),
                );
            }
            _ => {
                return Err("direct and incremental backends disagreed on absorption".into());
            }
        }
    }
    let t_scale = parity_i
        .time()
        .abs()
        .max(parity_d.time().abs())
        .max(f64::MIN_POSITIVE);
    if (parity_d.time() - parity_i.time()).abs() > 1.0e-11 * t_scale {
        parity_ok = false;
    }

    // 2. Timed Direct repetitions.
    let mut direct_samples = Vec::with_capacity(reps as usize);
    for rep in 0..reps {
        let mut sim = Simulation::new(model.clone(), init.clone(), seed_base + rep);
        if sim.run(warmup)?.absorbed {
            return Err("direct warmup absorbed unexpectedly".into());
        }
        let start = Instant::now();
        let summary = sim.run(steps)?;
        let elapsed = start.elapsed();
        if summary.absorbed || summary.steps != steps {
            return Err("direct benchmark absorbed before finishing steps".into());
        }
        direct_samples.push(elapsed.as_nanos() as f64 / steps as f64);
    }

    // 3. Timed Incremental repetitions.
    let mut inc_samples = Vec::with_capacity(reps as usize);
    for rep in 0..reps {
        let mut sim = IncrementalSimulation::new(model.clone(), init.clone(), seed_base + rep)?;
        if sim.run(warmup)?.absorbed {
            return Err("incremental warmup absorbed unexpectedly".into());
        }
        let start = Instant::now();
        let summary = sim.run(steps)?;
        let elapsed = start.elapsed();
        if summary.absorbed || summary.steps != steps {
            return Err("incremental benchmark absorbed before finishing steps".into());
        }
        inc_samples.push(elapsed.as_nanos() as f64 / steps as f64);
    }

    let direct_ns = summarize_samples(direct_samples);
    let inc_ns = summarize_samples(inc_samples);
    let mean_affected = total_affected as f64 / executed.max(1) as f64;
    let affected_fraction = if slots == 0 {
        0.0
    } else {
        mean_affected / slots as f64
    };
    let inc_events_per_s = 1.0e9 / inc_ns[0];
    let speedup = direct_ns[0] / inc_ns[0];

    Ok(BenchStats {
        slots,
        mean_affected,
        affected_fraction,
        direct_ns,
        inc_ns,
        inc_events_per_s,
        speedup,
        parity_ok,
    })
}

fn periodic_delta_sq(a: [i64; 3], b: [i64; 3], m: [i64; 3]) -> i64 {
    let mut r2 = 0_i64;
    for k in 0..3 {
        let mut d = (a[k] - b[k]).rem_euclid(m[k]);
        if d > m[k] / 2 {
            d -= m[k];
        }
        r2 += d * d;
    }
    r2
}

/// Deterministic Fe-Cr background with `defects` spaced non-sink defects outside RC_OFFSETS.
fn ris_state_with_separated_defects(
    model: &FeCrRis,
    cr_count: usize,
    defects_len: usize,
    seed: u64,
) -> Result<FeCrRisState, Box<dyn Error>> {
    let lattice = model.lattice();
    let n = lattice.site_count();
    let [lx, ly, lz] = lattice.cells();
    let m = [2 * lx as i64, 2 * ly as i64, 2 * lz as i64];

    let base = model.random_state_with_rng(cr_count, &mut placement_rng(seed), seed + 1)?;
    let occ: Vec<Species> = base
        .cells()
        .iter()
        .map(|c| match c {
            okrates_models::fecr_ris::Cell::Cr => Species::Cr,
            _ => Species::Fe,
        })
        .collect();

    let mut chosen: Vec<(usize, [i64; 3])> = Vec::with_capacity(defects_len);
    let stride = 131_usize;
    for step in 0..n {
        if chosen.len() == defects_len {
            break;
        }
        let site = (step.wrapping_mul(stride)) % n;
        let pos = lattice.position(site);
        if pos[0] == 0 {
            continue;
        }
        if chosen
            .iter()
            .all(|&(_, prev)| periodic_delta_sq(pos, prev, m) > 20)
        {
            chosen.push((site, pos));
        }
    }
    if chosen.len() != defects_len {
        return Err(format!(
            "could only place {} of {defects_len} separated non-sink defects on {:?}",
            chosen.len(),
            model.params().cells
        )
        .into());
    }

    let defects: Vec<Defect> = chosen
        .into_iter()
        .enumerate()
        .map(|(idx, (site, _))| {
            if idx % 2 == 0 {
                Defect::Vacancy { site }
            } else {
                Defect::Dumbbell {
                    site,
                    axis: idx % 6,
                    plus: Species::Fe,
                    minus: if idx % 4 == 1 {
                        Species::Cr
                    } else {
                        Species::Fe
                    },
                }
            }
        })
        .collect();

    Ok(model.state_with_defects(occ, &defects, seed + 2)?)
}

fn report_cross_template<M>(
    label: &str,
    model: &M,
    init: &M::State,
    steps: u64,
    reps: u64,
    seed: u64,
) -> Result<bool, Box<dyn Error>>
where
    M: IncrementalModel + Clone,
    M::State: Clone,
    M::Event: PartialEq + std::fmt::Debug,
    M::Error: Error + Send + Sync + 'static,
{
    let st = measure_direct_vs_incremental(model, init, steps, reps, seed)?;
    println!(
        "{label},{},{steps},{:.2},{:.6},{:.2},{:.2},{:.0},{:.3},{}",
        st.slots,
        st.mean_affected,
        st.affected_fraction,
        st.direct_ns[0],
        st.inc_ns[0],
        st.inc_events_per_s,
        st.speedup,
        if st.parity_ok {
            "PARITY_OK"
        } else {
            "MISMATCH"
        }
    );
    Ok(st.parity_ok)
}

fn run_benchmark(args: &Args) -> Result<(), Box<dyn Error>> {
    let dummy_params = FeCrRisParams {
        cells: args.cells,
        sink_planes: vec![0],
        temperature_k: args.temperature_k,
        k0_dpa_per_s: 1.0e-6,
        capacity: 4,
        dumbbell: DumbbellParams::senninger2016_r1(),
    };
    let probe_model = FeCrRis::new(dummy_params)?;
    let site_count = probe_model.lattice().site_count();
    let cr_count = ((site_count as f64) * args.cr_percent / 100.0).round() as usize;

    println!(
        "# application_benchmark arch={} os={} cells={:?} temperature_k={} cr_percent={} steps={} reps={}",
        env::consts::ARCH,
        env::consts::OS,
        args.cells,
        args.temperature_k,
        args.cr_percent,
        args.steps,
        args.reps
    );

    let mut all_parity_ok = true;

    // 1. Fe-Cr RIS realistic defect scaling (Direct vs Incremental).
    println!("# 1. fecr_ris_application_scaling");
    println!(
        "defects,capacity,M,steps,reps,mean_affected_slots,affected_fraction,direct_median_ns,direct_min_ns,direct_max_ns,incremental_median_ns,incremental_min_ns,incremental_max_ns,incremental_events_per_s,speedup,parity"
    );
    for &defects in [1_usize, 2, 4, 8, 16]
        .iter()
        .filter(|&&d| d <= args.max_defects)
    {
        let capacity = (2 * defects + 2).max(4);
        let model = FeCrRis::new(FeCrRisParams {
            cells: args.cells,
            sink_planes: vec![0],
            temperature_k: args.temperature_k,
            k0_dpa_per_s: 1.0e-6,
            capacity,
            dumbbell: DumbbellParams::senninger2016_r1(),
        })?;
        let state =
            ris_state_with_separated_defects(&model, cr_count, defects, 100 + defects as u64)?;
        let st = measure_direct_vs_incremental(&model, &state, args.steps, args.reps, 1000)?;
        if !st.parity_ok {
            all_parity_ok = false;
        }
        println!(
            "{defects},{capacity},{},{},{},{:.2},{:.6},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.0},{:.3},{}",
            st.slots,
            args.steps,
            args.reps,
            st.mean_affected,
            st.affected_fraction,
            st.direct_ns[0],
            st.direct_ns[1],
            st.direct_ns[2],
            st.inc_ns[0],
            st.inc_ns[1],
            st.inc_ns[2],
            st.inc_events_per_s,
            st.speedup,
            if st.parity_ok {
                "PARITY_OK"
            } else {
                "MISMATCH"
            }
        );
    }

    // 2. Defect-pool capacity invariance under Frenkel-pair creation and sink loss.
    println!("# 2. fecr_ris_capacity_invariance");
    println!(
        "capacity,M,steps,peak_defects,created,recombined,absorbed_v,absorbed_i,floored_db,floored_vac,time_bits,bitwise_match_p4"
    );
    let mut ref_sig: Option<(u64, u64, u64, u64, u64, u64, u64)> = None;
    for capacity in [4_usize, 8, 16, 64] {
        let model = FeCrRis::new(FeCrRisParams {
            cells: args.cells,
            sink_planes: vec![0],
            temperature_k: args.temperature_k,
            k0_dpa_per_s: 5.0e-2,
            capacity,
            dumbbell: DumbbellParams::senninger2016_r1(),
        })?;
        let state = model.random_state_with_rng(cr_count, &mut placement_rng(17), 29)?;
        let slots = model.slot_count(&state);
        let mut sim = IncrementalSimulation::new(model, state, 42)?;
        let summary = sim.run(args.steps)?;
        if summary.absorbed || summary.steps != args.steps {
            return Err("capacity invariance simulation absorbed unexpectedly".into());
        }
        let s = sim.state();
        let sig = (
            sim.time().to_bits(),
            s.created(),
            s.recombined(),
            s.absorbed_v(),
            s.absorbed_i(),
            s.floored_dumbbell_jumps(),
            s.floored_vacancy_jumps(),
        );
        let matched = match ref_sig {
            None => {
                ref_sig = Some(sig);
                true
            }
            Some(want) => sig == want,
        };
        if s.peak_defects() <= 4 && !matched {
            all_parity_ok = false;
        }
        println!(
            "{capacity},{slots},{},{},{},{},{},{},{},{},{:#018x},{matched}",
            args.steps,
            s.peak_defects(),
            s.created(),
            s.recombined(),
            s.absorbed_v(),
            s.absorbed_i(),
            s.floored_dumbbell_jumps(),
            s.floored_vacancy_jumps(),
            sim.time().to_bits(),
        );
    }

    // 3. Barrier floor policy sensitivity & candidate evaluation vs executed count diagnostics.
    println!("# 3. fecr_ris_floor_policy_sensitivity");
    println!(
        "policy,steps,sim_time_s,floor_evaluations,fired_floored_dumbbell,fired_floored_vacancy,eval_per_fired_ratio"
    );
    for (label, policy) in [
        ("symmetric_floor", BarrierFloorPolicy::SymmetricFloor),
        ("unfloored", BarrierFloorPolicy::Unfloored),
    ] {
        let model = FeCrRis::new(FeCrRisParams {
            cells: args.cells,
            sink_planes: vec![],
            temperature_k: args.temperature_k,
            k0_dpa_per_s: 0.0,
            capacity: 4,
            dumbbell: DumbbellParams::senninger2016_r1(),
        })?
        .with_barrier_floor_policy(policy);
        let mut occ: Vec<Species> = model
            .random_state_with_rng(cr_count, &mut placement_rng(2026), 1)?
            .cells()
            .iter()
            .map(|c| match c {
                okrates_models::fecr_ris::Cell::Cr => Species::Cr,
                _ => Species::Fe,
            })
            .collect();
        // Force a mixed Fe-Cr dumbbell facing two Cr neighbors on C_Cr compression sites.
        let center = model
            .lattice()
            .site_at([4, 4, 4])
            .ok_or("box too small for [4,4,4]")?;
        for o in [[3, 3, 3], [3, 3, 5]] {
            let nb = model
                .lattice()
                .site_at(o)
                .ok_or("box too small for C_Cr neighbor")?;
            occ[nb] = Species::Cr;
        }
        let state = model.state_with_defects(
            occ,
            &[Defect::Dumbbell {
                site: center,
                axis: 0,
                plus: Species::Fe,
                minus: Species::Cr,
            }],
            1,
        )?;
        model.reset_barrier_floor_evaluations();
        let mut sim = IncrementalSimulation::new(model, state, 7)?;
        let summary = sim.run(args.steps)?;
        if summary.absorbed || summary.steps != args.steps {
            return Err("floor sensitivity run absorbed unexpectedly".into());
        }
        let evals = sim.model().barrier_floor_evaluations();
        let fired_db = sim.state().floored_dumbbell_jumps();
        let fired_vac = sim.state().floored_vacancy_jumps();
        let fired_total = fired_db + fired_vac;
        let ratio = if fired_total == 0 {
            0.0
        } else {
            evals as f64 / fired_total as f64
        };
        println!(
            "{label},{},{:.6e},{evals},{fired_db},{fired_vac},{ratio:.3}",
            args.steps,
            sim.time()
        );
    }

    // 4. Cross-template realistic application throughput and Direct vs Incremental parity.
    println!("# 4. cross_template_application_throughput");
    println!(
        "template,M,steps,mean_affected_slots,affected_fraction,direct_median_ns,incremental_median_ns,incremental_events_per_s,speedup,parity"
    );

    // 4a. ReactionNetwork: Michaelis-Menten enzyme catalysis.
    let rn_channels = vec![
        ReactionChannel::new(vec![(0, 1), (1, 1)], vec![(2, 1)], 0.02).with_reverse(1),
        ReactionChannel::new(vec![(2, 1)], vec![(0, 1), (1, 1)], 1.5).with_reverse(0),
        ReactionChannel::new(vec![(2, 1)], vec![(0, 1), (3, 1)], 2.0),
    ];
    let rn_model = ReactionNetwork::new(4, rn_channels)?
        .with_conservation_laws(vec![vec![1, 0, 1, 0], vec![0, 1, 1, 1]])?;
    let s0 = (args.steps + 100).max(10_000);
    let rn_state = rn_model.initial_state(vec![200, s0, 0, 0])?;
    all_parity_ok &= report_cross_template(
        "reaction_network_mm",
        &rn_model,
        &rn_state,
        args.steps,
        args.reps,
        41,
    )?;

    // 4b. LatticeHopping: 3D FCC crowded ionic diffusion (4x4x4 cells = 256 sites, 32 ions).
    let fcc = PeriodicLattice::fcc([4, 4, 4], 4.0e-10)?;
    let hop_model = LatticeHopping::homogeneous(fcc, 1.0e8)?;
    let mut hop_rng = KmcRng::from_seed(77);
    let hop_state = hop_model.random_state_with_rng(32, &mut hop_rng)?;
    all_parity_ok &= report_cross_template(
        "lattice_hopping_fcc",
        &hop_model,
        &hop_state,
        args.steps,
        args.reps,
        42,
    )?;

    // 4c. LatticeGas: 2D square CO oxidation with lateral interactions (8x8 = 64 sites).
    let sq = PeriodicLattice::square_2d([8, 8], 2.8e-10)?;
    let lg_model = LatticeGas::new(
        sq,
        2,
        vec![
            SingleSiteRule::adsorption(0, 1.0, 12.0)?,
            SingleSiteRule::desorption(0, 3.5)?,
        ],
        vec![
            PairRule::dissociative_adsorption(1, 1, 1.0, 18.0)?,
            PairRule::associative_desorption(1, 1, 1.5)?,
            PairRule::diffusion(0, 25.0)?,
            PairRule::diffusion(1, 8.0)?,
            PairRule::reaction((Some(0), Some(1)), (None, None), 40.0)?,
        ],
        Some(LatticeGasEnergetics {
            temperature_k: 550.0,
            site_energies_ev: vec![-0.05, -0.02],
            pair_interactions_ev: vec![0.04, -0.02, -0.02, 0.06],
        }),
    )?;
    let lg_state = lg_model.empty_state();
    all_parity_ok &= report_cross_template(
        "lattice_gas_co_ox",
        &lg_model,
        &lg_state,
        args.steps,
        args.reps,
        43,
    )?;

    if !all_parity_ok {
        return Err("one or more parity or capacity invariance checks mismatched".into());
    }
    println!("all_parity = PARITY_OK");
    Ok(())
}

fn main() {
    let args = parse_args();
    if let Err(err) = run_benchmark(&args) {
        fail(err);
    }
}
