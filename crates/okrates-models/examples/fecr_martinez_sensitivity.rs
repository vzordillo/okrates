//! Central finite-difference sensitivities of the Martínez 2012 Fe–Cr tracer diffusivities to the
//! migration parameters (`DH0_FE`, `DH2_CR`, `DH0_CR`, `DH2_FE` in eV, `ln_nu_Fe`, `ln_nu_Cr`).
//!
//! Usage: `fecr_martinez_sensitivity <temperature_k> <cr_count> <replicas> <jumps>
//! [<delta_scale>=1] [<seed_base>=8000000] [<theta>=all] [<horizon>=seconds]`.
//!
//! `theta` is `all` or comma-separated indices 0 to 5 in the order above. `delta_scale`
//! multiplies the default steps (0.05 eV, 0.5 for ln nu). `horizon` is `seconds` (every run ends
//! at `jumps / (8 Gamma0)` of the M12 parameters) or `jumps` (each run ends at `jumps / (8 Gamma0)`
//! of its own shifted parameters). The setup is that of R-0008: 6x6x6 cells, 200 anneal sweeps,
//! 20 samples, unit lattice parameter, and the + and - runs share their replica seeds.
//! Prints `d ln R / d theta` for R = D_Fe, D_Cr and D_Cr/D_Fe with delete-1 jackknife standard
//! errors, and the floored barrier evaluations of both runs.

use std::env;

use okrates_models::fecr_martinez_fd::{
    DEFAULT_DELTA, FdConfig, Horizon, OBSERVABLE_NAMES, THETA_NAMES, fd_sensitivity,
};

const USAGE: &str = "usage: fecr_martinez_sensitivity <temperature_k> <cr_count> <replicas> <jumps> [<delta_scale>=1] [<seed_base>=8000000] [<theta>=all] [<horizon>=seconds|jumps]";

fn usage() -> ! {
    eprintln!("{USAGE}");
    std::process::exit(2);
}

fn parse<T: std::str::FromStr>(text: &str) -> T {
    text.parse().unwrap_or_else(|_| usage())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if !(4..=8).contains(&args.len()) {
        usage();
    }
    let temperature_k: f64 = parse(&args[0]);
    let cr_count: usize = parse(&args[1]);
    let replicas: u64 = parse(&args[2]);
    let jumps: f64 = parse(&args[3]);
    let delta_scale: f64 = args.get(4).map_or(1.0, |s| parse(s));
    let seed_base: u64 = args.get(5).map_or(8_000_000, |s| parse(s));
    let indices: Vec<usize> = match args.get(6).map(String::as_str) {
        None | Some("all") => (0..THETA_NAMES.len()).collect(),
        Some(list) => list.split(',').map(|s| parse(s.trim())).collect(),
    };
    let horizon = match args.get(7).map(String::as_str) {
        None | Some("seconds") => Horizon::BaseSeconds,
        Some("jumps") => Horizon::Jumps,
        Some(_) => usage(),
    };
    if !temperature_k.is_finite()
        || temperature_k <= 0.0
        || replicas < 2
        || !jumps.is_finite()
        || jumps <= 0.0
        || !delta_scale.is_finite()
        || delta_scale <= 0.0
        || indices.is_empty()
    {
        usage();
    }
    let mut seen = [false; THETA_NAMES.len()];
    for &i in &indices {
        if i >= THETA_NAMES.len() || std::mem::replace(&mut seen[i], true) {
            usage();
        }
    }
    let mut config = FdConfig::r0008(temperature_k, cr_count, replicas, jumps, seed_base);
    config.horizon = horizon;
    let mut results = Vec::with_capacity(indices.len());
    for i in indices {
        let delta = DEFAULT_DELTA[i] * delta_scale;
        match fd_sensitivity(&config, i, delta) {
            Ok(result) => results.push((i, delta, result)),
            Err(error) => {
                eprintln!("error: {error}");
                std::process::exit(1);
            }
        }
    }
    println!(
        "# T = {temperature_k}, cr_count = {cr_count}, replicas = {replicas}, jumps = {jumps:e}, delta_scale = {delta_scale}, seed_base = {seed_base}, horizon = {}",
        if horizon == Horizon::BaseSeconds {
            "seconds"
        } else {
            "jumps"
        }
    );
    println!("# theta delta observable dlnR_dtheta se floored_plus floored_minus");
    for (i, delta, result) in results {
        for (name, fd) in OBSERVABLE_NAMES.iter().zip(result.estimates) {
            println!(
                "{} {delta} {name} {:.9e} {:.9e} {} {}",
                THETA_NAMES[i], fd.value, fd.se, result.plus.floored, result.minus.floored
            );
        }
    }
}
