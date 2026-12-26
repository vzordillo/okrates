//! End-to-end tests: run the okrates-core example binaries and check exit
//! codes, output format and seeded values.
//!
//! Expected outputs were produced by running the examples; never edit them by hand.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

const PACKAGE: &str = "okrates-core";

/// Builds this package's examples once per test binary, so a filtered
/// `cargo test --test e2e` never runs a stale example binary, and returns a
/// command for the named example. Paths come from cargo's JSON messages.
fn example(name: &str) -> Command {
    static PATHS: OnceLock<HashMap<String, PathBuf>> = OnceLock::new();
    let paths = PATHS.get_or_init(|| {
        let output = Command::new(env!("CARGO"))
            .args(["build", "--locked", "-q", "--examples", "-p", PACKAGE])
            .arg("--message-format=json")
            .output()
            .expect("cargo runs");
        assert!(output.status.success(), "building the examples failed");
        let field = |line: &str, key: &str| -> Option<String> {
            let start = line.find(key)? + key.len();
            let end = line[start..].find('"')?;
            Some(line[start..start + end].to_string())
        };
        String::from_utf8(output.stdout)
            .expect("utf-8 cargo output")
            .lines()
            .filter(|line| line.contains(r#""kind":["example"]"#))
            .filter_map(|line| {
                let name = field(line, r#""name":""#)?;
                let exe = field(line, r#""executable":""#)?;
                Some((name, PathBuf::from(exe)))
            })
            .collect()
    });
    let mut command = Command::new(&paths[name]);
    command.env_remove("RAYON_NUM_THREADS");
    command
}

/// Runs a command and returns (exit code, stdout, stderr).
fn run(command: &mut Command) -> (i32, String, String) {
    let output = command.output().expect("example runs");
    (
        output.status.code().expect("exit code"),
        String::from_utf8(output.stdout).expect("utf-8 stdout"),
        String::from_utf8(output.stderr).expect("utf-8 stderr"),
    )
}

/// Asserts the usage-error contract: exit 2, empty stdout, message on stderr.
fn assert_usage_error(command: &mut Command, message: &str) {
    let (code, stdout, stderr) = run(command);
    assert_eq!(code, 2, "stderr: {stderr}");
    assert_eq!(stdout, "");
    assert_eq!(stderr, format!("{message}\n"));
}

/// The README command `cargo run --example random_walk -- 42 5`.
#[test]
fn random_walk_readme_output() {
    let (code, stdout, _) = run(example("random_walk").args(["42", "5"]));
    assert_eq!(code, 0);
    assert_eq!(
        stdout,
        "step 1 t=0.912933 0 -> 1\n\
         step 2 t=1.101330 1 -> 0\n\
         step 3 t=2.071264 0 -> 1\n\
         step 4 t=3.343817 1 -> 2\n\
         step 5 t=4.358610 2 -> 1\n\
         steps=5 time=4.358610\n"
    );
}

#[test]
fn random_walk_defaults_are_seed_42_and_10_steps() {
    let (code, default, _) = run(&mut example("random_walk"));
    let (_, explicit, _) = run(example("random_walk").args(["42", "10"]));
    assert_eq!(code, 0);
    assert_eq!(default, explicit);
    assert_eq!(default.lines().count(), 11);
}

#[test]
fn random_walk_bad_arguments() {
    let usage = "usage: random_walk [SEED] [STEPS]";
    assert_usage_error(example("random_walk").arg("x"), usage);
    assert_usage_error(example("random_walk").args(["42", "-1"]), usage);
    assert_usage_error(example("random_walk").args(["1", "2", "3"]), usage);
}

#[test]
fn catalog_scaling_small() {
    let (code, stdout, stderr) = run(example("catalog_scaling")
        .env("MAX_M", "32")
        .env("STEP_BUDGET", "1"));
    assert_eq!(code, 0, "stderr: {stderr}");
    let mut lines = stdout.lines();
    assert_eq!(
        lines.next(),
        Some(
            "backend,M,rho_update,rate_skew,bytes_per_slot,steps,reps,median_ns_per_step,min_ns_per_step,max_ns_per_step"
        )
    );
    let rows: Vec<Vec<&str>> = lines.map(|line| line.split(',').collect()).collect();
    assert_eq!(rows.len(), 4);
    for (row, (backend, m)) in rows.iter().zip([
        ("direct", "8"),
        ("sum_tree", "8"),
        ("direct", "32"),
        ("sum_tree", "32"),
    ]) {
        assert_eq!(row[0], backend);
        assert_eq!(row[1], m);
        assert_eq!(row[5..7], ["1000", "5"]);
        let ns: Vec<f64> = row[7..].iter().map(|v| v.parse().unwrap()).collect();
        assert_eq!(ns.len(), 3);
        assert!(ns[1] <= ns[0] && ns[0] <= ns[2], "{row:?}");
    }
}

#[test]
fn catalog_scaling_bad_environment() {
    let usage = "usage: catalog_scaling (env: MAX_M, STEP_BUDGET)";
    assert_usage_error(example("catalog_scaling").arg("--help"), usage);
    assert_usage_error(example("catalog_scaling").arg("32"), usage);
    assert_usage_error(
        example("catalog_scaling").env("MAX_M", "0"),
        "MAX_M must be an integer >= 1",
    );
    assert_usage_error(
        example("catalog_scaling").env("STEP_BUDGET", "x"),
        "STEP_BUDGET must be an integer >= 1",
    );
}

/// The example asserts its own frequencies and mean wait; the test checks
/// that it exits cleanly and prints all four comparison lines.
#[test]
fn event_selection_frequencies_and_mean_wait() {
    let (code, stdout, stderr) = run(&mut example("event_selection"));
    assert_eq!(code, 0, "stderr: {stderr}");
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 4, "{stdout}");
    for (line, p) in lines[..3].iter().zip(["0.16667", "0.33333", "0.50000"]) {
        let (measured, predicted) = line
            .strip_prefix("frequency = ")
            .and_then(|rest| rest.split_once("  predicted = "))
            .unwrap_or_else(|| panic!("unexpected line: {line}"));
        assert_eq!(predicted, p);
        let measured: f64 = measured.parse().unwrap();
        assert!(
            (measured - p.parse::<f64>().unwrap()).abs() < 0.01,
            "{line}"
        );
    }
    let (measured, predicted) = lines[3]
        .strip_prefix("mean wait = ")
        .and_then(|rest| rest.strip_suffix(" s"))
        .and_then(|rest| rest.split_once(" s  predicted = "))
        .unwrap_or_else(|| panic!("unexpected line: {}", lines[3]));
    assert_eq!(predicted, "0.16667");
    let measured: f64 = measured.parse().unwrap();
    assert!((measured - 1.0 / 6.0).abs() < 0.005, "{}", lines[3]);
}

#[test]
fn switch_open_fraction() {
    let (code, stdout, stderr) = run(&mut example("switch"));
    assert_eq!(code, 0, "stderr: {stderr}");
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 2, "{stdout}");
    assert_eq!(lines[0], "open visits = 50000 of 100000");
    let (measured, predicted) = lines[1]
        .strip_prefix("open time fraction = ")
        .and_then(|rest| rest.split_once("  predicted = "))
        .unwrap_or_else(|| panic!("unexpected line: {}", lines[1]));
    assert_eq!(predicted, "0.66667");
    let measured: f64 = measured.parse().unwrap();
    assert!((measured - 2.0 / 3.0).abs() < 0.01, "{}", lines[1]);
}

/// 12 sites, on = 1, off = 2: every replica starts at 0 bound sites and the
/// ensemble mean relaxes to 12 * on / (on + off) = 4 by t = 4 (rate 3).
#[test]
fn birth_death_csv_relaxes_to_equilibrium() {
    let (code, stdout, stderr) = run(&mut example("birth_death"));
    assert_eq!(code, 0, "stderr: {stderr}");
    let mut lines = stdout.lines();
    let header: Vec<String> = (0..=40)
        .map(|i| format!("{}", f64::from(i) / 10.0))
        .collect();
    assert_eq!(
        lines.next(),
        Some(format!("replica,{}", header.join(",")).as_str())
    );
    let rows: Vec<Vec<u32>> = lines
        .map(|line| {
            line.split(',')
                .skip(1)
                .map(|v| v.parse().unwrap())
                .collect()
        })
        .collect();
    assert_eq!(rows.len(), 4096);
    assert!(rows.iter().all(|row| row.len() == 41 && row[0] == 0));
    assert!(rows.iter().flatten().all(|&n| n <= 12));
    let mean = rows.iter().map(|row| f64::from(row[40])).sum::<f64>() / rows.len() as f64;
    // Binomial(12, 1/3): variance 8/3, standard error of the mean 0.0255.
    assert!((mean - 4.0).abs() < 0.13, "mean at t = 4: {mean}");
}

#[test]
fn master_equation_matches_exact_solution() {
    let (code, stdout, stderr) = run(&mut example("master_equation"));
    assert_eq!(code, 0, "stderr: {stderr}");
    let mut lines = stdout.lines().filter(|line| !line.starts_with('#'));
    assert_eq!(lines.next(), Some("t,p0,p1,p2,e0,e1,e2,se0,se1,se2"));
    let numbers = |line: &str| {
        line.split(',')
            .map(|v| v.parse::<f64>().unwrap())
            .collect::<Vec<_>>()
    };
    let mut max_z = 0.0_f64;
    for i in 0..=40 {
        let row = numbers(lines.next().unwrap());
        assert_eq!(row.len(), 10);
        assert_eq!(row[0], f64::from(i) / 10.0);
        assert!((row[1..4].iter().sum::<f64>() - 1.0).abs() < 1e-12);
        for x in 1..=3 {
            if i == 0 {
                assert_eq!(row[x], row[x + 3]);
            } else {
                let z = (row[x] - row[x + 3]).abs() / row[x + 6];
                assert!(z < 5.0, "{row:?}");
                max_z = max_z.max(z);
            }
        }
    }
    assert_eq!(lines.next(), Some(""));
    assert_eq!(lines.next(), Some("state,pi,flux_out_forward,flux_back"));
    let fluxes: Vec<_> = lines
        .by_ref()
        .take_while(|s| !s.is_empty())
        .map(numbers)
        .collect();
    assert_eq!(fluxes.len(), 3);
    assert_eq!(lines.next(), Some("bin_lo,bin_hi,count,expected"));
    let summary: HashMap<_, f64> = lines
        .next_back()
        .unwrap()
        .strip_prefix("summary,")
        .unwrap()
        .split(',')
        .map(|field| {
            let (key, value) = field.split_once('=').unwrap();
            (key, value.parse().unwrap())
        })
        .collect();
    assert_eq!(summary["max_z"], max_z);
    assert!(summary["ks_p"] > 1e-3);
    for (x, row) in fluxes.iter().enumerate() {
        assert_eq!(row[0], x as f64);
        assert!((row[2] - row[3] - summary["J"]).abs() < 1e-9);
    }
}

#[test]
fn sampling_grid_example_samples_pre_event_state_and_ties() {
    let (code, stdout, stderr) = run(&mut example("sampling_grid"));
    assert_eq!(code, 0, "stderr: {stderr}");
    let lines: Vec<_> = stdout.lines().collect();
    assert_eq!(lines.len(), 17);
    let tie = lines[0]
        .strip_prefix("event,1,")
        .unwrap()
        .strip_suffix(",1")
        .unwrap();
    assert_eq!(lines[8], format!("sample,{tie},1"));
    for (line, node) in lines[9..16].iter().zip(["1", "2", "0", "1", "2", "0", "1"]) {
        assert_eq!(line.rsplit_once(',').unwrap().1, node);
    }
    assert_eq!(
        lines[16],
        format!("summary,samples=8,tie_time={tie},tie_value=1,fired_steps=8,steps_in_window=7")
    );
}

#[test]
fn checkpoint_resume_example_matches_uninterrupted() {
    let (code, stdout, stderr) = run(&mut example("checkpoint_resume"));
    assert_eq!(code, 0, "stderr: {stderr}");
    let mut lines = stdout.lines();
    assert_eq!(lines.next(), Some("checkpoint,len=241"));
    assert_eq!(
        lines.next(),
        Some(r"header,magic=OKRCKPT\u{0},version=2,steps=1000")
    );
    let time: f64 = lines
        .next()
        .unwrap()
        .strip_prefix("summary,steps=2000,time=")
        .unwrap()
        .strip_suffix(",state=0,match=true,v1=UnsupportedVersion(1),params=ParamsMismatch")
        .unwrap()
        .parse()
        .unwrap();
    assert!((time - 1114.0465560769087).abs() < 1e-9);
    assert_eq!(lines.next(), None);
}

#[test]
fn sensitivity_two_state_matches_exact_derivatives() {
    let (code, stdout, stderr) = run(&mut example("sensitivity_two_state"));
    assert_eq!(code, 0, "stderr: {stderr}");
    let mut lines = stdout.lines();
    let summary = lines.next_back().unwrap().strip_prefix("summary,").unwrap();
    let mut fields = summary.split(',');
    for (prefix, key) in [
        ("fixed,0,", "fixed_z0="),
        ("fixed,1,", "fixed_z1="),
        ("window,10,", "window10_z="),
    ] {
        let row: Vec<f64> = lines
            .find_map(|line| line.strip_prefix(prefix))
            .unwrap()
            .split(',')
            .map(|v| v.parse().unwrap())
            .collect();
        let z: f64 = fields
            .next()
            .unwrap()
            .strip_prefix(key)
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(z, (row[0] - row[2]) / row[1]);
        assert!(z.abs() < 5.0, "{summary}");
    }
}

#[test]
fn uncertainty_lognormal_matches_exact_variance() {
    let (code, stdout, stderr) = run(&mut example("uncertainty_lognormal"));
    assert_eq!(code, 0, "stderr: {stderr}");
    let summary: HashMap<_, f64> = stdout
        .trim_end()
        .strip_prefix("summary,")
        .unwrap()
        .split(',')
        .map(|field| {
            let (key, value) = field.split_once('=').unwrap();
            (key, value.parse().unwrap())
        })
        .collect();
    let z = (summary["v_theta"] - summary["exact"]) / summary["se"];
    assert_eq!(summary["z"], z);
    assert!(z.abs() < 5.0, "{stdout}");
    for key in ["first_order", "mean", "q05", "q50", "q95"] {
        assert!(summary[key].is_finite(), "{stdout}");
    }
}

#[test]
fn fixed_parameter_examples_reject_unexpected_arguments() {
    for name in [
        "master_equation",
        "sensitivity_two_state",
        "uncertainty_lognormal",
        "sampling_grid",
        "checkpoint_resume",
    ] {
        let usage = format!("usage: {name}");
        assert_usage_error(example(name).arg("--help"), &usage);
        assert_usage_error(example(name).arg("extra"), &usage);
    }
}
