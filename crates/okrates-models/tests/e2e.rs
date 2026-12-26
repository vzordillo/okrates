//! End-to-end tests: run the okrates-models example binaries and check exit
//! codes, output format and seeded values.
//!
//! Expected outputs were produced by running the examples; never edit them by hand.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

const PACKAGE: &str = "okrates-models";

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

#[test]
fn vacancy_trajectory_output() {
    let (code, stdout, _) = run(example("vacancy_trajectory").args(["7", "3"]));
    assert_eq!(code, 0);
    assert_eq!(
        stdout,
        "rate 803859640.3012047\n\
         0.0 0.0\n\
         1.2903598491084096e-11 6.162616687499999e-20\n\
         1.1060356465215406e-10 8.216822249999999e-20\n\
         1.66623772633431e-10 6.162616687499999e-20\n"
    );
}

#[test]
fn vacancy_trajectory_bad_arguments() {
    let usage = "usage: vacancy_trajectory SEED STEPS";
    assert_usage_error(&mut example("vacancy_trajectory"), usage);
    assert_usage_error(example("vacancy_trajectory").arg("7"), usage);
    assert_usage_error(example("vacancy_trajectory").args(["7", "x"]), usage);
    assert_usage_error(example("vacancy_trajectory").args(["7", "3", "1"]), usage);
}

#[test]
fn vacancy_msd_small() {
    let (code, stdout, stderr) = run(example("vacancy_msd").args(["4", "7"]));
    assert_eq!(code, 0);
    assert_eq!(
        stdout,
        "parameterization = illustrative parameters, not a validated Fe parameterization\n\
         cells = [4, 4, 4]\n\
         nu = 1e13 s^-1\n\
         Em = 0.65 eV\n\
         T = 800 K\n\
         a = 2.8665e-10 m\n\
         r = 8.038596403012e8 s^-1\n\
         T_end = 1.554997834612e-7 s\n\
         D_theory = 6.605171778304e-11 m^2/s\n\
         d_hat = 6.388416346852e-11 m^2/s\n\
         se = 3.082756353273e-11 m^2/s\n\
         CI_95 = [3.463249213257e-12, 1.243050777238e-10] m^2/s\n\
         z_score_vs_theory = -0.070312216281\n\
         relative_error = 3.281601731602e-2\n\
         runs = 4\n\
         seed_base = 7\n\
         total_fired_steps = 4004\n"
    );
    assert!(stderr.starts_with("threads = "), "stderr: {stderr}");
}

#[test]
fn vacancy_msd_bad_arguments() {
    let usage = "usage: vacancy_msd [RUNS] [SEED_BASE]";
    assert_usage_error(example("vacancy_msd").arg("1"), usage);
    assert_usage_error(example("vacancy_msd").args(["4", "x"]), usage);
    assert_usage_error(example("vacancy_msd").args(["4", "7", "1"]), usage);

    let huge = (1_u64 << 62).to_string();
    let (code, stdout, stderr) = run(example("vacancy_msd").args([&huge, "7"]));
    assert_eq!(code, 1, "stderr: {stderr}");
    assert_eq!(stdout, "");
    assert_eq!(
        stderr,
        format!("error: cannot allocate ensemble results for {huge} replicas\n")
    );
}

#[test]
fn vacancy_msd_accepts_the_largest_seed_base() {
    // Replica streams are keyed by `(seed_base, id, role)`, so no seed addition can overflow.
    let (code, stdout, _) = run(example("vacancy_msd").args(["2", &u64::MAX.to_string()]));
    assert_eq!(code, 0);
    assert!(
        stdout.contains(&format!("seed_base = {}\n", u64::MAX)),
        "{stdout}"
    );
}

/// The minimum-size run: about 6 s in debug.
#[test]
#[ignore = "full tier: e2e"]
fn fecr_diffusion_small() {
    let (code, stdout, stderr) = run(example("fecr_diffusion")
        .env("RUNS_F", "2")
        .env("RUNS", "2"));
    assert_eq!(code, 0, "stderr: {stderr}");
    assert_eq!(stdout, include_str!("data/fecr_diffusion_runs2.txt"));
}

/// Fast-tier smoke test: the binary starts and rejects unexpected CLI args or a bad `RUNS_F` / `RUNS` before any work.
#[test]
fn fecr_diffusion_bad_environment() {
    let usage = "usage: fecr_diffusion (env: RUNS_F, RUNS, ANNEAL_SWEEPS)";
    assert_usage_error(example("fecr_diffusion").arg("--help"), usage);
    assert_usage_error(example("fecr_diffusion").arg("2"), usage);
    assert_usage_error(
        example("fecr_diffusion").env("RUNS_F", "1"),
        "RUNS_F must be an integer >= 2",
    );
    assert_usage_error(
        example("fecr_diffusion")
            .env("RUNS_F", "2")
            .env("RUNS", "1"),
        "RUNS must be an integer >= 2",
    );
}

/// Fast-tier smoke test: the binary rejects a non-positive `ANNEAL_SWEEPS` before any work.
#[test]
fn fecr_diffusion_bad_anneal_sweeps() {
    assert_usage_error(
        example("fecr_diffusion").env("ANNEAL_SWEEPS", "0"),
        "ANNEAL_SWEEPS must be an integer >= 1",
    );
}

#[test]
fn fecr_diffusion_reports_anneal_allocation_error() {
    let (code, stdout, stderr) = run(example("fecr_diffusion")
        .env("RUNS_F", "2")
        .env("RUNS", "2")
        .env("ANNEAL_SWEEPS", u64::MAX.to_string()));
    assert_eq!(code, 1, "stderr: {stderr}");
    assert_eq!(stdout, "");
    assert!(
        stderr.starts_with("error: cannot allocate anneal trace"),
        "stderr: {stderr}"
    );

    let huge = (1_u64 << 62).to_string();
    for (runs_f, runs) in [(&huge[..], "2"), ("2", &huge[..])] {
        let (code_r, stdout_r, stderr_r) = run(example("fecr_diffusion")
            .env("RUNS_F", runs_f)
            .env("RUNS", runs));
        assert_eq!(code_r, 1, "stderr: {stderr_r}");
        assert_eq!(stdout_r, "");
        assert_eq!(
            stderr_r,
            format!("error: cannot allocate ensemble results for {huge} replicas\n")
        );
    }
}

#[test]
fn fecr_observables_small() {
    let (code, stdout, stderr) = run(example("fecr_observables").args(["22", "7", "2", "20"]));
    assert_eq!(code, 0, "stderr: {stderr}");
    assert_eq!(stdout, include_str!("data/fecr_observables_small.txt"));
}

#[test]
fn fecr_observables_bad_args() {
    let usage = "usage: fecr_observables <cr_count> <seed_base> <runs> <anneal_sweeps> (runs >= 2)";
    assert_usage_error(example("fecr_observables").arg("--help"), usage);
    assert_usage_error(
        example("fecr_observables").args(["22", "7", "1", "0"]),
        usage,
    );
}

/// Removes every `us_per_step=<value>` field: it is a wall-clock time and not deterministic.
/// Applied to both the output and the expected file.
fn without_wall_time(text: &str) -> String {
    text.lines()
        .map(|line| {
            let Some(start) = line.find("us_per_step=") else {
                return line.to_string();
            };
            let value = &line[start + "us_per_step=".len()..];
            let end = value
                .find(' ')
                .map_or(line.len(), |n| line.len() - value.len() + n);
            format!("{}{}", &line[..start], &line[end..])
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// About 0.05 s in debug.
#[test]
fn fecr_ris_pilot_small() {
    let (code, stdout, stderr) = run(example("fecr_ris_pilot").args([
        "--cells",
        "6",
        "6",
        "6",
        "--temperature",
        "773",
        "--k0",
        "1e-3",
        "--dpa-end",
        "0.3",
        "--capacity",
        "64",
        "--seed",
        "7",
        "--report-every-steps",
        "200",
    ]));
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stdout.contains("us_per_step="));
    assert_eq!(
        without_wall_time(&stdout),
        without_wall_time(include_str!("data/fecr_ris_pilot_small.txt"))
    );
}

#[test]
fn fecr_ris_pilot_bad_args() {
    let usage = "usage: fecr_ris_pilot --temperature K --k0 dpa_per_s --dpa-end x --capacity P --seed s [--cells nx ny nz] [--report-every-steps n]";
    assert_usage_error(
        example("fecr_ris_pilot").args([
            "--temperature",
            "773",
            "--k0",
            "1e-3",
            "--dpa-end",
            "0.3",
            "--capacity",
            "64",
        ]),
        usage,
    );
    for bad_dpa in ["inf", "-inf", "NaN"] {
        assert_usage_error(
            example("fecr_ris_pilot").args([
                "--temperature",
                "773",
                "--k0",
                "1e-3",
                "--dpa-end",
                bad_dpa,
                "--capacity",
                "64",
                "--seed",
                "7",
            ]),
            usage,
        );
    }
    for bad_temp in ["0", "-10", "NaN", "inf", "-inf"] {
        assert_usage_error(
            example("fecr_ris_pilot").args([
                "--temperature",
                bad_temp,
                "--k0",
                "1e-3",
                "--dpa-end",
                "0.3",
                "--capacity",
                "64",
                "--seed",
                "7",
            ]),
            usage,
        );
    }
    for bad_k0 in ["0", "-1e-3", "inf", "-inf", "NaN"] {
        assert_usage_error(
            example("fecr_ris_pilot").args([
                "--temperature",
                "773",
                "--k0",
                bad_k0,
                "--dpa-end",
                "0.3",
                "--capacity",
                "64",
                "--seed",
                "7",
            ]),
            usage,
        );
    }
    for bad_cap in ["0", "1"] {
        assert_usage_error(
            example("fecr_ris_pilot").args([
                "--temperature",
                "773",
                "--k0",
                "1e-3",
                "--dpa-end",
                "0.3",
                "--capacity",
                bad_cap,
                "--seed",
                "7",
            ]),
            usage,
        );
    }
    assert_usage_error(
        example("fecr_ris_pilot").args([
            "--cells",
            "0",
            "6",
            "6",
            "--temperature",
            "773",
            "--k0",
            "1e-3",
            "--dpa-end",
            "0.3",
            "--capacity",
            "64",
            "--seed",
            "7",
        ]),
        usage,
    );
    assert_usage_error(
        example("fecr_ris_pilot").args([
            "--temperature",
            "773",
            "--k0",
            "1e-3",
            "--dpa-end",
            "0.3",
            "--capacity",
            "64",
            "--seed",
            "7",
            "--report-every-steps",
            "0",
        ]),
        usage,
    );
    for repeated_bad in [
        vec![
            "--temperature",
            "bad",
            "--temperature",
            "773",
            "--k0",
            "1e-3",
            "--dpa-end",
            "0.3",
            "--capacity",
            "64",
            "--seed",
            "7",
        ],
        vec![
            "--temperature",
            "773",
            "--k0",
            "bad",
            "--k0",
            "1e-3",
            "--dpa-end",
            "0.3",
            "--capacity",
            "64",
            "--seed",
            "7",
        ],
        vec![
            "--temperature",
            "773",
            "--k0",
            "1e-3",
            "--dpa-end",
            "bad",
            "--dpa-end",
            "0.3",
            "--capacity",
            "64",
            "--seed",
            "7",
        ],
        vec![
            "--temperature",
            "773",
            "--k0",
            "1e-3",
            "--dpa-end",
            "0.3",
            "--capacity",
            "bad",
            "--capacity",
            "64",
            "--seed",
            "7",
        ],
        vec![
            "--temperature",
            "773",
            "--k0",
            "1e-3",
            "--dpa-end",
            "0.3",
            "--capacity",
            "64",
            "--seed",
            "bad",
            "--seed",
            "7",
        ],
    ] {
        assert_usage_error(example("fecr_ris_pilot").args(repeated_bad), usage);
    }
}

/// About 3.5 s in debug.
#[test]
#[ignore = "full tier: e2e"]
fn fecr_observables_martinez_small() {
    let (code, stdout, stderr) =
        run(example("fecr_observables_martinez").args(["22", "7", "2", "20"]));
    assert_eq!(code, 0, "stderr: {stderr}");
    assert_eq!(
        stdout,
        include_str!("data/fecr_observables_martinez_small.txt")
    );
}

#[test]
fn fecr_observables_martinez_bad_args() {
    let usage = "usage: fecr_observables_martinez <cr_count> <seed_base> <runs> <anneal_sweeps> (runs >= 2)";
    assert_usage_error(example("fecr_observables_martinez").arg("--help"), usage);
    assert_usage_error(
        example("fecr_observables_martinez").args(["22", "7", "1", "0"]),
        usage,
    );
}

/// About 3 s in debug.
#[test]
#[ignore = "full tier: e2e"]
fn fecr_martinez_sensitivity_small() {
    let (code, stdout, stderr) = run(example("fecr_martinez_sensitivity")
        .args(["909.1", "2", "4", "2e3", "1", "7", "all", "seconds"]));
    assert_eq!(code, 0, "stderr: {stderr}");
    assert_eq!(
        stdout,
        include_str!("data/fecr_martinez_sensitivity_small.txt")
    );
}

#[test]
fn fecr_martinez_sensitivity_bad_args() {
    let usage = "usage: fecr_martinez_sensitivity <temperature_k> <cr_count> <replicas> <jumps> [<delta_scale>=1] [<seed_base>=8000000] [<theta>=all] [<horizon>=seconds|jumps]";
    assert_usage_error(&mut example("fecr_martinez_sensitivity"), usage);
    assert_usage_error(example("fecr_martinez_sensitivity").arg("--help"), usage);
    assert_usage_error(
        example("fecr_martinez_sensitivity").args(["909.1", "2", "1", "2e3"]),
        usage,
    );
    assert_usage_error(
        example("fecr_martinez_sensitivity").args(["909.1", "2", "4", "2e3", "1", "7", "6"]),
        usage,
    );
    assert_usage_error(
        example("fecr_martinez_sensitivity").args(["909.1", "2", "4", "2e3", "1", "7", "0,0"]),
        usage,
    );
    assert_usage_error(
        example("fecr_martinez_sensitivity").args(["909.1", "2", "4", "2e3", "1", "7", "0", "x"]),
        usage,
    );

    let huge = (1_u64 << 62).to_string();
    for runtime_bad in [["909.1", "500", "4", "2e3"], ["909.1", "2", &huge, "2e3"]] {
        let (code, stdout, stderr) = run(example("fecr_martinez_sensitivity").args(runtime_bad));
        assert_eq!(code, 1, "stderr: {stderr}");
        assert_eq!(stdout, "");
        assert!(stderr.starts_with("error: "), "stderr: {stderr}");
    }
}

#[test]
fn multi_vacancy_scaling_small() {
    let (code, stdout, stderr) = run(example("multi_vacancy_scaling")
        .env("MAX_N", "4")
        .env("STEP_BUDGET", "1"));
    assert_eq!(code, 0, "stderr: {stderr}");
    let mut lines = stdout.lines();
    assert_eq!(
        lines.next(),
        Some(
            "N,M,steps,direct_median_ns,direct_min_ns,direct_max_ns,\
             incremental_median_ns,incremental_min_ns,incremental_max_ns,speedup"
        )
    );
    let rows: Vec<Vec<&str>> = lines.map(|line| line.split(',').collect()).collect();
    assert_eq!(rows.len(), 2);
    for (row, (n, m)) in rows.iter().zip([("1", "8"), ("4", "32")]) {
        assert_eq!(row[..3], [n, m, "2000"]);
        let ns: Vec<f64> = row[3..].iter().map(|v| v.parse().unwrap()).collect();
        assert_eq!(ns.len(), 7);
        assert!(ns[1] <= ns[0] && ns[0] <= ns[2], "{row:?}");
        assert!(ns[4] <= ns[3] && ns[3] <= ns[5], "{row:?}");
    }
}

#[test]
fn multi_vacancy_scaling_bad_environment() {
    let usage = "usage: multi_vacancy_scaling (env: MAX_N, STEP_BUDGET)";
    assert_usage_error(example("multi_vacancy_scaling").arg("--help"), usage);
    assert_usage_error(example("multi_vacancy_scaling").arg("4"), usage);
    assert_usage_error(
        example("multi_vacancy_scaling").env("MAX_N", "-1"),
        "MAX_N must be an integer >= 1",
    );
    assert_usage_error(
        example("multi_vacancy_scaling").env("STEP_BUDGET", "0"),
        "STEP_BUDGET must be an integer >= 1",
    );
}

fn without_wall_s(text: &str) -> String {
    text.lines()
        .filter(|line| !line.starts_with("wall_s="))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn fecr_ris_transport_small() {
    let (code, stdout, stderr) = run(example("fecr_ris_transport").args([
        "--defect",
        "dumbbell",
        "--temperature",
        "650",
        "--cr-count",
        "43",
        "--runs",
        "4",
        "--t-end",
        "5e-11",
        "--samples",
        "8",
        "--seed",
        "7",
        "--cells",
        "6",
        "6",
        "6",
    ]));
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stdout.contains("wall_s="));
    assert_eq!(
        without_wall_s(&stdout),
        without_wall_s(include_str!("data/fecr_ris_transport_small.txt"))
    );
}

#[test]
fn fecr_ris_transport_bad_args() {
    let usage = "usage: fecr_ris_transport --defect <vacancy|dumbbell> --temperature K --cr-count N --runs R --t-end s --samples K --seed S [--t-equil s] [--cells nx ny nz] [--lattice-a m] [--max-steps N] [--fit <ols|origin>]";
    assert_usage_error(&mut example("fecr_ris_transport"), usage);
    assert_usage_error(
        example("fecr_ris_transport").args([
            "--defect",
            "void",
            "--temperature",
            "650",
            "--cr-count",
            "43",
            "--runs",
            "4",
            "--t-end",
            "5e-11",
            "--samples",
            "8",
            "--seed",
            "7",
        ]),
        usage,
    );
    assert_usage_error(
        example("fecr_ris_transport").args([
            "--defect",
            "vacancy",
            "--temperature",
            "650",
            "--cr-count",
            "43",
            "--runs",
            "4",
            "--t-end",
            "5e-11",
            "--samples",
            "8",
            "--seed",
            "7",
            "--max-steps",
            "0",
        ]),
        usage,
    );

    let huge = (1_u64 << 62).to_string();
    let (code, stdout, stderr) = run(example("fecr_ris_transport").args([
        "--defect",
        "vacancy",
        "--temperature",
        "650",
        "--cr-count",
        "43",
        "--runs",
        &huge,
        "--t-end",
        "5e-11",
        "--samples",
        "8",
        "--seed",
        "7",
        "--cells",
        "6",
        "6",
        "6",
    ]));
    assert_eq!(code, 1, "stderr: {stderr}");
    assert_eq!(stdout, "");
    assert!(
        stderr.contains("cannot allocate ensemble results"),
        "stderr: {stderr}"
    );
}

fn is_segregation_fit_line(line: &str) -> bool {
    line.starts_with("phi_rel_s_cr_tot=") || line.starts_with("s_cr_tot_inf_nm=")
}

fn without_timing_and_fit(text: &str) -> String {
    text.lines()
        .filter(|line| {
            !line.starts_with("wall_s=")
                && !line.starts_with("us_per_step=")
                && !is_segregation_fit_line(line)
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn segregation_fit_lines(text: &str) -> Vec<&str> {
    text.lines()
        .filter(|line| is_segregation_fit_line(line))
        .collect()
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::time::{SystemTime, UNIX_EPOCH};

        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        for _ in 0..1024 {
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("{prefix}_{pid}_{nanos}_{seq}"));
            match std::fs::create_dir(&dir) {
                Ok(()) => return Self(dir),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => panic!("failed to create temp dir {}: {err}", dir.display()),
            }
        }
        panic!("exhausted temp dir attempts for prefix {prefix}");
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn fecr_ris_segregation_small() {
    let tmp = TempDir::new("okrates_seg_small");
    let ts_path = tmp.path().join("ts.csv");
    let prof_path = tmp.path().join("prof.csv");
    let ts_arg = ts_path.to_str().unwrap().to_string();
    let prof_arg = prof_path.to_str().unwrap().to_string();

    let (code, stdout, stderr) = run(example("fecr_ris_segregation").args([
        "--temperature",
        "773",
        "--k0",
        "1e3",
        "--cr-count",
        "43",
        "--dpa-end",
        "2e-3",
        "--capacity",
        "32",
        "--runs",
        "2",
        "--samples",
        "4",
        "--seed",
        "7",
        "--cells",
        "8",
        "6",
        "6",
        "--timeseries-out",
        &ts_arg,
        "--profile-out",
        &prof_arg,
    ]));
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stdout.contains("wall_s="));
    assert!(stdout.contains("us_per_step="));
    let expected = include_str!("data/fecr_ris_segregation_small.txt");
    assert_eq!(
        without_timing_and_fit(&stdout),
        without_timing_and_fit(expected)
    );
    // All 42 simulation observable and counter lines match bit-for-bit above; the two post-hoc
    // golden-section exponential fit values depend on platform libm exp_m1/ln rounding (~3e-8
    // relative delta observed across targets), so check keys and 1e-6 relative tolerance.
    let got = segregation_fit_lines(&stdout);
    let exp = segregation_fit_lines(expected);
    assert_eq!(got.len(), 2, "expected 2 fit lines in {stdout}");
    assert_eq!(exp.len(), 2);
    for (g_line, e_line) in got.iter().zip(&exp) {
        let (gk, gv) = g_line.split_once('=').unwrap();
        let (ek, ev) = e_line.split_once('=').unwrap();
        assert_eq!(gk, ek);
        let g: f64 = gv.parse().unwrap();
        let e: f64 = ev.parse().unwrap();
        assert!(
            ((g - e) / e).abs() <= 1e-6,
            "{gk} differs beyond 1e-6 relative: got {g}, expected {e}"
        );
    }

    let ts_csv = std::fs::read_to_string(&ts_path).unwrap();
    let ts_lines: Vec<&str> = ts_csv.lines().collect();
    assert_eq!(
        ts_lines.first().copied(),
        Some(
            "dose_dpa,c_cr_gb,c_cr_gb_se,c_cr_bulk,c_cr_bulk_se,s_cr_tot_nm,s_cr_tot_nm_se,s_cr_linear_nm,s_cr_linear_nm_se"
        )
    );
    assert_eq!(ts_lines.len(), 5);

    let prof_csv = std::fs::read_to_string(&prof_path).unwrap();
    let prof_lines: Vec<&str> = prof_csv.lines().collect();
    assert_eq!(
        prof_lines.first().copied(),
        Some("d_planes,distance_nm,c_cr_mean,c_cr_se,c_v_mean,c_v_se,c_i_mean,c_i_se")
    );
    assert_eq!(prof_lines.len(), 17);
}

#[test]
fn fecr_ris_segregation_bad_args() {
    let usage = "usage: fecr_ris_segregation --temperature K --k0 dpa_per_s (--cr-frac f | --cr-count N) --dpa-end x --capacity P --runs R --samples K --seed S [--cells nx ny nz] [--sink-plane x] [--bulk-min-planes n] [--steady-start-dpa x] [--lattice-a m] [--max-steps N] [--timeseries-out path] [--profile-out path]";
    assert_usage_error(&mut example("fecr_ris_segregation"), usage);
    assert_usage_error(
        example("fecr_ris_segregation").args([
            "--temperature",
            "773",
            "--k0",
            "1e3",
            "--cr-frac",
            "0.1",
            "--cr-count",
            "43",
            "--dpa-end",
            "2e-3",
            "--capacity",
            "32",
            "--runs",
            "2",
            "--samples",
            "4",
            "--seed",
            "7",
        ]),
        usage,
    );
    assert_usage_error(
        example("fecr_ris_segregation").args([
            "--temperature",
            "773",
            "--k0",
            "1e3",
            "--cr-frac",
            "1.5",
            "--dpa-end",
            "2e-3",
            "--capacity",
            "32",
            "--runs",
            "2",
            "--samples",
            "4",
            "--seed",
            "7",
        ]),
        usage,
    );
    assert_usage_error(
        example("fecr_ris_segregation").args([
            "--temperature",
            "773",
            "--k0",
            "1e3",
            "--cr-count",
            "43",
            "--dpa-end",
            "2e-3",
            "--steady-start-dpa",
            "2e-3",
            "--capacity",
            "32",
            "--runs",
            "2",
            "--samples",
            "4",
            "--seed",
            "7",
        ]),
        usage,
    );
    assert_usage_error(
        example("fecr_ris_segregation").args([
            "--temperature",
            "773",
            "--k0",
            "1e3",
            "--cr-count",
            "43",
            "--dpa-end",
            "2e-3",
            "--capacity",
            "32",
            "--runs",
            "2",
            "--samples",
            "4",
            "--seed",
            "7",
            "--max-steps",
            "0",
        ]),
        usage,
    );

    let tmp = TempDir::new("okrates_seg_bad_args");
    let same_path = tmp.path().join("same.csv");
    let sub_dir = tmp.path().join("sub");
    std::fs::create_dir(&sub_dir).unwrap();
    let same_arg = same_path.to_str().unwrap().to_string();
    let eq_arg = sub_dir
        .join("..")
        .join("same.csv")
        .to_str()
        .unwrap()
        .to_string();
    for second_arg in [&same_arg, &eq_arg] {
        let (code, stdout, stderr) = run(example("fecr_ris_segregation").args([
            "--temperature",
            "773",
            "--k0",
            "1e3",
            "--cr-count",
            "43",
            "--dpa-end",
            "2e-3",
            "--capacity",
            "32",
            "--runs",
            "2",
            "--samples",
            "4",
            "--seed",
            "7",
            "--timeseries-out",
            &same_arg,
            "--profile-out",
            second_arg,
        ]));
        assert_eq!(code, 1, "stderr: {stderr}");
        assert_eq!(stdout, "");
        assert!(
            stderr.contains("must refer to different paths"),
            "stderr: {stderr}"
        );
        assert!(!same_path.exists());
    }
    #[cfg(unix)]
    {
        let hl_a = tmp.path().join("hla.csv");
        let hl_b = tmp.path().join("hlb.csv");
        std::fs::write(&hl_a, "keep\n").unwrap();
        std::fs::hard_link(&hl_a, &hl_b).unwrap();
        let (code, stdout, stderr) = run(example("fecr_ris_segregation").args([
            "--temperature",
            "773",
            "--k0",
            "1e3",
            "--cr-count",
            "43",
            "--dpa-end",
            "2e-3",
            "--capacity",
            "32",
            "--runs",
            "2",
            "--samples",
            "4",
            "--seed",
            "7",
            "--timeseries-out",
            hl_a.to_str().unwrap(),
            "--profile-out",
            hl_b.to_str().unwrap(),
        ]));
        assert_eq!(code, 1, "stderr: {stderr}");
        assert_eq!(stdout, "");
        assert!(
            stderr.contains("must refer to different paths"),
            "stderr: {stderr}"
        );
        assert_eq!(std::fs::read_to_string(&hl_a).unwrap(), "keep\n");
    }
}

#[test]
fn reaction_network_small() {
    let (code, stdout, stderr) = run(example("reaction_network").args([
        "--e0",
        "10",
        "--s0",
        "40",
        "--k-bind",
        "0.02",
        "--k-unbind",
        "0.35",
        "--k-cat",
        "0.25",
        "--t-end",
        "5.0",
        "--runs",
        "8",
        "--seed",
        "42",
    ]));
    assert_eq!(code, 0, "stderr: {stderr}");
    assert_eq!(stderr, "");
    assert_eq!(
        stdout,
        "species = [E, S, ES, P]\n\
         initial = [10, 40, 0, 0] k_bind = 0.02 k_unbind = 0.35 k_cat = 0.25\n\
         t_end = 5 runs = 8 seed = 42\n\
         mean_counts = [4.500000, 29.500000, 5.500000, 5.000000]\n\
         mean_firings = [18.500000, 8.000000, 5.000000] mean_steps = 31.500000\n\
         conservation = verified\n"
    );
}

#[test]
fn reaction_network_bad_args() {
    let usage = "usage: reaction_network --e0 N --s0 N --k-bind F --k-unbind F --k-cat F --t-end F --runs R --seed S";
    assert_usage_error(&mut example("reaction_network"), usage);
    assert_usage_error(example("reaction_network").arg("--unknown"), usage);
    let base = [
        "--e0",
        "10",
        "--s0",
        "40",
        "--k-bind",
        "0.02",
        "--k-unbind",
        "0.35",
        "--k-cat",
        "0.25",
        "--t-end",
        "5.0",
        "--runs",
        "8",
        "--seed",
        "42",
    ];
    for (flag, bad_val) in [("--runs", "0"), ("--t-end", "0"), ("--t-end", "nan")] {
        let mut args = base;
        let idx = args.iter().position(|&a| a == flag).unwrap();
        args[idx + 1] = bad_val;
        assert_usage_error(example("reaction_network").args(args), usage);
    }
    let mut bad_rate = base;
    bad_rate[5] = "-0.02";
    let (code, stdout, stderr) = run(example("reaction_network").args(bad_rate));
    assert_eq!(code, 1, "stderr: {stderr}");
    assert_eq!(stdout, "");
    assert!(
        stderr.contains("rate constant"),
        "expected rate constant error on stderr, got: {stderr}"
    );

    let huge = (1_u64 << 62).to_string();
    let mut huge_runs = base;
    let runs_idx = huge_runs.iter().position(|&a| a == "--runs").unwrap();
    huge_runs[runs_idx + 1] = &huge;
    let (code_h, stdout_h, stderr_h) = run(example("reaction_network").args(huge_runs));
    assert_eq!(code_h, 1, "stderr: {stderr_h}");
    assert_eq!(stdout_h, "");
    assert_eq!(
        stderr_h,
        format!("error: cannot allocate ensemble results for {huge} replicas\n")
    );
}

#[test]
fn ionic_diffusion_small() {
    let (code, stdout, stderr) = run(example("ionic_diffusion").args([
        "--lattice",
        "fcc",
        "--cells",
        "2",
        "2",
        "2",
        "--ions",
        "8",
        "--rate",
        "1000.0",
        "--lattice-a",
        "3.6e-10",
        "--t-end",
        "5e-3",
        "--runs",
        "8",
        "--seed",
        "42",
    ]));
    assert_eq!(code, 0, "stderr: {stderr}");
    assert_eq!(stderr, "");
    assert_eq!(
        stdout,
        "lattice = fcc dim = 3 cells = [2, 2, 2] sites = 32 ions = 8 theta = 0.250000\n\
         rate = 1000 a_m = 3.6e-10 t_end = 0.005 runs = 8 seed = 42\n\
         mean_tracer_msd_m2 = 3.072937500000e-18 mean_collective_msd_m2 = 2.467462500000e-18\n\
         D_tracer_m2_s = 1.024312500000e-16 D_collective_m2_s = 8.224875000000e-17 H_R = 1.245384 mean_steps = 368.875000\n\
         invariants = verified\n"
    );
}

#[test]
fn ionic_diffusion_bad_args() {
    let usage = "usage: ionic_diffusion --lattice (sc|fcc|square2d) --cells nx ny nz --ions N --rate F --lattice-a M --t-end F --runs R --seed S";
    assert_usage_error(&mut example("ionic_diffusion"), usage);
    assert_usage_error(example("ionic_diffusion").arg("--unknown"), usage);
    let base = [
        "--lattice",
        "fcc",
        "--cells",
        "2",
        "2",
        "2",
        "--ions",
        "8",
        "--rate",
        "1000.0",
        "--lattice-a",
        "3.6e-10",
        "--t-end",
        "5e-3",
        "--runs",
        "8",
        "--seed",
        "42",
    ];
    for (flag, bad_val) in [("--lattice", "bcc"), ("--runs", "0"), ("--t-end", "0")] {
        let mut args = base;
        let idx = args.iter().position(|&a| a == flag).unwrap();
        args[idx + 1] = bad_val;
        assert_usage_error(example("ionic_diffusion").args(args), usage);
    }
    let mut bad_sq = base;
    bad_sq[1] = "square2d";
    assert_usage_error(example("ionic_diffusion").args(bad_sq), usage);

    let mut bad_rate = base;
    bad_rate[9] = "-10.0";
    let (code, stdout, stderr) = run(example("ionic_diffusion").args(bad_rate));
    assert_eq!(code, 1, "stderr: {stderr}");
    assert_eq!(stdout, "");
    assert!(stderr.contains("jump rate"), "stderr: {stderr}");

    let huge = (1_u64 << 62).to_string();
    let mut huge_runs = base;
    let runs_idx = huge_runs.iter().position(|&a| a == "--runs").unwrap();
    huge_runs[runs_idx + 1] = &huge;
    let (code_h, stdout_h, stderr_h) = run(example("ionic_diffusion").args(huge_runs));
    assert_eq!(code_h, 1, "stderr: {stderr_h}");
    assert_eq!(stdout_h, "");
    assert_eq!(
        stderr_h,
        format!("error: cannot allocate ensemble results for {huge} replicas\n")
    );
}

#[test]
fn surface_catalysis_small() {
    let (code, stdout, stderr) =
        run(example("surface_catalysis").args(["19", "4", "0.05", "4", "4", "1.0", "1.0"]));
    assert_eq!(code, 0, "stderr: {stderr}");
    assert_eq!(stderr, "");
    assert_eq!(
        stdout,
        "surface = square2d cells = [4, 4] sites = 16 T = 550 p_CO = 1 p_O2 = 1\n\
         t_end = 0.05 runs = 4 seed = 19\n\
         mean_theta_CO = 0.218750 mean_theta_O = 0.328125 mean_theta_empty = 0.453125\n\
         mean_tof_per_site_hz = 5.937500 mean_co2_events = 4.750000 mean_steps = 30.000000\n\
         conservation = verified\n"
    );

    let (code_z, stdout_z, stderr_z) =
        run(example("surface_catalysis").args(["19", "2", "0.05", "4", "4", "0.0", "0.0"]));
    assert_eq!(code_z, 0, "stderr: {stderr_z}");
    assert_eq!(stderr_z, "");
    assert_eq!(
        stdout_z,
        "surface = square2d cells = [4, 4] sites = 16 T = 550 p_CO = 0 p_O2 = 0\n\
         t_end = 0.05 runs = 2 seed = 19\n\
         mean_theta_CO = 0.000000 mean_theta_O = 0.000000 mean_theta_empty = 1.000000\n\
         mean_tof_per_site_hz = 0.000000 mean_co2_events = 0.000000 mean_steps = 0.000000\n\
         conservation = verified\n"
    );
}

#[test]
fn surface_catalysis_bad_args() {
    let usage = "usage: surface_catalysis [seed] [runs] [t_end] [nx] [ny] [p_co_bar] [p_o2_bar]";
    assert_usage_error(example("surface_catalysis").arg("bad"), usage);
    assert_usage_error(
        example("surface_catalysis").args(["19", "0", "0.05"]),
        usage,
    );
    assert_usage_error(example("surface_catalysis").args(["19", "4", "0"]), usage);
    assert_usage_error(example("surface_catalysis").args(["19", "4", "NaN"]), usage);
    assert_usage_error(
        example("surface_catalysis").args(["19", "4", "0.05", "4", "4", "1.0", "1.0", "extra"]),
        usage,
    );

    let (code_nx, stdout_nx, stderr_nx) =
        run(example("surface_catalysis").args(["19", "4", "0.05", "0", "4"]));
    assert_eq!(code_nx, 1, "stderr: {stderr_nx}");
    assert_eq!(stdout_nx, "");
    assert!(stderr_nx.starts_with("error: "), "stderr: {stderr_nx}");

    let (code_p, stdout_p, stderr_p) =
        run(example("surface_catalysis").args(["19", "4", "0.05", "4", "4", "-1.0", "1.0"]));
    assert_eq!(code_p, 1, "stderr: {stderr_p}");
    assert_eq!(stdout_p, "");
    assert!(stderr_p.contains("pressure"), "stderr: {stderr_p}");

    let huge = (1_u64 << 62).to_string();
    let (code_h, stdout_h, stderr_h) =
        run(example("surface_catalysis").args(["19", &huge, "0.05", "4", "4", "1.0", "1.0"]));
    assert_eq!(code_h, 1, "stderr: {stderr_h}");
    assert_eq!(stdout_h, "");
    assert_eq!(
        stderr_h,
        format!("error: cannot allocate ensemble results for {huge} replicas\n")
    );
}

#[test]
fn application_benchmark_small() {
    let (code, stdout, stderr) = run(example("application_benchmark").args([
        "--steps",
        "40",
        "--reps",
        "2",
        "--max-defects",
        "4",
        "--cells",
        "6",
        "6",
        "6",
        "--cr-percent",
        "10.0",
        "--temperature",
        "773",
    ]));
    assert_eq!(code, 0, "stderr: {stderr}");
    assert_eq!(stderr, "");
    for required in [
        "# application_benchmark",
        "# 1. fecr_ris_application_scaling",
        "# 2. fecr_ris_capacity_invariance",
        "# 3. fecr_ris_floor_policy_sensitivity",
        "# 4. cross_template_application_throughput",
        "all_parity = PARITY_OK",
    ] {
        assert!(
            stdout.contains(required),
            "missing {required:?} in:\n{stdout}"
        );
    }
    for cap in ["4,", "8,", "16,", "64,"] {
        assert!(
            stdout.contains(&format!("\n{cap}")),
            "missing capacity row {cap} in:\n{stdout}"
        );
    }
    assert!(stdout.contains("symmetric_floor,40,"));
    assert!(stdout.contains("unfloored,40,"));
    assert!(stdout.contains("reaction_network_mm,"));
    assert!(stdout.contains("lattice_hopping_fcc,"));
    assert!(stdout.contains("lattice_gas_co_ox,"));
    assert!(!stdout.contains("MISMATCH"));
    assert!(!stdout.contains(",false"));
}

#[test]
fn application_benchmark_bad_args() {
    let usage = "usage: application_benchmark [--steps <N>] [--reps <R>] [--max-defects <D>] [--cells <nx> <ny> <nz>] [--cr-percent <pct>] [--temperature <K>]";
    for bad in [
        vec!["--unknown"],
        vec!["--steps", "0"],
        vec!["--reps", "0"],
        vec!["--max-defects", "0"],
        vec!["--cells", "0", "6", "6"],
        vec!["--cr-percent", "105.0"],
        vec!["--temperature", "-10"],
    ] {
        assert_usage_error(example("application_benchmark").args(bad), usage);
    }

    let (code, stdout, stderr) = run(example("application_benchmark").args([
        "--steps",
        "10",
        "--reps",
        "1",
        "--max-defects",
        "1",
        "--cells",
        "4",
        "4",
        "4",
    ]));
    assert_eq!(code, 1, "stderr: {stderr}");
    assert_eq!(stdout, "");
    assert!(stderr.contains("error: "), "stderr: {stderr}");
}

#[test]
fn fecr_snapshot_small() {
    let args = ["43", "7", "2", "1", "4", "2", "773"];
    let (code, stdout, stderr) = run(example("fecr_snapshot").args(args));
    assert_eq!(code, 0, "stderr: {stderr}");
    assert_eq!(stderr, "");
    let (_, stdout_repeat, _) = run(example("fecr_snapshot").args(args));
    assert_eq!(stdout, stdout_repeat);

    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 5 * 434);

    let expected_meta = [
        ("anneal", "0", 0.0_f64, "0 0 0"),
        ("anneal", "1", 0.0, "0 0 0"),
        ("anneal", "2", 0.0, "0 0 0"),
        (
            "diffusion",
            "2",
            1.767_729_520_251_816_3e-10,
            "2.855 -2.855 2.855",
        ),
        (
            "diffusion",
            "4",
            1.925_844_287_180_948e-10,
            "2.855 -2.855 2.855",
        ),
    ];
    let mut frames_atoms: Vec<Vec<&str>> = Vec::with_capacity(5);
    for (idx, &(exp_stage, exp_step, exp_time, exp_disp)) in expected_meta.iter().enumerate() {
        let base = idx * 434;
        assert_eq!(lines[base], "432");
        let header = lines[base + 1];
        assert!(header.starts_with(
            "Lattice=\"17.13 0 0 0 17.13 0 0 0 17.13\" Properties=species:S:1:pos:R:3 pbc=\"T T T\" "
        ));
        assert!(header.contains(&format!("Stage={exp_stage} Step={exp_step} Time=")));
        assert!(header.ends_with(&format!("VacancyDisp=\"{exp_disp}\"")));
        let time_str = header
            .split("Time=")
            .nth(1)
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap();
        let t: f64 = time_str.parse().unwrap();
        if exp_time == 0.0 {
            assert_eq!(t, 0.0);
        } else {
            assert!(
                ((t - exp_time) / exp_time).abs() <= 1e-12,
                "t={t} vs {exp_time}"
            );
        }

        let atoms = &lines[base + 2..base + 434];
        let mut fe = 0_usize;
        let mut cr = 0_usize;
        let mut vac = 0_usize;
        for &atom_line in atoms {
            let mut parts = atom_line.split_whitespace();
            match parts.next().unwrap() {
                "Fe" => fe += 1,
                "Cr" => cr += 1,
                "V" => vac += 1,
                other => panic!("unexpected species {other}"),
            }
            for _ in 0..3 {
                let c: f64 = parts.next().unwrap().parse().unwrap();
                assert!((0.0..17.13).contains(&c), "coord out of cell: {c}");
            }
            assert!(parts.next().is_none());
        }
        assert_eq!((fe, cr, vac), (388, 43, 1));
        frames_atoms.push(atoms.to_vec());
    }
    assert_ne!(frames_atoms[0], frames_atoms[2]);
    assert_ne!(frames_atoms[2], frames_atoms[3]);
}

#[test]
fn fecr_snapshot_bad_args() {
    let usage = "usage: fecr_snapshot <cr_count> <seed> <anneal_sweeps> <sweeps_per_frame> <jumps> <jumps_per_frame> <temperature_k>";
    assert_usage_error(&mut example("fecr_snapshot"), usage);
    assert_usage_error(
        example("fecr_snapshot").args(["43", "7", "2", "1", "4", "2"]),
        usage,
    );
    assert_usage_error(
        example("fecr_snapshot").args(["43", "7", "2", "1", "4", "2", "773", "extra"]),
        usage,
    );
    assert_usage_error(
        example("fecr_snapshot").args(["43", "7", "2", "0", "4", "2", "773"]),
        usage,
    );
    assert_usage_error(
        example("fecr_snapshot").args(["43", "7", "2", "1", "4", "0", "773"]),
        usage,
    );
    assert_usage_error(
        example("fecr_snapshot").args(["bad", "7", "2", "1", "4", "2", "773"]),
        usage,
    );

    for bad_runtime in [
        ["432", "7", "2", "1", "4", "2", "773"],
        ["43", "7", "2", "1", "4", "2", "-10"],
    ] {
        let (code, stdout, stderr) = run(example("fecr_snapshot").args(bad_runtime));
        assert_eq!(code, 1, "stderr: {stderr}");
        assert_eq!(stdout, "");
        assert!(stderr.starts_with("error: "), "stderr: {stderr}");
    }
}

#[test]
fn first_simulation_output() {
    let (code, stdout, stderr) = run(&mut example("first_simulation"));
    assert_eq!(code, 0, "stderr: {stderr}");
    let value = |key: &str| -> &str {
        stdout
            .lines()
            .find_map(|line| line.strip_prefix(key))
            .unwrap_or_else(|| panic!("missing {key} in {stdout}"))
    };
    let number = |key: &str| value(key).parse::<f64>().expect("a float");
    assert_eq!(stdout.lines().count(), 7);
    assert_eq!(value("replicas="), "200");
    assert_eq!(value("jumps="), "1000");
    let rate = okrates_models::vacancy::jump_rate(1e13, 0.65, 800.0).expect("valid parameters");
    assert_eq!(number("rate=").to_bits(), rate.to_bits());
    let a = 2.8665e-10_f64;
    assert_eq!(number("d_exact=").to_bits(), (rate * a * a).to_bits());
    assert!(number("se=") > 0.0);
    assert!(number("z=").abs() < 3.0, "z = {}", number("z="));
}
