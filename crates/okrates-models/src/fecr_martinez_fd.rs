//! Central finite-difference sensitivities of the Fe–Cr tracer diffusivities to the Martínez
//! 2012 migration parameters (`docs/e4-spec.md`, amendment 1).
//!
//! The parameter vector is θ = (DH0_FE, DH2_CR, DH0_CR, DH2_FE in eV, ln ν_Fe, ln ν_Cr), the
//! order of [`Martinez2012::ln_rate_derivatives`]. For each θ_i the R-0008 setup (6×6×6 cells,
//! pre-anneal, `origin_slope` fit on `k_count` samples, unit lattice parameter) is run at
//! θ_i + δ and θ_i − δ with the same replica seeds (common random numbers), and
//! `∂ln R/∂θ_i ≈ [ln R(+) − ln R(−)] / (2δ)` is formed for `R` in {D*_Fe, D*_Cr, D*_Cr/D*_Fe},
//! each a ratio of replica means. The standard error is a delete-1 jackknife over replicas of
//! the whole expression: replica `r` is removed from the + and − runs together.

use crate::bcc::BccLattice;
use crate::fecr::{FeCrError, FeCrModel};
use crate::fecr_diffusion::{TransportError, run_composition};
use crate::fecr_martinez::{MIGRATION_PARAMETER_COUNT, Martinez2012, params};
use crate::vacancy::BOLTZMANN_EV_PER_K;

/// R-0008 cell count (432 sites, one vacancy).
pub const CELLS: [usize; 3] = [6, 6, 6];

/// Names of θ in order.
pub const THETA_NAMES: [&str; MIGRATION_PARAMETER_COUNT] = [
    "DH0_FE", "DH2_CR", "DH0_CR", "DH2_FE", "ln_nu_Fe", "ln_nu_Cr",
];

/// Default step sizes: 0.05 eV for the four enthalpies, 0.5 for the two ln ν.
pub const DEFAULT_DELTA: [f64; MIGRATION_PARAMETER_COUNT] = [0.05, 0.05, 0.05, 0.05, 0.5, 0.5];

/// Names of the three observables `R` in the order of [`FdResult::estimates`].
pub const OBSERVABLE_NAMES: [&str; 3] = ["D_Fe", "D_Cr", "D_Cr/D_Fe"];

/// Migration parameters: enthalpies `[DH0_FE, DH2_CR, DH0_CR, DH2_FE]` (eV) and `[ν_Fe, ν_Cr]` (s⁻¹).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Theta {
    pub dh: [f64; 4],
    pub nu: [f64; 2],
}

impl Theta {
    /// The M12 values.
    pub fn m12() -> Self {
        Self {
            dh: [
                params::DH0_FE,
                params::DH2_CR,
                params::DH0_CR,
                params::DH2_FE,
            ],
            nu: [params::NU_FE, params::NU_CR],
        }
    }

    /// θ with component `i` shifted by `h` (eV for `i < 4`, in ln ν for `i >= 4`).
    ///
    /// # Panics
    ///
    /// If `i >= MIGRATION_PARAMETER_COUNT`.
    pub fn shifted(mut self, i: usize, h: f64) -> Self {
        match i {
            0..4 => self.dh[i] += h,
            4..MIGRATION_PARAMETER_COUNT => self.nu[i - 4] *= h.exp(),
            _ => panic!("parameter index {i} out of range"),
        }
        self
    }

    /// Single-vacancy pure-Fe jump rate `Γ0 = ν_Fe e^{DS_MIG} e^{−DH0_FE/kT}`.
    pub fn gamma0(&self, temperature_k: f64) -> f64 {
        self.nu[0]
            * params::DS_MIG.exp()
            * (-self.dh[0] / (BOLTZMANN_EV_PER_K * temperature_k)).exp()
    }

    /// M12 energetics refitted to this θ.
    pub fn energetics(&self, temperature_k: f64) -> Result<Martinez2012, TransportError> {
        Ok(
            Martinez2012::with_attempt_frequencies(temperature_k, self.nu[0], self.nu[1])?
                .with_migration_enthalpies(self.dh)?,
        )
    }
}

/// How the end time of a shifted run is chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Horizon {
    /// `t_end = jumps / (8 Γ0(M12))` seconds for every run (what the physics needs).
    BaseSeconds,
    /// `t_end = jumps / (8 Γ0(θ shifted))`: a fixed number of jumps per run, for the exact check F1.
    Jumps,
}

/// Setup shared by all runs of one finite-difference evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FdConfig {
    pub temperature_k: f64,
    pub cr_count: usize,
    pub replicas: u64,
    /// Nominal jumps per replica: `t_end = jumps / (8 Γ0)`.
    pub jumps: f64,
    pub seed_base: u64,
    pub anneal_sweeps: u64,
    pub k_count: usize,
    pub horizon: Horizon,
}

impl FdConfig {
    /// R-0008 setup: 6×6×6 cells, 200 anneal sweeps, 20 samples, seconds horizon.
    pub fn r0008(
        temperature_k: f64,
        cr_count: usize,
        replicas: u64,
        jumps: f64,
        seed_base: u64,
    ) -> Self {
        Self {
            temperature_k,
            cr_count,
            replicas,
            jumps,
            seed_base,
            anneal_sweeps: 200,
            k_count: 20,
            horizon: Horizon::BaseSeconds,
        }
    }
}

/// Per-replica tracer diffusivities (`a = 1`) of one run.
#[derive(Clone, Debug, PartialEq)]
pub struct ShiftedRun {
    pub d_fe: Vec<f64>,
    pub d_cr: Vec<f64>,
    /// Candidate barrier evaluations with `raw < max(0, ΔE)` over the whole run.
    pub floored: u64,
    pub t_end: f64,
}

/// Runs the ensemble at `theta` with the replica seeds of `config`.
pub fn run_shifted(config: &FdConfig, theta: &Theta) -> Result<ShiftedRun, TransportError> {
    let base = Theta::m12();
    let t_end = match config.horizon {
        Horizon::BaseSeconds => config.jumps / (8.0 * base.gamma0(config.temperature_k)),
        Horizon::Jumps => config.jumps / (8.0 * theta.gamma0(config.temperature_k)),
    };
    let energetics = theta.energetics(config.temperature_k)?;
    let model = FeCrModel::new(
        BccLattice::new(CELLS).expect("6x6x6 is a valid lattice"),
        energetics.clone(),
        theta.nu[0],
        config.temperature_k,
    )?;
    let replicas = run_composition(
        &model,
        config.cr_count,
        config.seed_base,
        config.replicas,
        t_end,
        config.k_count,
        1.0,
        config.anneal_sweeps,
    )?;
    Ok(ShiftedRun {
        d_fe: replicas.iter().map(|r| r.estimate.tracer[0]).collect(),
        d_cr: replicas.iter().map(|r| r.estimate.tracer[1]).collect(),
        floored: energetics.barrier_floor_evaluations(),
        t_end,
    })
}

/// A finite-difference estimate and its jackknife standard error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fd {
    pub value: f64,
    pub se: f64,
}

/// `[ln(Σnum₊/Σden₊) − ln(Σnum₋/Σden₋)] / (2δ)` with the delete-1 jackknife SE over replicas,
/// where replica `r` of the + and − runs is deleted together. Ratio of means, so for `den = 1`
/// it is the plain mean. Returns NaN (value and SE) if `delta` is not finite and positive, the
/// inputs differ in length, hold fewer than two replicas, any of the four means, over all
/// replicas or over any delete-1 subset, is not positive and finite, or the estimate or its SE
/// is not finite.
pub fn paired_fd_ln_ratio(
    num_plus: &[f64],
    den_plus: &[f64],
    num_minus: &[f64],
    den_minus: &[f64],
    delta: f64,
) -> Fd {
    let n = num_plus.len();
    let nan = Fd {
        value: f64::NAN,
        se: f64::NAN,
    };
    if !delta.is_finite()
        || delta <= 0.0
        || n < 2
        || [den_plus.len(), num_minus.len(), den_minus.len()] != [n; 3]
    {
        return nan;
    }
    let sum = |x: &[f64]| x.iter().sum::<f64>();
    let totals = [sum(num_plus), sum(den_plus), sum(num_minus), sum(den_minus)];
    let valid = |t: &[f64; 4]| {
        t.iter().all(|x| x.is_finite() && *x > 0.0)
            && [t[0] / t[1], t[2] / t[3]]
                .iter()
                .all(|x| x.is_finite() && *x > 0.0)
    };
    let fd = |t: [f64; 4]| ((t[0] / t[1]).ln() - (t[2] / t[3]).ln()) / (2.0 * delta);
    let subsets: Vec<[f64; 4]> = (0..n)
        .map(|r| {
            [
                totals[0] - num_plus[r],
                totals[1] - den_plus[r],
                totals[2] - num_minus[r],
                totals[3] - den_minus[r],
            ]
        })
        .collect();
    if !valid(&totals) || !subsets.iter().all(valid) {
        return nan;
    }
    let value = fd(totals);
    let loo: Vec<f64> = subsets.into_iter().map(fd).collect();
    let mean = sum(&loo) / n as f64;
    let spread: f64 = loo.iter().map(|x| (x - mean).powi(2)).sum();
    let se = ((n - 1) as f64 / n as f64 * spread).sqrt();
    if !value.is_finite() || !se.is_finite() {
        return nan;
    }
    Fd { value, se }
}

/// Estimates of `∂ln R/∂θ_i` for `R` in [`OBSERVABLE_NAMES`] (D*_Cr terms are NaN without Cr).
pub fn paired_fd(plus: &ShiftedRun, minus: &ShiftedRun, delta: f64) -> [Fd; 3] {
    let ones = vec![1.0; plus.d_fe.len()];
    [
        paired_fd_ln_ratio(&plus.d_fe, &ones, &minus.d_fe, &ones, delta),
        paired_fd_ln_ratio(&plus.d_cr, &ones, &minus.d_cr, &ones, delta),
        paired_fd_ln_ratio(&plus.d_cr, &plus.d_fe, &minus.d_cr, &minus.d_fe, delta),
    ]
}

/// Result of one central difference.
#[derive(Clone, Debug, PartialEq)]
pub struct FdResult {
    pub theta_index: usize,
    pub delta: f64,
    pub estimates: [Fd; 3],
    pub plus: ShiftedRun,
    pub minus: ShiftedRun,
}

/// Central finite difference in θ_`theta_index` with step `delta`, + and − runs on the same seeds.
///
/// # Errors
///
/// Before any run: [`FeCrError::ParameterIndex`] if `theta_index >= MIGRATION_PARAMETER_COUNT`,
/// [`FeCrError::FiniteDifferenceStep`] if `delta` is not finite and positive, and
/// [`TransportError::InsufficientReplicas`] if `config.replicas < 2`.
pub fn fd_sensitivity(
    config: &FdConfig,
    theta_index: usize,
    delta: f64,
) -> Result<FdResult, TransportError> {
    if theta_index >= MIGRATION_PARAMETER_COUNT {
        return Err(FeCrError::ParameterIndex(theta_index).into());
    }
    if !delta.is_finite() || delta <= 0.0 {
        return Err(FeCrError::FiniteDifferenceStep(delta).into());
    }
    if config.replicas < 2 {
        return Err(TransportError::InsufficientReplicas(config.replicas));
    }
    let base = Theta::m12();
    let plus = run_shifted(config, &base.shifted(theta_index, delta))?;
    let minus = run_shifted(config, &base.shifted(theta_index, -delta))?;
    Ok(FdResult {
        theta_index,
        delta,
        estimates: paired_fd(&plus, &minus, delta),
        plus,
        minus,
    })
}
