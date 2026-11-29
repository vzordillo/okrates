//! Transport observables and statistical estimators for the single-vacancy Fe–Cr model.
//!
//! Tracer coefficients are `D*_a = slope(Sum_a |dr|^2 / N_a) / 6`, vacancy diffusivity
//! is `D_v = slope(|dR_v|^2) / 6`, and collective Onsager-related coefficients per vacancy
//! (`Lambda = L k_B T Omega / c_v`, `c_v = 1/N`) are `Lambda_ab = slope(dR_a . dR_b) / 6`.
//! The correlation factor `f = N_atoms * mean(D*_all) / mean(D_v)` is estimated as a ratio
//! of ensemble means with delete-1 jackknife standard error (Quenouille, *J. R. Stat. Soc. B*
//! **11**, 68–84 (1949), doi:10.1111/j.2517-6161.1949.tb00023.x; Quenouille, *Biometrika* **43**,
//! 353–360 (1956), doi:10.1093/biomet/43.3-4.353; Tukey, *Ann. Math. Stat.* **29**, 614 (1958)).
//! For pure BCC vacancy-mediated self-diffusion with equivalent nearest-neighbor jumps on an
//! infinite lattice, the geometric correlation factor is `f_0 = 0.72722` (Compaan and Haven,
//! *Trans. Faraday Soc.* **52**, 786–801 (1956), doi:10.1039/TF9565200786); species-dependent
//! Fe–Cr jump barriers shift the effective alloy correlation factor away from `f_0`.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;

use okrates_core::{
    AbsorptionPolicy, Checkpointable, GridError, Observe, SampleGrid, SampledTrajectory,
    SamplingError, Simulation, StreamRole, run_ensemble, sample_trajectory_with,
};
use okrates_schema::{Conditions, EstimatorSpec, RngPolicy, RunManifest};

use crate::fecr::{Energetics, FeCrError, FeCrModel, FeCrState, Species};
use crate::fecr_anneal::KawasakiAnnealer;

/// Linear regression estimator for extracting diffusivities from trajectory displacements.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FitMethod {
    #[default]
    WindowedOls,
    OriginSlope,
}

impl FitMethod {
    pub fn name(self) -> &'static str {
        match self {
            Self::WindowedOls => "windowed_ols",
            Self::OriginSlope => "origin_slope",
        }
    }
}

/// Time window `[t_equil, t_end]` (s), sample count, `lattice_parameter`, and slope estimator for Fe–Cr transport.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransportConfig {
    pub t_equil: f64,
    pub t_end: f64,
    pub sample_count: usize,
    pub lattice_parameter: f64,
    pub fit_method: FitMethod,
    pub max_steps: Option<u64>,
}

impl TransportConfig {
    pub fn windowed(t_equil: f64, t_end: f64, sample_count: usize, lattice_parameter: f64) -> Self {
        Self {
            t_equil,
            t_end,
            sample_count,
            lattice_parameter,
            fit_method: FitMethod::WindowedOls,
            max_steps: None,
        }
    }

    pub fn from_origin(t_end: f64, sample_count: usize, lattice_parameter: f64) -> Self {
        Self {
            t_equil: 0.0,
            t_end,
            sample_count,
            lattice_parameter,
            fit_method: FitMethod::OriginSlope,
            max_steps: None,
        }
    }
}

/// Configuration, allocation, model, or trajectory-sampling failure in Fe–Cr transport runs.
#[derive(Debug)]
pub enum TransportError {
    Model(FeCrError),
    InvalidLatticeParameter(f64),
    InsufficientSamples {
        fit_method: FitMethod,
        sample_count: usize,
    },
    InsufficientReplicas(u64),
    Sampling(SamplingError<FeCrError>),
}

impl fmt::Display for TransportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Model(err) => write!(f, "{err}"),
            Self::InvalidLatticeParameter(a) => {
                write!(f, "lattice_parameter must be finite and positive, got {a}")
            }
            Self::InsufficientSamples {
                fit_method,
                sample_count,
            } => write!(
                f,
                "fit method {} requires more samples than {sample_count}",
                fit_method.name()
            ),
            Self::InsufficientReplicas(runs) => {
                write!(
                    f,
                    "ensemble summary requires at least 2 replicas, got {runs}"
                )
            }
            Self::Sampling(err) => write!(f, "{err}"),
        }
    }
}

impl Error for TransportError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Model(err) => Some(err),
            Self::Sampling(err) => Some(err),
            Self::InvalidLatticeParameter(_)
            | Self::InsufficientSamples { .. }
            | Self::InsufficientReplicas(_) => None,
        }
    }
}

impl From<FeCrError> for TransportError {
    fn from(err: FeCrError) -> Self {
        Self::Model(err)
    }
}

impl From<SamplingError<FeCrError>> for TransportError {
    fn from(err: SamplingError<FeCrError>) -> Self {
        Self::Sampling(err)
    }
}

impl From<GridError> for TransportError {
    fn from(err: GridError) -> Self {
        Self::Sampling(SamplingError::Grid(err))
    }
}

/// Squared and collective dot-product displacements in `lattice_parameter^2` units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Observables {
    pub tracer: [f64; 2],
    pub tracer_all: f64,
    /// `[dR_Fe.dR_Fe, dR_Fe.dR_Cr, dR_Cr.dR_Cr]`.
    pub collective: [f64; 3],
    pub s: f64,
    pub vacancy: f64,
}

fn dot(a: [i128; 3], b: [i128; 3]) -> f64 {
    (0..3).map(|axis| (a[axis] as f64) * (b[axis] as f64)).sum()
}

fn validate_lattice_parameter(lattice_parameter: f64) -> Result<(), TransportError> {
    let half = 0.5 * lattice_parameter;
    let scale = half * half;
    if !lattice_parameter.is_finite()
        || lattice_parameter <= 0.0
        || !scale.is_finite()
        || scale == 0.0
    {
        return Err(TransportError::InvalidLatticeParameter(lattice_parameter));
    }
    Ok(())
}

fn check_sample_allocation(sample_count: usize) -> Result<(), FeCrError> {
    let mut probe = Vec::<Observables>::new();
    probe
        .try_reserve_exact(sample_count)
        .map_err(|_| FeCrError::SampleAllocation(sample_count))
}

/// Evaluates tracer, collective, and vacancy squared displacements in `lattice_parameter^2` units.
pub fn observables(state: &FeCrState, lattice_parameter: f64) -> Observables {
    let half = 0.5 * lattice_parameter;
    let scale = half * half;
    let [n_fe, n_cr, _] = state.counts();
    let sum_fe = state.tracer_squared_sum(Species::Fe);
    let sum_cr = state.tracer_squared_sum(Species::Cr);
    let per_atom = |sum: f64, count: usize| {
        if count == 0 {
            0.0
        } else {
            sum / count as f64 * scale
        }
    };
    let n_atoms = n_fe + n_cr;
    let r_fe = state.collective_displacement(Species::Fe);
    let r_cr = state.collective_displacement(Species::Cr);
    let vac = state.vacancy_displacement().map(i128::from);
    Observables {
        tracer: [per_atom(sum_fe, n_fe), per_atom(sum_cr, n_cr)],
        tracer_all: per_atom(sum_fe + sum_cr, n_atoms),
        collective: [
            dot(r_fe, r_fe) * scale,
            dot(r_fe, r_cr) * scale,
            dot(r_cr, r_cr) * scale,
        ],
        s: (sum_fe + sum_cr) * scale,
        vacancy: dot(vac, vac) * scale,
    }
}

/// Records [`observables`] at a fixed lattice parameter.
///
/// A named type rather than a closure: `|_, state| observables(state, a)` in a function generic over
/// `E` hits a rustc 1.100.0 release-codegen ICE (see `okrates_core::sample_trajectory_with`).
struct ObservablesAt {
    lattice_parameter: f64,
}

impl<E: Energetics> Observe<FeCrModel<E>, Observables> for ObservablesAt {
    fn observe(&mut self, _model: &FeCrModel<E>, state: &FeCrState) -> Observables {
        observables(state, self.lattice_parameter)
    }
}

/// Lazily samples [`observables`] on `grid` without evaluating displacements on intermediate jumps
/// (mid-trajectory errors such as `MaxStepsExceeded` leave `sim` at the last completed jump).
pub fn sample_fecr_run<E: Energetics>(
    sim: &mut Simulation<FeCrModel<E>>,
    grid: &SampleGrid,
    lattice_parameter: f64,
    max_steps: Option<u64>,
) -> Result<SampledTrajectory<Observables>, TransportError> {
    validate_lattice_parameter(lattice_parameter)?;
    Ok(sample_trajectory_with(
        sim,
        grid,
        max_steps,
        AbsorptionPolicy::Error,
        ObservablesAt { lattice_parameter },
    )?)
}

/// Samples [`observables`] at `t_k = k * t_end / k_count` (`k = 1..=k_count`), returning `(times, samples, fired_steps)`.
pub fn sample_run<E: Energetics>(
    model: FeCrModel<E>,
    state: FeCrState,
    seed: u64,
    t_end: f64,
    k_count: usize,
    lattice_parameter: f64,
) -> Result<(Vec<f64>, Vec<Observables>, u64), TransportError> {
    validate_lattice_parameter(lattice_parameter)?;
    check_sample_allocation(k_count)?;
    let grid = SampleGrid::from_origin(t_end, k_count)?;
    let mut sim = Simulation::new(model, state, seed);
    let traj = sample_fecr_run(&mut sim, &grid, lattice_parameter, None)?;
    Ok((traj.times, traj.values, traj.fired_steps))
}

fn frexp_f64(x: f64) -> (f64, i32) {
    const EXP_MASK: u64 = 0x7ff_u64 << 52;
    const HALF_EXP: u64 = 1022_u64 << 52;
    const TWO_POW_54: f64 = (1_u64 << 54) as f64;

    if x == 0.0 || !x.is_finite() {
        return (x, 0);
    }
    let bits = x.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    if biased == 0 {
        let norm_bits = (x * TWO_POW_54).to_bits();
        let norm_biased = ((norm_bits >> 52) & 0x7ff) as i32;
        let mant = f64::from_bits((norm_bits & !EXP_MASK) | HALF_EXP);
        (mant, norm_biased - 1022 - 54)
    } else {
        let mant = f64::from_bits((bits & !EXP_MASK) | HALF_EXP);
        (mant, biased - 1022)
    }
}

fn ldexp_f64(x: f64, exp: i32) -> f64 {
    const EXP_MASK: u64 = 0x7ff_u64 << 52;

    if x == 0.0 || !x.is_finite() {
        return x;
    }
    let (m, e_x) = frexp_f64(x);
    let total_exp = e_x.saturating_add(exp);
    if total_exp > 1024 {
        return f64::INFINITY.copysign(m);
    }
    if total_exp < -1074 {
        return 0.0_f64.copysign(m);
    }
    if total_exp >= -1021 {
        let biased = (total_exp + 1022) as u64;
        f64::from_bits((m.to_bits() & !EXP_MASK) | (biased << 52))
    } else {
        let biased = (total_exp + 54 + 1022) as u64;
        let shifted = f64::from_bits((m.to_bits() & !EXP_MASK) | (biased << 52));
        shifted * f64::from_bits(969_u64 << 52)
    }
}

#[inline]
fn two_sum_f64(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let a_prime = s - b;
    let b_prime = s - a_prime;
    (s, (a - a_prime) + (b - b_prime))
}

#[inline]
fn two_prod_f64(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    (p, a.mul_add(b, -p))
}

/// Radix-2 scaled double-double `(hi + lo) * 2^exp` for overflow/underflow-immune fallback regression.
#[derive(Clone, Copy, Debug)]
struct ScaledDd {
    hi: f64,
    lo: f64,
    exp: i32,
}

impl ScaledDd {
    const ZERO: Self = Self {
        hi: 0.0,
        lo: 0.0,
        exp: 0,
    };

    fn from_f64(x: f64) -> Self {
        if x == 0.0 {
            Self::ZERO
        } else {
            let (hi, exp) = frexp_f64(x);
            Self { hi, lo: 0.0, exp }
        }
    }

    fn normalize(hi: f64, lo: f64, exp: i32) -> Self {
        let (s, e) = two_sum_f64(hi, lo);
        if s == 0.0 {
            return Self::ZERO;
        }
        let (m_hi, de) = frexp_f64(s);
        let m_lo = ldexp_f64(e, -de);
        Self {
            hi: m_hi,
            lo: m_lo,
            exp: exp.saturating_add(de),
        }
    }

    fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
            exp: self.exp,
        }
    }

    fn add(self, rhs: Self) -> Self {
        if self.hi == 0.0 {
            return rhs;
        }
        if rhs.hi == 0.0 {
            return self;
        }
        let (a, b) = if self.exp > rhs.exp || (self.exp == rhs.exp && self.hi.abs() >= rhs.hi.abs())
        {
            (self, rhs)
        } else {
            (rhs, self)
        };
        let shift = a.exp.saturating_sub(b.exp);
        if shift > 110 {
            return a;
        }
        let b_hi = ldexp_f64(b.hi, -shift);
        let b_lo = ldexp_f64(b.lo, -shift);
        let (s1, e1) = two_sum_f64(a.hi, b_hi);
        let (s2, e2) = two_sum_f64(a.lo, b_lo);
        let (c_hi, c_lo) = two_sum_f64(s1, e1 + s2);
        let (c_hi, c_lo) = two_sum_f64(c_hi, c_lo + e2);
        Self::normalize(c_hi, c_lo, a.exp)
    }

    fn sub(self, rhs: Self) -> Self {
        self.add(rhs.neg())
    }

    fn mul(self, rhs: Self) -> Self {
        if self.hi == 0.0 || rhs.hi == 0.0 {
            return Self::ZERO;
        }
        let (p, e) = two_prod_f64(self.hi, rhs.hi);
        let (hi, lo) = two_sum_f64(p, e + self.hi * rhs.lo + self.lo * rhs.hi);
        Self::normalize(hi, lo, self.exp.saturating_add(rhs.exp))
    }

    fn sum_sorted(mut terms: Vec<Self>) -> Self {
        terms.retain(|t| t.hi != 0.0);
        terms.sort_by(|a, b| {
            b.exp
                .cmp(&a.exp)
                .then_with(|| b.hi.abs().total_cmp(&a.hi.abs()))
        });
        terms.into_iter().fold(Self::ZERO, Self::add)
    }

    fn div_to_f64(self, den: Self) -> f64 {
        if den.hi == 0.0 {
            return f64::NAN;
        }
        if self.hi == 0.0 {
            return 0.0;
        }
        let q1 = self.hi / den.hi;
        let (p, e) = two_prod_f64(q1, den.hi);
        let rem = ((self.hi - p) - e) + self.lo - q1 * den.lo;
        let q = q1 + rem / (den.hi + den.lo);
        ldexp_f64(q, self.exp.saturating_sub(den.exp))
    }
}

/// Through-origin slope `Sum(t_i v_i) / Sum(t_i^2)` (`NaN` on empty or mismatched slices).
pub fn origin_slope(times: &[f64], values: &[f64]) -> f64 {
    if times.is_empty() || times.len() != values.len() {
        return f64::NAN;
    }
    let mut num = 0.0_f64;
    let mut abs_num = 0.0_f64;
    let mut subnormal_prod = false;
    for (&t, &v) in times.iter().zip(values) {
        let p = t * v;
        if t != 0.0 && v != 0.0 && p.abs() < f64::MIN_POSITIVE {
            subnormal_prod = true;
        }
        num += p;
        abs_num += p.abs();
    }
    let den: f64 = times.iter().map(|t| t * t).sum();
    if !subnormal_prod
        && num.is_finite()
        && abs_num.is_finite()
        && den.is_finite()
        && den >= 1e-290
        && ((num.abs() >= 1e-290 && num.abs() > 1e-12 * abs_num)
            || times
                .iter()
                .zip(values)
                .all(|(&t, &v)| t == 0.0 || v == 0.0))
    {
        return num / den;
    }
    if times.iter().any(|t| !t.is_finite()) || values.iter().any(|v| !v.is_finite()) {
        return f64::NAN;
    }
    let mut num_terms = Vec::with_capacity(times.len());
    let mut den_terms = Vec::with_capacity(times.len());
    for (&t, &v) in times.iter().zip(values) {
        if t == 0.0 {
            continue;
        }
        let t_dd = ScaledDd::from_f64(t);
        den_terms.push(t_dd.mul(t_dd));
        if v != 0.0 {
            num_terms.push(t_dd.mul(ScaledDd::from_f64(v)));
        }
    }
    let den_dd = ScaledDd::sum_sorted(den_terms);
    if den_dd.hi == 0.0 {
        return f64::NAN;
    }
    ScaledDd::sum_sorted(num_terms).div_to_f64(den_dd)
}

/// Ordinary least-squares slope with free intercept (`NaN` if `< 2` points or mismatched slices).
pub fn ols_slope(times: &[f64], values: &[f64]) -> f64 {
    if times.len() < 2 || times.len() != values.len() {
        return f64::NAN;
    }
    let n = times.len() as f64;
    let t0 = times[0];
    let mean_dt = times.iter().map(|&t| t - t0).sum::<f64>() / n;
    let mean_v = values.iter().sum::<f64>() / n;
    let mut num = 0.0_f64;
    let mut abs_num = 0.0_f64;
    let mut subnormal_prod = false;
    for (&t, &v) in times.iter().zip(values) {
        let dt_c = (t - t0) - mean_dt;
        let dv_c = v - mean_v;
        let p = dt_c * dv_c;
        if dt_c != 0.0 && dv_c != 0.0 && p.abs() < f64::MIN_POSITIVE {
            subnormal_prod = true;
        }
        num += p;
        abs_num += p.abs();
    }
    let den: f64 = times.iter().map(|&t| ((t - t0) - mean_dt).powi(2)).sum();
    if !subnormal_prod
        && num.is_finite()
        && abs_num.is_finite()
        && den.is_finite()
        && den >= 1e-290
        && ((num.abs() >= 1e-290 && num.abs() > 1e-12 * abs_num)
            || values.iter().all(|&v| v == values[0]))
    {
        return num / den;
    }
    if times.iter().any(|t| !t.is_finite()) || values.iter().any(|v| !v.is_finite()) {
        return f64::NAN;
    }

    let max_abs_t = times.iter().fold(0.0_f64, |acc, &t| acc.max(t.abs()));
    if max_abs_t == 0.0 {
        return f64::NAN;
    }
    let max_span_t0 = times
        .iter()
        .fold(0.0_f64, |acc, &t| acc.max((t - t0).abs()));
    let t_ref = if max_span_t0.is_finite() && max_span_t0 <= 0.5 * max_abs_t {
        ScaledDd::from_f64(t0)
    } else {
        ScaledDd::ZERO
    };

    let dt: Vec<ScaledDd> = times
        .iter()
        .map(|&t| ScaledDd::from_f64(t).sub(t_ref))
        .collect();
    let sum_dt = ScaledDd::sum_sorted(dt.clone());
    let n_dd = ScaledDd::from_f64(n);

    let mut dev_n = Vec::with_capacity(times.len());
    let mut anchor_v: Option<f64> = None;
    for (&d, &v) in dt.iter().zip(values) {
        let dn = n_dd.mul(d).sub(sum_dt);
        if dn.hi != 0.0 {
            anchor_v = Some(match anchor_v {
                Some(cur) if cur.abs() <= v.abs() => cur,
                _ => v,
            });
        }
        dev_n.push(dn);
    }
    let Some(v_ref_raw) = anchor_v else {
        return f64::NAN;
    };
    let max_abs_v = dev_n
        .iter()
        .zip(values)
        .filter(|(dn, _)| dn.hi != 0.0)
        .fold(0.0_f64, |acc, (_, &v)| acc.max(v.abs()));
    let max_span_v = dev_n
        .iter()
        .zip(values)
        .filter(|(dn, _)| dn.hi != 0.0)
        .fold(0.0_f64, |acc, (_, &v)| acc.max((v - v_ref_raw).abs()));
    let v_ref = if max_span_v.is_finite() && max_span_v <= 0.5 * max_abs_v {
        ScaledDd::from_f64(v_ref_raw)
    } else {
        ScaledDd::ZERO
    };

    let mut num_terms = Vec::with_capacity(times.len());
    let mut den_terms = Vec::with_capacity(times.len());
    for (&dn, &v) in dev_n.iter().zip(values) {
        if dn.hi == 0.0 {
            continue;
        }
        den_terms.push(dn.mul(dn));
        let dv = ScaledDd::from_f64(v).sub(v_ref);
        if dv.hi != 0.0 {
            num_terms.push(dn.mul(dv));
        }
    }
    let den_dd = ScaledDd::sum_sorted(den_terms);
    if den_dd.hi == 0.0 {
        return f64::NAN;
    }
    n_dd.mul(ScaledDd::sum_sorted(num_terms)).div_to_f64(den_dd)
}

/// Sample mean and standard error `s / sqrt(n)` with Bessel correction `n - 1`.
///
/// Returns `(NaN, NaN)` when empty and `(values[0], NaN)` when `values.len() == 1`.
pub fn mean_se(values: &[f64]) -> (f64, f64) {
    if values.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    if values.len() == 1 {
        return (values[0], f64::NAN);
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, (variance / n).sqrt())
}

/// Ratio-of-means `scale * mean(u) / mean(v)` and delete-1 jackknife standard error.
pub fn jackknife_ratio_mean_se(numerators: &[f64], denominators: &[f64], scale: f64) -> (f64, f64) {
    let r = numerators.len();
    if r == 0 || r != denominators.len() {
        return (f64::NAN, f64::NAN);
    }
    let sum_u: f64 = numerators.iter().sum();
    let sum_v: f64 = denominators.iter().sum();
    if sum_v == 0.0 || !sum_u.is_finite() || !sum_v.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let ratio = scale * (sum_u / sum_v);
    if r < 2 {
        return (ratio, f64::NAN);
    }
    let mut loo = Vec::with_capacity(r);
    for (&u, &v) in numerators.iter().zip(denominators) {
        let den_minus = sum_v - v;
        if den_minus == 0.0 {
            return (ratio, f64::NAN);
        }
        loo.push(scale * ((sum_u - u) / den_minus));
    }
    let mean_loo = loo.iter().sum::<f64>() / r as f64;
    let factor = (r - 1) as f64 / r as f64;
    let var = factor * loo.iter().map(|&x| (x - mean_loo).powi(2)).sum::<f64>();
    (ratio, var.sqrt())
}

/// Per-replica diffusivity estimates (`slope / 6`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReplicaEstimate {
    pub tracer: [f64; 2],
    pub tracer_all: f64,
    pub collective: [f64; 3],
    pub s: f64,
    pub vacancy: f64,
}

/// Fits three-dimensional diffusivity coefficients (`slope / 6`) across all observable channels.
pub fn estimate(
    times: &[f64],
    samples: &[Observables],
    slope: fn(&[f64], &[f64]) -> f64,
) -> ReplicaEstimate {
    let fit = |f: &dyn Fn(&Observables) -> f64| {
        let values: Vec<f64> = samples.iter().map(f).collect();
        slope(times, &values) / 6.0
    };
    ReplicaEstimate {
        tracer: [fit(&|o| o.tracer[0]), fit(&|o| o.tracer[1])],
        tracer_all: fit(&|o| o.tracer_all),
        collective: [
            fit(&|o| o.collective[0]),
            fit(&|o| o.collective[1]),
            fit(&|o| o.collective[2]),
        ],
        s: fit(&|o| o.s),
        vacancy: fit(&|o| o.vacancy),
    }
}

/// Diffusivity fit, split-window drift estimates, jump count, and optional anneal trace for one replica.
#[derive(Clone, Debug, PartialEq)]
pub struct ReplicaRun {
    pub estimate: ReplicaEstimate,
    pub early_tracer_all: Option<f64>,
    pub late_tracer_all: Option<f64>,
    pub fired: u64,
    pub anneal_energy: Vec<f64>,
    pub final_sro_alpha1: Option<f64>,
}

/// Runs `runs` parallel replicas using domain-separated [`StreamRole`] RNG substreams and `config`.
pub fn run_transport<E: Energetics + Clone + Sync>(
    model: &FeCrModel<E>,
    cr_count: usize,
    seed_base: u64,
    runs: u64,
    config: &TransportConfig,
    anneal_sweeps: u64,
) -> Result<Vec<ReplicaRun>, TransportError> {
    validate_lattice_parameter(config.lattice_parameter)?;
    let min_samples = match config.fit_method {
        FitMethod::WindowedOls => 2,
        FitMethod::OriginSlope => 1,
    };
    if config.sample_count < min_samples {
        return Err(TransportError::InsufficientSamples {
            fit_method: config.fit_method,
            sample_count: config.sample_count,
        });
    }
    if cr_count >= model.lattice().site_count() {
        return Err(TransportError::Model(FeCrError::TooManyAtoms));
    }
    check_sample_allocation(config.sample_count)?;
    if anneal_sweeps > 0 {
        let additional = usize::try_from(anneal_sweeps)
            .map_err(|_| FeCrError::SweepAllocation(anneal_sweeps))?;
        let mut probe = Vec::<f64>::new();
        probe
            .try_reserve(additional)
            .map_err(|_| FeCrError::SweepAllocation(anneal_sweeps))?;
    }
    let grid = SampleGrid::windowed(config.t_equil, config.t_end, config.sample_count)?;
    let slope_fn: fn(&[f64], &[f64]) -> f64 = match config.fit_method {
        FitMethod::WindowedOls => ols_slope,
        FitMethod::OriginSlope => origin_slope,
    };

    run_ensemble(
        seed_base,
        runs,
        |ctx| -> Result<ReplicaRun, TransportError> {
            let mut init_rng = ctx.rng(StreamRole::InitialState);
            let mut state = model.random_state_with_rng(cr_count, &mut init_rng)?;
            let mut anneal_energy = Vec::new();
            let mut final_sro_alpha1 = None;
            if anneal_sweeps > 0 {
                let mut annealer = KawasakiAnnealer::new(
                    model,
                    state.occupancy().to_vec(),
                    ctx.rng(StreamRole::Equilibration),
                )?;
                annealer.run_sweeps(anneal_sweeps)?;
                let a = annealer.finish();
                final_sro_alpha1 = Some(a.diagnostics.final_sro_alpha1);
                anneal_energy = a.energy;
                state = model.state(a.occupancy)?;
            }
            let mut sim = Simulation::with_rng(model.clone(), state, ctx.rng(StreamRole::Dynamics));
            let traj =
                sample_fecr_run(&mut sim, &grid, config.lattice_parameter, config.max_steps)?;
            let est = estimate(&traj.times, &traj.values, slope_fn);
            let fit_half = |ts: &[f64], vs: &[Observables]| -> Option<f64> {
                if ts.len() < 2 || ts.first() >= ts.last() {
                    return None;
                }
                let d = estimate(ts, vs, ols_slope).tracer_all;
                d.is_finite().then_some(d)
            };
            let (early_tracer_all, late_tracer_all) = if traj.times.len() >= 4 {
                let mid = traj.times.len() / 2;
                (
                    fit_half(&traj.times[..mid], &traj.values[..mid]),
                    fit_half(&traj.times[mid..], &traj.values[mid..]),
                )
            } else {
                (None, None)
            };
            Ok(ReplicaRun {
                estimate: est,
                early_tracer_all,
                late_tracer_all,
                fired: traj.fired_steps,
                anneal_energy,
                final_sro_alpha1,
            })
        },
    )
    .into_iter()
    .collect()
}

/// Convenience wrapper running `runs` replicas on `[0, t_end]` with [`FitMethod::OriginSlope`].
#[allow(clippy::too_many_arguments)]
pub fn run_composition<E: Energetics + Clone + Sync>(
    model: &FeCrModel<E>,
    cr_count: usize,
    seed_base: u64,
    runs: u64,
    t_end: f64,
    k_count: usize,
    lattice_parameter: f64,
    anneal_sweeps: u64,
) -> Result<Vec<ReplicaRun>, TransportError> {
    let config = TransportConfig::from_origin(t_end, k_count, lattice_parameter);
    run_transport(model, cr_count, seed_base, runs, &config, anneal_sweeps)
}

/// Ensemble means and standard errors `(mean, se)` of diffusivities, tracer ratio, correlation factor `f`, and window drift.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Summary {
    pub vacancy: (f64, f64),
    pub tracer: [(f64, f64); 2],
    pub tracer_all: (f64, f64),
    /// Paired ratio-of-means `mean(D*_Cr) / mean(D*_Fe)` and delete-1 jackknife SE (`(NaN, NaN)` in pure Fe or pure Cr).
    pub tracer_ratio: (f64, f64),
    pub collective: [(f64, f64); 3],
    /// Consistent ratio-of-means `n_atoms * mean(D*_all) / mean(D_v)` and delete-1 jackknife SE.
    pub f: (f64, f64),
    pub mean_jumps: f64,
    /// Relative drift `(mean_late - mean_early) / |mean_late|` of `D*_all` (`NaN` if `< 4` samples).
    pub window_drift_ratio: f64,
}

/// Reduces replica runs to ensemble `(mean, se)` transport coefficients (`tracer[0]` is `(NaN, NaN)` when `n_cr >= n_atoms`; `tracer[1]` is `(NaN, NaN)` when `n_cr == 0`).
pub fn summarize(runs: &[ReplicaRun], n_cr: usize, n_atoms: usize) -> Summary {
    let column = |f: &dyn Fn(&ReplicaEstimate) -> f64| {
        let values: Vec<f64> = runs.iter().map(|r| f(&r.estimate)).collect();
        mean_se(&values)
    };
    let numerators: Vec<f64> = runs.iter().map(|r| r.estimate.tracer_all).collect();
    let denominators: Vec<f64> = runs.iter().map(|r| r.estimate.vacancy).collect();
    let tracer_ratio = if n_cr == 0 || n_cr >= n_atoms {
        (f64::NAN, f64::NAN)
    } else {
        let d_cr: Vec<f64> = runs.iter().map(|r| r.estimate.tracer[1]).collect();
        let d_fe: Vec<f64> = runs.iter().map(|r| r.estimate.tracer[0]).collect();
        jackknife_ratio_mean_se(&d_cr, &d_fe, 1.0)
    };
    let window_drift_ratio = if runs
        .iter()
        .all(|r| r.early_tracer_all.is_some() && r.late_tracer_all.is_some())
        && !runs.is_empty()
    {
        let mean_early =
            runs.iter().filter_map(|r| r.early_tracer_all).sum::<f64>() / runs.len() as f64;
        let mean_late =
            runs.iter().filter_map(|r| r.late_tracer_all).sum::<f64>() / runs.len() as f64;
        if mean_late.abs() > 0.0 {
            (mean_late - mean_early) / mean_late.abs()
        } else {
            f64::NAN
        }
    } else {
        f64::NAN
    };

    Summary {
        vacancy: column(&|e| e.vacancy),
        tracer: [
            if n_cr >= n_atoms {
                (f64::NAN, f64::NAN)
            } else {
                column(&|e| e.tracer[0])
            },
            if n_cr == 0 {
                (f64::NAN, f64::NAN)
            } else {
                column(&|e| e.tracer[1])
            },
        ],
        tracer_all: column(&|e| e.tracer_all),
        tracer_ratio,
        collective: [
            column(&|e| e.collective[0]),
            column(&|e| e.collective[1]),
            column(&|e| e.collective[2]),
        ],
        f: jackknife_ratio_mean_se(&numerators, &denominators, n_atoms as f64),
        mean_jumps: runs.iter().map(|r| u128::from(r.fired)).sum::<u128>() as f64
            / runs.len() as f64,
        window_drift_ratio,
    }
}

/// Builds a [`RunManifest`] recording model parameter digest, optional barrier digest, RNG policy, and estimator config.
#[allow(clippy::too_many_arguments)]
pub fn build_fecr_manifest<M: Checkpointable>(
    model: &M,
    cells: [usize; 3],
    cr_count: usize,
    temperature_k: f64,
    seed_base: u64,
    runs: u64,
    config: &TransportConfig,
    anneal_sweeps: u64,
    barrier_set_sha256: Option<String>,
) -> RunManifest {
    let mut encoded_params = Vec::new();
    model.encode_params(&mut encoded_params);
    let n_sites = 2_usize
        .saturating_mul(cells[0])
        .saturating_mul(cells[1])
        .saturating_mul(cells[2]);
    let n_fe = n_sites.saturating_sub(cr_count).saturating_sub(1);
    let mut composition = BTreeMap::new();
    composition.insert("Fe".to_string(), n_fe);
    composition.insert("Cr".to_string(), cr_count);
    composition.insert("Vacancy".to_string(), 1);
    let mut manifest = RunManifest::new(
        M::MODEL_ID,
        &encoded_params,
        "direct",
        RngPolicy::chacha12_substreams(seed_base),
        Conditions {
            cells,
            lattice_parameter: config.lattice_parameter,
            temperature_k,
            composition,
        },
    );
    manifest.barrier_set_sha256 = barrier_set_sha256;
    manifest.estimator = Some(EstimatorSpec {
        fit_method: config.fit_method.name().to_string(),
        t_equil: config.t_equil,
        t_end: config.t_end,
        sample_count: config.sample_count,
        replicas: runs,
        anneal_sweeps,
    });
    manifest
}
