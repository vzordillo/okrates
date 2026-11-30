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

/// Exact dyadic decomposition `(-1)^neg * mant * 2^exp` of a nonzero finite `f64`
/// with odd `1 <= mant < 2^53` and `exp in -1074..=1023`.
fn exact_dyadic_f64(x: f64) -> Option<(bool, u64, i32)> {
    debug_assert!(x.is_finite());
    if x == 0.0 {
        return None;
    }
    let bits = x.to_bits();
    let neg = (bits >> 63) != 0;
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1_u64 << 52) - 1);
    let (mut mant, mut exp) = if raw_exp == 0 {
        (frac, -1074)
    } else {
        ((1_u64 << 52) | frac, raw_exp - 1023 - 52)
    };
    let tz = mant.trailing_zeros();
    mant >>= tz;
    exp += tz as i32;
    Some((neg, mant, exp))
}

/// Exact unsigned integer (`little-endian u64` limbs, no trailing zeros) used strictly on
/// extreme-scale / high-cancellation regression and jackknife fallback paths.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct BigUint {
    limbs: Vec<u64>,
}

impl BigUint {
    fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    fn trim(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }

    fn bit_len(&self) -> usize {
        match self.limbs.last() {
            None => 0,
            Some(&top) => (self.limbs.len() - 1) * 64 + (64 - top.leading_zeros() as usize),
        }
    }

    fn cmp_mag(&self, other: &Self) -> std::cmp::Ordering {
        self.limbs
            .len()
            .cmp(&other.limbs.len())
            .then_with(|| self.limbs.iter().rev().cmp(other.limbs.iter().rev()))
    }

    fn add_shifted_u128(&mut self, val: u128, shift_bits: usize) {
        if val == 0 {
            return;
        }
        let word_shift = shift_bits / 64;
        let bit_shift = (shift_bits % 64) as u32;
        let lo = val as u64;
        let hi = (val >> 64) as u64;
        let words = if bit_shift == 0 {
            [lo, hi, 0]
        } else {
            [
                lo << bit_shift,
                (lo >> (64 - bit_shift)) | (hi << bit_shift),
                hi >> (64 - bit_shift),
            ]
        };
        if self.limbs.len() < word_shift + 3 {
            self.limbs.resize(word_shift + 3, 0);
        }
        let mut carry = 0_u128;
        for (offset, &w) in words.iter().enumerate() {
            let idx = word_shift + offset;
            let sum = u128::from(self.limbs[idx]) + u128::from(w) + carry;
            self.limbs[idx] = sum as u64;
            carry = sum >> 64;
        }
        let mut idx = word_shift + 3;
        while carry != 0 {
            if idx == self.limbs.len() {
                self.limbs.push(carry as u64);
                break;
            }
            let sum = u128::from(self.limbs[idx]) + carry;
            self.limbs[idx] = sum as u64;
            carry = sum >> 64;
            idx += 1;
        }
        self.trim();
    }

    fn add(&self, rhs: &Self) -> Self {
        let len = self.limbs.len().max(rhs.limbs.len());
        let mut out = Vec::with_capacity(len + 1);
        let mut carry = 0_u128;
        for i in 0..len {
            let a = *self.limbs.get(i).unwrap_or(&0);
            let b = *rhs.limbs.get(i).unwrap_or(&0);
            let sum = u128::from(a) + u128::from(b) + carry;
            out.push(sum as u64);
            carry = sum >> 64;
        }
        if carry != 0 {
            out.push(carry as u64);
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    fn sub_assign(&mut self, rhs: &Self) {
        let mut borrow = 0_u64;
        for i in 0..self.limbs.len() {
            let b = *rhs.limbs.get(i).unwrap_or(&0);
            let (d1, c1) = self.limbs[i].overflowing_sub(b);
            let (d2, c2) = d1.overflowing_sub(borrow);
            self.limbs[i] = d2;
            borrow = u64::from(c1 || c2);
        }
        debug_assert_eq!(borrow, 0);
        self.trim();
    }

    fn sub_abs(a: Self, b: Self) -> (bool, Self) {
        match a.cmp_mag(&b) {
            std::cmp::Ordering::Greater => {
                let mut r = a;
                r.sub_assign(&b);
                (false, r)
            }
            std::cmp::Ordering::Less => {
                let mut r = b;
                r.sub_assign(&a);
                (true, r)
            }
            std::cmp::Ordering::Equal => (false, Self::default()),
        }
    }

    fn mul_u64(&self, k: u64) -> Self {
        if self.is_zero() || k == 0 {
            return Self::default();
        }
        let mut out = Vec::with_capacity(self.limbs.len() + 1);
        let mut carry = 0_u128;
        for &a in &self.limbs {
            let prod = u128::from(a) * u128::from(k) + carry;
            out.push(prod as u64);
            carry = prod >> 64;
        }
        if carry != 0 {
            out.push(carry as u64);
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    fn mul(&self, rhs: &Self) -> Self {
        if self.is_zero() || rhs.is_zero() {
            return Self::default();
        }
        let mut out = vec![0_u64; self.limbs.len() + rhs.limbs.len()];
        for (i, &a) in self.limbs.iter().enumerate() {
            let mut carry = 0_u128;
            for (j, &b) in rhs.limbs.iter().enumerate() {
                let acc = u128::from(out[i + j]) + u128::from(a) * u128::from(b) + carry;
                out[i + j] = acc as u64;
                carry = acc >> 64;
            }
            out[i + rhs.limbs.len()] = carry as u64;
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    fn shl_bits(&self, bits: usize) -> Self {
        if self.is_zero() || bits == 0 {
            return self.clone();
        }
        let word_shift = bits / 64;
        let bit_shift = (bits % 64) as u32;
        let mut out = vec![0_u64; word_shift + self.limbs.len() + usize::from(bit_shift > 0)];
        if bit_shift == 0 {
            out[word_shift..word_shift + self.limbs.len()].copy_from_slice(&self.limbs);
        } else {
            let mut carry = 0_u64;
            for (i, &a) in self.limbs.iter().enumerate() {
                out[word_shift + i] = (a << bit_shift) | carry;
                carry = a >> (64 - bit_shift);
            }
            out[word_shift + self.limbs.len()] = carry;
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    fn shr_one(&mut self) {
        let len = self.limbs.len();
        for i in 0..len {
            let next = if i + 1 < len { self.limbs[i + 1] } else { 0 };
            self.limbs[i] = (self.limbs[i] >> 1) | (next << 63);
        }
        self.trim();
    }
}

/// Exact signed accumulator built from separate positive and negative `BigUint` magnitudes.
#[derive(Clone, Debug, Default)]
struct SignedAcc {
    pos: BigUint,
    neg: BigUint,
}

impl SignedAcc {
    fn add_shifted_u128(&mut self, neg: bool, val: u128, shift_bits: usize) {
        if neg {
            self.neg.add_shifted_u128(val, shift_bits);
        } else {
            self.pos.add_shifted_u128(val, shift_bits);
        }
    }

    fn into_signed(self) -> (bool, BigUint) {
        BigUint::sub_abs(self.pos, self.neg)
    }
}

fn signed_add(neg_a: bool, a: BigUint, neg_b: bool, b: BigUint) -> (bool, BigUint) {
    if neg_a == neg_b {
        let sum = a.add(&b);
        if sum.is_zero() {
            (false, sum)
        } else {
            (neg_a, sum)
        }
    } else if neg_a {
        BigUint::sub_abs(b, a)
    } else {
        BigUint::sub_abs(a, b)
    }
}

/// Computes the exact IEEE-754 round-to-nearest-even `f64` for `(-1)^neg * (num / den) * 2^exp2`.
fn div_round_to_f64(neg: bool, num: &BigUint, den: &BigUint, exp2: i32) -> f64 {
    if den.is_zero() {
        return f64::NAN;
    }
    if num.is_zero() {
        return 0.0;
    }
    let bn = num.bit_len() as i64;
    let bd = den.bit_len() as i64;
    let mut e = i64::from(exp2) + (bn - bd);
    let lt = if bn >= bd {
        num.cmp_mag(&den.shl_bits((bn - bd) as usize)) == std::cmp::Ordering::Less
    } else {
        num.shl_bits((bd - bn) as usize).cmp_mag(den) == std::cmp::Ordering::Less
    };
    if lt {
        e -= 1;
    }
    if e > 1023 {
        return if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if e < -1075 {
        return 0.0;
    }

    let ulp_exp = (e - 52).max(-1074);
    let shift = i64::from(exp2) - ulp_exp;
    let (mut rem, d) = if shift >= 0 {
        (num.shl_bits(shift as usize), den.clone())
    } else {
        (num.clone(), den.shl_bits((-shift) as usize))
    };

    let mut q = 0_u64;
    if e >= ulp_exp {
        let top_bit = (e - ulp_exp) as u32;
        let mut d_shifted = d.shl_bits(top_bit as usize);
        for bit in (0..=top_bit).rev() {
            if rem.cmp_mag(&d_shifted) != std::cmp::Ordering::Less {
                rem.sub_assign(&d_shifted);
                q |= 1_u64 << bit;
            }
            if bit > 0 {
                d_shifted.shr_one();
            }
        }
    }

    let twice_rem = rem.shl_bits(1);
    let round_up = match twice_rem.cmp_mag(&d) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Equal => (q & 1) == 1,
        std::cmp::Ordering::Less => false,
    };
    if round_up {
        q += 1;
    }
    if q == 0 {
        return 0.0;
    }
    let sign_bit = u64::from(neg) << 63;
    if ulp_exp == -1074 && q < (1_u64 << 52) {
        return f64::from_bits(sign_bit | q);
    }
    let (final_q, final_e) = if q == (1_u64 << 53) {
        (q >> 1, ulp_exp + 53)
    } else {
        (q, ulp_exp + 52)
    };
    if final_e > 1023 {
        return if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    let biased_exp = (final_e + 1023) as u64;
    let mant = final_q & ((1_u64 << 52) - 1);
    f64::from_bits(sign_bit | (biased_exp << 52) | mant)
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
        let q = num / den;
        if num == 0.0 || (q.is_finite() && q.abs() >= f64::MIN_POSITIVE) {
            return q;
        }
    }
    if times.iter().any(|t| !t.is_finite()) || values.iter().any(|v| !v.is_finite()) {
        return f64::NAN;
    }
    let t_dyadic: Vec<Option<(bool, u64, i32)>> =
        times.iter().map(|&t| exact_dyadic_f64(t)).collect();
    let Some(min_t_exp) = t_dyadic.iter().flatten().map(|&(_, _, e)| e).min() else {
        return f64::NAN;
    };
    let v_dyadic: Vec<Option<(bool, u64, i32)>> =
        values.iter().map(|&v| exact_dyadic_f64(v)).collect();
    let Some(min_v_exp) = v_dyadic.iter().flatten().map(|&(_, _, e)| e).min() else {
        return 0.0;
    };

    let mut s_tt = BigUint::default();
    let mut s_tv = SignedAcc::default();
    for (&td, &vd) in t_dyadic.iter().zip(&v_dyadic) {
        let Some((tn, tm, te)) = td else {
            continue;
        };
        let dt_shift = (te - min_t_exp) as usize;
        s_tt.add_shifted_u128(u128::from(tm) * u128::from(tm), 2 * dt_shift);
        if let Some((vn, vm, ve)) = vd {
            let dv_shift = (ve - min_v_exp) as usize;
            s_tv.add_shifted_u128(
                tn ^ vn,
                u128::from(tm) * u128::from(vm),
                dt_shift + dv_shift,
            );
        }
    }
    let (num_neg, num_mag) = s_tv.into_signed();
    div_round_to_f64(num_neg, &num_mag, &s_tt, min_v_exp - min_t_exp)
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
        let q = num / den;
        if num == 0.0 || (q.is_finite() && q.abs() >= f64::MIN_POSITIVE) {
            return q;
        }
    }
    if times.iter().any(|t| !t.is_finite()) || values.iter().any(|v| !v.is_finite()) {
        return f64::NAN;
    }
    if times.iter().all(|&t| t == times[0]) {
        return f64::NAN;
    }
    if values.iter().all(|&v| v == values[0]) {
        return 0.0;
    }

    let t_dyadic: Vec<Option<(bool, u64, i32)>> =
        times.iter().map(|&t| exact_dyadic_f64(t)).collect();
    let Some(min_t_exp) = t_dyadic.iter().flatten().map(|&(_, _, e)| e).min() else {
        return f64::NAN;
    };
    let v_dyadic: Vec<Option<(bool, u64, i32)>> =
        values.iter().map(|&v| exact_dyadic_f64(v)).collect();
    let Some(min_v_exp) = v_dyadic.iter().flatten().map(|&(_, _, e)| e).min() else {
        return 0.0;
    };

    let mut s_t = SignedAcc::default();
    let mut s_v = SignedAcc::default();
    let mut s_tt = BigUint::default();
    let mut s_tv = SignedAcc::default();
    for (&td, &vd) in t_dyadic.iter().zip(&v_dyadic) {
        if let Some((tn, tm, te)) = td {
            let dt_shift = (te - min_t_exp) as usize;
            s_t.add_shifted_u128(tn, u128::from(tm), dt_shift);
            s_tt.add_shifted_u128(u128::from(tm) * u128::from(tm), 2 * dt_shift);
            if let Some((vn, vm, ve)) = vd {
                let dv_shift = (ve - min_v_exp) as usize;
                s_v.add_shifted_u128(vn, u128::from(vm), dv_shift);
                s_tv.add_shifted_u128(
                    tn ^ vn,
                    u128::from(tm) * u128::from(vm),
                    dt_shift + dv_shift,
                );
            }
        } else if let Some((vn, vm, ve)) = vd {
            let dv_shift = (ve - min_v_exp) as usize;
            s_v.add_shifted_u128(vn, u128::from(vm), dv_shift);
        }
    }

    let n_u64 = times.len() as u64;
    let (st_neg, st_mag) = s_t.into_signed();
    let (sv_neg, sv_mag) = s_v.into_signed();
    let (stv_neg, stv_mag) = s_tv.into_signed();

    let (den_neg, den_mag) = BigUint::sub_abs(s_tt.mul_u64(n_u64), st_mag.mul(&st_mag));
    debug_assert!(!den_neg);
    if den_mag.is_zero() {
        return f64::NAN;
    }

    let prod_neg = st_neg ^ sv_neg;
    let (num_neg, num_mag) = signed_add(
        stv_neg,
        stv_mag.mul_u64(n_u64),
        !prod_neg,
        st_mag.mul(&sv_mag),
    );
    div_round_to_f64(num_neg, &num_mag, &den_mag, min_v_exp - min_t_exp)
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

fn exact_jackknife_ratio_mean_se(
    numerators: &[f64],
    denominators: &[f64],
    scale: f64,
) -> (f64, f64) {
    let r = numerators.len();
    let u_dyadic: Vec<Option<(bool, u64, i32)>> =
        numerators.iter().map(|&x| exact_dyadic_f64(x)).collect();
    let v_dyadic: Vec<Option<(bool, u64, i32)>> =
        denominators.iter().map(|&x| exact_dyadic_f64(x)).collect();
    let Some(min_v_exp) = v_dyadic.iter().flatten().map(|&(_, _, e)| e).min() else {
        return (f64::NAN, f64::NAN);
    };
    let min_u_exp = u_dyadic
        .iter()
        .flatten()
        .map(|&(_, _, e)| e)
        .min()
        .unwrap_or(0);

    let mut sum_u_acc = SignedAcc::default();
    let mut sum_v_acc = SignedAcc::default();
    for (&ud, &vd) in u_dyadic.iter().zip(&v_dyadic) {
        if let Some((un, um, ue)) = ud {
            sum_u_acc.add_shifted_u128(un, u128::from(um), (ue - min_u_exp) as usize);
        }
        if let Some((vn, vm, ve)) = vd {
            sum_v_acc.add_shifted_u128(vn, u128::from(vm), (ve - min_v_exp) as usize);
        }
    }
    let (sum_u_neg, sum_u_mag) = sum_u_acc.into_signed();
    let (sum_v_neg, sum_v_mag) = sum_v_acc.into_signed();
    if sum_v_mag.is_zero() {
        return (f64::NAN, f64::NAN);
    }

    let Some((scale_neg, scale_mant, scale_exp)) = exact_dyadic_f64(scale) else {
        if r < 2 {
            return (0.0, f64::NAN);
        }
        for &vd in &v_dyadic {
            let (_, dm) = if let Some((vn, vm, ve)) = vd {
                let mut item = BigUint::default();
                item.add_shifted_u128(u128::from(vm), (ve - min_v_exp) as usize);
                signed_add(sum_v_neg, sum_v_mag.clone(), !vn, item)
            } else {
                (sum_v_neg, sum_v_mag.clone())
            };
            if dm.is_zero() {
                return (0.0, f64::NAN);
            }
        }
        return (0.0, 0.0);
    };

    let ratio = div_round_to_f64(
        sum_u_neg ^ sum_v_neg ^ scale_neg,
        &sum_u_mag.mul_u64(scale_mant),
        &sum_v_mag,
        (min_u_exp - min_v_exp) + scale_exp,
    );
    if !ratio.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    if r < 2 {
        return (ratio, f64::NAN);
    }

    let mut loo = Vec::with_capacity(r);
    for (&ud, &vd) in u_dyadic.iter().zip(&v_dyadic) {
        let (dn, dm) = if let Some((vn, vm, ve)) = vd {
            let mut item = BigUint::default();
            item.add_shifted_u128(u128::from(vm), (ve - min_v_exp) as usize);
            signed_add(sum_v_neg, sum_v_mag.clone(), !vn, item)
        } else {
            (sum_v_neg, sum_v_mag.clone())
        };
        if dm.is_zero() {
            return (ratio, f64::NAN);
        }
        let (un, um) = if let Some((in_neg, im, ie)) = ud {
            let mut item = BigUint::default();
            item.add_shifted_u128(u128::from(im), (ie - min_u_exp) as usize);
            signed_add(sum_u_neg, sum_u_mag.clone(), !in_neg, item)
        } else {
            (sum_u_neg, sum_u_mag.clone())
        };
        let val = div_round_to_f64(
            un ^ dn ^ scale_neg,
            &um.mul_u64(scale_mant),
            &dm,
            (min_u_exp - min_v_exp) + scale_exp,
        );
        if !val.is_finite() {
            return (ratio, f64::NAN);
        }
        loo.push(val);
    }
    let mean_loo = loo.iter().sum::<f64>() / r as f64;
    let factor = (r - 1) as f64 / r as f64;
    let var = factor * loo.iter().map(|&x| (x - mean_loo).powi(2)).sum::<f64>();
    (ratio, var.sqrt())
}

/// Ratio-of-means `scale * mean(u) / mean(v)` and delete-1 jackknife standard error.
pub fn jackknife_ratio_mean_se(numerators: &[f64], denominators: &[f64], scale: f64) -> (f64, f64) {
    let r = numerators.len();
    if r == 0 || r != denominators.len() || !scale.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let mut max_abs = 0.0_f64;
    for (&u, &v) in numerators.iter().zip(denominators) {
        if !u.is_finite() || !v.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        max_abs = max_abs.max(u.abs()).max(v.abs());
    }
    if max_abs == 0.0 {
        return (f64::NAN, f64::NAN);
    }

    let (_, max_exp) = frexp_f64(max_abs);
    let shift = if max_exp > 500 {
        500 - max_exp
    } else if max_exp < -500 {
        -500 - max_exp
    } else {
        0
    };

    // Well-conditioned normal-scale fast path preserving bit-exact summation order on standard ensembles.
    if shift == 0 {
        let sum_u: f64 = numerators.iter().sum();
        let sum_v: f64 = denominators.iter().sum();
        let sum_abs_u: f64 = numerators.iter().map(|x| x.abs()).sum();
        let sum_abs_v: f64 = denominators.iter().map(|x| x.abs()).sum();
        if sum_abs_v == 0.0 {
            return (f64::NAN, f64::NAN);
        }
        if sum_u.is_finite()
            && sum_v.is_finite()
            && sum_abs_u.is_finite()
            && sum_abs_v.is_finite()
            && sum_v.abs() > 1e-6 * sum_abs_v
            && (sum_abs_u == 0.0 || sum_u.abs() > 1e-6 * sum_abs_u)
        {
            let ratio = scale * (sum_u / sum_v);
            if ratio.is_finite() {
                if r < 2 {
                    return (ratio, f64::NAN);
                }
                let mut loo = Vec::with_capacity(r);
                let mut well_conditioned = true;
                for (&u, &v) in numerators.iter().zip(denominators) {
                    let num_minus = sum_u - u;
                    let den_minus = sum_v - v;
                    if den_minus.abs() <= 1e-6 * sum_abs_v
                        || (sum_abs_u > 0.0 && num_minus.abs() <= 1e-6 * sum_abs_u)
                    {
                        well_conditioned = false;
                        break;
                    }
                    let val = scale * (num_minus / den_minus);
                    if !val.is_finite() {
                        well_conditioned = false;
                        break;
                    }
                    loo.push(val);
                }
                if well_conditioned {
                    let mean_loo = loo.iter().sum::<f64>() / r as f64;
                    let factor = (r - 1) as f64 / r as f64;
                    let var = factor * loo.iter().map(|&x| (x - mean_loo).powi(2)).sum::<f64>();
                    return (ratio, var.sqrt());
                }
            }
        }
    }

    let mut u_s = Vec::with_capacity(r);
    let mut v_s = Vec::with_capacity(r);
    let mut any_underflow = false;
    let mut sum_abs_v = 0.0_f64;
    for (&u, &v) in numerators.iter().zip(denominators) {
        let us = ldexp_f64(u, shift);
        let vs = ldexp_f64(v, shift);
        if (u != 0.0 && us == 0.0) || (v != 0.0 && vs == 0.0) {
            any_underflow = true;
        }
        sum_abs_v += vs.abs();
        u_s.push(us);
        v_s.push(vs);
    }
    if any_underflow || !sum_abs_v.is_finite() {
        return exact_jackknife_ratio_mean_se(numerators, denominators, scale);
    }

    let mut prefix_u = vec![0.0_f64; r];
    let mut suffix_u = vec![0.0_f64; r];
    let mut prefix_v = vec![0.0_f64; r];
    let mut suffix_v = vec![0.0_f64; r];
    let mut prefix_abs_v = vec![0.0_f64; r];
    let mut suffix_abs_v = vec![0.0_f64; r];
    for i in 1..r {
        prefix_u[i] = prefix_u[i - 1] + u_s[i - 1];
        prefix_v[i] = prefix_v[i - 1] + v_s[i - 1];
        prefix_abs_v[i] = prefix_abs_v[i - 1] + v_s[i - 1].abs();
    }
    for i in (0..r - 1).rev() {
        suffix_u[i] = suffix_u[i + 1] + u_s[i + 1];
        suffix_v[i] = suffix_v[i + 1] + v_s[i + 1];
        suffix_abs_v[i] = suffix_abs_v[i + 1] + v_s[i + 1].abs();
    }
    let sum_u = prefix_u[r - 1] + u_s[r - 1];
    let sum_v = prefix_v[r - 1] + v_s[r - 1];
    if sum_abs_v == 0.0 {
        return (f64::NAN, f64::NAN);
    }
    if !sum_u.is_finite() || !sum_v.is_finite() || sum_v.abs() <= 1e-12 * sum_abs_v {
        return exact_jackknife_ratio_mean_se(numerators, denominators, scale);
    }
    let ratio = scale * (sum_u / sum_v);
    if !ratio.is_finite() {
        return exact_jackknife_ratio_mean_se(numerators, denominators, scale);
    }
    if r < 2 {
        return (ratio, f64::NAN);
    }

    let mut loo = Vec::with_capacity(r);
    for i in 0..r {
        let den_minus = prefix_v[i] + suffix_v[i];
        let retained_abs_v = prefix_abs_v[i] + suffix_abs_v[i];
        if retained_abs_v == 0.0 {
            return (ratio, f64::NAN);
        }
        if !den_minus.is_finite() || den_minus.abs() <= 1e-12 * retained_abs_v {
            return exact_jackknife_ratio_mean_se(numerators, denominators, scale);
        }
        let num_minus = prefix_u[i] + suffix_u[i];
        let val = scale * (num_minus / den_minus);
        if !val.is_finite() {
            return exact_jackknife_ratio_mean_se(numerators, denominators, scale);
        }
        loo.push(val);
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

/// Ensemble `(mean, se)` diffusivity and ratio summaries, plus scalar `mean_jumps` and `window_drift_ratio`.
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
