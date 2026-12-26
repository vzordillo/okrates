//! Propagation of parameter samples to an observable (`docs/e3-spec.md`).
//!
//! Each parameter sample `θ_k` is run with `N` replicas; replica `r` of sample `k` uses
//! [`ReplicaContext`] id `k·N + r`, the scheme of [`crate::run_ensemble`]. The
//! parameter-induced variance of `E[F | θ]` is separated from the replica noise as
//! `V_θ = var_k(m_k) − mean_k(e_k)`, with `e_k = s_k²/N`.

use std::fmt;

use rayon::prelude::*;

use crate::ensemble::ReplicaContext;

/// Invalid sizes for [`propagate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UncertaintyError {
    /// Fewer than 3 parameter samples (the jackknife of a variance needs 3).
    TooFewSamples { samples: usize },
    /// Fewer than 2 replicas per sample (no replica variance).
    TooFewReplicas { replicas: u64 },
    /// The largest replica id `k·N + r` exceeds `u64`.
    IdOverflow { samples: usize, replicas: u64 },
}

impl fmt::Display for UncertaintyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooFewSamples { samples } => {
                write!(f, "need at least 3 parameter samples, got {samples}")
            }
            Self::TooFewReplicas { replicas } => {
                write!(f, "need at least 2 replicas per sample, got {replicas}")
            }
            Self::IdOverflow { samples, replicas } => write!(
                f,
                "replica id overflow: {samples} samples of {replicas} replicas exceed u64"
            ),
        }
    }
}

impl std::error::Error for UncertaintyError {}

/// Per-sample replica means `m_k` and squared standard errors `e_k = s_k²/N`.
#[derive(Clone, Debug, PartialEq)]
pub struct Propagation {
    means: Vec<f64>,
    squared_errors: Vec<f64>,
}

impl Propagation {
    /// Replica means `m_k`, in sample order.
    pub fn means(&self) -> &[f64] {
        &self.means
    }

    /// Squared standard errors `e_k = s_k²/N`, in sample order.
    pub fn squared_errors(&self) -> &[f64] {
        &self.squared_errors
    }

    /// `V_θ = var_k(m_k) − mean_k(e_k)` (not clipped at 0) and its delete-one jackknife SE over `k`.
    pub fn parameter_variance(&self) -> (f64, f64) {
        let k = self.means.len() as f64;
        let mean_m = self.means.iter().sum::<f64>() / k;
        let centred: Vec<f64> = self.means.iter().map(|m| m - mean_m).collect();
        let s1: f64 = centred.iter().sum();
        let s2: f64 = centred.iter().map(|c| c * c).sum();
        let sum_e: f64 = self.squared_errors.iter().sum();
        let mean_e = sum_e / k;
        let estimate = (s2 - s1 * s1 / k) / (k - 1.0) - mean_e;
        if !s2.is_finite() || !mean_e.is_finite() {
            return (estimate, f64::NAN);
        }
        // Drop the `k`-invariant leading constant `s2 / (m - 1) - (sum_e - mean_e) / m`
        // from each delete-one value before centering to avoid `O(K)` cancellation.
        let m = k - 1.0;
        let deltas: Vec<f64> = centred
            .iter()
            .zip(&self.squared_errors)
            .map(|(c, e)| (e - mean_e) / m - (c * c + (s1 - c) * (s1 - c) / m) / (m - 1.0))
            .collect();
        (estimate, jackknife_se(&deltas))
    }

    /// Mean over parameters `mean_k(m_k)` and its delete-one jackknife SE over `k`
    /// (algebraically equal to the sample standard error of the mean).
    pub fn mean(&self) -> (f64, f64) {
        let k = self.means.len() as f64;
        let mean = self.means.iter().sum::<f64>() / k;
        let var = self.means.iter().map(|m| (m - mean).powi(2)).sum::<f64>() / (k - 1.0);
        (mean, (var / k).sqrt())
    }

    /// The 5 %, 50 % and 95 % quantiles of the per-sample means (E3-D1).
    ///
    /// Returns `[NaN; 3]` if any per-sample mean is `NaN`.
    pub fn quantiles(&self) -> [f64; 3] {
        if self.means.iter().any(|x| x.is_nan()) {
            return [f64::NAN; 3];
        }
        let mut sorted = self.means.clone();
        sorted.sort_by(f64::total_cmp);
        [0.05, 0.5, 0.95].map(|p| sorted_quantile(&sorted, p))
    }

    /// Quantile `p` in `[0, 1]` of the per-sample means, linear interpolation between order
    /// statistics at position `(K − 1)·p`.
    ///
    /// Returns `NaN` if any per-sample mean is `NaN`. Panics if `p` is outside `[0, 1]`.
    pub fn quantile(&self, p: f64) -> f64 {
        assert!((0.0..=1.0).contains(&p), "quantile level must be in [0, 1]");
        if self.means.iter().any(|x| x.is_nan()) {
            return f64::NAN;
        }
        let mut sorted = self.means.clone();
        sorted.sort_by(f64::total_cmp);
        sorted_quantile(&sorted, p)
    }
}

fn sorted_quantile(sorted: &[f64], p: f64) -> f64 {
    let h = (sorted.len() - 1) as f64 * p;
    let lo = h.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let t = h - lo as f64;
    let a = sorted[lo];
    let b = sorted[hi];
    if lo == hi || t == 0.0 || a == b {
        a
    } else if a.is_finite() && b.is_finite() && a.signum() == b.signum() {
        a + t * (b - a)
    } else {
        (1.0 - t) * a + t * b
    }
}

/// `sqrt((n − 1)/n · Σ (g_i − ḡ)²)` over delete-one values `g_i`.
fn jackknife_se(leave_out: &[f64]) -> f64 {
    let n = leave_out.len() as f64;
    let mean = leave_out.iter().sum::<f64>() / n;
    let spread: f64 = leave_out.iter().map(|g| (g - mean).powi(2)).sum();
    ((n - 1.0) / n * spread).sqrt()
}

/// Runs `replicas` replicas of every sample in parallel on the active Rayon pool.
///
/// Replica `r` of sample `k` receives `ReplicaContext { id: k·replicas + r, base_seed }`.
/// Each sample is reduced serially in `r` and samples are collected in `k` order, so results
/// do not depend on thread count.
pub fn propagate<P, F>(
    samples: &[P],
    replicas: u64,
    base_seed: u64,
    run: F,
) -> Result<Propagation, UncertaintyError>
where
    P: Sync,
    F: Fn(&P, ReplicaContext) -> f64 + Sync,
{
    if samples.len() < 3 {
        return Err(UncertaintyError::TooFewSamples {
            samples: samples.len(),
        });
    }
    if replicas < 2 {
        return Err(UncertaintyError::TooFewReplicas { replicas });
    }
    let overflow = UncertaintyError::IdOverflow {
        samples: samples.len(),
        replicas,
    };
    let last_sample = u64::try_from(samples.len() - 1).map_err(|_| overflow)?;
    last_sample
        .checked_mul(replicas)
        .and_then(|first| first.checked_add(replicas - 1))
        .ok_or(overflow)?;
    let n = replicas as f64;
    let (means, squared_errors) = samples
        .par_iter()
        .enumerate()
        .map(|(k, theta)| {
            let first = k as u64 * replicas;
            let values: Vec<f64> = (0..replicas)
                .map(|r| {
                    run(
                        theta,
                        ReplicaContext {
                            id: first + r,
                            base_seed,
                        },
                    )
                })
                .collect();
            let sum: f64 = values.iter().sum();
            let mean = if sum.is_finite() {
                sum / n
            } else {
                values.iter().map(|&v| v / n).sum()
            };
            let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
            (mean, var / n)
        })
        .unzip();
    Ok(Propagation {
        means,
        squared_errors,
    })
}

/// Fallible version of [`first_order`]: computes `(Jᵀ Σ J, tr(Σ C))` with `C = Cov(Ĵ)`
/// (E3-D2: reported side by side, not subtracted).
///
/// Returns `Err` unless `sigma` and `j_cov` are `p × p` with `p = j.len()`, every entry of `j`,
/// `sigma`, and `j_cov` is finite, `sigma` is symmetric per pair to within
/// `1e-12 · max(√(|Σ_aa|·|Σ_bb|), |Σ_ab|, |Σ_ba|)`, and `sigma` is positive semi-definite
/// (checked via complete-pivoting Cholesky with tolerance `1e-12` on the dimensionless
/// correlation submatrix of positive-diagonal entries).
pub fn try_first_order(
    j: &[f64],
    sigma: &[Vec<f64>],
    j_cov: &[Vec<f64>],
) -> Result<(f64, f64), &'static str> {
    let p = j.len();
    if !(sigma.len() == p && sigma.iter().all(|row| row.len() == p)) {
        return Err("Σ must be p × p");
    }
    if !(j_cov.len() == p && j_cov.iter().all(|row| row.len() == p)) {
        return Err("Cov(Ĵ) must be p × p");
    }
    if !j.iter().all(|v| v.is_finite()) {
        return Err("J entries must be finite");
    }
    if !sigma.iter().flatten().all(|v| v.is_finite()) {
        return Err("Σ entries must be finite");
    }
    if !j_cov.iter().flatten().all(|v| v.is_finite()) {
        return Err("Cov(Ĵ) entries must be finite");
    }
    const TOL: f64 = 1e-12;
    for a in 0..p {
        for b in 0..a {
            let pair_scale = (sigma[a][a].abs().sqrt() * sigma[b][b].abs().sqrt())
                .max(sigma[a][b].abs())
                .max(sigma[b][a].abs());
            let diff = (sigma[a][b] - sigma[b][a]).abs();
            if !(diff.is_finite() && pair_scale.is_finite() && diff <= TOL * pair_scale) {
                return Err("Σ must be symmetric");
            }
        }
    }
    if !is_symmetric_psd(sigma) {
        return Err("Σ must be positive semi-definite");
    }
    let mut quadratic = 0.0;
    let mut trace = 0.0;
    for a in 0..p {
        for b in 0..p {
            quadratic += j[a] * sigma[a][b] * j[b];
            trace += sigma[a][b] * j_cov[b][a];
        }
    }
    Ok((quadratic, trace))
}

/// First-order variance `Jᵀ Σ J` and the bias term `tr(Σ C)` with `C = Cov(Ĵ)` (E3-D2: reported
/// side by side, not subtracted).
///
/// Panics on any validation failure reported by [`try_first_order`].
pub fn first_order(j: &[f64], sigma: &[Vec<f64>], j_cov: &[Vec<f64>]) -> (f64, f64) {
    try_first_order(j, sigma, j_cov).unwrap_or_else(|msg| panic!("{msg}"))
}

/// Checks positive semi-definiteness of the symmetrized `0.5 * (Σ + Σᵀ)` in scale-invariant
/// dimensionless coordinates.
///
/// Rejects any negative diagonal entry and any zero diagonal entry with a non-zero symmetrized
/// off-diagonal, then runs complete-pivoting Cholesky (`TOL = 1e-12`) on the dimensionless
/// correlation submatrix `C_ab = 0.5 * ((Σ_{ia,ib} / s_a) / s_b + (Σ_{ib,ia} / s_a) / s_b)`
/// with `s_a = √Σ_{ia,ia}` and `C_aa = 1.0`.
fn is_symmetric_psd(sigma: &[Vec<f64>]) -> bool {
    let p = sigma.len();
    if p == 0 {
        return true;
    }
    const TOL: f64 = 1e-12;
    let mut pos_idx = Vec::with_capacity(p);
    let mut std_devs = Vec::with_capacity(p);
    for (i, row) in sigma.iter().enumerate() {
        let d = row[i];
        if !d.is_finite() || d < 0.0 {
            return false;
        }
        if d == 0.0 {
            for (j, &v) in row.iter().enumerate() {
                if v != -sigma[j][i] {
                    return false;
                }
            }
        } else {
            pos_idx.push(i);
            std_devs.push(d.sqrt());
        }
    }
    let m = pos_idx.len();
    if m == 0 {
        return true;
    }
    let mut a = vec![vec![0.0; m]; m];
    for r in 0..m {
        a[r][r] = 1.0;
        let ir = pos_idx[r];
        let sr = std_devs[r];
        for c in (r + 1)..m {
            let ic = pos_idx[c];
            let sc = std_devs[c];
            let v = 0.5 * ((sigma[ir][ic] / sr) / sc) + 0.5 * ((sigma[ic][ir] / sr) / sc);
            if !v.is_finite() {
                return false;
            }
            a[r][c] = v;
            a[c][r] = v;
        }
    }
    for k in 0..m {
        let mut pivot_idx = k;
        let mut pivot = a[k][k];
        for (i, row) in a.iter().enumerate().skip(k) {
            let d = row[i];
            if !d.is_finite() || d < -TOL {
                return false;
            }
            if d > pivot {
                pivot = d;
                pivot_idx = i;
            }
        }
        if pivot <= TOL {
            for (i, row) in a.iter().enumerate().skip(k) {
                for &v in &row[(i + 1)..] {
                    if !v.is_finite() || v.abs() > TOL {
                        return false;
                    }
                }
            }
            return true;
        }
        if pivot_idx != k {
            a.swap(k, pivot_idx);
            for row in &mut a {
                row.swap(k, pivot_idx);
            }
        }
        for i in (k + 1)..m {
            let factor = a[i][k] / pivot;
            for j in i..m {
                let v = a[i][j] - factor * a[k][j];
                a[i][j] = v;
                a[j][i] = v;
            }
        }
    }
    true
}
