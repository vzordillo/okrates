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
        let estimate = (s2 - s1 * s1 / k) / (k - 1.0) - sum_e / k;
        let leave_out: Vec<f64> = centred
            .iter()
            .zip(&self.squared_errors)
            .map(|(c, e)| {
                let m = k - 1.0;
                (s2 - c * c - (s1 - c) * (s1 - c) / m) / (m - 1.0) - (sum_e - e) / m
            })
            .collect();
        (estimate, jackknife_se(&leave_out))
    }

    /// Mean over parameters `mean_k(m_k)` and its delete-one jackknife SE over `k`.
    pub fn mean(&self) -> (f64, f64) {
        let k = self.means.len() as f64;
        let sum: f64 = self.means.iter().sum();
        let leave_out: Vec<f64> = self.means.iter().map(|m| (sum - m) / (k - 1.0)).collect();
        (sum / k, jackknife_se(&leave_out))
    }

    /// The 5 %, 50 % and 95 % quantiles of the per-sample means (E3-D1).
    pub fn quantiles(&self) -> [f64; 3] {
        [0.05, 0.5, 0.95].map(|p| self.quantile(p))
    }

    /// Quantile `p` in `[0, 1]` of the per-sample means, linear interpolation between order
    /// statistics at position `(K − 1)·p`. Panics if `p` is outside `[0, 1]`.
    pub fn quantile(&self, p: f64) -> f64 {
        assert!((0.0..=1.0).contains(&p), "quantile level must be in [0, 1]");
        let mut sorted = self.means.clone();
        sorted.sort_by(f64::total_cmp);
        let h = (sorted.len() - 1) as f64 * p;
        let lo = h.floor() as usize;
        let hi = (lo + 1).min(sorted.len() - 1);
        sorted[lo] + (h - lo as f64) * (sorted[hi] - sorted[lo])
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
            let mean = values.iter().sum::<f64>() / n;
            let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
            (mean, var / n)
        })
        .unzip();
    Ok(Propagation {
        means,
        squared_errors,
    })
}

/// First-order variance `Jᵀ Σ J` and the bias term `tr(Σ C)` with `C = Cov(Ĵ)` (E3-D2: reported
/// side by side, not subtracted).
///
/// Panics unless `sigma` and `j_cov` are `p × p` with `p = j.len()` and `sigma` is symmetric
/// to within `1e-12` of its largest absolute entry.
pub fn first_order(j: &[f64], sigma: &[Vec<f64>], j_cov: &[Vec<f64>]) -> (f64, f64) {
    let p = j.len();
    assert!(
        sigma.len() == p && sigma.iter().all(|row| row.len() == p),
        "Σ must be p × p"
    );
    assert!(
        j_cov.len() == p && j_cov.iter().all(|row| row.len() == p),
        "Cov(Ĵ) must be p × p"
    );
    let scale = sigma.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()));
    for a in 0..p {
        for b in 0..a {
            assert!(
                (sigma[a][b] - sigma[b][a]).abs() <= 1e-12 * scale,
                "Σ must be symmetric"
            );
        }
    }
    let mut quadratic = 0.0;
    let mut trace = 0.0;
    for a in 0..p {
        for b in 0..p {
            quadratic += j[a] * sigma[a][b] * j[b];
            trace += sigma[a][b] * j_cov[b][a];
        }
    }
    (quadratic, trace)
}
