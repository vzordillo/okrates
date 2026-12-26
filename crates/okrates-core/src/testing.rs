//! Statistical hypothesis tests and exact finite-state CTMC solvers for verification suites.

/// Lanczos log-gamma approximation (`g = 7`, 9-term Chebyshev fit).
pub fn ln_gamma(z: f64) -> f64 {
    const G: f64 = 7.0;
    const C: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        return std::f64::consts::PI.ln()
            - (std::f64::consts::PI * z).sin().ln()
            - ln_gamma(1.0 - z);
    }
    let z = z - 1.0;
    let mut sum = C[0];
    for (i, c) in C.iter().enumerate().skip(1) {
        sum += c / (z + i as f64);
    }
    let t = z + G + 0.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + sum.ln()
}

/// Temme's uniform asymptotic expansion for `Q(a, x)` at large `a` (DLMF §8.12.18–19).
fn gamma_q_temme(a: f64, x: f64) -> f64 {
    // Exact Taylor coefficients of `c_0(eta)` and `c_1(eta)` around `eta = 0`.
    const C0: [f64; 14] = [
        -3.333_333_333_333_333e-1,
        8.333_333_333_333_333e-2,
        -1.481_481_481_481_481_5e-2,
        1.157_407_407_407_407_3e-3,
        3.527_336_860_670_194e-4,
        -1.787_551_440_329_218e-4,
        3.919_263_178_522_438e-5,
        -2.185_448_510_679_992e-6,
        -1.854_062_210_715_16e-6,
        8.296_711_340_953_087e-7,
        -1.766_595_273_682_607_8e-7,
        6.707_853_543_401_498e-9,
        1.026_180_978_424_030_9e-8,
        -4.382_036_018_453_353e-9,
    ];
    const C1: [f64; 14] = [
        -1.851_851_851_851_852e-3,
        -3.472_222_222_222_222e-3,
        2.645_502_645_502_645_4e-3,
        -9.902_263_374_485_596e-4,
        2.057_613_168_724_279_8e-4,
        -4.018_775_720_164_609e-7,
        -1.809_855_033_448_997_7e-5,
        7.649_160_916_081_11e-6,
        -1.612_090_089_456_344_6e-6,
        4.647_127_802_807_434e-9,
        1.378_633_446_915_721e-7,
        -5.752_545_603_517_705e-8,
        1.195_162_859_977_814_8e-8,
        -1.754_324_171_974_764_7e-11,
    ];

    let mu = (x - a) / a;
    let eta = if mu.abs() < 0.15 {
        let mut s = 0.0;
        let mut p = 1.0;
        for k in 0..24 {
            s += p / (k + 2) as f64;
            p *= -mu;
        }
        mu * (2.0 * s).sqrt()
    } else {
        let lam = x / a;
        let t = 2.0 * (lam - 1.0 - lam.ln());
        t.max(0.0).sqrt().copysign(mu)
    };

    let y = eta * (0.5 * a).sqrt();
    if y >= 27.5 {
        return 0.0;
    }
    if y <= -27.5 {
        return 1.0;
    }

    let (c0, c1) = if eta.abs() < 0.2 {
        let eval = |coeffs: &[f64; 14]| -> f64 {
            let mut acc = 0.0;
            for &c in coeffs.iter().rev() {
                acc = acc * eta + c;
            }
            acc
        };
        (eval(&C0), eval(&C1))
    } else {
        let lam = x / a;
        let c0 = 1.0 / mu - 1.0 / eta;
        let c1 = 1.0 / (eta * eta * eta) - lam / (mu * mu * mu) - 1.0 / (12.0 * mu);
        (c0, c1)
    };

    let y2 = y * y;
    let half_erfc = if y >= 0.0 {
        0.5 * gamma_q(0.5, y2)
    } else {
        1.0 - 0.5 * gamma_q(0.5, y2)
    };
    let rem = (-y2).exp() / ((2.0 * std::f64::consts::PI).sqrt() * a.sqrt()) * (c0 + c1 / a);
    (half_erfc + rem).clamp(0.0, 1.0)
}

/// Regularized upper incomplete gamma `Q(a, x) = 1 - P(a, x)`.
pub fn gamma_q(a: f64, x: f64) -> f64 {
    assert!(a.is_finite() && a > 0.0, "gamma_q requires finite a > 0");
    assert!(!x.is_nan(), "gamma_q requires non-NaN x");
    if x <= 0.0 {
        return 1.0;
    }
    if !x.is_finite() {
        return 0.0;
    }
    if a >= 1e5 {
        return gamma_q_temme(a, x);
    }
    if x < a || x - a < 1.0 {
        let mut term = 1.0;
        let mut sum = 1.0;
        for n in 1..=10_000 {
            term *= x / (a + n as f64);
            sum += term;
            if term <= sum * 1e-17 {
                break;
            }
        }
        let p = (a * x.ln() - x - ln_gamma(a + 1.0) + sum.ln()).exp();
        (1.0 - p).clamp(0.0, 1.0)
    } else {
        const TINY: f64 = 1e-300;
        let mut b = (x - a) + 1.0;
        let mut c = 1.0 / TINY;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..10_000 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < TINY {
                d = TINY;
            }
            c = b + an / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            let delta = d * c;
            h *= delta;
            if (delta - 1.0).abs() < 1e-16 {
                break;
            }
        }
        ((a * x.ln() - x - ln_gamma(a)).exp() * h).clamp(0.0, 1.0)
    }
}

/// Upper `alpha` critical value of a chi-square distribution with `df` degrees of freedom.
pub fn chi2_upper_quantile(df: usize, alpha: f64) -> f64 {
    assert!(df >= 1, "chi2_upper_quantile requires df >= 1");
    assert!(
        alpha.is_finite() && alpha > 0.0 && alpha < 1.0,
        "chi2_upper_quantile requires alpha in (0, 1), got {alpha}"
    );
    let a = df as f64 / 2.0;
    let mut hi = (df as f64).max(1.0) * 10.0 + 50.0;
    while gamma_q(a, hi / 2.0) > alpha {
        hi *= 2.0;
    }
    let mut lo = 0.0;
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if gamma_q(a, mid / 2.0) > alpha {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Pearson chi-square goodness-of-fit statistic `sum_i (O_i - N p_i)^2 / (N p_i)` (`+inf` if `O_i > 0` where `p_i == 0`).
pub fn chi2_statistic(observed: &[u64], expected_probs: &[f64]) -> f64 {
    assert!(
        !observed.is_empty(),
        "chi2_statistic requires non-empty bins"
    );
    assert_eq!(observed.len(), expected_probs.len());
    let total_u128: u128 = observed.iter().copied().map(u128::from).sum();
    assert!(
        total_u128 > 0,
        "chi2_statistic requires positive total count"
    );
    let prob_sum: f64 = expected_probs.iter().sum();
    assert!(
        expected_probs.iter().all(|&p| p.is_finite() && p >= 0.0) && (prob_sum - 1.0).abs() <= 1e-9,
        "expected_probs must be non-negative and sum to 1 (sum={prob_sum})"
    );
    let total = total_u128 as f64;
    observed
        .iter()
        .zip(expected_probs)
        .map(|(&obs, &p)| {
            let exp = total * p;
            if exp == 0.0 {
                if obs == 0 { 0.0 } else { f64::INFINITY }
            } else {
                (obs as f64 - exp).powi(2) / exp
            }
        })
        .sum()
}

/// One-sample Kolmogorov–Smirnov statistic `D_n = sup_x |F_n(x) - F(x)|`.
pub fn ks_statistic<F: Fn(f64) -> f64>(samples: &[f64], cdf: F) -> f64 {
    assert!(!samples.is_empty());
    assert!(
        samples.iter().all(|x| !x.is_nan()),
        "ks_statistic samples must not contain NaN"
    );
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len() as f64;
    let mut d_max = 0.0_f64;
    for (i, &x) in sorted.iter().enumerate() {
        let raw_f = cdf(x);
        assert!(!raw_f.is_nan(), "ks_statistic CDF returned NaN");
        let f_x = raw_f.clamp(0.0, 1.0);
        let d_lo = f_x - (i as f64) / n;
        let d_hi = ((i + 1) as f64) / n - f_x;
        d_max = d_max.max(d_lo.abs()).max(d_hi.abs());
    }
    d_max
}

/// Asymptotic Kolmogorov survival probability `P(sqrt(n) D_n >= lambda)` with Stephens' finite-`n` correction.
pub fn ks_pvalue(d: f64, n: usize) -> f64 {
    assert!(n >= 1, "ks_pvalue requires n >= 1");
    assert!(
        d.is_finite() && d >= 0.0,
        "ks_pvalue requires finite d >= 0, got {d}"
    );
    let root_n = (n as f64).sqrt();
    let lambda = (root_n + 0.12 + 0.11 / root_n) * d;
    if lambda < 0.04 {
        return 1.0;
    }
    if lambda < 0.8 {
        // Jacobi theta dual series for fast small-lambda convergence.
        let coeff = (2.0 * std::f64::consts::PI).sqrt() / lambda;
        let base = -(std::f64::consts::PI * std::f64::consts::PI) / (8.0 * lambda * lambda);
        let mut sum = 0.0;
        for k in 1..=200 {
            let odd = (2 * k - 1) as f64;
            let term = (odd * odd * base).exp();
            sum += term;
            if term <= sum * 1e-16 {
                break;
            }
        }
        return (1.0 - coeff * sum).clamp(0.0, 1.0);
    }
    let mut sum = 0.0;
    for k in 1..=200 {
        let sign = if k % 2 == 1 { 1.0 } else { -1.0 };
        let term = 2.0 * sign * (-2.0 * (k as f64).powi(2) * lambda * lambda).exp();
        sum += term;
        if term.abs() < 1e-16 {
            break;
        }
    }
    sum.clamp(0.0, 1.0)
}

fn is_strongly_connected(rates: &[Vec<f64>]) -> bool {
    let n = rates.len();
    if n <= 1 {
        return true;
    }
    let reachable = |reverse: bool| -> usize {
        let mut seen = vec![false; n];
        let mut stack = vec![0_usize];
        seen[0] = true;
        let mut count = 1_usize;
        while let Some(u) = stack.pop() {
            for (v, seen_v) in seen.iter_mut().enumerate() {
                if u != v && !*seen_v {
                    let edge = if reverse { rates[v][u] } else { rates[u][v] };
                    if edge > 0.0 {
                        *seen_v = true;
                        count += 1;
                        stack.push(v);
                    }
                }
            }
        }
        count
    };
    reachable(false) == n && reachable(true) == n
}

#[derive(Clone, Copy, Debug)]
struct ScaledNonNeg {
    m: f64,
    e: i64,
}

impl ScaledNonNeg {
    const ZERO: Self = Self { m: 0.0, e: 0 };

    fn from_f64(x: f64) -> Self {
        if x == 0.0 {
            return Self::ZERO;
        }
        let (x_norm, bias_adj) = if x < f64::MIN_POSITIVE {
            (x * (1_u64 << 54) as f64, -54_i64)
        } else {
            (x, 0_i64)
        };
        let bits = x_norm.to_bits();
        let e = ((bits >> 52) & 0x7ff) as i64 - 1022 + bias_adj;
        let m = f64::from_bits((bits & ((1_u64 << 52) - 1)) | (0x3fe_u64 << 52));
        Self { m, e }
    }

    fn add(self, rhs: Self) -> Self {
        if self.m == 0.0 {
            return rhs;
        }
        if rhs.m == 0.0 {
            return self;
        }
        let (hi, lo) = if self.e >= rhs.e {
            (self, rhs)
        } else {
            (rhs, self)
        };
        let diff = hi.e - lo.e;
        if diff > 54 {
            return hi;
        }
        let sum = hi.m + lo.m * 0.5_f64.powi(diff as i32);
        if sum >= 1.0 {
            Self {
                m: 0.5 * sum,
                e: hi.e + 1,
            }
        } else {
            Self { m: sum, e: hi.e }
        }
    }

    fn mul(self, rhs: Self) -> Self {
        if self.m == 0.0 || rhs.m == 0.0 {
            return Self::ZERO;
        }
        let prod = self.m * rhs.m;
        if prod < 0.5 {
            Self {
                m: 2.0 * prod,
                e: self.e + rhs.e - 1,
            }
        } else {
            Self {
                m: prod,
                e: self.e + rhs.e,
            }
        }
    }

    fn div(self, rhs: Self) -> Self {
        assert!(rhs.m > 0.0, "ScaledNonNeg division by zero");
        if self.m == 0.0 {
            return Self::ZERO;
        }
        let quot = self.m / rhs.m;
        if quot >= 1.0 {
            Self {
                m: 0.5 * quot,
                e: self.e - rhs.e + 1,
            }
        } else {
            Self {
                m: quot,
                e: self.e - rhs.e,
            }
        }
    }

    fn abs_rel_diff(self, rhs: Self) -> f64 {
        let (hi, lo) = if self.e > rhs.e || (self.e == rhs.e && self.m >= rhs.m) {
            (self, rhs)
        } else {
            (rhs, self)
        };
        if hi.m == 0.0 {
            return 0.0;
        }
        let diff = hi.e - lo.e;
        if diff > 54 {
            return 1.0;
        }
        (hi.m - lo.m * 0.5_f64.powi(diff as i32)).abs() / hi.m
    }

    fn to_f64(self) -> f64 {
        if self.m == 0.0 || self.e < -1075 {
            return 0.0;
        }
        let e1 = self.e.clamp(-1020, 1023) as i32;
        let e2 = (self.e - e1 as i64).clamp(-1022, 1023) as i32;
        (self.m * 2.0_f64.powi(e1)) * 2.0_f64.powi(e2)
    }
}

/// Solves `Q^T pi = 0`, `sum_i pi_i = 1` for an irreducible finite-state CTMC rate matrix `rates[i][j]` (`i != j`)
/// via subtraction-free Grassmann–Taksar–Heyman state reduction (*Oper. Res.* **33**, 1107, 1985).
///
/// Componentwise relative flow balance is checked on the internal radix-2 scaled weights before
/// converting to `f64`; positive stationary weights below the `f64` subnormal range may round to
/// `0.0` in the returned vector.
pub fn solve_stationary_ctmc(rates: &[Vec<f64>]) -> Vec<f64> {
    let n = rates.len();
    assert!(n >= 1, "solve_stationary_ctmc requires at least one state");
    let mut has_positive = false;
    for (i, row) in rates.iter().enumerate() {
        assert_eq!(row.len(), n);
        assert!(
            row[i].is_finite(),
            "CTMC diagonal entry rates[{i}][{i}] must be finite, got {}",
            row[i]
        );
        for (j, &r) in row.iter().enumerate() {
            if i != j {
                assert!(
                    r.is_finite() && r >= 0.0,
                    "CTMC off-diagonal rate rates[{i}][{j}] must be finite and non-negative, got {r}"
                );
                if r > 0.0 {
                    has_positive = true;
                }
            }
        }
    }
    if n == 1 {
        return vec![1.0];
    }
    assert!(
        has_positive && is_strongly_connected(rates),
        "CTMC rate matrix is reducible"
    );

    let orig: Vec<Vec<ScaledNonNeg>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    if i == j {
                        ScaledNonNeg::ZERO
                    } else {
                        ScaledNonNeg::from_f64(rates[i][j])
                    }
                })
                .collect()
        })
        .collect();
    let mut w = orig.clone();

    for k in (1..n).rev() {
        let mut s = ScaledNonNeg::ZERO;
        for &wkj in &w[k][..k] {
            s = s.add(wkj);
        }
        assert!(s.m > 0.0, "CTMC state reduction encountered isolated block");
        for row in w.iter_mut().take(k) {
            row[k] = row[k].div(s);
        }
        let wk_prefix = w[k][..k].to_vec();
        for (i, row) in w.iter_mut().enumerate().take(k) {
            let wik = row[k];
            if wik.m == 0.0 {
                continue;
            }
            for (j, &wkj) in wk_prefix.iter().enumerate() {
                if i != j && wkj.m > 0.0 {
                    row[j] = row[j].add(wik.mul(wkj));
                }
            }
        }
    }

    let mut u = vec![ScaledNonNeg::ZERO; n];
    u[0] = ScaledNonNeg::from_f64(1.0);
    let mut norm = u[0];
    for j in 1..n {
        let mut sum = ScaledNonNeg::ZERO;
        for i in 0..j {
            sum = sum.add(u[i].mul(w[i][j]));
        }
        u[j] = sum;
        norm = norm.add(sum);
    }

    let pi_scaled: Vec<ScaledNonNeg> = u.into_iter().map(|ui| ui.div(norm)).collect();
    let tol = (n as f64) * 1e-12;
    for i in 0..n {
        let mut inflow = ScaledNonNeg::ZERO;
        let mut out_rate = ScaledNonNeg::ZERO;
        for j in 0..n {
            if i != j {
                inflow = inflow.add(pi_scaled[j].mul(orig[j][i]));
                out_rate = out_rate.add(orig[i][j]);
            }
        }
        let outflow = pi_scaled[i].mul(out_rate);
        let rel_err = inflow.abs_rel_diff(outflow);
        assert!(
            rel_err <= tol,
            "CTMC flow balance residual {rel_err:e} at state {i} exceeds {tol:e}"
        );
    }

    let mut pi: Vec<f64> = pi_scaled.into_iter().map(ScaledNonNeg::to_f64).collect();
    let sum_pi: f64 = pi.iter().sum();
    assert!(
        sum_pi.is_finite() && (sum_pi - 1.0).abs() <= 1e-12,
        "CTMC stationary distribution failed normalization (sum={sum_pi})"
    );
    for p in &mut pi {
        *p /= sum_pi;
    }
    pi
}

#[derive(Clone, Copy, Debug, Default)]
struct Dd(f64, f64);

#[inline]
fn dd_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    if !s.is_finite() {
        return (s, 0.0);
    }
    let a_prime = s - b;
    let b_prime = s - a_prime;
    (s, (a - a_prime) + (b - b_prime))
}

#[inline]
fn dd_two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    if p == 0.0 || !p.is_finite() {
        (p, 0.0)
    } else {
        (p, a.mul_add(b, -p))
    }
}

impl Dd {
    const ZERO: Self = Self(0.0, 0.0);

    #[inline]
    fn from_f64(x: f64) -> Self {
        Self(x, 0.0)
    }

    #[inline]
    fn neg(self) -> Self {
        Self(-self.0, -self.1)
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        let (s, e) = dd_two_sum(self.0, rhs.0);
        let (s2, e2) = dd_two_sum(self.1, rhs.1);
        let (hi, lo) = dd_two_sum(s, e + s2);
        let (hi, lo) = dd_two_sum(hi, lo + e2);
        Self(hi, lo)
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let (p, e) = dd_two_prod(self.0, rhs.0);
        if !p.is_finite() {
            return Self(p, 0.0);
        }
        let (hi, lo) = dd_two_sum(p, e + self.0 * rhs.1 + self.1 * rhs.0);
        Self(hi, lo)
    }

    #[inline]
    fn div(self, rhs: Self) -> Self {
        let q1 = self.0 / rhs.0;
        if !q1.is_finite() {
            return Self(q1, 0.0);
        }
        let r = self.add(rhs.mul(Self::from_f64(q1)).neg());
        let q2 = r.0 / rhs.0;
        let r2 = r.add(rhs.mul(Self::from_f64(q2)).neg());
        let q3 = r2.0 / rhs.0;
        let (hi, lo) = dd_two_sum(q1, q2);
        Self(hi, lo).add(Self::from_f64(q3))
    }

    #[inline]
    fn div_u32(self, k: u32) -> Self {
        let kf = k as f64;
        let q1 = self.0 / kf;
        let (p, e) = dd_two_prod(q1, kf);
        let rem = (self.0 - p) - e + self.1;
        let (hi, lo) = dd_two_sum(q1, rem / kf);
        Self(hi, lo)
    }

    #[inline]
    fn scale_pow2(self, f: f64) -> Self {
        Self(self.0 * f, self.1 * f)
    }

    #[inline]
    fn to_f64(self) -> f64 {
        self.0 + self.1
    }
}

fn dd_mat_mul(a: &[Vec<Dd>], b: &[Vec<Dd>]) -> Vec<Vec<Dd>> {
    let n = a.len();
    let mut out = vec![vec![Dd::ZERO; n]; n];
    for i in 0..n {
        for k in 0..n {
            let aik = a[i][k];
            if aik.0 == 0.0 && aik.1 == 0.0 {
                continue;
            }
            for j in 0..n {
                let bkj = b[k][j];
                if bkj.0 == 0.0 && bkj.1 == 0.0 && !aik.0.is_nan() {
                    continue;
                }
                out[i][j] = out[i][j].add(aik.mul(bkj));
            }
        }
    }
    out
}

fn reanchor_zero_row_sums(m: &mut [Vec<Dd>], closed_zero_rows: &[bool]) {
    for (i, (row, &closed)) in m.iter_mut().zip(closed_zero_rows).enumerate() {
        if !closed {
            continue;
        }
        let mut off = Dd::ZERO;
        for (j, &cell) in row.iter().enumerate() {
            if i != j {
                off = off.add(cell);
            }
        }
        row[i] = off.neg();
    }
}

fn normalize_closed_rows(p: &mut [Vec<Dd>], closed_zero_rows: &[bool]) {
    for (row, &closed) in p.iter_mut().zip(closed_zero_rows) {
        if !closed {
            continue;
        }
        let mut sum = Dd::ZERO;
        for &cell in row.iter() {
            sum = sum.add(cell);
        }
        if sum.0 > 0.0 && sum.0.is_finite() && !(sum.0 == 1.0 && sum.1 == 0.0) {
            for cell in row.iter_mut() {
                *cell = cell.div(sum);
            }
        }
    }
}

fn exp_scaled_dd(
    mut scaled: Vec<Vec<Dd>>,
    scale_exp: u32,
    closed_zero_rows: &[bool],
) -> Vec<Vec<Dd>> {
    let n = scaled.len();
    let any_closed = closed_zero_rows.iter().any(|&c| c);
    if any_closed {
        reanchor_zero_row_sums(&mut scaled, closed_zero_rows);
    }
    let mut p = scaled.clone();
    for (i, row) in p.iter_mut().enumerate() {
        row[i] = row[i].add(Dd::from_f64(1.0));
    }
    let mut term = scaled.clone();
    for k in 2..=25 {
        let next = dd_mat_mul(&term, &scaled);
        for i in 0..n {
            for j in 0..n {
                term[i][j] = next[i][j].div_u32(k);
                p[i][j] = p[i][j].add(term[i][j]);
            }
        }
    }
    if any_closed {
        normalize_closed_rows(&mut p, closed_zero_rows);
    }
    for _ in 0..scale_exp {
        p = dd_mat_mul(&p, &p);
        if any_closed {
            normalize_closed_rows(&mut p, closed_zero_rows);
        }
    }
    p
}

fn expm1_scaled_dd(
    mut scaled: Vec<Vec<Dd>>,
    scale_exp: u32,
    closed_zero_rows: &[bool],
) -> Vec<Vec<Dd>> {
    let n = scaled.len();
    let any_closed = closed_zero_rows.iter().any(|&c| c);
    if any_closed {
        reanchor_zero_row_sums(&mut scaled, closed_zero_rows);
    }
    let mut a = scaled.clone();
    let mut term = scaled.clone();
    for k in 2..=25 {
        let next = dd_mat_mul(&term, &scaled);
        for i in 0..n {
            for j in 0..n {
                term[i][j] = next[i][j].div_u32(k);
                a[i][j] = a[i][j].add(term[i][j]);
            }
        }
    }
    if any_closed {
        reanchor_zero_row_sums(&mut a, closed_zero_rows);
    }
    for _ in 0..scale_exp {
        let sq = dd_mat_mul(&a, &a);
        for i in 0..n {
            for j in 0..n {
                a[i][j] = a[i][j].scale_pow2(2.0).add(sq[i][j]);
            }
        }
        if any_closed {
            reanchor_zero_row_sums(&mut a, closed_zero_rows);
        }
    }
    a
}

/// Matrix exponential `exp(m)` via rescaled scaling-and-squaring in double-double precision.
pub fn mat_exp(m: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = m.len();
    assert!(
        m.iter()
            .all(|row| row.len() == n && row.iter().all(|v| v.is_finite())),
        "mat_exp requires a square matrix with finite entries"
    );
    if n == 0 {
        return Vec::new();
    }
    let max_entry = m.iter().flatten().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if max_entry == 0.0 {
        let mut id = vec![vec![0.0; n]; n];
        for (i, row) in id.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        return id;
    }
    let rescaled_norm = m
        .iter()
        .map(|row| row.iter().map(|&v| v.abs() / max_entry).sum::<f64>())
        .fold(0.0_f64, f64::max);
    let log2_norm = max_entry.log2() + rescaled_norm.log2();
    let scale_exp = if log2_norm > -1.0 {
        (log2_norm + 1.0).ceil().max(0.0) as u32
    } else {
        0
    };
    let s1 = scale_exp.min(1022) as i32;
    let s2 = (scale_exp - s1 as u32).min(1022) as i32;
    let f1 = 0.5_f64.powi(s1);
    let f2 = 0.5_f64.powi(s2);
    let mut closed_zero_rows: Vec<bool> = m
        .iter()
        .enumerate()
        .map(|(i, row)| {
            row[i] <= 0.0 && {
                let row_max = row.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
                let pre = if row_max > 1e290 {
                    f64::MIN_POSITIVE
                } else {
                    1.0
                };
                let mut off = Dd::ZERO;
                let mut nonneg = true;
                for (j, &v) in row.iter().enumerate() {
                    if i != j {
                        if v < 0.0 {
                            nonneg = false;
                            break;
                        }
                        off = off.add(Dd::from_f64(v * pre));
                    }
                }
                nonneg && off.add(Dd::from_f64(row[i] * pre)).to_f64() == 0.0
            }
        })
        .collect();
    loop {
        let mut changed = false;
        for i in 0..n {
            if closed_zero_rows[i]
                && m[i]
                    .iter()
                    .enumerate()
                    .any(|(j, &v)| v != 0.0 && !closed_zero_rows[j])
            {
                closed_zero_rows[i] = false;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let scaled: Vec<Vec<Dd>> = m
        .iter()
        .map(|row| row.iter().map(|&v| Dd::from_f64((v * f1) * f2)).collect())
        .collect();
    let p = exp_scaled_dd(scaled, scale_exp, &closed_zero_rows);
    p.into_iter()
        .map(|row| row.into_iter().map(Dd::to_f64).collect())
        .collect()
}

/// Exact phase-type absorption CDF `F(t) = 1 - alpha_0^T exp(t S) 1` on transient states.
pub fn absorbing_escape_cdf(
    transient_rates: &[Vec<f64>],
    exit_rates: &[f64],
    initial_dist: &[f64],
    t: f64,
) -> f64 {
    assert!(t.is_finite(), "absorbing_escape_cdf requires finite t");
    let n = transient_rates.len();
    assert!(
        n >= 1,
        "absorbing_escape_cdf requires at least one transient state"
    );
    assert_eq!(exit_rates.len(), n);
    assert_eq!(initial_dist.len(), n);
    let mut max_rate = 0.0_f64;
    for i in 0..n {
        assert_eq!(transient_rates[i].len(), n);
        assert!(
            exit_rates[i].is_finite() && exit_rates[i] >= 0.0,
            "exit_rates[{i}] must be finite and non-negative"
        );
        assert!(
            initial_dist[i].is_finite() && initial_dist[i] >= 0.0,
            "initial_dist[{i}] must be finite and non-negative"
        );
        max_rate = max_rate.max(exit_rates[i]);
        for (j, &r) in transient_rates[i].iter().enumerate() {
            if i != j {
                assert!(
                    r.is_finite() && r >= 0.0,
                    "transient_rates[{i}][{j}] must be finite and non-negative"
                );
                max_rate = max_rate.max(r);
            }
        }
    }
    let dist_sum: f64 = initial_dist.iter().sum();
    assert!(
        (dist_sum - 1.0).abs() <= 1e-9,
        "initial_dist must sum to 1, got {dist_sum}"
    );
    if t <= 0.0 || max_rate == 0.0 {
        return 0.0;
    }
    let rescaled_row_max = (0..n)
        .map(|i| {
            let off: f64 = transient_rates[i]
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != i)
                .map(|(_, &r)| r / max_rate)
                .sum();
            2.0 * (off + exit_rates[i] / max_rate)
        })
        .fold(0.0_f64, f64::max);
    let log2_norm = t.log2() + max_rate.log2() + rescaled_row_max.log2();
    let scale_exp = if log2_norm > -1.0 {
        (log2_norm + 1.0).ceil().max(0.0) as u32
    } else {
        0
    };
    let s1 = scale_exp.min(1022) as i32;
    let rem = scale_exp - s1 as u32;
    let s2 = rem.min(1022) as i32;
    let s3 = (rem - s2 as u32).min(1022) as i32;
    let f1 = 0.5_f64.powi(s1);
    let f2 = 0.5_f64.powi(s2);
    let f3 = 0.5_f64.powi(s3);
    let scale_rate = |r: f64| -> Dd {
        let prod = r * t;
        if prod.is_finite() {
            let (p, e) = dd_two_prod(r, t);
            Dd::from_f64(p)
                .add(Dd::from_f64(e))
                .scale_pow2(f1)
                .scale_pow2(f2)
                .scale_pow2(f3)
        } else {
            let (p, e) = dd_two_prod(r * f1, t * f2);
            Dd(p * f3, e * f3)
        }
    };
    let m = n + 1;
    let mut scaled = vec![vec![Dd::ZERO; m]; m];
    for i in 0..n {
        for (j, &r) in transient_rates[i].iter().enumerate() {
            if i != j && r > 0.0 {
                scaled[i][j] = scale_rate(r);
            }
        }
        if exit_rates[i] > 0.0 {
            scaled[i][n] = scale_rate(exit_rates[i]);
        }
    }
    let a = expm1_scaled_dd(scaled, scale_exp, &vec![true; m]);
    let mut absorbed = Dd::ZERO;
    for (i, &p0) in initial_dist.iter().enumerate() {
        absorbed = absorbed.add(a[i][n].mul(Dd::from_f64(p0)));
    }
    absorbed.to_f64().clamp(0.0, 1.0)
}
