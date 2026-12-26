//! Fe–Cr pair-interaction energetics of Martínez, Senninger, Fu, and Soisson,
//! *Phys. Rev. B* **86**, 224109 (2012), doi:10.1103/PhysRevB.86.224109 ("M12"),
//! with `Ω(x, T)` from Levesque, Martínez, Fu, Nastar, and Soisson,
//! *Phys. Rev. B* **84**, 184205 (2011), doi:10.1103/PhysRevB.84.184205 (PWSCF-PAW Table I).
//!
//! Model conventions:
//! - 1NN and 2NN bonds (`g_2NN = 0.5 * g_1NN`); Einstein + linear `c_P` from M12 Table I,
//!   with `h_AA = +2H/11`, `s_AA = +2S/11`, and `s_FeCr` carrying `-Omega(x)/(11 Theta)`.
//! - Local Cr concentration `x = (n_Cr(s) + n_Cr(t)) / 30` over `{s} ∪ 1NN ∪ 2NN`,
//!   treating vacancies and saddle-end empty sites as non-Cr.
//! - Saddle-point interactions `g_tilde[jumper][spectator]` are fitted at construction to
//!   reproduce pure-metal and dilute-solute migration free energies from M12 Table I.
//! - Because M12 has no global lower bound on `raw = E_saddle - E_initial`, [`BarrierFloorPolicy`]
//!   controls transitions where `raw < max(0, dE)` (default [`BarrierFloorPolicy::SymmetricFloor`]
//!   raises the saddle to `max(G_initial, G_final)` so forward/reverse detailed balance stays exact).

use std::error::Error;

use okrates_core::Checkpointable;

use crate::bcc::{BccLattice, SADDLE_SITE_INDICES};
use crate::fecr::{
    Energetics, FeCrError, FeCrJump, FeCrModel, FeCrState, Species, decode_fecr_state,
    encode_fecr_common_params, encode_fecr_state,
};
use crate::vacancy::BOLTZMANN_EV_PER_K;

/// M12 and Levesque Table I constants (energies in eV, entropies in `k_B`, temperatures in K).
pub mod params {
    pub const H0_FE: f64 = -4.28;
    pub const H0_CR: f64 = -4.10;
    pub const CP_THETA_FE: f64 = 310.0;
    pub const CP_LINEAR_FE: f64 = 6.64e-4;
    pub const CP_THETA_CR: f64 = 360.0;
    pub const CP_LINEAR_CR: f64 = 5.0e-4;
    pub const DHF_V_FE: f64 = 2.18;
    pub const DHF_V_CR: f64 = 2.33;
    pub const DSF_V_FE: f64 = 4.1;
    pub const DSF_V_CR: f64 = 4.1;
    pub const THETA_K: f64 = 1480.0;
    pub const DH0_FE: f64 = 0.69;
    pub const DH2_FE: f64 = 0.57;
    pub const DH0_CR: f64 = 0.78;
    pub const DH2_CR: f64 = 0.70;
    pub const DS_MIG: f64 = 2.1;
    pub const OMEGA_ALPHA: f64 = 0.070;
    pub const OMEGA_BETA: f64 = -2.288;
    pub const OMEGA_GAMMA: f64 = 4.439;
    pub const OMEGA_DELTA: f64 = -2.480;
    pub const NU_FE: f64 = 1e13;
    pub const NU_CR: f64 = 1e13;
}

use params::*;

const LOCAL_DENOMINATOR: f64 = 30.0;
const MIN_CELLS: usize = 3;
/// Maximum size of a [`region`]: two disjoint `{s} ∪ 1NN ∪ 2NN` shells of 15 sites.
const REGION_MAX: usize = 30;

/// Handling of M12 jumps whose raw pair-model barrier falls below `max(0, dE)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BarrierFloorPolicy {
    /// Clamps barrier to `max(raw, max(0, dE))`, preserving exact detailed balance.
    #[default]
    SymmetricFloor,
    /// Returns the raw pair-model barrier without clamping.
    Unfloored,
    /// Signals an invalid transition (`NaN` barrier -> `SimError::InvalidRate`) without panicking.
    Strict,
}

impl BarrierFloorPolicy {
    pub(crate) fn to_byte(self) -> u8 {
        match self {
            Self::SymmetricFloor => 0,
            Self::Unfloored => 1,
            Self::Strict => 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cell {
    Fe,
    Cr,
    Vacancy,
    Empty,
}

impl From<Species> for Cell {
    fn from(species: Species) -> Self {
        match species {
            Species::Fe => Self::Fe,
            Species::Cr => Self::Cr,
            Species::Vacancy => Self::Vacancy,
        }
    }
}

#[inline]
fn cr_count_raw(lattice: &BccLattice, occupancy: &[Species], site: usize) -> u32 {
    let neighbors = lattice.neighbors(site);
    let second = lattice.second_neighbors(site);
    let mut n = u32::from(matches!(occupancy[site], Species::Cr));
    let mut k = 0;
    while k < 8 {
        n += u32::from(matches!(occupancy[neighbors[k]], Species::Cr));
        k += 1;
    }
    let mut k = 0;
    while k < 6 {
        n += u32::from(matches!(occupancy[second[k]], Species::Cr));
        k += 1;
    }
    n
}

fn is_mixed(a: Cell, b: Cell) -> bool {
    matches!((a, b), (Cell::Fe, Cell::Cr) | (Cell::Cr, Cell::Fe))
}

#[inline]
fn hash_site(site: usize) -> usize {
    (((site as u32).wrapping_mul(0x9e37_79b9)) >> 26) as usize
}

#[inline]
fn lookup_region(map_key: &[usize; 64], map_val: &[u16; 64], site: usize) -> u16 {
    let mut slot = hash_site(site);
    loop {
        let k = map_key[slot];
        if k == site {
            return map_val[slot];
        }
        if k == usize::MAX {
            return 0;
        }
        slot = (slot + 1) & 63;
    }
}

#[inline]
fn delta_of(fl: u8, dw0: i32, dw1: i32) -> i32 {
    (if (fl & 0x13) != 0 { dw0 } else { 0 }) + (if (fl & 0x2c) != 0 { dw1 } else { 0 })
}

fn omega(x: f64) -> f64 {
    (x - OMEGA_ALPHA) * (OMEGA_BETA * x * x + OMEGA_GAMMA * x + OMEGA_DELTA)
}

fn cp_integrals(theta: f64, linear: f64, t: f64) -> (f64, f64) {
    if t == 0.0 {
        return (0.0, 0.0);
    }
    let k = BOLTZMANN_EV_PER_K;
    let u = theta / t;
    let (einstein_h, einstein_s) = if u > 700.0 {
        (0.0, 0.0)
    } else {
        let e = u.exp_m1();
        let ln_term = if u < 1e-3 {
            (-(-u).exp_m1()).ln()
        } else {
            (-(-u).exp()).ln_1p()
        };
        (3.0 * k * theta / e, 3.0 * k * (u / e - ln_term))
    };
    (
        einstein_h + linear * k * t * t / 2.0,
        einstein_s + linear * k * t,
    )
}

/// Sorted, deduplicated union of `{c0} ∪ 1NN(c0) ∪ 2NN(c0) ∪ {c1} ∪ 1NN(c1) ∪ 2NN(c1)` with
/// 6-bit shell membership flags (`0x10 = c0`, `0x01 = 1NN(c0)`, `0x02 = 2NN(c0)`,
/// `0x20 = c1`, `0x04 = 1NN(c1)`, `0x08 = 2NN(c1)`), plus `(idx_c0, idx_c1)`.
fn build_region(
    lattice: &BccLattice,
    c0: usize,
    c1: usize,
) -> ([usize; REGION_MAX], [u8; REGION_MAX], usize, usize, usize) {
    debug_assert_ne!(c0, c1);
    let mut items = [0_u64; REGION_MAX];
    let mut n = 0_usize;
    let mut push = |site: usize, bit: u8| {
        items[n] = ((site as u64) << 8) | u64::from(bit);
        n += 1;
    };
    push(c0, 0x10);
    for &t in lattice.neighbors(c0) {
        push(t, 0x01);
    }
    for &t in lattice.second_neighbors(c0) {
        push(t, 0x02);
    }
    push(c1, 0x20);
    for &t in lattice.neighbors(c1) {
        push(t, 0x04);
    }
    for &t in lattice.second_neighbors(c1) {
        push(t, 0x08);
    }
    debug_assert_eq!(n, REGION_MAX);

    for i in 1..REGION_MAX {
        let x = items[i];
        let mut j = i;
        while j > 0 && items[j - 1] > x {
            items[j] = items[j - 1];
            j -= 1;
        }
        items[j] = x;
    }

    let mut region = [0_usize; REGION_MAX];
    let mut flags = [0_u8; REGION_MAX];
    let mut len = 0_usize;
    let mut idx_c0 = 0_usize;
    let mut idx_c1 = 0_usize;
    for &x in &items {
        let site = (x >> 8) as usize;
        let fl = (x & 0xff) as u8;
        let idx = if len > 0 && region[len - 1] == site {
            flags[len - 1] |= fl;
            len - 1
        } else {
            region[len] = site;
            flags[len] = fl;
            len += 1;
            len - 1
        };
        if (fl & 0x10) != 0 {
            idx_c0 = idx;
        } else if (fl & 0x20) != 0 {
            idx_c1 = idx;
        }
    }
    (region, flags, len, idx_c0, idx_c1)
}

/// Number of θ in [`Martinez2012::ln_rate_derivatives`].
pub const MIGRATION_PARAMETER_COUNT: usize = 6;

/// Spectator sites of the saddle for `p` jumping into `q`: 1NN of `p` that are 2NN of `q`,
/// then 2NN of `p` that are 1NN of `q`, each in neighbour-table order (`None` if `q` is not a
/// 1NN of `p`).
fn saddle_spectators(lattice: &BccLattice, q: usize, p: usize) -> Option<[usize; 6]> {
    let dir = lattice.neighbors(p).iter().position(|&k| k == q)?;
    let (nb_idx, sn_idx) = SADDLE_SITE_INDICES[dir];
    let (nb, sn) = (lattice.neighbors(p), lattice.second_neighbors(p));
    Some([
        nb[nb_idx[0] as usize],
        nb[nb_idx[1] as usize],
        nb[nb_idx[2] as usize],
        sn[sn_idx[0] as usize],
        sn[sn_idx[1] as usize],
        sn[sn_idx[2] as usize],
    ])
}

/// Temperature- and local-concentration-dependent M12 1NN/2NN pair energetics (energies in eV, rates in s⁻¹).
#[derive(Clone, Debug)]
pub struct Martinez2012 {
    temperature_k: f64,
    nu: [f64; 2],
    saddle: [[f64; 2]; 2],
    g_aa: [f64; 2],
    g_av: [f64; 2],
    omega_scale: f64,
    fe_cr_bond_table: [f64; 61],
    policy: BarrierFloorPolicy,
    floor_activations: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

impl Martinez2012 {
    /// Creates M12 energetics at `temperature_k >= 0` (`0 K` allowed for static checks) using [`BarrierFloorPolicy::SymmetricFloor`].
    pub fn new(temperature_k: f64) -> Result<Self, FeCrError> {
        Self::with_policy(
            temperature_k,
            NU_FE,
            NU_CR,
            BarrierFloorPolicy::SymmetricFloor,
        )
    }

    pub fn with_attempt_frequencies(
        temperature_k: f64,
        nu_fe: f64,
        nu_cr: f64,
    ) -> Result<Self, FeCrError> {
        Self::with_policy(
            temperature_k,
            nu_fe,
            nu_cr,
            BarrierFloorPolicy::SymmetricFloor,
        )
    }

    pub fn with_policy(
        temperature_k: f64,
        nu_fe: f64,
        nu_cr: f64,
        policy: BarrierFloorPolicy,
    ) -> Result<Self, FeCrError> {
        for nu in [nu_fe, nu_cr] {
            if !nu.is_finite() || nu <= 0.0 {
                return Err(FeCrError::AttemptFrequency(nu));
            }
        }
        if !temperature_k.is_finite() || temperature_k < 0.0 {
            return Err(FeCrError::Temperature(temperature_k));
        }
        let t = temperature_k;
        let k = BOLTZMANN_EV_PER_K;
        let kt = t * k;
        let gibbs = |h0: f64, theta: f64, linear: f64| {
            let (ih, is) = cp_integrals(theta, linear, t);
            h0 + ih - t * is
        };
        let g_aa = [
            2.0 * gibbs(H0_FE, CP_THETA_FE, CP_LINEAR_FE) / 11.0,
            2.0 * gibbs(H0_CR, CP_THETA_CR, CP_LINEAR_CR) / 11.0,
        ];
        let g_av = [
            (DHF_V_FE - kt * DSF_V_FE) / 11.0 + g_aa[0] / 2.0,
            (DHF_V_CR - kt * DSF_V_CR) / 11.0 + g_aa[1] / 2.0,
        ];
        let omega_scale = (1.0 - t / THETA_K) / 11.0;
        let mid_aa = 0.5 * (g_aa[0] + g_aa[1]);
        let fe_cr_bond_table = std::array::from_fn(|n_sum| {
            let x = f64::from(n_sum as u32) / LOCAL_DENOMINATOR;
            mid_aa - omega(x) * omega_scale
        });
        let mut model = Self {
            temperature_k,
            nu: [nu_fe, nu_cr],
            saddle: [[0.0; 2]; 2],
            g_aa,
            g_av,
            omega_scale,
            fe_cr_bond_table,
            policy,
            floor_activations: std::sync::Arc::default(),
        };
        model.fit_saddle([DH0_FE, DH2_CR, DH0_CR, DH2_FE]);
        if !kt.is_finite()
            || !omega_scale.is_finite()
            || model.g_aa.iter().any(|v| !v.is_finite())
            || model.g_av.iter().any(|v| !v.is_finite())
            || model.fe_cr_bond_table.iter().any(|v| !v.is_finite())
            || model.saddle.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(FeCrError::Temperature(temperature_k));
        }
        Ok(model)
    }

    /// Fits the saddle table to `dh = [DH0_FE, DH2_CR, DH0_CR, DH2_FE]` (θ order of
    /// [`Self::ln_rate_derivatives`]); `self.saddle` must be zero on entry.
    fn fit_saddle(&mut self, dh: [f64; 4]) {
        let lattice = BccLattice::new([6, 6, 6]).expect("6x6x6 is a valid lattice");
        let site = |p: [i64; 3]| lattice.site_at(p).expect("valid BCC position");
        let ts = self.temperature_k * BOLTZMANN_EV_PER_K * DS_MIG;
        let dh0 = [dh[0], dh[2]];
        let dh2 = [dh[3], dh[1]];
        let vacancy = site([5, 5, 5]);
        let species = [Species::Fe, Species::Cr];
        let mut saddle = [[0.0; 2]; 2];
        for m in 0..2 {
            let solute = 1 - m;
            let mut occupancy = vec![species[m]; lattice.site_count()];
            occupancy[vacancy] = Species::Vacancy;
            let jumper = site([6, 4, 4]);
            let b = self.barrier_raw(&lattice, &occupancy, vacancy, jumper);
            saddle[m][m] = (dh0[m] - ts - b) / 6.0;

            let jumper = site([4, 4, 4]);
            occupancy[jumper] = species[solute];
            let b = self.barrier_raw(&lattice, &occupancy, vacancy, jumper);
            saddle[solute][m] = (dh2[m] - ts - b) / 6.0;
        }
        self.saddle = saddle;
    }

    pub fn policy(&self) -> BarrierFloorPolicy {
        self.policy
    }

    pub fn attempt_frequencies(&self) -> [f64; 2] {
        self.nu
    }

    /// Saddle interactions `g_tilde[jumper][neighbour]` in eV (`Fe = 0`, `Cr = 1`).
    pub fn saddle_interactions(&self) -> [[f64; 2]; 2] {
        self.saddle
    }

    /// Count of candidate [`Energetics::barrier`] evaluations across all neighbor directions
    /// where `raw < max(0, dE)` (shared across clones; does not equal executed transitions).
    pub fn barrier_floor_evaluations(&self) -> u64 {
        self.floor_activations
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Resets [`Self::barrier_floor_evaluations`] (shared across clones).
    pub fn reset_barrier_floor_evaluations(&self) {
        self.floor_activations
            .store(0, std::sync::atomic::Ordering::Relaxed);
    }

    /// Alias for [`Self::barrier_floor_evaluations`] (counts candidate evaluations, not executed jumps).
    pub fn floor_activations(&self) -> u64 {
        self.barrier_floor_evaluations()
    }

    /// Alias for [`Self::reset_barrier_floor_evaluations`].
    pub fn reset_floor_activations(&self) {
        self.reset_barrier_floor_evaluations();
    }

    /// Returns `true` when the unfloored saddle barrier `E_saddle - E_initial` falls below `max(0, dE)`
    /// without incrementing [`Self::barrier_floor_evaluations`].
    pub fn is_raw_barrier_floored(
        &self,
        lattice: &BccLattice,
        occupancy: &[Species],
        vacancy_site: usize,
        atom_site: usize,
    ) -> bool {
        let (raw, de) =
            self.raw_barrier_and_exchange_delta(lattice, occupancy, vacancy_site, atom_site);
        raw.is_finite() && de.is_finite() && raw < de.max(0.0)
    }

    /// Unfloored `E_saddle - E_initial` in eV (`NaN` if sites violate single-vacancy invariants
    /// or are not nearest neighbours).
    pub fn raw_barrier(
        &self,
        lattice: &BccLattice,
        occupancy: &[Species],
        vacancy_site: usize,
        atom_site: usize,
    ) -> f64 {
        self.barrier_raw(lattice, occupancy, vacancy_site, atom_site)
    }

    #[doc(hidden)]
    pub fn with_saddle_shift(mut self, shift_ev: f64) -> Self {
        for row in &mut self.saddle {
            for g in row {
                *g += shift_ev;
            }
        }
        self
    }

    /// Refits the saddle table to migration enthalpies `dh = [DH0_FE, DH2_CR, DH0_CR, DH2_FE]`
    /// in eV (the θ order of [`Self::ln_rate_derivatives`]); the M12 values are
    /// [`params::DH0_FE`], [`params::DH2_CR`], [`params::DH0_CR`] and [`params::DH2_FE`], and
    /// passing them leaves the saddle table unchanged. The migration entropy and the
    /// attempt frequencies are not affected.
    ///
    /// # Errors
    ///
    /// [`FeCrError::NonFinite`] if any entry of `dh` is not finite.
    pub fn with_migration_enthalpies(mut self, dh: [f64; 4]) -> Result<Self, FeCrError> {
        if dh.iter().any(|x| !x.is_finite()) {
            return Err(FeCrError::NonFinite);
        }
        self.saddle = [[0.0; 2]; 2];
        self.fit_saddle(dh);
        Ok(self)
    }

    /// Writes `∂ln k/∂θ` for `atom_site` jumping into `vacancy_site` to `out[..6]`, with
    /// θ = (DH0_FE, DH2_CR, DH0_CR, DH2_FE in eV, ln ν_Fe, ln ν_Cr), and returns whether the
    /// barrier floor is active (`raw <= max(0, dE)`, the kink included). Under
    /// [`BarrierFloorPolicy::SymmetricFloor`] a floored jump has zero DH derivatives.
    /// Writes `NaN` and returns `false` if the sites violate single-vacancy invariants,
    /// `6 k_B T` is not positive, or [`BarrierFloorPolicy::Strict`] rejects a floored jump.
    pub fn ln_rate_derivatives(
        &self,
        lattice: &BccLattice,
        occupancy: &[Species],
        vacancy_site: usize,
        atom_site: usize,
        out: &mut [f64],
    ) -> bool {
        let out = &mut out[..MIGRATION_PARAMETER_COUNT];
        out.fill(0.0);
        let (raw, de) =
            self.raw_barrier_and_exchange_delta(lattice, occupancy, vacancy_site, atom_site);
        let inv_kt = -1.0 / (self.temperature_k * BOLTZMANN_EV_PER_K);
        let scale = -1.0 / (6.0 * self.temperature_k * BOLTZMANN_EV_PER_K);
        if !raw.is_finite()
            || !de.is_finite()
            || (self.policy == BarrierFloorPolicy::Strict && raw < de.max(0.0))
            || !inv_kt.is_finite()
            || !scale.is_finite()
        {
            out.fill(f64::NAN);
            return false;
        }
        let floored = raw <= de.max(0.0);
        let jumper = if occupancy[atom_site] == Species::Fe {
            0
        } else {
            1
        };
        out[4 + jumper] = 1.0;
        if floored && self.policy == BarrierFloorPolicy::SymmetricFloor {
            return true;
        }
        let Some(spectators) = saddle_spectators(lattice, vacancy_site, atom_site) else {
            out.fill(f64::NAN);
            return false;
        };
        let mut n = [0_u32; 2];
        for k in spectators {
            n[usize::from(occupancy[k] == Species::Cr)] += 1;
        }
        // Fe jumper: [Fe][Fe] is DH0_FE, [Fe][Cr] is DH2_CR; Cr jumper: [Cr][Cr] is DH0_CR, [Cr][Fe] is DH2_FE.
        if jumper == 0 {
            out[0] = scale * f64::from(n[0]);
            out[1] = scale * f64::from(n[1]);
        } else {
            out[2] = scale * f64::from(n[1]);
            out[3] = scale * f64::from(n[0]);
        }
        floored
    }

    pub fn temperature_k(&self) -> f64 {
        self.temperature_k
    }

    #[inline]
    pub(crate) fn fe_cr_bond_energy(&self, n_sum: u32) -> f64 {
        if let Some(&e) = self.fe_cr_bond_table.get(n_sum as usize) {
            e
        } else {
            let x = f64::from(n_sum) / LOCAL_DENOMINATOR;
            0.5 * (self.g_aa[0] + self.g_aa[1]) - omega(x) * self.omega_scale
        }
    }

    #[inline]
    fn bond(&self, a: Cell, b: Cell, n_sum: u32) -> f64 {
        use Cell::{Cr, Empty, Fe, Vacancy};
        match (a, b) {
            (Empty, _) | (_, Empty) | (Vacancy, Vacancy) => 0.0,
            (Vacancy, Fe) | (Fe, Vacancy) => self.g_av[0],
            (Vacancy, Cr) | (Cr, Vacancy) => self.g_av[1],
            (Fe, Fe) => self.g_aa[0],
            (Cr, Cr) => self.g_aa[1],
            (Fe, Cr) | (Cr, Fe) => self.fe_cr_bond_energy(n_sum),
        }
    }

    /// Exact per-bond differences over the union of `{c0, c1}` 1NN/2NN shells, one per `[after_c0, after_c1]`
    /// entry in `afters`, so unchanged bulk bonds cancel identically to zero. Each sum accumulates
    /// in the same bond order as a single-view pass.
    fn region_differences<const N: usize>(
        &self,
        lattice: &BccLattice,
        occupancy: &[Species],
        [c0, c1]: [usize; 2],
        afters: [[Cell; 2]; N],
    ) -> [f64; N] {
        let (region, flags, r_len, idx_c0, idx_c1) = build_region(lattice, c0, c1);
        let w0 = i32::from(occupancy[c0] == Species::Cr);
        let w1 = i32::from(occupancy[c1] == Species::Cr);
        let dw0: [i32; N] = std::array::from_fn(|k| i32::from(afters[k][0] == Cell::Cr) - w0);
        let dw1: [i32; N] = std::array::from_fn(|k| i32::from(afters[k][1] == Cell::Cr) - w1);
        let all_dw_zero = (0..N).all(|k| dw0[k] == 0 && dw1[k] == 0);

        let mut before_cr = [u32::MAX; REGION_MAX];
        let get_cr = |cache: &mut [u32; REGION_MAX], idx: usize, site: usize| -> u32 {
            if cache[idx] == u32::MAX {
                cache[idx] = cr_count_raw(lattice, occupancy, site);
            }
            cache[idx]
        };

        let mut sums = [0.0; N];

        if all_dw_zero {
            for i in 0..r_len {
                let s = region[i];
                let fl = flags[i];
                if (fl & 0x30) != 0 {
                    debug_assert_ne!(fl & 0x30, 0x30);
                    let s_before = Cell::from(occupancy[s]);
                    let s_after: [Cell; N] = if (fl & 0x10) != 0 {
                        std::array::from_fn(|k| afters[k][0])
                    } else {
                        std::array::from_fn(|k| afters[k][1])
                    };
                    for (shell, weight) in [
                        (&lattice.neighbors(s)[..], 1.0),
                        (&lattice.second_neighbors(s)[..], 0.5),
                    ] {
                        for &t in shell {
                            if t < s {
                                continue;
                            }
                            let t_before = Cell::from(occupancy[t]);
                            let mut n_t = u32::MAX;
                            let mut get_nt = |cache: &mut [u32; REGION_MAX]| -> u32 {
                                if n_t == u32::MAX {
                                    n_t = if t == c0 {
                                        get_cr(cache, idx_c0, c0)
                                    } else if t == c1 {
                                        get_cr(cache, idx_c1, c1)
                                    } else {
                                        cr_count_raw(lattice, occupancy, t)
                                    };
                                }
                                n_t
                            };
                            let n_sum_before = if is_mixed(s_before, t_before) {
                                get_cr(&mut before_cr, i, s) + get_nt(&mut before_cr)
                            } else {
                                0
                            };
                            let bond_before = self.bond(s_before, t_before, n_sum_before);
                            for k in 0..N {
                                let t_after = if t == c0 {
                                    afters[k][0]
                                } else if t == c1 {
                                    afters[k][1]
                                } else {
                                    t_before
                                };
                                let n_sum_after = if is_mixed(s_after[k], t_after) {
                                    get_cr(&mut before_cr, i, s) + get_nt(&mut before_cr)
                                } else {
                                    0
                                };
                                sums[k] += weight
                                    * (self.bond(s_after[k], t_after, n_sum_after) - bond_before);
                            }
                        }
                    }
                } else if (fl & 0x05) != 0x05 && (fl & 0x0a) != 0x0a {
                    let s_before = Cell::from(occupancy[s]);
                    for (c, idx_c, end_pos, cond, weight) in [
                        (c0, idx_c0, 0_usize, (fl & 0x01) != 0, 1.0),
                        (c1, idx_c1, 1, (fl & 0x04) != 0, 1.0),
                        (c0, idx_c0, 0, (fl & 0x02) != 0, 0.5),
                        (c1, idx_c1, 1, (fl & 0x08) != 0, 0.5),
                    ] {
                        if cond && c > s {
                            let t_before = Cell::from(occupancy[c]);
                            let n_sum_before = if is_mixed(s_before, t_before) {
                                get_cr(&mut before_cr, i, s) + get_cr(&mut before_cr, idx_c, c)
                            } else {
                                0
                            };
                            let bond_before = self.bond(s_before, t_before, n_sum_before);
                            for k in 0..N {
                                let t_after = afters[k][end_pos];
                                let n_sum_after = if is_mixed(s_before, t_after) {
                                    get_cr(&mut before_cr, i, s) + get_cr(&mut before_cr, idx_c, c)
                                } else {
                                    0
                                };
                                sums[k] += weight
                                    * (self.bond(s_before, t_after, n_sum_after) - bond_before);
                            }
                        }
                    }
                } else {
                    let s_before = Cell::from(occupancy[s]);
                    for (shell, weight) in [
                        (&lattice.neighbors(s)[..], 1.0),
                        (&lattice.second_neighbors(s)[..], 0.5),
                    ] {
                        for &t in shell {
                            if (t == c0 || t == c1) && t > s {
                                let (idx_c, end_pos) = if t == c0 {
                                    (idx_c0, 0_usize)
                                } else {
                                    (idx_c1, 1)
                                };
                                let t_before = Cell::from(occupancy[t]);
                                let n_sum_before = if is_mixed(s_before, t_before) {
                                    get_cr(&mut before_cr, i, s) + get_cr(&mut before_cr, idx_c, t)
                                } else {
                                    0
                                };
                                let bond_before = self.bond(s_before, t_before, n_sum_before);
                                for k in 0..N {
                                    let t_after = afters[k][end_pos];
                                    let n_sum_after = if is_mixed(s_before, t_after) {
                                        get_cr(&mut before_cr, i, s)
                                            + get_cr(&mut before_cr, idx_c, t)
                                    } else {
                                        0
                                    };
                                    sums[k] += weight
                                        * (self.bond(s_before, t_after, n_sum_after) - bond_before);
                                }
                            }
                        }
                    }
                }
            }
            return sums;
        }

        let mut map_key = [usize::MAX; 64];
        let mut map_val = [0_u16; 64];
        for i in 0..r_len {
            let key = region[i];
            let mut slot = hash_site(key);
            while map_key[slot] != usize::MAX {
                slot = (slot + 1) & 63;
            }
            map_key[slot] = key;
            map_val[slot] = ((i as u16) << 8) | u16::from(flags[i]);
        }

        for i in 0..r_len {
            let s = region[i];
            let fl = flags[i];
            let site_delta: [i32; N] = std::array::from_fn(|k| delta_of(fl, dw0[k], dw1[k]));
            if (fl & 0x30) != 0 {
                debug_assert_ne!(fl & 0x30, 0x30);
                let s_before = Cell::from(occupancy[s]);
                let s_after: [Cell; N] = if (fl & 0x10) != 0 {
                    std::array::from_fn(|k| afters[k][0])
                } else {
                    std::array::from_fn(|k| afters[k][1])
                };
                for (shell, weight) in [
                    (&lattice.neighbors(s)[..], 1.0),
                    (&lattice.second_neighbors(s)[..], 0.5),
                ] {
                    for &t in shell {
                        if t < s {
                            continue;
                        }
                        let tv = lookup_region(&map_key, &map_val, t);
                        debug_assert_ne!(tv, 0);
                        let t_fl = (tv & 0xff) as u8;
                        let t_idx = (tv >> 8) as usize;
                        let t_before = Cell::from(occupancy[t]);
                        let n_sum_before = if is_mixed(s_before, t_before) {
                            get_cr(&mut before_cr, i, s) + get_cr(&mut before_cr, t_idx, t)
                        } else {
                            0
                        };
                        let bond_before = self.bond(s_before, t_before, n_sum_before);
                        for k in 0..N {
                            let t_after = if t == c0 {
                                afters[k][0]
                            } else if t == c1 {
                                afters[k][1]
                            } else {
                                t_before
                            };
                            let n_sum_after = if is_mixed(s_after[k], t_after) {
                                (get_cr(&mut before_cr, i, s) as i32 + site_delta[k]) as u32
                                    + (get_cr(&mut before_cr, t_idx, t) as i32
                                        + delta_of(t_fl, dw0[k], dw1[k]))
                                        as u32
                            } else {
                                0
                            };
                            sums[k] += weight
                                * (self.bond(s_after[k], t_after, n_sum_after) - bond_before);
                        }
                    }
                }
            } else {
                let sp_s = occupancy[s];
                let s_before = Cell::from(sp_s);
                for (shell, weight) in [
                    (&lattice.neighbors(s)[..], 1.0),
                    (&lattice.second_neighbors(s)[..], 0.5),
                ] {
                    for &t in shell {
                        let t_changed = t == c0 || t == c1;
                        if !t_changed
                            && !matches!(
                                (sp_s, occupancy[t]),
                                (Species::Fe, Species::Cr) | (Species::Cr, Species::Fe)
                            )
                        {
                            continue;
                        }
                        let tv = lookup_region(&map_key, &map_val, t);
                        if t < s && tv != 0 {
                            continue;
                        }
                        let t_fl = (tv & 0xff) as u8;
                        if t_changed {
                            let t_idx = (tv >> 8) as usize;
                            let t_before = Cell::from(occupancy[t]);
                            let n_sum_before = if is_mixed(s_before, t_before) {
                                get_cr(&mut before_cr, i, s) + get_cr(&mut before_cr, t_idx, t)
                            } else {
                                0
                            };
                            let bond_before = self.bond(s_before, t_before, n_sum_before);
                            for k in 0..N {
                                let t_after = if t == c0 { afters[k][0] } else { afters[k][1] };
                                let n_sum_after = if is_mixed(s_before, t_after) {
                                    (get_cr(&mut before_cr, i, s) as i32 + site_delta[k]) as u32
                                        + (get_cr(&mut before_cr, t_idx, t) as i32
                                            + delta_of(t_fl, dw0[k], dw1[k]))
                                            as u32
                                } else {
                                    0
                                };
                                sums[k] += weight
                                    * (self.bond(s_before, t_after, n_sum_after) - bond_before);
                            }
                        } else {
                            let dt: [i32; N] = std::array::from_fn(|k| {
                                site_delta[k] + delta_of(t_fl, dw0[k], dw1[k])
                            });
                            if dt.iter().all(|&d| d == 0) {
                                continue;
                            }
                            let n_t = if tv != 0 {
                                get_cr(&mut before_cr, (tv >> 8) as usize, t)
                            } else {
                                cr_count_raw(lattice, occupancy, t)
                            };
                            let n_sum_before = get_cr(&mut before_cr, i, s) + n_t;
                            let bond_before = self.fe_cr_bond_energy(n_sum_before);
                            for k in 0..N {
                                if dt[k] != 0 {
                                    sums[k] += weight
                                        * (self.fe_cr_bond_energy(
                                            (n_sum_before as i32 + dt[k]) as u32,
                                        ) - bond_before);
                                }
                            }
                        }
                    }
                }
            }
        }
        sums
    }

    fn local_delta(
        &self,
        lattice: &BccLattice,
        occupancy: &[Species],
        sites: [usize; 2],
        after: [Cell; 2],
    ) -> f64 {
        let [delta] = self.region_differences(lattice, occupancy, sites, [after]);
        delta
    }

    /// Bond free energy between two site contents; `None` is an empty site (no bonds).
    #[inline]
    pub(crate) fn bond_energy(&self, a: Option<Species>, b: Option<Species>, n_sum: u32) -> f64 {
        self.bond(
            a.map_or(Cell::Empty, Cell::from),
            b.map_or(Cell::Empty, Cell::from),
            n_sum,
        )
    }

    /// Saddle interaction sum over the 6 spectators of `atom_site` jumping into the vacancy at
    /// `vacancy_site` (`None` if the sites violate single-vacancy invariants or are not 1NN).
    fn saddle_spectator_sum(
        &self,
        lattice: &BccLattice,
        occupancy: &[Species],
        vacancy_site: usize,
        atom_site: usize,
    ) -> Option<f64> {
        if lattice.cells().iter().any(|&c| c < MIN_CELLS) || occupancy.len() != lattice.site_count()
        {
            return None;
        }
        let (q, p) = (vacancy_site, atom_site);
        if q >= occupancy.len() || p >= occupancy.len() || occupancy[q] != Species::Vacancy {
            return None;
        }
        let jumper = match occupancy[p] {
            Species::Fe => 0,
            Species::Cr => 1,
            Species::Vacancy => return None,
        };
        let mut spectators = 0.0;
        for k in saddle_spectators(lattice, q, p)? {
            let neighbour = match occupancy[k] {
                Species::Fe => 0,
                Species::Cr => 1,
                Species::Vacancy => return None,
            };
            spectators += self.saddle[jumper][neighbour];
        }
        Some(spectators)
    }

    /// Barrier without the sign check; `atom_site` jumps into the vacancy at `vacancy_site`.
    fn barrier_raw(
        &self,
        lattice: &BccLattice,
        occupancy: &[Species],
        vacancy_site: usize,
        atom_site: usize,
    ) -> f64 {
        let Some(spectators) =
            self.saddle_spectator_sum(lattice, occupancy, vacancy_site, atom_site)
        else {
            return f64::NAN;
        };
        spectators
            + self.local_delta(
                lattice,
                occupancy,
                [atom_site, vacancy_site],
                [Cell::Empty, Cell::Empty],
            )
    }

    /// `(barrier_raw, exchange_delta)` in one pass over their shared region, bitwise equal to
    /// the two separate evaluations (`(NaN, NaN)` when `barrier_raw` is `NaN`).
    fn raw_barrier_and_exchange_delta(
        &self,
        lattice: &BccLattice,
        occupancy: &[Species],
        vacancy_site: usize,
        atom_site: usize,
    ) -> (f64, f64) {
        let Some(spectators) =
            self.saddle_spectator_sum(lattice, occupancy, vacancy_site, atom_site)
        else {
            return (f64::NAN, f64::NAN);
        };
        let (q, p) = (vacancy_site, atom_site);
        let [raw_local, de] = self.region_differences(
            lattice,
            occupancy,
            [p, q],
            [
                [Cell::Empty, Cell::Empty],
                [Cell::Vacancy, occupancy[p].into()],
            ],
        );
        (spectators + raw_local, de)
    }
}

impl Energetics for Martinez2012 {
    fn total_energy(&self, lattice: &BccLattice, occupancy: &[Species]) -> f64 {
        if lattice.cells().iter().any(|&c| c < MIN_CELLS) || occupancy.len() != lattice.site_count()
        {
            return f64::NAN;
        }
        let n: Vec<u32> = (0..occupancy.len())
            .map(|s| cr_count_raw(lattice, occupancy, s))
            .collect();
        let mut sum = 0.0;
        for s in 0..occupancy.len() {
            let a = Cell::from(occupancy[s]);
            for (shell, weight) in [
                (&lattice.neighbors(s)[..], 1.0),
                (&lattice.second_neighbors(s)[..], 0.5),
            ] {
                for &t in shell {
                    if t > s {
                        sum += weight * self.bond(a, occupancy[t].into(), n[s] + n[t]);
                    }
                }
            }
        }
        sum
    }

    fn exchange_delta(
        &self,
        lattice: &BccLattice,
        occupancy: &[Species],
        vacancy_site: usize,
        atom_site: usize,
    ) -> f64 {
        if lattice.cells().iter().any(|&c| c < MIN_CELLS)
            || occupancy.len() != lattice.site_count()
            || vacancy_site >= occupancy.len()
            || atom_site >= occupancy.len()
            || vacancy_site == atom_site
            || occupancy[vacancy_site] != Species::Vacancy
            || occupancy[atom_site] == Species::Vacancy
        {
            return f64::NAN;
        }
        self.local_delta(
            lattice,
            occupancy,
            [vacancy_site, atom_site],
            [occupancy[atom_site].into(), Cell::Vacancy],
        )
    }

    fn swap_delta(&self, lattice: &BccLattice, occupancy: &[Species], i: usize, j: usize) -> f64 {
        if lattice.cells().iter().any(|&c| c < MIN_CELLS)
            || occupancy.len() != lattice.site_count()
            || i >= occupancy.len()
            || j >= occupancy.len()
        {
            return f64::NAN;
        }
        if i == j || occupancy[i] == occupancy[j] {
            return 0.0;
        }
        self.local_delta(
            lattice,
            occupancy,
            [i, j],
            [occupancy[j].into(), occupancy[i].into()],
        )
    }

    fn barrier(
        &self,
        lattice: &BccLattice,
        occupancy: &[Species],
        vacancy_site: usize,
        atom_site: usize,
    ) -> f64 {
        let (raw, de) =
            self.raw_barrier_and_exchange_delta(lattice, occupancy, vacancy_site, atom_site);
        if !raw.is_finite() || !de.is_finite() {
            return f64::NAN;
        }
        let floor = de.max(0.0);
        if raw < floor {
            self.floor_activations
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return match self.policy {
                BarrierFloorPolicy::SymmetricFloor => floor,
                BarrierFloorPolicy::Unfloored => raw,
                BarrierFloorPolicy::Strict => f64::NAN,
            };
        }
        raw
    }

    fn attempt_frequency(&self, atom: Species) -> Option<f64> {
        match atom {
            Species::Fe => Some(self.nu[0]),
            Species::Cr => Some(self.nu[1]),
            Species::Vacancy => None,
        }
    }

    fn validate(&self, lattice: &BccLattice, temperature_k: f64) -> Result<(), FeCrError> {
        if lattice.cells().iter().any(|&c| c < MIN_CELLS) {
            return Err(FeCrError::LatticeTooSmall {
                min_cells: MIN_CELLS,
            });
        }
        if temperature_k != self.temperature_k {
            return Err(FeCrError::TemperatureMismatch {
                model: temperature_k,
                energetics: self.temperature_k,
            });
        }
        Ok(())
    }
}

impl okrates_core::sensitivity::RateDerivatives for FeCrModel<Martinez2012> {
    fn parameter_count(&self) -> usize {
        MIGRATION_PARAMETER_COUNT
    }

    fn ln_rate_derivatives(&self, state: &FeCrState, event: &FeCrJump, out: &mut [f64]) {
        if event.direction >= 8 {
            out.fill(f64::NAN);
            return;
        }
        let target = self.lattice().neighbor(state.vacancy(), event.direction);
        self.energetics().ln_rate_derivatives(
            self.lattice(),
            state.occupancy(),
            state.vacancy(),
            target,
            out,
        );
    }
}

impl Checkpointable for FeCrModel<Martinez2012> {
    const MODEL_ID: &'static str = "okrates.fecr_martinez2012";

    fn encode_params(&self, out: &mut Vec<u8>) {
        encode_fecr_common_params(self, out);
        let e = self.energetics();
        out.extend_from_slice(&e.temperature_k.to_bits().to_le_bytes());
        for &nu in &e.nu {
            out.extend_from_slice(&nu.to_bits().to_le_bytes());
        }
        for row in &e.saddle {
            for &g in row {
                out.extend_from_slice(&g.to_bits().to_le_bytes());
            }
        }
        out.push(e.policy.to_byte());
    }

    fn encode_state(&self, state: &Self::State, out: &mut Vec<u8>) {
        encode_fecr_state(state, out);
    }

    fn decode_state(&self, bytes: &[u8]) -> Result<Self::State, Box<dyn Error + Send + Sync>> {
        decode_fecr_state(self, bytes)
    }
}
