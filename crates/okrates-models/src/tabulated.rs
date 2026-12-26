//! Tabulated Fe–Cr barrier energetics backed by a validated [`okrates_schema::BarrierSet`].
//!
//! Lookup probes `(migrating_species, env_key)` in decreasing specificity:
//! 1. `"cr_saddle={cs},cr_atom={ca},cr_vac={cv}"` (or reverse `"cr_saddle={cs},cr_atom={cv},cr_vac={ca}"`)
//! 2. `"cr_atom={ca},cr_vac={cv}"` (or reverse `"cr_atom={cv},cr_vac={ca}"`)
//! 3. `"cr_saddle={cs}"`
//! 4. `"*"`

use std::collections::HashMap;
use std::error::Error;

use okrates_core::Checkpointable;
use okrates_schema::{BarrierRecord, BarrierSet};

use crate::bcc::{BccLattice, SADDLE_SITE_INDICES};
use crate::fecr::{
    Energetics, FeCrError, FeCrModel, Species, decode_fecr_state, encode_fecr_common_params,
    encode_fecr_state,
};

const MIN_CELLS_SADDLE: usize = 3;

/// Entries of the pre-resolved lookup table: 2 species × 7 `cr_saddle` × 8 `cr_atom` × 8 `cr_vac`.
const TABLE_LEN: usize = 2 * 7 * 8 * 8;

/// Index of `(sp, cs, ca, cv)` in the lookup table (`sp` is Fe or Cr, `cs <= 6`, `ca, cv <= 7`).
fn table_index(sp: Species, cs: u8, ca: u8, cv: u8) -> usize {
    let s = usize::from(sp == Species::Cr);
    ((s * 7 + usize::from(cs)) * 8 + usize::from(ca)) * 8 + usize::from(cv)
}

#[derive(Clone, Copy, Debug)]
struct ResolvedJump {
    barrier_ev: f64,
    delta_ev: f64,
    attempt_hz: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum EnvKey {
    Wildcard,
    Saddle { cs: u8 },
    Pair { ca: u8, cv: u8 },
    Full { cs: u8, ca: u8, cv: u8 },
}

impl EnvKey {
    fn uses_saddle(self) -> bool {
        matches!(self, Self::Saddle { .. } | Self::Full { .. })
    }

    fn reverse(self) -> Self {
        match self {
            Self::Wildcard => Self::Wildcard,
            Self::Saddle { cs } => Self::Saddle { cs },
            Self::Pair { ca, cv } => Self::Pair { ca: cv, cv: ca },
            Self::Full { cs, ca, cv } => Self::Full { cs, ca: cv, cv: ca },
        }
    }

    fn is_symmetric(self) -> bool {
        self.reverse() == self
    }
}

fn parse_env_key(env_key: &str) -> Result<EnvKey, String> {
    if env_key == "*" {
        return Ok(EnvKey::Wildcard);
    }
    let mut cs: Option<u8> = None;
    let mut ca: Option<u8> = None;
    let mut cv: Option<u8> = None;
    for part in env_key.split(',') {
        let Some((k, raw_v)) = part.split_once('=') else {
            return Err("expected \"*\" or comma-separated key=value clauses".to_string());
        };
        let parse_bounded = |limit: u8, label: &str| -> Result<u8, String> {
            let val = raw_v
                .parse::<u8>()
                .map_err(|_| format!("{label} count {raw_v:?} must be a non-negative integer"))?;
            if val > limit {
                return Err(format!(
                    "{label} count {val} exceeds BCC shell maximum {limit}"
                ));
            }
            Ok(val)
        };
        match k {
            "cr_saddle" => {
                if cs.replace(parse_bounded(6, "cr_saddle")?).is_some() {
                    return Err("duplicate cr_saddle clause".to_string());
                }
            }
            "cr_atom" => {
                if ca.replace(parse_bounded(7, "cr_atom")?).is_some() {
                    return Err("duplicate cr_atom clause".to_string());
                }
            }
            "cr_vac" => {
                if cv.replace(parse_bounded(7, "cr_vac")?).is_some() {
                    return Err("duplicate cr_vac clause".to_string());
                }
            }
            other => {
                return Err(format!(
                    "unknown clause {other:?}; expected cr_saddle, cr_atom, or cr_vac"
                ));
            }
        }
    }
    match (cs, ca, cv) {
        (Some(cs), None, None) => Ok(EnvKey::Saddle { cs }),
        (None, Some(ca), Some(cv)) => Ok(EnvKey::Pair { ca, cv }),
        (Some(cs), Some(ca), Some(cv)) => Ok(EnvKey::Full { cs, ca, cv }),
        _ => Err("cr_atom and cr_vac must be specified together".to_string()),
    }
}

fn record_forward(rec: &BarrierRecord) -> ResolvedJump {
    ResolvedJump {
        barrier_ev: rec.forward_barrier_ev,
        delta_ev: rec.delta_energy_ev,
        attempt_hz: rec.attempt_frequency_hz,
    }
}

fn record_reverse(rec: &BarrierRecord) -> ResolvedJump {
    ResolvedJump {
        barrier_ev: rec.reverse_barrier_ev,
        delta_ev: -rec.delta_energy_ev,
        attempt_hz: rec
            .reverse_attempt_frequency_hz
            .unwrap_or(rec.attempt_frequency_hz),
    }
}

/// Resolves `(sp, cs, ca, cv)` by the precedence in the module docs through the canonical-key
/// `index` into `records`.
fn resolve_env_by_key(
    index: &HashMap<(Species, EnvKey), usize>,
    records: &[BarrierRecord],
    uses_saddle_shell: bool,
    (sp, cs, ca, cv): (Species, u8, u8, u8),
) -> Option<ResolvedJump> {
    let get = |key: EnvKey| index.get(&(sp, key)).map(|&idx| &records[idx]);
    if uses_saddle_shell {
        if let Some(rec) = get(EnvKey::Full { cs, ca, cv }) {
            return Some(record_forward(rec));
        }
        if ca != cv
            && let Some(rec) = get(EnvKey::Full { cs, ca: cv, cv: ca })
        {
            return Some(record_reverse(rec));
        }
    }

    if let Some(rec) = get(EnvKey::Pair { ca, cv }) {
        return Some(record_forward(rec));
    }
    if ca != cv
        && let Some(rec) = get(EnvKey::Pair { ca: cv, cv: ca })
    {
        return Some(record_reverse(rec));
    }

    if uses_saddle_shell && let Some(rec) = get(EnvKey::Saddle { cs }) {
        return Some(record_forward(rec));
    }

    get(EnvKey::Wildcard).map(record_forward)
}

/// Rate-table Fe–Cr energetics backed by a validated [`BarrierSet`].
///
/// Defines local transition barriers, attempt frequencies, and [`Self::transition_delta_ev`] rather
/// than a global Hamiltonian (`total_energy`, `exchange_delta`, and `swap_delta` return `NaN`, and
/// [`Energetics::supports_equilibrium_swaps`] is `false`). Pairwise record reciprocity does not by
/// itself imply Kolmogorov cycle consistency; use [`Self::is_globally_conservative`] or
/// [`Self::cycle_log_rate_ratio`] to check equilibrium conservativeness.
#[derive(Clone, Debug)]
pub struct TabulatedEnergetics {
    barrier_set: BarrierSet,
    sha256: String,
    legacy_json_sha256: Option<String>,
    /// Every `(sp, cs, ca, cv)` resolved at construction by [`resolve_env_by_key`].
    table: Box<[Option<ResolvedJump>; TABLE_LEN]>,
    uses_saddle_shell: bool,
}

impl TabulatedEnergetics {
    pub fn new(barrier_set: BarrierSet) -> Result<Self, FeCrError> {
        barrier_set
            .validate()
            .map_err(|err| FeCrError::BarrierTable(err.to_string()))?;
        let sha256 = barrier_set.canonical_sha256();
        // Checkpoints written before the canonical digest carry this one instead.
        #[allow(deprecated)]
        let legacy_json_sha256 = barrier_set.content_sha256().ok();

        let mut index = HashMap::with_capacity(barrier_set.records.len());
        let mut parsed_keys = Vec::with_capacity(barrier_set.records.len());
        let mut uses_saddle_shell = false;
        for (idx, rec) in barrier_set.records.iter().enumerate() {
            let sp = match rec.migrating_species.as_str() {
                "Fe" => Species::Fe,
                "Cr" => Species::Cr,
                other => {
                    return Err(FeCrError::BarrierTable(format!(
                        "unsupported migrating_species {other:?} in record {:?}; expected \"Fe\" or \"Cr\"",
                        rec.id
                    )));
                }
            };
            let key = parse_env_key(&rec.env_key).map_err(|reason| {
                FeCrError::BarrierTable(format!(
                    "invalid env_key {:?} in record {:?}: {reason}",
                    rec.env_key, rec.id
                ))
            })?;
            if key.uses_saddle() {
                uses_saddle_shell = true;
            }
            if key.is_symmetric()
                && (rec.delta_energy_ev.abs() > barrier_set.tolerance_ev
                    || (rec.forward_barrier_ev - rec.reverse_barrier_ev).abs()
                        > barrier_set.tolerance_ev)
            {
                return Err(FeCrError::BarrierTable(format!(
                    "symmetric environment key {:?} in record {:?} requires |delta_energy_ev| <= {} and |forward - reverse| <= {}",
                    rec.env_key, rec.id, barrier_set.tolerance_ev, barrier_set.tolerance_ev
                )));
            }
            if let Some(rev_hz) = rec.reverse_attempt_frequency_hz
                && (rev_hz - rec.attempt_frequency_hz).abs()
                    > 1e-12 * rec.attempt_frequency_hz.min(rev_hz)
            {
                return Err(FeCrError::BarrierTable(format!(
                    "record {:?} specifies unequal forward/reverse attempt frequencies ({} vs {} Hz) incompatible with energy-only detailed balance",
                    rec.id, rec.attempt_frequency_hz, rev_hz
                )));
            }
            if index.insert((sp, key), idx).is_some() {
                return Err(FeCrError::BarrierTable(format!(
                    "duplicate canonical environment key ({}, {:?}) in record {:?}",
                    sp.name(),
                    rec.env_key,
                    rec.id
                )));
            }
            parsed_keys.push((sp, key));
        }

        for (idx, (&(sp, key), rec)) in parsed_keys.iter().zip(&barrier_set.records).enumerate() {
            let rev_key = key.reverse();
            if rev_key != key
                && let Some(&other_idx) = index.get(&(sp, rev_key))
                && other_idx > idx
            {
                let other = &barrier_set.records[other_idx];
                let tol = barrier_set.tolerance_ev;
                if (rec.forward_barrier_ev - other.reverse_barrier_ev).abs() > tol
                    || (rec.reverse_barrier_ev - other.forward_barrier_ev).abs() > tol
                    || (rec.delta_energy_ev + other.delta_energy_ev).abs() > tol
                    || ((rec.forward_barrier_ev - other.forward_barrier_ev) - rec.delta_energy_ev)
                        .abs()
                        > tol
                    || ((other.forward_barrier_ev - rec.forward_barrier_ev) - other.delta_energy_ev)
                        .abs()
                        > tol
                {
                    return Err(FeCrError::BarrierTable(format!(
                        "complementary records {:?} and {:?} disagree beyond tolerance {tol} eV",
                        rec.id, other.id
                    )));
                }
                let rec_rev_hz = rec
                    .reverse_attempt_frequency_hz
                    .unwrap_or(rec.attempt_frequency_hz);
                let other_rev_hz = other
                    .reverse_attempt_frequency_hz
                    .unwrap_or(other.attempt_frequency_hz);
                if (rec.attempt_frequency_hz - other_rev_hz).abs()
                    > 1e-12 * rec.attempt_frequency_hz.min(other_rev_hz)
                    || (rec_rev_hz - other.attempt_frequency_hz).abs()
                        > 1e-12 * rec_rev_hz.min(other.attempt_frequency_hz)
                {
                    return Err(FeCrError::BarrierTable(format!(
                        "complementary records {:?} and {:?} disagree in attempt frequency",
                        rec.id, other.id
                    )));
                }
            }
        }

        let mut table = Box::new([None; TABLE_LEN]);
        for sp in [Species::Fe, Species::Cr] {
            for cs in 0..=6 {
                for ca in 0..=7 {
                    for cv in 0..=7 {
                        table[table_index(sp, cs, ca, cv)] = resolve_env_by_key(
                            &index,
                            &barrier_set.records,
                            uses_saddle_shell,
                            (sp, cs, ca, cv),
                        );
                    }
                }
            }
        }

        Ok(Self {
            barrier_set,
            sha256,
            legacy_json_sha256,
            table,
            uses_saddle_shell,
        })
    }

    pub fn barrier_set(&self) -> &BarrierSet {
        &self.barrier_set
    }

    /// [`BarrierSet::canonical_sha256`] of the table, recorded in manifests and checkpoints.
    pub fn barrier_set_sha256(&self) -> &str {
        &self.sha256
    }

    /// Local reaction-energy difference `E_after - E_before` in eV from the matched barrier record
    /// (`NaN` if unresolved or if `atom_site` is not a nearest neighbour of `vacancy_site`).
    pub fn transition_delta_ev(
        &self,
        lattice: &BccLattice,
        occupancy: &[Species],
        vacancy_site: usize,
        atom_site: usize,
    ) -> f64 {
        self.resolve(lattice, occupancy, vacancy_site, atom_site)
            .map_or(f64::NAN, |j| j.delta_ev)
    }

    fn resolve_env(&self, sp: Species, cs: u8, ca: u8, cv: u8) -> Option<ResolvedJump> {
        self.table[table_index(sp, cs, ca, cv)]
    }

    fn resolve(
        &self,
        lattice: &BccLattice,
        occupancy: &[Species],
        vacancy_site: usize,
        atom_site: usize,
    ) -> Option<ResolvedJump> {
        if (self.uses_saddle_shell && lattice.cells().iter().any(|&c| c < MIN_CELLS_SADDLE))
            || occupancy.len() != lattice.site_count()
            || vacancy_site >= occupancy.len()
            || atom_site >= occupancy.len()
            || occupancy[vacancy_site] != Species::Vacancy
        {
            return None;
        }
        let sp = occupancy[atom_site];
        if sp == Species::Vacancy {
            return None;
        }
        let dir = lattice
            .neighbors(atom_site)
            .iter()
            .position(|&k| k == vacancy_site)?;

        let ca = lattice
            .neighbors(atom_site)
            .iter()
            .filter(|&&k| k != vacancy_site && occupancy[k] == Species::Cr)
            .count() as u8;
        let cv = lattice
            .neighbors(vacancy_site)
            .iter()
            .filter(|&&k| k != atom_site && occupancy[k] == Species::Cr)
            .count() as u8;
        let cs = if self.uses_saddle_shell {
            let (nb_idx, sn_idx) = SADDLE_SITE_INDICES[dir];
            let (nb, sn) = (
                lattice.neighbors(atom_site),
                lattice.second_neighbors(atom_site),
            );
            nb_idx
                .iter()
                .map(|&i| nb[usize::from(i)])
                .chain(sn_idx.iter().map(|&i| sn[usize::from(i)]))
                .filter(|&k| occupancy[k] == Species::Cr)
                .count() as u8
        } else {
            0
        };

        self.resolve_env(sp, cs, ca, cv)
    }

    /// Checks whether resolved energy steps satisfy the linear 1NN pair-bond relation
    /// `delta_E(sp, cs, ca, cv) = c_sp * (cv - ca)` across all geometrically reachable BCC
    /// `(cs, ca, cv)` shells within `tolerance_ev` (sufficient for a path-independent configuration
    /// potential on periodic BCC lattices, though nonlinear vacancy-coordination potentials can
    /// also be path-independent). Of the 7 `cr_atom` (`cr_vac`) sites, 3 are saddle sites, so a
    /// shell is reachable iff `ca.saturating_sub(4) + cv.saturating_sub(4) <= cs <= ca.min(3) + cv.min(3)`.
    pub fn is_globally_conservative(&self, tolerance_ev: f64) -> bool {
        if !tolerance_ev.is_finite() || tolerance_ev < 0.0 {
            return false;
        }
        for sp in [Species::Fe, Species::Cr] {
            let Some((f01, r01)) = self
                .resolve_env(sp, 0, 0, 1)
                .zip(self.resolve_env(sp, 0, 1, 0))
            else {
                return false;
            };
            let c_sp = f01.barrier_ev - r01.barrier_ev;
            for ca in 0..=7_u8 {
                for cv in 0..=7_u8 {
                    for cs in
                        (ca.saturating_sub(4) + cv.saturating_sub(4))..=(ca.min(3) + cv.min(3))
                    {
                        let Some((fwd, rev)) = self
                            .resolve_env(sp, cs, ca, cv)
                            .zip(self.resolve_env(sp, cs, cv, ca))
                        else {
                            return false;
                        };
                        if (fwd.attempt_hz - rev.attempt_hz).abs()
                            > 1e-12 * fwd.attempt_hz.min(rev.attempt_hz)
                        {
                            return false;
                        }
                        let expected = c_sp * (f64::from(cv) - f64::from(ca));
                        if ((fwd.barrier_ev - rev.barrier_ev) - expected).abs() > tolerance_ev
                            || (fwd.delta_ev - expected).abs() > tolerance_ev
                        {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    /// Evaluates `(sum_delta_ev, sum_ln(k_fwd / k_rev))` around a closed `vacancy_walk` of jump
    /// directions `0..8` returning `initial_occupancy` to itself (`(0, 0)` iff cycle-balanced).
    pub fn cycle_log_rate_ratio(
        &self,
        lattice: &BccLattice,
        initial_occupancy: &[Species],
        vacancy_walk: &[usize],
        temperature_k: f64,
    ) -> Result<(f64, f64), FeCrError> {
        use crate::fecr::FeCrJump;
        use okrates_core::Model;

        let model = FeCrModel::new(lattice.clone(), self.clone(), 1.0e13, temperature_k)?;
        let mut state = model.state(initial_occupancy.to_vec())?;
        let mut sum_delta_ev = 0.0_f64;
        let mut sum_ln_ratio = 0.0_f64;
        for &dir in vacancy_walk {
            if dir >= 8 {
                return Err(FeCrError::InvalidDirection(dir));
            }
            let v_site = state.vacancy();
            let a_site = lattice.neighbor(v_site, dir);
            let Some(resolved) = self.resolve(lattice, state.occupancy(), v_site, a_site) else {
                return Err(FeCrError::BarrierTable(format!(
                    "unresolved environment on jump direction {dir} from site {v_site}"
                )));
            };
            let kf = model.rate(&state, dir);
            if !kf.is_finite() || kf <= 0.0 {
                return Err(FeCrError::BarrierTable(format!(
                    "non-positive or non-finite forward jump rate {kf} on direction {dir}"
                )));
            }
            model.apply(&mut state, &FeCrJump { direction: dir })?;
            let kr = model.rate(&state, 7 - dir);
            if !kr.is_finite() || kr <= 0.0 {
                return Err(FeCrError::BarrierTable(format!(
                    "non-positive or non-finite reverse jump rate {kr} on direction {}",
                    7 - dir
                )));
            }
            sum_delta_ev += resolved.delta_ev;
            sum_ln_ratio += kf.ln() - kr.ln();
        }
        if state.occupancy() != initial_occupancy {
            return Err(FeCrError::BarrierTable(
                "vacancy walk does not close to initial occupancy".to_string(),
            ));
        }
        Ok((sum_delta_ev, sum_ln_ratio))
    }
}

impl Energetics for TabulatedEnergetics {
    fn total_energy(&self, _lattice: &BccLattice, _occupancy: &[Species]) -> f64 {
        f64::NAN
    }

    fn exchange_delta(
        &self,
        _lattice: &BccLattice,
        _occupancy: &[Species],
        _vacancy_site: usize,
        _atom_site: usize,
    ) -> f64 {
        f64::NAN
    }

    fn swap_delta(
        &self,
        _lattice: &BccLattice,
        _occupancy: &[Species],
        _i: usize,
        _j: usize,
    ) -> f64 {
        f64::NAN
    }

    fn barrier(
        &self,
        lattice: &BccLattice,
        occupancy: &[Species],
        vacancy_site: usize,
        atom_site: usize,
    ) -> f64 {
        self.resolve(lattice, occupancy, vacancy_site, atom_site)
            .map_or(f64::NAN, |j| j.barrier_ev)
    }

    fn jump_attempt_frequency(
        &self,
        lattice: &BccLattice,
        occupancy: &[Species],
        vacancy_site: usize,
        atom_site: usize,
    ) -> Option<f64> {
        self.resolve(lattice, occupancy, vacancy_site, atom_site)
            .map(|j| j.attempt_hz)
    }

    fn jump_parameters(
        &self,
        lattice: &BccLattice,
        occupancy: &[Species],
        vacancy_site: usize,
        atom_site: usize,
    ) -> (f64, Option<f64>) {
        self.resolve(lattice, occupancy, vacancy_site, atom_site)
            .map_or((f64::NAN, None), |j| (j.barrier_ev, Some(j.attempt_hz)))
    }

    fn supports_equilibrium_swaps(&self) -> bool {
        false
    }

    fn validate(&self, lattice: &BccLattice, temperature_k: f64) -> Result<(), FeCrError> {
        if self.uses_saddle_shell && lattice.cells().iter().any(|&c| c < MIN_CELLS_SADDLE) {
            return Err(FeCrError::LatticeTooSmall {
                min_cells: MIN_CELLS_SADDLE,
            });
        }
        self.barrier_set
            .validate_at_temperature(temperature_k)
            .map_err(|err| FeCrError::BarrierTable(err.to_string()))
    }
}

impl Checkpointable for FeCrModel<TabulatedEnergetics> {
    const MODEL_ID: &'static str = "okrates.fecr_tabulated";

    fn encode_params(&self, out: &mut Vec<u8>) {
        encode_fecr_common_params(self, out);
        out.extend_from_slice(self.energetics().barrier_set_sha256().as_bytes());
    }

    /// Accepts checkpoints that recorded the earlier `serde_json` digest of the same table.
    fn legacy_params(&self) -> Vec<Vec<u8>> {
        let Some(legacy) = &self.energetics().legacy_json_sha256 else {
            return Vec::new();
        };
        let mut out = Vec::new();
        encode_fecr_common_params(self, &mut out);
        out.extend_from_slice(legacy.as_bytes());
        vec![out]
    }

    fn encode_state(&self, state: &Self::State, out: &mut Vec<u8>) {
        encode_fecr_state(state, out);
    }

    fn decode_state(&self, bytes: &[u8]) -> Result<Self::State, Box<dyn Error + Send + Sync>> {
        decode_fecr_state(self, bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::{EnvKey, TABLE_LEN, TabulatedEnergetics, parse_env_key, table_index};
    use crate::fecr::Species;
    use okrates_schema::{BarrierRecord, BarrierSet};

    fn record(id: usize, sp: Species, env_key: String, ef: f64, de: f64, hz: f64) -> BarrierRecord {
        BarrierRecord {
            id: format!("r{id}"),
            migrating_species: sp.name().to_string(),
            env_key,
            forward_barrier_ev: ef,
            reverse_barrier_ev: ef - de,
            delta_energy_ev: de,
            attempt_frequency_hz: hz,
            reverse_attempt_frequency_hz: None,
            barrier_std_ev: None,
            temp_range_k: None,
            provenance: None,
        }
    }

    /// Partial tables over all 896 `(sp, cs, ca, cv)` cells: with every key kind, and without
    /// saddle keys. Only one of each complementary key pair is present.
    fn tables() -> Vec<BarrierSet> {
        let mut with_saddle = Vec::new();
        let mut pair_only = Vec::new();
        for (s, sp) in [Species::Fe, Species::Cr].into_iter().enumerate() {
            let s = s as u8;
            for cs in 0..=6_u8 {
                for ca in 0..=7_u8 {
                    for cv in ca..=7_u8 {
                        if (cs + 2 * ca + cv + s).is_multiple_of(3) {
                            let de = if ca == cv {
                                0.0
                            } else {
                                0.01 * f64::from(cv - ca) + 0.001 * f64::from(cs)
                            };
                            let key = format!("cr_saddle={cs},cr_atom={ca},cr_vac={cv}");
                            let id = with_saddle.len();
                            with_saddle.push(record(
                                id,
                                sp,
                                key,
                                0.7 + 0.01 * f64::from(cs),
                                de,
                                1.0e13 + f64::from(cs),
                            ));
                        }
                    }
                }
            }
            for ca in 0..=7_u8 {
                for cv in ca..=7_u8 {
                    if (ca + cv + s).is_multiple_of(2) {
                        let de = 0.007 * f64::from(cv - ca);
                        let ef = 0.65 + 0.004 * f64::from(ca);
                        let key = format!("cr_atom={ca},cr_vac={cv}");
                        with_saddle.push(record(
                            with_saddle.len(),
                            sp,
                            key.clone(),
                            ef,
                            de,
                            1.1e13,
                        ));
                        pair_only.push(record(pair_only.len(), sp, key, ef, de, 1.1e13));
                    }
                }
            }
            for cs in (usize::from(s)..=6).step_by(2) {
                let key = format!("cr_saddle={cs}");
                with_saddle.push(record(
                    with_saddle.len(),
                    sp,
                    key,
                    0.62 + 0.01 * cs as f64,
                    0.0,
                    0.9e13,
                ));
            }
            if sp == Species::Fe {
                with_saddle.push(record(
                    with_saddle.len(),
                    sp,
                    "*".to_string(),
                    0.66,
                    0.0,
                    1.0e13,
                ));
                pair_only.push(record(
                    pair_only.len(),
                    sp,
                    "*".to_string(),
                    0.66,
                    0.0,
                    1.0e13,
                ));
            }
        }
        vec![
            BarrierSet::new("with_saddle", 1e-12, with_saddle).unwrap(),
            BarrierSet::new("pair_only", 1e-12, pair_only).unwrap(),
        ]
    }

    /// The documented precedence by linear scan over the records (no canonical-key index):
    /// `(barrier_ev, delta_ev, attempt_hz)`.
    fn reference(set: &BarrierSet, sp: Species, cs: u8, ca: u8, cv: u8) -> Option<[f64; 3]> {
        let find = |key: EnvKey| {
            set.records
                .iter()
                .find(|r| r.migrating_species == sp.name() && parse_env_key(&r.env_key) == Ok(key))
        };
        let fwd = |r: &BarrierRecord| {
            [
                r.forward_barrier_ev,
                r.delta_energy_ev,
                r.attempt_frequency_hz,
            ]
        };
        let rev = |r: &BarrierRecord| {
            [
                r.reverse_barrier_ev,
                -r.delta_energy_ev,
                r.attempt_frequency_hz,
            ]
        };
        find(EnvKey::Full { cs, ca, cv })
            .map(fwd)
            .or_else(|| {
                (ca != cv)
                    .then(|| find(EnvKey::Full { cs, ca: cv, cv: ca }).map(rev))
                    .flatten()
            })
            .or_else(|| find(EnvKey::Pair { ca, cv }).map(fwd))
            .or_else(|| {
                (ca != cv)
                    .then(|| find(EnvKey::Pair { ca: cv, cv: ca }).map(rev))
                    .flatten()
            })
            .or_else(|| find(EnvKey::Saddle { cs }).map(fwd))
            .or_else(|| find(EnvKey::Wildcard).map(fwd))
    }

    #[test]
    fn lookup_table_matches_linear_precedence_on_all_896_entries() {
        for set in tables() {
            let tab = TabulatedEnergetics::new(set.clone()).unwrap();
            let (mut checked, mut resolved) = (0, 0);
            for sp in [Species::Fe, Species::Cr] {
                for cs in 0..=6 {
                    for ca in 0..=7 {
                        for cv in 0..=7 {
                            let got = tab.table[table_index(sp, cs, ca, cv)].map(|j| {
                                [j.barrier_ev, j.delta_ev, j.attempt_hz].map(f64::to_bits)
                            });
                            let want = reference(&set, sp, cs, ca, cv).map(|r| r.map(f64::to_bits));
                            assert_eq!(got, want, "{} {sp:?} cs={cs} ca={ca} cv={cv}", set.name);
                            checked += 1;
                            resolved += usize::from(got.is_some());
                        }
                    }
                }
            }
            assert_eq!(checked, TABLE_LEN);
            assert!(
                resolved > 0 && resolved < TABLE_LEN,
                "{}: {resolved}",
                set.name
            );
        }
    }
}
