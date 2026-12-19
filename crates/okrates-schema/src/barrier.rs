//! BarrierRecord v1 schema and pairwise transition reciprocity validator.

use std::collections::HashSet;
use std::error::Error;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::digest::sha256_hex;

/// Supported [`BarrierSet`] JSON schema version (`1`).
pub const BARRIER_SCHEMA_VERSION: u32 = 1;
const BOLTZMANN_EV_PER_K: f64 = 1.380_649e-23 / 1.602_176_634e-19;

/// Electronic-structure code, exchange-correlation functional, and workflow identifier for a [`BarrierRecord`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BarrierProvenance {
    pub source_code: String,
    pub functional: Option<String>,
    pub workflow_id: Option<String>,
}

/// Elementary transition barrier record with forward/reverse consistency and optional UQ (`barrier_std_ev`).
///
/// Sign convention: `delta_energy_ev = E_final - E_initial`. [`BarrierSet::validate`] checks
/// `|(forward_barrier_ev - reverse_barrier_ev) - delta_energy_ev| <= tolerance_ev` (pairwise
/// energy-level reciprocity; global equilibrium on a state graph additionally requires cycle
/// consistency of `delta_energy_ev` across closed walks). Use [`Self::equilibrium_rate_ratio`] to
/// inspect single-transition rate reciprocity when `reverse_attempt_frequency_hz` is specified.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BarrierRecord {
    pub id: String,
    pub migrating_species: String,
    pub env_key: String,
    pub forward_barrier_ev: f64,
    pub reverse_barrier_ev: f64,
    pub delta_energy_ev: f64,
    pub attempt_frequency_hz: f64,
    pub reverse_attempt_frequency_hz: Option<f64>,
    pub barrier_std_ev: Option<f64>,
    pub temp_range_k: Option<[f64; 2]>,
    pub provenance: Option<BarrierProvenance>,
}

impl BarrierRecord {
    /// Checks non-negativity, finiteness, attempt frequencies, uncertainty, and `temp_range_k` bounds.
    fn validate_fields(&self) -> Result<(), BarrierValidationError> {
        for (field, val) in [
            ("forward_barrier_ev", self.forward_barrier_ev),
            ("reverse_barrier_ev", self.reverse_barrier_ev),
            ("delta_energy_ev", self.delta_energy_ev),
            ("attempt_frequency_hz", self.attempt_frequency_hz),
        ] {
            if !val.is_finite() {
                return Err(BarrierValidationError::NonFiniteField {
                    id: self.id.clone(),
                    field,
                });
            }
        }
        if self.forward_barrier_ev < 0.0 {
            return Err(BarrierValidationError::NegativeBarrier {
                id: self.id.clone(),
                direction: "forward",
                value_ev: self.forward_barrier_ev,
            });
        }
        if self.reverse_barrier_ev < 0.0 {
            return Err(BarrierValidationError::NegativeBarrier {
                id: self.id.clone(),
                direction: "reverse",
                value_ev: self.reverse_barrier_ev,
            });
        }
        if self.attempt_frequency_hz <= 0.0 {
            return Err(BarrierValidationError::InvalidAttemptFrequency {
                id: self.id.clone(),
                value_hz: self.attempt_frequency_hz,
            });
        }
        if let Some(rev_v0) = self.reverse_attempt_frequency_hz
            && (!rev_v0.is_finite() || rev_v0 <= 0.0)
        {
            return Err(BarrierValidationError::InvalidAttemptFrequency {
                id: self.id.clone(),
                value_hz: rev_v0,
            });
        }
        if let Some(std_ev) = self.barrier_std_ev
            && (!std_ev.is_finite() || std_ev < 0.0)
        {
            return Err(BarrierValidationError::NegativeUncertainty {
                id: self.id.clone(),
                std_ev,
            });
        }
        if let Some([min_k, max_k]) = self.temp_range_k
            && (!min_k.is_finite() || !max_k.is_finite() || min_k <= 0.0 || min_k > max_k)
        {
            return Err(BarrierValidationError::InvalidTemperatureBounds {
                id: self.id.clone(),
                min_k,
                max_k,
            });
        }
        Ok(())
    }

    /// Returns the detailed-balance ratio `k_fwd(T) / (k_rev(T) * exp(-delta_energy_ev / (k_B T)))`.
    ///
    /// Uses `reverse_attempt_frequency_hz` when present (falling back to `attempt_frequency_hz`).
    /// An exact value of `1.0` indicates rate-level detailed balance at `temperature_k`; energy
    /// reciprocity (`forward_barrier_ev - reverse_barrier_ev == delta_energy_ev`) and prefactor
    /// equality should be verified separately because compensating discrepancies can still yield `1.0`.
    pub fn equilibrium_rate_ratio(
        &self,
        temperature_k: f64,
    ) -> Result<f64, BarrierValidationError> {
        if !temperature_k.is_finite() || temperature_k <= 0.0 {
            return Err(BarrierValidationError::InvalidTemperature(temperature_k));
        }
        let kt = BOLTZMANN_EV_PER_K * temperature_k;
        if !kt.is_finite() || kt == 0.0 {
            return Err(BarrierValidationError::InvalidTemperature(temperature_k));
        }
        self.validate_fields()?;
        let rev_v0 = self
            .reverse_attempt_frequency_hz
            .unwrap_or(self.attempt_frequency_hz);
        let residual_ev =
            (self.forward_barrier_ev - self.reverse_barrier_ev) - self.delta_energy_ev;
        let ratio = (self.attempt_frequency_hz.ln() - rev_v0.ln() - residual_ev / kt).exp();
        if !ratio.is_finite() {
            return Err(BarrierValidationError::InvalidTemperature(temperature_k));
        }
        Ok(ratio)
    }
}

/// Schema, bounds, temperature-window, or detailed-balance reciprocity violation in a [`BarrierSet`].
#[derive(Clone, Debug, PartialEq)]
pub enum BarrierValidationError {
    UnsupportedSchema(u32),
    InvalidTolerance(f64),
    InvalidTemperature(f64),
    EmptyBarrierSet,
    DuplicateEnvironment {
        species: String,
        env_key: String,
    },
    NonFiniteField {
        id: String,
        field: &'static str,
    },
    NegativeBarrier {
        id: String,
        direction: &'static str,
        value_ev: f64,
    },
    InvalidAttemptFrequency {
        id: String,
        value_hz: f64,
    },
    NegativeUncertainty {
        id: String,
        std_ev: f64,
    },
    InvalidTemperatureBounds {
        id: String,
        min_k: f64,
        max_k: f64,
    },
    TemperatureOutOfRange {
        id: String,
        temperature_k: f64,
        min_k: f64,
        max_k: f64,
    },
    DetailedBalanceViolation {
        id: String,
        forward_ev: f64,
        reverse_ev: f64,
        delta_ev: f64,
        residual_ev: f64,
        tolerance_ev: f64,
    },
}

impl fmt::Display for BarrierValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedSchema(v) => write!(
                f,
                "unsupported barrier schema version {v}, expected {BARRIER_SCHEMA_VERSION}"
            ),
            Self::InvalidTolerance(tol) => write!(f, "invalid tolerance {tol} eV"),
            Self::InvalidTemperature(t) => {
                write!(f, "temperature must be finite and positive, got {t} K")
            }
            Self::EmptyBarrierSet => write!(f, "barrier set must contain at least one record"),
            Self::DuplicateEnvironment { species, env_key } => {
                write!(
                    f,
                    "duplicate barrier key ({species}, {env_key:?}) in barrier set"
                )
            }
            Self::NonFiniteField { id, field } => {
                write!(f, "barrier record {id:?} has non-finite {field}")
            }
            Self::NegativeBarrier {
                id,
                direction,
                value_ev,
            } => write!(
                f,
                "barrier record {id:?} has negative {direction} barrier {value_ev} eV"
            ),
            Self::InvalidAttemptFrequency { id, value_hz } => write!(
                f,
                "barrier record {id:?} has invalid attempt frequency {value_hz} Hz"
            ),
            Self::NegativeUncertainty { id, std_ev } => write!(
                f,
                "barrier record {id:?} has invalid uncertainty {std_ev} eV"
            ),
            Self::InvalidTemperatureBounds { id, min_k, max_k } => write!(
                f,
                "barrier record {id:?} has invalid temperature bounds [{min_k}, {max_k}] K"
            ),
            Self::TemperatureOutOfRange {
                id,
                temperature_k,
                min_k,
                max_k,
            } => write!(
                f,
                "temperature {temperature_k} K is outside [{min_k}, {max_k}] K for barrier {id:?}"
            ),
            Self::DetailedBalanceViolation {
                id,
                forward_ev,
                reverse_ev,
                delta_ev,
                residual_ev,
                tolerance_ev,
            } => write!(
                f,
                "detailed balance violated for {id:?}: |(Ef={forward_ev} - Er={reverse_ev}) - dE={delta_ev}| = {residual_ev:.3e} > {tolerance_ev:.3e} eV"
            ),
        }
    }
}

impl Error for BarrierValidationError {}

/// Error returned by lossless [`BarrierSet::to_json_pretty`] / [`BarrierSet::from_json_str`].
#[derive(Debug)]
pub enum BarrierJsonError {
    Json(serde_json::Error),
    Validation(BarrierValidationError),
}

impl fmt::Display for BarrierJsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json(err) => write!(f, "barrier JSON error: {err}"),
            Self::Validation(err) => write!(f, "{err}"),
        }
    }
}

impl Error for BarrierJsonError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Json(err) => Some(err),
            Self::Validation(err) => Some(err),
        }
    }
}

impl From<serde_json::Error> for BarrierJsonError {
    fn from(err: serde_json::Error) -> Self {
        Self::Json(err)
    }
}

impl From<BarrierValidationError> for BarrierJsonError {
    fn from(err: BarrierValidationError) -> Self {
        Self::Validation(err)
    }
}

/// Validated collection of unique `(migrating_species, env_key)` [`BarrierRecord`]s within `tolerance_ev` (eV).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BarrierSet {
    pub schema_version: u32,
    pub name: String,
    pub tolerance_ev: f64,
    pub records: Vec<BarrierRecord>,
}

impl BarrierSet {
    pub fn new(
        name: impl Into<String>,
        tolerance_ev: f64,
        records: Vec<BarrierRecord>,
    ) -> Result<Self, BarrierValidationError> {
        let set = Self {
            schema_version: BARRIER_SCHEMA_VERSION,
            name: name.into(),
            tolerance_ev,
            records,
        };
        set.validate()?;
        Ok(set)
    }

    /// Checks schema version, key uniqueness, bounds, and `|(Ef - Er) - dE| <= tolerance_ev` (prefactor equality is not checked here).
    pub fn validate(&self) -> Result<(), BarrierValidationError> {
        if self.schema_version != BARRIER_SCHEMA_VERSION {
            return Err(BarrierValidationError::UnsupportedSchema(
                self.schema_version,
            ));
        }
        if !self.tolerance_ev.is_finite() || self.tolerance_ev < 0.0 {
            return Err(BarrierValidationError::InvalidTolerance(self.tolerance_ev));
        }
        if self.records.is_empty() {
            return Err(BarrierValidationError::EmptyBarrierSet);
        }

        let mut seen = HashSet::with_capacity(self.records.len());
        for rec in &self.records {
            if !seen.insert((rec.migrating_species.as_str(), rec.env_key.as_str())) {
                return Err(BarrierValidationError::DuplicateEnvironment {
                    species: rec.migrating_species.clone(),
                    env_key: rec.env_key.clone(),
                });
            }
            rec.validate_fields()?;

            let residual =
                (rec.forward_barrier_ev - rec.reverse_barrier_ev - rec.delta_energy_ev).abs();
            if residual > self.tolerance_ev {
                return Err(BarrierValidationError::DetailedBalanceViolation {
                    id: rec.id.clone(),
                    forward_ev: rec.forward_barrier_ev,
                    reverse_ev: rec.reverse_barrier_ev,
                    delta_ev: rec.delta_energy_ev,
                    residual_ev: residual,
                    tolerance_ev: self.tolerance_ev,
                });
            }
        }
        Ok(())
    }

    /// Validates and serializes this [`BarrierSet`] losslessly as pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String, BarrierJsonError> {
        self.validate()?;
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Parses and validates a lossless [`BarrierSet`] JSON document.
    pub fn from_json_str(json: &str) -> Result<Self, BarrierJsonError> {
        let set: Self = serde_json::from_str(json)?;
        set.validate()?;
        Ok(set)
    }

    pub fn validate_at_temperature(
        &self,
        temperature_k: f64,
    ) -> Result<(), BarrierValidationError> {
        if !temperature_k.is_finite() || temperature_k <= 0.0 {
            return Err(BarrierValidationError::InvalidTemperature(temperature_k));
        }
        self.validate()?;
        for rec in &self.records {
            if let Some([min_k, max_k]) = rec.temp_range_k
                && (temperature_k < min_k || temperature_k > max_k)
            {
                return Err(BarrierValidationError::TemperatureOutOfRange {
                    id: rec.id.clone(),
                    temperature_k,
                    min_k,
                    max_k,
                });
            }
        }
        Ok(())
    }

    /// SHA-256 of the compact `serde_json` text of this set.
    ///
    /// The digest depends on how `serde_json` formats floats, so a dependency update can change
    /// it for the same records. Kept to check manifests and checkpoints written before
    /// [`Self::canonical_sha256`] existed.
    #[deprecated(
        note = "depends on serde_json float formatting; use `canonical_sha256`, which hashes a \
                fixed binary encoding"
    )]
    pub fn content_sha256(&self) -> Result<String, serde_json::Error> {
        Ok(sha256_hex(&serde_json::to_vec(self)?))
    }

    /// Lowercase hex SHA-256 of [`Self::canonical_bytes`].
    ///
    /// Depends only on the field values and record order, not on any serializer.
    pub fn canonical_sha256(&self) -> String {
        sha256_hex(&self.canonical_bytes())
    }

    /// Fixed binary encoding hashed by [`Self::canonical_sha256`] (layout version 1).
    ///
    /// Starts with the tag `okrates.barrier_set.canonical.v1\0`, then every field in declaration
    /// order: `u32` and `u64` little-endian, `f64` as its IEEE-754 bit pattern (little-endian, so
    /// `-0.0` and `0.0` differ), strings as a `u64` byte length and UTF-8 bytes, sequences as a
    /// `u64` count and their items, and options as `0` or `1` followed by the value. Adding a
    /// field to [`BarrierSet`], [`BarrierRecord`] or [`BarrierProvenance`] does not compile until
    /// it is encoded here, and must come with a new layout version.
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let Self {
            schema_version,
            name,
            tolerance_ev,
            records,
        } = self;
        let mut out = Vec::with_capacity(64 + 160 * records.len());
        out.extend_from_slice(CANONICAL_TAG);
        out.extend_from_slice(&schema_version.to_le_bytes());
        put_str(&mut out, name);
        put_f64(&mut out, *tolerance_ev);
        put_len(&mut out, records.len());
        for record in records {
            let BarrierRecord {
                id,
                migrating_species,
                env_key,
                forward_barrier_ev,
                reverse_barrier_ev,
                delta_energy_ev,
                attempt_frequency_hz,
                reverse_attempt_frequency_hz,
                barrier_std_ev,
                temp_range_k,
                provenance,
            } = record;
            put_str(&mut out, id);
            put_str(&mut out, migrating_species);
            put_str(&mut out, env_key);
            for v in [
                forward_barrier_ev,
                reverse_barrier_ev,
                delta_energy_ev,
                attempt_frequency_hz,
            ] {
                put_f64(&mut out, *v);
            }
            put_opt(&mut out, reverse_attempt_frequency_hz.as_ref(), |o, v| {
                put_f64(o, *v)
            });
            put_opt(&mut out, barrier_std_ev.as_ref(), |o, v| put_f64(o, *v));
            put_opt(&mut out, temp_range_k.as_ref(), |o, [lo, hi]| {
                put_f64(o, *lo);
                put_f64(o, *hi);
            });
            put_opt(&mut out, provenance.as_ref(), |o, p| {
                let BarrierProvenance {
                    source_code,
                    functional,
                    workflow_id,
                } = p;
                put_str(o, source_code);
                put_opt(o, functional.as_ref(), |o, s| put_str(o, s));
                put_opt(o, workflow_id.as_ref(), |o, s| put_str(o, s));
            });
        }
        out
    }
}

const CANONICAL_TAG: &[u8] = b"okrates.barrier_set.canonical.v1\0";

fn put_len(out: &mut Vec<u8>, len: usize) {
    out.extend_from_slice(&(len as u64).to_le_bytes());
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    put_len(out, s.len());
    out.extend_from_slice(s.as_bytes());
}

fn put_f64(out: &mut Vec<u8>, v: f64) {
    out.extend_from_slice(&v.to_bits().to_le_bytes());
}

fn put_opt<T>(out: &mut Vec<u8>, value: Option<&T>, put: impl FnOnce(&mut Vec<u8>, &T)) {
    match value {
        None => out.push(0),
        Some(v) => {
            out.push(1);
            put(out, v);
        }
    }
}
