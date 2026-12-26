//! RunManifest v1 provenance contract for reproducible KMC simulations.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::digest::sha256_hex;

/// Supported [`RunManifest`] JSON schema version (`1`).
pub const MANIFEST_SCHEMA_VERSION: u32 = 1;

/// PRNG algorithm, `base_seed`, and 256-bit key substream layout recorded in [`RunManifest`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RngPolicy {
    pub algorithm: String,
    pub base_seed: u64,
    pub stream_policy: String,
}

impl RngPolicy {
    pub fn chacha12_substreams(base_seed: u64) -> Self {
        Self {
            algorithm: "ChaCha12Rng".to_string(),
            base_seed,
            stream_policy: "key[0..8]=seed,key[8..16]=replica,key[16..24]=role".to_string(),
        }
    }
}

/// Supercell dimensions, `lattice_parameter`, `temperature_k` (K), and site counts by species.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Conditions {
    pub cells: [usize; 3],
    pub lattice_parameter: f64,
    pub temperature_k: f64,
    pub composition: BTreeMap<String, usize>,
}

/// Trajectory sampling window `[t_equil, t_end]`, sample/replica counts, and pre-run Kawasaki sweeps.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EstimatorSpec {
    pub fit_method: String,
    pub t_equil: f64,
    pub t_end: f64,
    pub sample_count: usize,
    pub replicas: u64,
    pub anneal_sweeps: u64,
}

/// Self-describing provenance record tying outputs to code, parameters, RNG streams, and lineage.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunManifest {
    pub schema_version: u32,
    pub crate_version: String,
    pub git_sha: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_dirty: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build_target: Option<String>,
    pub reproducibility_tier: String,
    pub model_id: String,
    pub params_sha256: String,
    pub barrier_set_sha256: Option<String>,
    pub parent_checkpoint_sha256: Option<String>,
    pub catalog_backend: String,
    pub rng: RngPolicy,
    pub conditions: Conditions,
    pub estimator: Option<EstimatorSpec>,
}

/// JSON parsing, schema version, or field invariant failure when loading or validating a [`RunManifest`].
#[derive(Debug)]
pub enum ManifestError {
    UnsupportedVersion(u32),
    InvalidField { field: &'static str, reason: String },
    Json(serde_json::Error),
}

impl fmt::Display for ManifestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedVersion(v) => write!(
                f,
                "unsupported manifest schema version {v}, expected {MANIFEST_SCHEMA_VERSION}"
            ),
            Self::InvalidField { field, reason } => {
                write!(f, "invalid manifest field {field}: {reason}")
            }
            Self::Json(err) => write!(f, "manifest JSON error: {err}"),
        }
    }
}

impl Error for ManifestError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::UnsupportedVersion(_) | Self::InvalidField { .. } => None,
            Self::Json(err) => Some(err),
        }
    }
}

impl From<serde_json::Error> for ManifestError {
    fn from(err: serde_json::Error) -> Self {
        Self::Json(err)
    }
}

fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn invalid_field(field: &'static str, reason: impl Into<String>) -> ManifestError {
    ManifestError::InvalidField {
        field,
        reason: reason.into(),
    }
}

impl RunManifest {
    pub fn new(
        model_id: impl Into<String>,
        encoded_params: &[u8],
        catalog_backend: impl Into<String>,
        rng: RngPolicy,
        conditions: Conditions,
    ) -> Self {
        let git_dirty = match option_env!("OKRATES_GIT_DIRTY") {
            Some("true") => Some(true),
            Some("false") => Some(false),
            _ => None,
        };
        let build_target = option_env!("OKRATES_TARGET")
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != "unknown")
            .map(str::to_string);
        Self {
            schema_version: MANIFEST_SCHEMA_VERSION,
            crate_version: env!("CARGO_PKG_VERSION").to_string(),
            git_sha: env!("OKRATES_GIT_SHA").to_string(),
            git_dirty,
            build_target,
            reproducibility_tier: "bitwise_same_crate_same_fp".to_string(),
            model_id: model_id.into(),
            params_sha256: sha256_hex(encoded_params),
            barrier_set_sha256: None,
            parent_checkpoint_sha256: None,
            catalog_backend: catalog_backend.into(),
            rng,
            conditions,
            estimator: None,
        }
    }

    pub fn git_dirty(&self) -> Option<bool> {
        self.git_dirty
    }

    pub fn build_target(&self) -> Option<&str> {
        self.build_target.as_deref()
    }

    pub fn with_parent_checkpoint(mut self, checkpoint_bytes: &[u8]) -> Self {
        self.parent_checkpoint_sha256 = Some(sha256_hex(checkpoint_bytes));
        self
    }

    /// Validates schema version, SHA-256 hex digests, supercell/thermodynamic conditions, and estimator bounds.
    pub fn validate(&self) -> Result<(), ManifestError> {
        if self.schema_version != MANIFEST_SCHEMA_VERSION {
            return Err(ManifestError::UnsupportedVersion(self.schema_version));
        }
        for (field, val) in [
            ("crate_version", self.crate_version.as_str()),
            ("git_sha", self.git_sha.as_str()),
            ("reproducibility_tier", self.reproducibility_tier.as_str()),
            ("model_id", self.model_id.as_str()),
            ("catalog_backend", self.catalog_backend.as_str()),
            ("rng.algorithm", self.rng.algorithm.as_str()),
            ("rng.stream_policy", self.rng.stream_policy.as_str()),
        ] {
            if val.trim().is_empty() {
                return Err(invalid_field(field, "must be non-empty"));
            }
        }
        if let Some(target) = &self.build_target
            && target.trim().is_empty()
        {
            return Err(invalid_field(
                "build_target",
                "must be non-empty when present",
            ));
        }
        if !is_sha256_hex(&self.params_sha256) {
            return Err(invalid_field(
                "params_sha256",
                "must be a 64-character hexadecimal SHA-256 digest",
            ));
        }
        if let Some(sha) = &self.barrier_set_sha256
            && !is_sha256_hex(sha)
        {
            return Err(invalid_field(
                "barrier_set_sha256",
                "must be a 64-character hexadecimal SHA-256 digest",
            ));
        }
        if let Some(sha) = &self.parent_checkpoint_sha256
            && !is_sha256_hex(sha)
        {
            return Err(invalid_field(
                "parent_checkpoint_sha256",
                "must be a 64-character hexadecimal SHA-256 digest",
            ));
        }
        if self.conditions.cells.contains(&0) {
            return Err(invalid_field(
                "conditions.cells",
                "cell dimensions must all be positive",
            ));
        }
        if !self.conditions.lattice_parameter.is_finite()
            || self.conditions.lattice_parameter <= 0.0
        {
            return Err(invalid_field(
                "conditions.lattice_parameter",
                "must be finite and positive",
            ));
        }
        if !self.conditions.temperature_k.is_finite() || self.conditions.temperature_k <= 0.0 {
            return Err(invalid_field(
                "conditions.temperature_k",
                "must be finite and positive",
            ));
        }
        if self.conditions.composition.is_empty()
            || self
                .conditions
                .composition
                .keys()
                .any(|sp| sp.trim().is_empty())
        {
            return Err(invalid_field(
                "conditions.composition",
                "must contain at least one non-empty species key",
            ));
        }
        if let Some(est) = &self.estimator {
            let min_samples = match est.fit_method.as_str() {
                "windowed_ols" => 2,
                "origin_slope" => 1,
                _ => {
                    return Err(invalid_field(
                        "estimator.fit_method",
                        "must be \"windowed_ols\" or \"origin_slope\"",
                    ));
                }
            };
            if !est.t_equil.is_finite() || est.t_equil < 0.0 {
                return Err(invalid_field(
                    "estimator.t_equil",
                    "must be finite and non-negative",
                ));
            }
            if !est.t_end.is_finite() || est.t_end <= est.t_equil {
                return Err(invalid_field(
                    "estimator.t_end",
                    "must be finite and strictly greater than t_equil",
                ));
            }
            if est.sample_count < min_samples {
                return Err(invalid_field(
                    "estimator.sample_count",
                    format!("must be at least {min_samples}"),
                ));
            }
            if est.replicas == 0 {
                return Err(invalid_field("estimator.replicas", "must be at least 1"));
            }
        }
        Ok(())
    }

    /// Validates this manifest and serializes it as pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String, ManifestError> {
        self.validate()?;
        Ok(serde_json::to_string_pretty(self)?)
    }

    pub fn from_json(json: &str) -> Result<Self, ManifestError> {
        let parsed: Self = serde_json::from_str(json)?;
        parsed.validate()?;
        Ok(parsed)
    }

    /// SHA-256 of the compact `serde_json` text of this manifest.
    ///
    /// This skips [`Self::validate`] and depends on how `serde_json` formats floats, so a
    /// dependency update can change it for the same fields. Kept to check manifests written before
    /// [`Self::canonical_sha256`] existed.
    #[deprecated(
        note = "skips validation and depends on serde_json float formatting; use `canonical_sha256`, \
                which validates and hashes a fixed binary encoding"
    )]
    pub fn manifest_sha256(&self) -> Result<String, serde_json::Error> {
        let canonical = serde_json::to_vec(self)?;
        Ok(sha256_hex(&canonical))
    }

    /// Lowercase hex SHA-256 of [`Self::canonical_bytes`].
    ///
    /// Validates the manifest first and depends only on field values, not on any serializer.
    pub fn canonical_sha256(&self) -> Result<String, ManifestError> {
        Ok(sha256_hex(&self.canonical_bytes()?))
    }

    /// Validated fixed binary encoding hashed by [`Self::canonical_sha256`] (layout version 1).
    ///
    /// Calls [`Self::validate`] first. Starts with the tag `okrates.run_manifest.canonical.v1\0`,
    /// then every field in declaration order: `u32` and `u64` (including `usize`) little-endian,
    /// `bool` as `0` or `1`, `f64` as its IEEE-754 bit pattern (little-endian, so `-0.0` and
    /// `0.0` differ), strings as a `u64` byte length and UTF-8 bytes, `BTreeMap` entries as a
    /// `u64` count followed by `(key, value)` pairs in ascending key order, and options as `0` or
    /// `1` followed by the value. Adding a field to [`RunManifest`], [`RngPolicy`], [`Conditions`],
    /// or [`EstimatorSpec`] does not compile until it is encoded here, and must come with a new
    /// layout version.
    pub fn canonical_bytes(&self) -> Result<Vec<u8>, ManifestError> {
        self.validate()?;
        let Self {
            schema_version,
            crate_version,
            git_sha,
            git_dirty,
            build_target,
            reproducibility_tier,
            model_id,
            params_sha256,
            barrier_set_sha256,
            parent_checkpoint_sha256,
            catalog_backend,
            rng,
            conditions,
            estimator,
        } = self;
        let mut out = Vec::with_capacity(512);
        out.extend_from_slice(CANONICAL_TAG);
        out.extend_from_slice(&schema_version.to_le_bytes());
        put_str(&mut out, crate_version);
        put_str(&mut out, git_sha);
        put_opt(&mut out, git_dirty.as_ref(), |o, &b| o.push(u8::from(b)));
        put_opt(&mut out, build_target.as_ref(), |o, s| put_str(o, s));
        put_str(&mut out, reproducibility_tier);
        put_str(&mut out, model_id);
        put_str(&mut out, params_sha256);
        put_opt(&mut out, barrier_set_sha256.as_ref(), |o, s| put_str(o, s));
        put_opt(&mut out, parent_checkpoint_sha256.as_ref(), |o, s| {
            put_str(o, s)
        });
        put_str(&mut out, catalog_backend);
        let RngPolicy {
            algorithm,
            base_seed,
            stream_policy,
        } = rng;
        put_str(&mut out, algorithm);
        out.extend_from_slice(&base_seed.to_le_bytes());
        put_str(&mut out, stream_policy);
        let Conditions {
            cells,
            lattice_parameter,
            temperature_k,
            composition,
        } = conditions;
        for &c in cells {
            put_len(&mut out, c);
        }
        put_f64(&mut out, *lattice_parameter);
        put_f64(&mut out, *temperature_k);
        put_len(&mut out, composition.len());
        for (species, &count) in composition {
            put_str(&mut out, species);
            put_len(&mut out, count);
        }
        put_opt(&mut out, estimator.as_ref(), |o, est| {
            let EstimatorSpec {
                fit_method,
                t_equil,
                t_end,
                sample_count,
                replicas,
                anneal_sweeps,
            } = est;
            put_str(o, fit_method);
            put_f64(o, *t_equil);
            put_f64(o, *t_end);
            put_len(o, *sample_count);
            o.extend_from_slice(&replicas.to_le_bytes());
            o.extend_from_slice(&anneal_sweeps.to_le_bytes());
        });
        Ok(out)
    }
}

const CANONICAL_TAG: &[u8] = b"okrates.run_manifest.canonical.v1\0";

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
