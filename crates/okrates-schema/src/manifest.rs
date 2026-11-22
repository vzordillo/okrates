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

    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    pub fn from_json(json: &str) -> Result<Self, ManifestError> {
        let parsed: Self = serde_json::from_str(json)?;
        parsed.validate()?;
        Ok(parsed)
    }

    pub fn manifest_sha256(&self) -> Result<String, serde_json::Error> {
        let canonical = serde_json::to_vec(self)?;
        Ok(sha256_hex(&canonical))
    }
}
