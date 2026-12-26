//! Provenance manifests, thermodynamic barrier schemas, and DFT workflow JSON adapters.
//!
//! ## Modules
//! - [`barrier`]: [`BarrierRecord`] and [`BarrierSet`] validation (detailed-balance reciprocity,
//!   temperature windows, lossless JSON serialization, SHA-256 content digest)
//! - [`manifest`]: [`RunManifest`] v1 provenance records for reproducible runs
//! - [`adapters`]: JSON import/export for `pymatgen`/`atomate2` VASP NEB and
//!   `AiiDA-QuantumESPRESSO` workflows
//! - [`digest`]: [`sha256_hex`] digest helper
//!
//! ## Quick example
//! ```
//! use okrates_schema::{BarrierRecord, BarrierSet};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let set = BarrierSet::new(
//!     "fe_pure_jump",
//!     1e-6,
//!     vec![BarrierRecord {
//!         id: "fe_1nn".into(),
//!         migrating_species: "Fe".into(),
//!         env_key: "*".into(),
//!         forward_barrier_ev: 0.65,
//!         reverse_barrier_ev: 0.65,
//!         delta_energy_ev: 0.0,
//!         attempt_frequency_hz: 1e13,
//!         reverse_attempt_frequency_hz: None,
//!         barrier_std_ev: None,
//!         temp_range_k: Some([300.0, 1200.0]),
//!         provenance: None,
//!     }],
//! )?;
//! assert_eq!(set.canonical_sha256().len(), 64);
//! # Ok(())
//! # }
//! ```

#![forbid(unsafe_code)]

pub mod adapters;
pub mod barrier;
pub mod digest;
pub mod manifest;

pub use adapters::{
    AdapterError, AiidaQeNebExport, AiidaQePath, PymatgenNebCollection, PymatgenNebTask,
    export_aiida_qe_json, export_pymatgen_vasp_json, import_aiida_qe_json,
    import_pymatgen_vasp_json,
};
pub use barrier::{
    BARRIER_SCHEMA_VERSION, BarrierJsonError, BarrierProvenance, BarrierRecord, BarrierSet,
    BarrierValidationError,
};
pub use digest::sha256_hex;
pub use manifest::{
    Conditions, EstimatorSpec, MANIFEST_SCHEMA_VERSION, ManifestError, RngPolicy, RunManifest,
};
