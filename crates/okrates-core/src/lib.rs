//! Serial and ensemble kinetic Monte Carlo engine primitives.
//!
//! Models implement [`Model`] (and optionally [`IncrementalModel`] for O(log M)
//! [`SumTreeCatalog`] updates) and run inside [`Simulation`] or
//! [`IncrementalSimulation`]. Results can be observed step-by-step, sampled onto a
//! time grid via [`sample_trajectory`], checkpointed losslessly (schema v2), or
//! executed in deterministic parallel ensembles via [`run_ensemble`].
//!
//! ## Modules
//! - Contracts: [`model`], [`topology`], [`rate`]
//! - Engines & catalogs: [`catalog`], [`simulation`], [`incremental`]
//! - Numerics & provenance: [`clock`], [`rng`], [`checkpoint`]
//! - Sampling, ensembles & verification: [`sampler`], [`ensemble`], [`mod@reference`], [`testing`]
//!
//! ## Quick example
//! ```
//! use okrates_core::Simulation;
//! use okrates_core::reference::GraphRandomWalk;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let model = GraphRandomWalk::new(vec![
//!     vec![(1, 2.0), (2, 1.0)],
//!     vec![(0, 1.0), (2, 2.0)],
//!     vec![(0, 1.5), (1, 1.5)],
//! ])?;
//! let mut sim = Simulation::new(model, 0, 42);
//! let summary = sim.run(10)?;
//! assert_eq!(summary.steps, 10);
//! assert!(sim.time() > 0.0);
//! # Ok(())
//! # }
//! ```

#![forbid(unsafe_code)]

pub mod catalog;
pub mod checkpoint;
pub mod clock;
pub mod ensemble;
pub mod incremental;
pub mod model;
pub mod rate;
pub mod reference;
pub mod rng;
pub mod sampler;
pub mod sensitivity;
pub mod simulation;
pub mod testing;
pub mod topology;
pub mod uncertainty;

pub use catalog::{CatalogBackend, DirectCatalog, Engine, SumTreeCatalog};
pub use checkpoint::{CheckpointError, Checkpointable, SCHEMA_VERSION};
pub use clock::{Clock, ClockError};
#[allow(deprecated)]
pub use ensemble::{EnsembleError, Replica, ReplicaContext, run_ensemble, run_replicas};
pub use incremental::{
    IncrementalModel, IncrementalSimulation, SumTree, verify_incremental_step_parity,
};
pub use model::{CloneRollback, IndependentSnapshot, Model, ReversibleModel};
pub use rate::{Rate, RateError};
pub use rng::{KmcRng, StreamRole};
pub use sampler::{
    AbsorptionPolicy, GridError, Observe, SampleGrid, SampledTrajectory, SamplingError,
    TrajectorySource, sample_trajectory, sample_trajectory_with,
};
pub use simulation::{RunSummary, SimError, Simulation, Step};
pub use topology::{
    CoupledModel, EnumeratedTopology, RateDependencies, RateModel, SlotError, SlottedTopology,
    TopologyOnlyDependencies, TransitionTopology,
};
