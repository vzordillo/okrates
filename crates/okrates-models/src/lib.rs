//! Kinetic Monte Carlo physics models, estimators, and general KMC templates.
//!
//! ## BCC alloy & radiation-defect models
//! - Lattices & vacancies: [`bcc`], [`vacancy`], [`multi_vacancy`]
//! - Fe–Cr vacancy diffusion: [`fecr`], [`fecr_martinez`], [`tabulated`], [`fecr_anneal`],
//!   [`fecr_martinez_fd`], [`fecr_diffusion`]
//! - Fe–Cr radiation-induced segregation (RIS): [`fecr_ris`], [`fecr_ris_transport`],
//!   [`fecr_ris_segregation`]
//!
//! ## General KMC templates
//! - Well-mixed mass-action chemistry: [`reaction_network`]
//! - Non-BCC periodic ionic diffusion (SC, FCC, 2D square): [`lattice_hopping`]
//! - Surface adsorption, desorption, diffusion, and catalysis: [`lattice_gas`]
//!
//! ## Quick example
//! ```
//! use okrates_core::Simulation;
//! use okrates_models::bcc::BccLattice;
//! use okrates_models::vacancy::VacancyDiffusion;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let lattice = BccLattice::new([4, 4, 4])?;
//! let model = VacancyDiffusion::new(lattice, 1.0);
//! let state = model.initial_state(0)?;
//! let mut sim = Simulation::new(model, state, 42);
//! sim.run(100)?;
//! assert_eq!(sim.steps(), 100);
//! assert!(sim.state().squared_displacement(1.0) >= 0.0);
//! # Ok(())
//! # }
//! ```

#![forbid(unsafe_code)]

pub mod bcc;
pub mod fecr;
pub mod fecr_anneal;
pub mod fecr_diffusion;
pub mod fecr_martinez;
pub mod fecr_martinez_fd;
pub mod fecr_ris;
pub mod fecr_ris_segregation;
pub mod fecr_ris_transport;
pub mod lattice_gas;
pub mod lattice_hopping;
pub mod multi_vacancy;
pub mod reaction_network;
pub mod tabulated;
pub mod vacancy;
