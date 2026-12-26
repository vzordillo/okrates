//! Resume a weighted walk and compare it with an uninterrupted run.

use std::error::Error;

use okrates_core::reference::GraphRandomWalk;
use okrates_core::{CheckpointError, Simulation};

fn main() -> Result<(), Box<dyn Error>> {
    if std::env::args_os().len() > 1 {
        eprintln!("usage: checkpoint_resume");
        std::process::exit(2);
    }
    let mut edges = vec![vec![(1, 1.0), (2, 2.0)], vec![(0, 3.0)], vec![(0, 1.0)]];
    let model = GraphRandomWalk::new(edges.clone())?;
    let seed = 42;
    let mut uninterrupted = Simulation::new(model.clone(), 0, seed);
    uninterrupted.run(2_000)?;

    // docs:start
    let mut sim = Simulation::new(model.clone(), 0, seed);
    sim.run(1_000)?;
    let bytes = sim.checkpoint();

    // Resume with the same graph and rates. The checkpoint supplies the RNG state.
    let mut resumed = Simulation::resume(model.clone(), &bytes)?;
    resumed.run(1_000)?;

    assert_eq!(resumed.steps(), uninterrupted.steps());
    assert_eq!(resumed.time().to_bits(), uninterrupted.time().to_bits());
    assert_eq!(resumed.state(), uninterrupted.state());
    // docs:end

    println!("checkpoint,len={}", bytes.len());
    let magic = std::str::from_utf8(&bytes[..8])?.escape_default();
    let version = u32::from_le_bytes(bytes[8..12].try_into()?);
    let steps = u64::from_le_bytes(bytes[12..20].try_into()?);
    println!("header,magic={magic},version={version},steps={steps}");

    let mut old = bytes.clone();
    old[8..12].copy_from_slice(&1_u32.to_le_bytes());
    let v1 = Simulation::resume(model, &old)
        .err()
        .expect("v1 must be rejected");
    assert!(matches!(v1, CheckpointError::UnsupportedVersion(1)));

    edges[0][0].1 = 4.0;
    let params = Simulation::resume(GraphRandomWalk::new(edges)?, &bytes)
        .err()
        .expect("changed rates must be rejected");
    assert!(matches!(params, CheckpointError::ParamsMismatch));

    println!(
        "summary,steps={},time={:?},state={},match=true,v1={v1:?},params={params:?}",
        resumed.steps(),
        resumed.time(),
        resumed.state()
    );
    Ok(())
}
