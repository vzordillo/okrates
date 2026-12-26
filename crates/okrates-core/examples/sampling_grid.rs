//! Compare event-by-event output with observations on an explicit time grid.

use std::error::Error;

use okrates_core::reference::GraphRandomWalk;
use okrates_core::{AbsorptionPolicy, SampleGrid, Simulation, Step, sample_trajectory};

fn main() -> Result<(), Box<dyn Error>> {
    if std::env::args_os().len() > 1 {
        eprintln!("usage: sampling_grid");
        std::process::exit(2);
    }
    let model = GraphRandomWalk::new(vec![vec![(1, 1.0)], vec![(2, 1.0)], vec![(0, 1.0)]])?;
    let seed = 42;
    let mut sim = Simulation::new(model.clone(), 0, seed);
    let mut events = Vec::new();
    for index in 1..=8 {
        assert!(matches!(sim.step()?, Step::Fired { .. }), "ring absorbed");
        events.push((sim.clock(), *sim.state()));
        println!("event,{index},{:?},{}", sim.time(), sim.state());
    }

    // The first wait starts at zero, so its timestamp is an exact clock tie.
    let tie_time = events[0].0.time();
    assert!(
        events[0].0.cmp_f64(tie_time).is_eq(),
        "expected an exact tie"
    );
    let mut times = vec![tie_time];
    for pair in events.windows(2) {
        times.push(pair[0].0.time().midpoint(pair[1].0.time()));
    }

    let grid = SampleGrid::explicit(times)?;
    let mut replay = Simulation::new(model, 0, seed);
    let samples = sample_trajectory(
        &mut replay,
        &grid,
        None,
        AbsorptionPolicy::Error,
        |_, node| *node,
    )?;
    assert_eq!(samples.values[0], events[0].1, "tie must include the jump");
    for (i, (&time, &value)) in samples.times.iter().zip(&samples.values).enumerate() {
        if i > 0 {
            let (before, state) = events[i - 1];
            assert!(
                before.cmp_f64(time).is_lt() && events[i].0.cmp_f64(time).is_gt(),
                "expected a strict crossing at {time}"
            );
            assert_eq!(value, state, "expected the state before event {}", i + 1);
        }
        println!("sample,{time:?},{value}");
    }
    println!(
        "summary,samples={},tie_time={tie_time:?},tie_value={},fired_steps={},steps_in_window={}",
        samples.values.len(),
        samples.values[0],
        samples.fired_steps,
        samples.steps_in_window
    );
    Ok(())
}
