//! Measure event frequencies and waiting times on a four-site ring.
use okrates_core::reference::GraphRandomWalk;
use okrates_core::{Simulation, Step};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let edges = (0..4)
        .map(|i| vec![((i + 1) % 4, 1.0), ((i + 2) % 4, 2.0), ((i + 3) % 4, 3.0)])
        .collect();
    let mut sim = Simulation::new(GraphRandomWalk::new(edges)?, 0, 42);
    let mut counts = [0_u32; 3];
    let n = 60_000;
    for _ in 0..n {
        let Step::Fired { event, .. } = sim.step()? else {
            panic!("every site has three exits");
        };
        let offset = (event.to + 4 - event.from) % 4;
        counts[offset - 1] += 1;
    }

    let samples = f64::from(n);
    for (count, p) in counts.into_iter().zip([1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0]) {
        let frequency = f64::from(count) / samples;
        let se = (p * (1.0 - p) / samples).sqrt();
        println!("frequency = {frequency:.5}  predicted = {p:.5}");
        assert!((frequency - p).abs() < 5.0 * se);
    }
    let mean = sim.time() / samples;
    let expected = 1.0 / 6.0;
    println!("mean wait = {mean:.5} s  predicted = {expected:.5} s");
    assert!((mean - expected).abs() < 5.0 * expected / samples.sqrt());
    Ok(())
}
