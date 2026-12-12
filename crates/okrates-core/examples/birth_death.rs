//! Sample 12 independent binding sites. Each CSV row is a trajectory.
//! Run with: cargo run --locked --example birth_death > birth_death.csv
use okrates_core::{
    AbsorptionPolicy, Model, SampleGrid, Simulation, StreamRole, run_ensemble, sample_trajectory,
};
use std::io::{self, Write};

#[derive(Clone, Copy)]
struct Binding {
    sites: u32,
    on: f64,
    off: f64,
}

#[derive(Debug, PartialEq)]
enum Event {
    Bind,
    Release,
}

impl Model for Binding {
    type State = u32;
    type Event = Event;
    type Error = io::Error;

    fn enumerate_events(&self, &n: &u32, emit: &mut dyn FnMut(Event, f64)) {
        if n < self.sites {
            emit(Event::Bind, f64::from(self.sites - n) * self.on);
        }
        if n > 0 {
            emit(Event::Release, f64::from(n) * self.off);
        }
    }

    fn apply(&self, n: &mut u32, event: &Event) -> io::Result<()> {
        match event {
            Event::Bind if *n < self.sites => *n += 1,
            Event::Release if *n > 0 => *n -= 1,
            _ => return Err(io::Error::other("unavailable transition")),
        }
        Ok(())
    }
}

fn check_boundaries(model: &Binding) {
    for (initial, forbidden, allowed, rate) in [
        (0, Event::Release, Event::Bind, model.on),
        (model.sites, Event::Bind, Event::Release, model.off),
    ] {
        let mut events = Vec::new();
        model.enumerate_events(&initial, &mut |e, r| events.push((e, r)));
        assert_eq!(events, [(allowed, f64::from(model.sites) * rate)]);
        let mut n = initial;
        assert!(model.apply(&mut n, &forbidden).is_err());
        assert_eq!(n, initial);
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Binding {
        sites: 12,
        on: 1.0,
        off: 2.0,
    };
    check_boundaries(&model);
    let grid = SampleGrid::explicit((0..=40).map(|i| f64::from(i) / 10.0).collect())?;
    let runs = run_ensemble(42, 4096, |replica| {
        let mut sim = Simulation::with_rng(model, 0, replica.rng(StreamRole::Dynamics));
        sample_trajectory(&mut sim, &grid, None, AbsorptionPolicy::Error, |_, &n| n)
            .map(|path| path.values)
    });

    let mut out = io::BufWriter::new(io::stdout().lock());
    write!(out, "replica")?;
    for t in grid.times() {
        write!(out, ",{t}")?;
    }
    writeln!(out)?;
    for (id, run) in runs.into_iter().enumerate() {
        write!(out, "{id}")?;
        for count in run? {
            write!(out, ",{count}")?;
        }
        writeln!(out)?;
    }
    out.flush()?;
    Ok(())
}
