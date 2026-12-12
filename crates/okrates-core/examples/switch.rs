//! A two-state switch with asymmetric opening and closing rates.
use okrates_core::{Model, Simulation, Step};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Gate {
    Closed,
    Open,
}

enum Action {
    Open,
    Close,
}

struct Switch {
    opening: f64,
    closing: f64,
}

impl Model for Switch {
    type State = Gate;
    type Event = Action;
    type Error = std::io::Error;

    fn enumerate_events(&self, state: &Gate, emit: &mut dyn FnMut(Action, f64)) {
        match state {
            Gate::Closed => emit(Action::Open, self.opening),
            Gate::Open => emit(Action::Close, self.closing),
        }
    }

    fn apply(&self, state: &mut Gate, event: &Action) -> Result<(), Self::Error> {
        *state = match (*state, event) {
            (Gate::Closed, Action::Open) => Gate::Open,
            (Gate::Open, Action::Close) => Gate::Closed,
            _ => return Err(std::io::Error::other("transition unavailable")),
        };
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Switch {
        opening: 2.0,
        closing: 1.0,
    };
    let mut initial = Gate::Closed;
    assert!(model.apply(&mut initial, &Action::Close).is_err());
    assert_eq!(initial, Gate::Closed);

    let mut sim = Simulation::new(model, initial, 42);
    let mut open_time = 0.0;
    let mut open_visits = 0;
    for _ in 0..100_000 {
        let before = *sim.state();
        let Step::Fired { dt, .. } = sim.step()? else {
            panic!("both rates are positive");
        };
        assert_ne!(before, *sim.state());
        if before == Gate::Open {
            open_time += dt;
            open_visits += 1;
        }
    }
    assert_eq!(open_visits, 50_000);
    let fraction = open_time / sim.time();
    println!("open visits = {open_visits} of 100000");
    println!(
        "open time fraction = {fraction:.5}  predicted = {:.5}",
        2.0 / 3.0
    );
    assert!((fraction - 2.0 / 3.0).abs() < 0.01);
    Ok(())
}
