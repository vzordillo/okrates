//! Tests for the incremental sum-tree scheduler and transactional rollback guarantees.

use std::error::Error;
use std::fmt;

use okrates_core::reference::{GraphRandomWalk, Hop};
use okrates_core::{
    Checkpointable, IncrementalModel, IncrementalSimulation, Model, ReversibleModel, SimError,
    Simulation, SlotError, Step, SumTree,
};

fn star() -> GraphRandomWalk {
    GraphRandomWalk::new(vec![
        vec![(1, 1.0), (2, 2.0), (3, 3.0), (4, 4.0), (5, 0.0)],
        vec![(0, 0.5)],
        vec![(0, 0.5)],
        vec![(0, 0.5)],
        vec![(0, 0.5)],
        vec![(0, 0.5)],
    ])
    .unwrap()
}

#[test]
fn incremental_catalog_matches_rebuild_on_star_graph() {
    let mut sim = IncrementalSimulation::new(star(), 0, 3).unwrap();
    for _ in 0..5000 {
        sim.step().unwrap();
        let model = sim.model();
        let state = sim.state();
        let rates: Vec<f64> = (0..model.slot_count(state))
            .map(|s| model.slot_rate(state, s))
            .collect();
        assert_eq!(*sim.tree(), SumTree::new(&rates));
    }
}

#[test]
fn absorbing_state_draws_nothing() {
    let model = || GraphRandomWalk::new(vec![vec![]]).unwrap();
    let mut sim = IncrementalSimulation::new(model(), 0, 99).unwrap();
    for _ in 0..3 {
        assert_eq!(sim.step().unwrap(), Step::Absorbed);
    }
    let fresh = IncrementalSimulation::new(model(), 0, 99).unwrap();
    assert_eq!(sim.checkpoint(), fresh.checkpoint());
}

fn advance(sim: &mut IncrementalSimulation<GraphRandomWalk>, steps: u64) -> Vec<(Hop, u64)> {
    (0..steps)
        .map(|_| match sim.step().unwrap() {
            Step::Fired { event, dt } => (event, dt.to_bits()),
            Step::Absorbed => panic!("star must not absorb"),
        })
        .collect()
}

#[test]
fn restart_is_bitwise() {
    const N: u64 = 300;
    let mut reference = IncrementalSimulation::new(star(), 0, 11).unwrap();
    let expected = advance(&mut reference, N);

    for split in [0_u64, 1, 15, 16, 17, 31, 32, 33, 100] {
        let mut sim = IncrementalSimulation::new(star(), 0, 11).unwrap();
        let mut recorded = advance(&mut sim, split);
        let bytes = sim.checkpoint();
        drop(sim);
        let mut resumed = IncrementalSimulation::resume(star(), &bytes).unwrap();
        recorded.extend(advance(&mut resumed, N - split));
        assert_eq!(recorded, expected, "split {split}");
        assert_eq!(
            resumed.checkpoint(),
            reference.checkpoint(),
            "split {split}"
        );
    }
}

#[test]
fn incremental_matches_direct_checkpoint_layout() {
    let direct = Simulation::new(star(), 0, 5);
    let incremental = IncrementalSimulation::new(star(), 0, 5).unwrap();
    assert_eq!(direct.checkpoint(), incremental.checkpoint());
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FaultMode {
    ApplyError,
    SlotOutOfRange,
    MidUpdateNaNRate,
    SlotCountMutated,
    ClockOverflow,
}

#[derive(Debug, PartialEq, Eq)]
struct FaultError;

impl fmt::Display for FaultError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "injected model fault")
    }
}

impl Error for FaultError {}

#[derive(Clone)]
struct FaultyIncremental {
    mode: FaultMode,
}

impl Model for FaultyIncremental {
    type State = [u64; 2];
    type Event = usize;
    type Error = FaultError;

    fn enumerate_events(&self, state: &Self::State, emit: &mut dyn FnMut(Self::Event, f64)) {
        for slot in 0..3 {
            emit(slot, self.slot_rate(state, slot));
        }
    }

    fn apply(&self, state: &mut Self::State, event: &Self::Event) -> Result<(), Self::Error> {
        self.apply_reversible(state, event).map(|_| ())
    }
}

impl ReversibleModel for FaultyIncremental {
    type Undo = [u64; 2];

    fn apply_reversible(
        &self,
        state: &mut Self::State,
        event: &Self::Event,
    ) -> Result<Self::Undo, Self::Error> {
        if self.mode == FaultMode::ApplyError {
            return Err(FaultError);
        }
        let prev = *state;
        state[0] += 1;
        state[1] = *event as u64 + 10;
        Ok(prev)
    }

    fn undo(&self, state: &mut Self::State, undo: Self::Undo) {
        *state = undo;
    }
}

impl IncrementalModel for FaultyIncremental {
    fn slot_count(&self, state: &Self::State) -> usize {
        if self.mode == FaultMode::SlotCountMutated && state[0] > 0 {
            4
        } else {
            3
        }
    }

    fn slot_rate(&self, state: &Self::State, slot: usize) -> f64 {
        if self.mode == FaultMode::ClockOverflow {
            return if slot == 0 { 1e-308 } else { 0.0 };
        }
        if self.mode == FaultMode::MidUpdateNaNRate && state[0] > 0 && slot == 2 {
            return f64::NAN;
        }
        (slot + 1) as f64 + state[0] as f64
    }

    fn slot_event(&self, _state: &Self::State, slot: usize) -> Self::Event {
        slot
    }

    fn affected_slots(&self, _state: &Self::State, _event: &Self::Event, out: &mut Vec<usize>) {
        // Slot 0 and 1 are valid first, then slot 2 or out-of-range slot 99 triggers rollback.
        out.push(0);
        out.push(1);
        if self.mode == FaultMode::SlotOutOfRange {
            out.push(99);
        } else {
            out.push(2);
        }
    }
}

impl Checkpointable for FaultyIncremental {
    const MODEL_ID: &'static str = "test.faulty_incremental";

    fn encode_params(&self, out: &mut Vec<u8>) {
        out.push(self.mode as u8);
    }

    fn encode_state(&self, state: &Self::State, out: &mut Vec<u8>) {
        out.extend_from_slice(&state[0].to_le_bytes());
        out.extend_from_slice(&state[1].to_le_bytes());
    }

    fn decode_state(&self, bytes: &[u8]) -> Result<Self::State, Box<dyn Error + Send + Sync>> {
        let a = u64::from_le_bytes(bytes[0..8].try_into()?);
        let b = u64::from_le_bytes(bytes[8..16].try_into()?);
        Ok([a, b])
    }
}

#[test]
fn failed_incremental_steps_roll_back_state_tree_clock_and_rng_atomically() {
    for mode in [
        FaultMode::ApplyError,
        FaultMode::SlotOutOfRange,
        FaultMode::MidUpdateNaNRate,
        FaultMode::SlotCountMutated,
        FaultMode::ClockOverflow,
    ] {
        let mut sim = IncrementalSimulation::new(FaultyIncremental { mode }, [0, 7], 42).unwrap();
        let state_before = *sim.state();
        let tree_before = sim.tree().clone();
        let ckpt_before = sim.checkpoint();

        let err = sim.step().unwrap_err();
        match mode {
            FaultMode::ApplyError => assert!(matches!(err, SimError::Model(FaultError))),
            FaultMode::SlotOutOfRange => assert!(matches!(
                err,
                SimError::InvalidSlot {
                    slot: 99,
                    slot_count: 3
                }
            )),
            FaultMode::MidUpdateNaNRate => {
                assert!(matches!(err, SimError::InvalidRate { index: 2, .. }));
            }
            FaultMode::SlotCountMutated => assert!(matches!(
                err,
                SimError::SlotCountChanged {
                    expected: 3,
                    found: 4
                }
            )),
            FaultMode::ClockOverflow => assert!(matches!(err, SimError::Clock(_))),
        }

        assert_eq!(*sim.state(), state_before, "mode={mode:?}");
        assert_eq!(*sim.tree(), tree_before, "mode={mode:?}");
        assert_eq!(sim.steps(), 0, "mode={mode:?}");
        assert_eq!(sim.time(), 0.0, "mode={mode:?}");
        assert_eq!(sim.checkpoint(), ckpt_before, "mode={mode:?}");
    }
}

struct OversizedSlotsModel(usize);

impl Model for OversizedSlotsModel {
    type State = ();
    type Event = ();
    type Error = FaultError;

    fn enumerate_events(&self, _: &(), _: &mut dyn FnMut((), f64)) {}
    fn apply(&self, _: &mut (), _: &()) -> Result<(), FaultError> {
        Ok(())
    }
}

impl ReversibleModel for OversizedSlotsModel {
    type Undo = ();

    fn apply_reversible(&self, _: &mut (), _: &()) -> Result<(), FaultError> {
        Ok(())
    }
    fn undo(&self, _: &mut (), _: ()) {}
}

impl IncrementalModel for OversizedSlotsModel {
    fn slot_count(&self, _: &()) -> usize {
        self.0
    }
    fn slot_rate(&self, _: &(), _: usize) -> f64 {
        0.0
    }
    fn slot_event(&self, _: &(), _: usize) {}
    fn affected_slots(&self, _: &(), _: &(), _: &mut Vec<usize>) {}
}

#[test]
fn oversized_slot_count_returns_catalog_too_large_error() {
    for count in [usize::MAX, (usize::MAX >> 1) + 2] {
        assert_eq!(
            SumTree::try_with_len(count),
            Err(SlotError::TooLarge { slot_count: count })
        );
        assert!(matches!(
            IncrementalSimulation::new(OversizedSlotsModel(count), (), 1),
            Err(SimError::CatalogTooLarge { slot_count }) if slot_count == count
        ));
    }
}

#[test]
fn sum_tree_rejects_invalid_and_overflowing_rates_with_rollback() {
    use okrates_core::RateError;

    assert_eq!(
        SumTree::try_new(&[1.0, -0.5]),
        Err(SlotError::InvalidRate {
            slot: 1,
            source: RateError::Negative(-0.5),
        })
    );
    assert_eq!(
        SumTree::try_new(&[f64::NAN]),
        Err(SlotError::InvalidRate {
            slot: 0,
            source: RateError::NaN,
        })
    );
    assert_eq!(
        SumTree::try_new(&[f64::INFINITY]),
        Err(SlotError::InvalidRate {
            slot: 0,
            source: RateError::Infinite(f64::INFINITY),
        })
    );
    assert_eq!(
        SumTree::try_new(&[f64::MAX, f64::MAX]),
        Err(SlotError::TotalNotFinite)
    );

    let mut tree = SumTree::try_new(&[1.0, f64::MAX]).unwrap();
    let before = tree.clone();
    assert_eq!(tree.try_set(0, f64::MAX), Err(SlotError::TotalNotFinite));
    assert_eq!(tree, before, "tree must roll back after sum overflow");
    assert_eq!(
        tree.try_set(0, -1.0),
        Err(SlotError::InvalidRate {
            slot: 0,
            source: RateError::Negative(-1.0),
        })
    );
    assert_eq!(tree, before);
}

#[test]
fn coupled_model_with_rate_dependencies_and_parity_checker() {
    use okrates_core::{
        CatalogBackend, CoupledModel, EnumeratedTopology, RateDependencies, RateModel,
        SlottedTopology, SumTreeCatalog, TopologyOnlyDependencies, TransitionTopology,
        verify_incremental_step_parity,
    };
    use std::convert::Infallible;

    #[derive(Clone, Copy)]
    struct TwoSlotTopology;

    impl TransitionTopology for TwoSlotTopology {
        type State = [u64; 2];
        type Event = usize;
        type Undo = usize;
        type Error = Infallible;

        fn apply(&self, state: &mut Self::State, event: &Self::Event) -> Result<usize, Infallible> {
            state[*event] += 1;
            Ok(*event)
        }

        fn undo(&self, state: &mut Self::State, undo: usize) {
            state[undo] -= 1;
        }
    }

    impl EnumeratedTopology for TwoSlotTopology {
        fn enumerate_candidates(&self, _state: &Self::State, emit: &mut dyn FnMut(usize)) {
            emit(0);
            emit(1);
        }
    }

    impl SlottedTopology for TwoSlotTopology {
        fn slot_count(&self, _state: &Self::State) -> usize {
            2
        }

        fn slot_event(&self, _state: &Self::State, slot: usize) -> usize {
            slot
        }

        fn affected_slots(&self, _state: &Self::State, event: &usize, out: &mut Vec<usize>) {
            // Topology claims only the fired channel's own slot depends on its counter.
            out.push(*event);
        }
    }

    #[derive(Clone, Copy)]
    struct CrossCoupledRates;

    impl RateModel<TwoSlotTopology> for CrossCoupledRates {
        fn rate(&self, _: &TwoSlotTopology, state: &[u64; 2], event: &usize) -> f64 {
            // Slot 1 rate depends non-topologically on state[0] + state[1].
            if *event == 0 {
                1.0
            } else {
                1.0 + (state[0] + state[1]) as f64
            }
        }
    }

    #[derive(Clone, Copy)]
    struct AllRateDeps;

    impl RateDependencies<TwoSlotTopology> for AllRateDeps {
        fn affected_rate_slots(
            &self,
            _: &TwoSlotTopology,
            _: &[u64; 2],
            _: &usize,
            out: &mut Vec<usize>,
        ) {
            out.push(0);
            out.push(1);
        }
    }

    // Without RateDependencies, TopologyOnlyDependencies omits slot 1 when slot 0 fires.
    let incomplete =
        CoupledModel::<_, _, TopologyOnlyDependencies>::new(TwoSlotTopology, CrossCoupledRates);
    let mut s_before = [0, 0];
    let mut cat_bad = SumTreeCatalog::build(&incomplete, &s_before).unwrap();
    let mut s_after = s_before;
    cat_bad
        .apply_and_update(&incomplete, &mut s_after, 0)
        .unwrap();
    let parity_err =
        verify_incremental_step_parity(&incomplete, &s_before, &s_after, &0, cat_bad.tree(), 0.0)
            .unwrap_err();
    assert!(
        parity_err.contains("affected_slots omitted slot 1"),
        "unexpected error: {parity_err}"
    );

    // With RateDependencies, slot 1 is invalidated and parity holds across repeated steps.
    let complete = CoupledModel::with_dependencies(TwoSlotTopology, CrossCoupledRates, AllRateDeps);
    let mut cat_ok = SumTreeCatalog::build(&complete, &s_before).unwrap();
    s_before = [0, 0];
    for slot in [0_usize, 1, 0, 0, 1] {
        let mut s_next = s_before;
        let event = cat_ok
            .apply_and_update(&complete, &mut s_next, slot)
            .unwrap();
        verify_incremental_step_parity(&complete, &s_before, &s_next, &event, cat_ok.tree(), 1e-12)
            .unwrap();
        s_before = s_next;
    }

    // Balanced pairwise reduction must agree at tol = 0.0 for order-sensitive scales like [1e16, 1, 1, 1].
    struct IllConditionedModel;

    impl Model for IllConditionedModel {
        type State = [f64; 2];
        type Event = usize;
        type Error = Infallible;

        fn enumerate_events(&self, s: &[f64; 2], emit: &mut dyn FnMut(usize, f64)) {
            for (slot, rate) in [s[0], 1.0, 1.0, s[1]].into_iter().enumerate() {
                emit(slot, rate);
            }
        }

        fn apply(&self, _: &mut [f64; 2], _: &usize) -> Result<(), Infallible> {
            Ok(())
        }
    }

    impl ReversibleModel for IllConditionedModel {
        type Undo = ();

        fn apply_reversible(&self, _: &mut [f64; 2], _: &usize) -> Result<(), Infallible> {
            Ok(())
        }

        fn undo(&self, _: &mut [f64; 2], _: ()) {}
    }

    impl IncrementalModel for IllConditionedModel {
        fn slot_count(&self, _: &[f64; 2]) -> usize {
            4
        }

        fn slot_rate(&self, s: &[f64; 2], slot: usize) -> f64 {
            match slot {
                0 => s[0],
                1 | 2 => 1.0,
                _ => s[1],
            }
        }

        fn slot_event(&self, _: &[f64; 2], slot: usize) -> usize {
            slot
        }

        fn affected_slots(&self, _: &[f64; 2], _: &usize, out: &mut Vec<usize>) {
            out.push(0);
            out.push(3);
        }
    }

    let ill_state = [1e16, 1.0];
    let ill_cat = SumTreeCatalog::build(&IllConditionedModel, &ill_state).unwrap();
    verify_incremental_step_parity(
        &IllConditionedModel,
        &ill_state,
        &ill_state,
        &0,
        ill_cat.tree(),
        0.0,
    )
    .unwrap();

    // Swapping [1.0, f64::MAX] -> [f64::MAX, 1.0] must apply decreases before increases so intermediate totals stay finite.
    struct SwapExtremeRatesModel;

    impl Model for SwapExtremeRatesModel {
        type State = [f64; 2];
        type Event = usize;
        type Error = Infallible;

        fn enumerate_events(&self, s: &[f64; 2], emit: &mut dyn FnMut(usize, f64)) {
            emit(0, s[0]);
            emit(1, s[1]);
        }

        fn apply(&self, s: &mut [f64; 2], _: &usize) -> Result<(), Infallible> {
            s.swap(0, 1);
            Ok(())
        }
    }

    impl ReversibleModel for SwapExtremeRatesModel {
        type Undo = ();

        fn apply_reversible(&self, s: &mut [f64; 2], _: &usize) -> Result<(), Infallible> {
            s.swap(0, 1);
            Ok(())
        }

        fn undo(&self, s: &mut [f64; 2], _: ()) {
            s.swap(0, 1);
        }
    }

    impl IncrementalModel for SwapExtremeRatesModel {
        fn slot_count(&self, _: &[f64; 2]) -> usize {
            2
        }

        fn slot_rate(&self, s: &[f64; 2], slot: usize) -> f64 {
            s[slot]
        }

        fn slot_event(&self, _: &[f64; 2], slot: usize) -> usize {
            slot
        }

        fn affected_slots(&self, _: &[f64; 2], _: &usize, out: &mut Vec<usize>) {
            // Deliberately emit the increasing slot (0) before the decreasing slot (1).
            out.push(0);
            out.push(1);
        }
    }

    let mut swap_state = [1.0, f64::MAX];
    let swap_before = swap_state;
    let mut swap_cat = SumTreeCatalog::build(&SwapExtremeRatesModel, &swap_state).unwrap();
    swap_cat
        .apply_and_update(&SwapExtremeRatesModel, &mut swap_state, 1)
        .unwrap();
    assert_eq!(swap_state, [f64::MAX, 1.0]);
    verify_incremental_step_parity(
        &SwapExtremeRatesModel,
        &swap_before,
        &swap_state,
        &1,
        swap_cat.tree(),
        0.0,
    )
    .unwrap();
}

#[test]
fn sum_tree_catalog_rejects_overflowing_initial_and_resumed_totals() {
    use okrates_core::CheckpointError;
    use std::convert::Infallible;

    #[derive(Clone, Copy)]
    struct OverflowOnFlagModel;

    impl Model for OverflowOnFlagModel {
        type State = bool;
        type Event = usize;
        type Error = Infallible;

        fn enumerate_events(&self, state: &bool, emit: &mut dyn FnMut(usize, f64)) {
            let r = if *state { f64::MAX } else { 1.0 };
            emit(0, r);
            emit(1, r);
        }

        fn apply(&self, _: &mut bool, _: &usize) -> Result<(), Infallible> {
            Ok(())
        }
    }

    impl ReversibleModel for OverflowOnFlagModel {
        type Undo = ();

        fn apply_reversible(&self, _: &mut bool, _: &usize) -> Result<(), Infallible> {
            Ok(())
        }

        fn undo(&self, _: &mut bool, _: ()) {}
    }

    impl IncrementalModel for OverflowOnFlagModel {
        fn slot_count(&self, _: &bool) -> usize {
            2
        }

        fn slot_rate(&self, state: &bool, _: usize) -> f64 {
            if *state { f64::MAX } else { 1.0 }
        }

        fn slot_event(&self, _: &bool, slot: usize) -> usize {
            slot
        }

        fn affected_slots(&self, _: &bool, _: &usize, out: &mut Vec<usize>) {
            out.extend([0, 1]);
        }
    }

    impl Checkpointable for OverflowOnFlagModel {
        const MODEL_ID: &'static str = "test.overflow_on_flag";

        fn encode_params(&self, _: &mut Vec<u8>) {}

        fn encode_state(&self, state: &bool, out: &mut Vec<u8>) {
            out.push(u8::from(*state));
        }

        fn decode_state(&self, bytes: &[u8]) -> Result<bool, Box<dyn Error + Send + Sync>> {
            match bytes {
                [0] => Ok(false),
                [1] => Ok(true),
                _ => Err("invalid bool state".into()),
            }
        }
    }

    assert!(matches!(
        IncrementalSimulation::new(OverflowOnFlagModel, true, 1),
        Err(SimError::TotalRateNotFinite)
    ));

    let valid = IncrementalSimulation::new(OverflowOnFlagModel, false, 1).unwrap();
    let mut ckpt = valid.checkpoint();
    *ckpt.last_mut().unwrap() = 1;
    assert!(matches!(
        IncrementalSimulation::resume(OverflowOnFlagModel, &ckpt),
        Err(CheckpointError::InvalidState(_))
    ));
}

#[test]
fn sum_tree_catalog_allocated_bytes_and_into_parts() {
    let mut sim = IncrementalSimulation::new(star(), 0, 7).unwrap();
    let tree_only = std::mem::size_of_val(sim.tree().nodes());
    assert_eq!(sim.engine().catalog().allocated_bytes(), tree_only);
    sim.step().unwrap();
    assert!(sim.engine().catalog().allocated_bytes() > tree_only);

    let expected_state = *sim.state();
    let expected_clock = sim.clock();
    let expected_steps = sim.steps();
    let (_, state, clock, steps) = sim.into_parts();
    assert_eq!(state, expected_state);
    assert_eq!(clock, expected_clock);
    assert_eq!(steps, expected_steps);

    let mut sim2 = IncrementalSimulation::new(star(), 0, 7).unwrap();
    sim2.step().unwrap();
    assert_eq!(sim2.into_state(), expected_state);
}

#[test]
fn sum_tree_catalog_skips_unchanged_and_handles_duplicates_and_overflow_rollback() {
    use okrates_core::{CatalogBackend, RateError, SumTreeCatalog};
    use std::convert::Infallible;

    // 1. Unchanged slots (including -0.0 normalized to +0.0) + duplicates + changing slots
    // produce bit-identical SumTree nodes and trajectories vs DirectCatalog.
    #[derive(Clone, Copy)]
    struct DupUnchangedModel;

    impl Model for DupUnchangedModel {
        type State = u64;
        type Event = usize;
        type Error = Infallible;

        fn enumerate_events(&self, state: &u64, emit: &mut dyn FnMut(usize, f64)) {
            for slot in 0..8 {
                emit(slot, self.slot_rate(state, slot));
            }
        }

        fn apply(&self, state: &mut u64, event: &usize) -> Result<(), Infallible> {
            *state = state.wrapping_add(*event as u64 + 1);
            Ok(())
        }
    }

    impl ReversibleModel for DupUnchangedModel {
        type Undo = u64;

        fn apply_reversible(&self, state: &mut u64, event: &usize) -> Result<u64, Infallible> {
            let prev = *state;
            *state = state.wrapping_add(*event as u64 + 1);
            Ok(prev)
        }

        fn undo(&self, state: &mut u64, undo: u64) {
            *state = undo;
        }
    }

    impl IncrementalModel for DupUnchangedModel {
        fn slot_count(&self, _: &u64) -> usize {
            8
        }

        fn slot_rate(&self, state: &u64, slot: usize) -> f64 {
            match slot {
                0 => -0.0, // unchanged zero via negative zero
                1 => 2.5,  // unchanged positive
                2 => 0.0,  // unchanged zero
                3 => 1.0 + (state % 4) as f64,
                4 => 4.0 - (state % 4) as f64,
                _ => (slot as f64) * 0.5, // unchanged positive
            }
        }

        fn slot_event(&self, _: &u64, slot: usize) -> usize {
            slot
        }

        fn affected_slots(&self, _: &u64, _: &usize, out: &mut Vec<usize>) {
            // Mix unchanged slots, changed slots, and repeated duplicates.
            out.extend([0, 1, 2, 3, 3, 4, 4, 1, 5, 6, 7, 3]);
        }
    }

    let mut direct = Simulation::new(DupUnchangedModel, 0, 55);
    let mut inc = IncrementalSimulation::new(DupUnchangedModel, 0, 55).unwrap();
    for _ in 0..100 {
        let sd = direct.step().unwrap();
        let si = inc.step().unwrap();
        assert_eq!(sd, si);
        assert_eq!(direct.state(), inc.state());
        assert_eq!(direct.time().to_bits(), inc.time().to_bits());
        let rates: Vec<f64> = (0..8)
            .map(|s| DupUnchangedModel.slot_rate(inc.state(), s))
            .collect();
        assert_eq!(*inc.tree(), SumTree::new(&rates));
    }

    // 2. Error ordering preserved when unchanged slots precede invalid rate or out-of-range slot.
    struct UnchangedThenErrorModel(bool);

    impl Model for UnchangedThenErrorModel {
        type State = u64;
        type Event = usize;
        type Error = Infallible;

        fn enumerate_events(&self, state: &u64, emit: &mut dyn FnMut(usize, f64)) {
            for slot in 0..3 {
                emit(slot, self.slot_rate(state, slot));
            }
        }

        fn apply(&self, state: &mut u64, _: &usize) -> Result<(), Infallible> {
            *state += 1;
            Ok(())
        }
    }

    impl ReversibleModel for UnchangedThenErrorModel {
        type Undo = u64;

        fn apply_reversible(&self, state: &mut u64, _: &usize) -> Result<u64, Infallible> {
            let prev = *state;
            *state += 1;
            Ok(prev)
        }

        fn undo(&self, state: &mut u64, undo: u64) {
            *state = undo;
        }
    }

    impl IncrementalModel for UnchangedThenErrorModel {
        fn slot_count(&self, _: &u64) -> usize {
            3
        }

        fn slot_rate(&self, state: &u64, slot: usize) -> f64 {
            if *state > 0 && !self.0 && slot == 1 {
                return f64::NAN;
            }
            1.0
        }

        fn slot_event(&self, _: &u64, slot: usize) -> usize {
            slot
        }

        fn affected_slots(&self, _: &u64, _: &usize, out: &mut Vec<usize>) {
            out.push(0); // unchanged
            if self.0 {
                out.push(99); // out of range
                out.push(1);
            } else {
                out.push(1); // NaN
                out.push(99);
            }
        }
    }

    let mut s_oob = 0_u64;
    let mut cat_oob = SumTreeCatalog::build(&UnchangedThenErrorModel(true), &s_oob).unwrap();
    let tree_before = cat_oob.tree().clone();
    assert!(matches!(
        cat_oob.apply_and_update(&UnchangedThenErrorModel(true), &mut s_oob, 0),
        Err(SimError::InvalidSlot {
            slot: 99,
            slot_count: 3
        })
    ));
    assert_eq!(s_oob, 0);
    assert_eq!(*cat_oob.tree(), tree_before);

    let mut s_nan = 0_u64;
    let mut cat_nan = SumTreeCatalog::build(&UnchangedThenErrorModel(false), &s_nan).unwrap();
    assert!(matches!(
        cat_nan.apply_and_update(&UnchangedThenErrorModel(false), &mut s_nan, 0),
        Err(SimError::InvalidRate {
            index: 1,
            source: RateError::NaN
        })
    ));
    assert_eq!(s_nan, 0);
    assert_eq!(*cat_nan.tree(), tree_before);

    // 3. Decrease + duplicate increase + overflowing increase rolls back tree and state atomically.
    struct DupOverflowRollbackModel;

    impl Model for DupOverflowRollbackModel {
        type State = [f64; 3];
        type Event = usize;
        type Error = Infallible;

        fn enumerate_events(&self, state: &[f64; 3], emit: &mut dyn FnMut(usize, f64)) {
            for (slot, &r) in state.iter().enumerate() {
                emit(slot, r);
            }
        }

        fn apply(&self, state: &mut [f64; 3], _: &usize) -> Result<(), Infallible> {
            *state = [f64::MAX, 1.0, f64::MAX];
            Ok(())
        }
    }

    impl ReversibleModel for DupOverflowRollbackModel {
        type Undo = [f64; 3];

        fn apply_reversible(
            &self,
            state: &mut [f64; 3],
            _: &usize,
        ) -> Result<[f64; 3], Infallible> {
            let prev = *state;
            *state = [f64::MAX, 1.0, f64::MAX];
            Ok(prev)
        }

        fn undo(&self, state: &mut [f64; 3], undo: [f64; 3]) {
            *state = undo;
        }
    }

    impl IncrementalModel for DupOverflowRollbackModel {
        fn slot_count(&self, _: &[f64; 3]) -> usize {
            3
        }

        fn slot_rate(&self, state: &[f64; 3], slot: usize) -> f64 {
            state[slot]
        }

        fn slot_event(&self, _: &[f64; 3], slot: usize) -> usize {
            slot
        }

        fn affected_slots(&self, _: &[f64; 3], _: &usize, out: &mut Vec<usize>) {
            // Duplicate decreasing slot 1, duplicate increasing slot 0, then overflowing slot 2.
            out.extend([0, 0, 1, 1, 2]);
        }
    }

    let mut ov_state = [1.0, f64::MAX, 0.0];
    let ov_before = ov_state;
    let mut ov_cat = SumTreeCatalog::build(&DupOverflowRollbackModel, &ov_state).unwrap();
    let ov_tree_before = ov_cat.tree().clone();
    assert!(matches!(
        ov_cat.apply_and_update(&DupOverflowRollbackModel, &mut ov_state, 1),
        Err(SimError::TotalRateNotFinite)
    ));
    assert_eq!(ov_state, ov_before);
    assert_eq!(*ov_cat.tree(), ov_tree_before);
}

#[test]
fn sum_tree_catalog_simultaneous_extreme_decrease_increase_and_rollback() {
    use okrates_core::{CatalogBackend, SumTreeCatalog, verify_incremental_step_parity};
    use std::convert::Infallible;

    // 4-slot tree where left subtree (slots 0, 1) and right subtree (slots 2, 3) are distinct:
    // simultaneously swapping `0.6 * f64::MAX` from slot 0 to slot 2 (with increasing slot 2
    // emitted before decreasing slot 0) must succeed without spurious intermediate overflow,
    // and an actual final overflow must roll back both state and tree bit-identically.
    #[derive(Clone, Copy)]
    struct ExtremeSubtreeModel {
        next: [f64; 4],
    }

    impl Model for ExtremeSubtreeModel {
        type State = [f64; 4];
        type Event = usize;
        type Error = Infallible;

        fn enumerate_events(&self, state: &[f64; 4], emit: &mut dyn FnMut(usize, f64)) {
            for (slot, &r) in state.iter().enumerate() {
                emit(slot, r);
            }
        }

        fn apply(&self, state: &mut [f64; 4], _: &usize) -> Result<(), Infallible> {
            *state = self.next;
            Ok(())
        }
    }

    impl ReversibleModel for ExtremeSubtreeModel {
        type Undo = [f64; 4];

        fn apply_reversible(
            &self,
            state: &mut [f64; 4],
            _: &usize,
        ) -> Result<[f64; 4], Infallible> {
            let prev = *state;
            *state = self.next;
            Ok(prev)
        }

        fn undo(&self, state: &mut [f64; 4], undo: [f64; 4]) {
            *state = undo;
        }
    }

    impl IncrementalModel for ExtremeSubtreeModel {
        fn slot_count(&self, _: &[f64; 4]) -> usize {
            4
        }

        fn slot_rate(&self, state: &[f64; 4], slot: usize) -> f64 {
            state[slot]
        }

        fn slot_event(&self, _: &[f64; 4], slot: usize) -> usize {
            slot
        }

        fn affected_slots(&self, _: &[f64; 4], _: &usize, out: &mut Vec<usize>) {
            // Emit increasing right-subtree slots before decreasing left-subtree slot, with duplicates.
            out.extend([2, 1, 0, 2, 0]);
        }
    }

    let big = 0.6 * f64::MAX;
    let small = 0.1 * f64::MAX;

    // 1. Valid simultaneous decrease + increase across subtrees (`0.6*MAX` moves slot 0 -> slot 2).
    let ok_model = ExtremeSubtreeModel {
        next: [0.0, 0.0, big, 0.0],
    };
    let mut ok_state = [big, 0.0, 0.0, 0.0];
    let ok_before = ok_state;
    let mut ok_cat = SumTreeCatalog::build(&ok_model, &ok_state).unwrap();
    ok_cat
        .apply_and_update(&ok_model, &mut ok_state, 0)
        .unwrap();
    assert_eq!(ok_state, [0.0, 0.0, big, 0.0]);
    assert_eq!(*ok_cat.tree(), SumTree::new(&ok_state));
    verify_incremental_step_parity(&ok_model, &ok_before, &ok_state, &0, ok_cat.tree(), 0.0)
        .unwrap();

    // 2. Final overflow (`0.6*MAX + 0.6*MAX > f64::MAX`) rolls back state & tree bit-identically.
    let fail_model = ExtremeSubtreeModel {
        next: [small, big, big, 0.0],
    };
    let mut fail_state = [big, small, 0.0, 0.0];
    let fail_before = fail_state;
    let mut fail_cat = SumTreeCatalog::build(&fail_model, &fail_state).unwrap();
    let tree_before = fail_cat.tree().clone();
    assert!(matches!(
        fail_cat.apply_and_update(&fail_model, &mut fail_state, 0),
        Err(SimError::TotalRateNotFinite)
    ));
    assert_eq!(fail_state, fail_before);
    assert_eq!(*fail_cat.tree(), tree_before);
    assert_eq!(
        fail_cat
            .tree()
            .nodes()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        tree_before
            .nodes()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
}
