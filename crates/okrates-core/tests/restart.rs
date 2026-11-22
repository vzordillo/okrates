//! Checkpoint and restart tests for schema version 2.

use okrates_core::reference::{GraphRandomWalk, Hop};
use okrates_core::{CheckpointError, Simulation, Step};

const N: u64 = 200;
const SEED: u64 = 7;
const SPLITS: [u64; 9] = [0, 1, 15, 16, 17, 31, 32, 33, 100];

fn ring_with(first_rate_scale: f64) -> GraphRandomWalk {
    let adjacency = (0..8)
        .map(|i| {
            let forward = 0.5 * (i + 1) as f64 * if i == 0 { first_rate_scale } else { 1.0 };
            vec![((i + 1) % 8, forward), ((i + 7) % 8, 1.0)]
        })
        .collect();
    GraphRandomWalk::new(adjacency).unwrap()
}

fn ring() -> GraphRandomWalk {
    ring_with(1.0)
}

fn advance(sim: &mut Simulation<GraphRandomWalk>, steps: u64) -> Vec<(Hop, u64)> {
    (0..steps)
        .map(|_| match sim.step().unwrap() {
            Step::Fired { event, dt } => (event, dt.to_bits()),
            Step::Absorbed => panic!("ring must not absorb"),
        })
        .collect()
}

#[test]
fn resumed_trajectory_matches_uninterrupted() {
    let mut reference = Simulation::new(ring(), 0, SEED);
    let expected = advance(&mut reference, N);

    for k in SPLITS {
        let mut sim = Simulation::new(ring(), 0, SEED);
        let mut recorded = advance(&mut sim, k);
        let bytes = sim.checkpoint();
        drop(sim);
        let mut resumed = Simulation::resume(ring(), &bytes).unwrap();
        recorded.extend(advance(&mut resumed, N - k));

        assert_eq!(recorded, expected, "split {k}");
        assert_eq!(resumed.state(), reference.state(), "split {k}");
        assert_eq!(resumed.time().to_bits(), reference.time().to_bits());
        assert_eq!(
            resumed.clock().compensation().to_bits(),
            reference.clock().compensation().to_bits()
        );
        assert_eq!(resumed.steps(), reference.steps());
        assert_eq!(resumed.checkpoint(), reference.checkpoint(), "split {k}");
    }
}

#[test]
fn resume_in_absorbed_state() {
    let model = || GraphRandomWalk::new(vec![vec![(1, 2.0)], vec![]]).unwrap();
    let mut sim = Simulation::new(model(), 0, 1);
    assert!(matches!(sim.step().unwrap(), Step::Fired { .. }));
    let bytes = sim.checkpoint();
    let mut resumed = Simulation::resume(model(), &bytes).unwrap();
    assert_eq!(resumed.step().unwrap(), Step::Absorbed);
    assert_eq!(resumed.checkpoint(), bytes);
}

#[test]
fn golden_checkpoint_bytes() {
    let model = GraphRandomWalk::new(vec![vec![(1, 1.0)], vec![(0, 3.0)]]).unwrap();
    let mut sim = Simulation::new(model, 0, 1);
    advance(&mut sim, 3);
    assert_eq!(sim.checkpoint(), GOLDEN);
}

const GOLDEN: [u8; 201] = [
    79, 75, 82, 67, 75, 80, 84, 0, 2, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 71, 44, 54, 205, 29, 195,
    16, 64, 0, 0, 0, 0, 0, 32, 178, 60, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 25, 0, 0, 0, 111, 107, 114, 97, 116, 101, 115, 46, 103, 114, 97, 112, 104, 95,
    114, 97, 110, 100, 111, 109, 95, 119, 97, 108, 107, 56, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0,
    0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 240, 63, 1, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 64, 8, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0,
    0, 0, 0, 0,
];

fn good_bytes() -> Vec<u8> {
    let mut sim = Simulation::new(ring(), 0, SEED);
    advance(&mut sim, 5);
    sim.checkpoint()
}

fn resume_err(bytes: &[u8]) -> CheckpointError {
    match Simulation::resume(ring(), bytes) {
        Ok(_) => panic!("resume unexpectedly succeeded"),
        Err(error) => error,
    }
}

const VERSION_AT: usize = 8;
const TIME_AT: usize = 8 + 4 + 8;
const COMP_AT: usize = TIME_AT + 8;

#[test]
fn bad_magic_is_rejected() {
    let mut bytes = good_bytes();
    bytes[0] ^= 0xff;
    assert!(matches!(resume_err(&bytes), CheckpointError::BadMagic));
}

#[test]
fn other_version_is_rejected() {
    for bad_version in [1_u32, 3_u32] {
        let mut bytes = good_bytes();
        bytes[VERSION_AT..VERSION_AT + 4].copy_from_slice(&bad_version.to_le_bytes());
        assert!(matches!(
            resume_err(&bytes),
            CheckpointError::UnsupportedVersion(v) if v == bad_version
        ));
    }
}

#[test]
fn truncated_input_is_rejected() {
    let mut bytes = good_bytes();
    bytes.pop();
    assert!(matches!(resume_err(&bytes), CheckpointError::Truncated));
}

#[test]
fn trailing_bytes_are_rejected() {
    let mut bytes = good_bytes();
    bytes.push(0);
    assert!(matches!(resume_err(&bytes), CheckpointError::TrailingBytes));
}

#[test]
fn invalid_time_and_compensation_are_rejected() {
    for time in [-1.0_f64, -0.0_f64, f64::NAN, f64::INFINITY] {
        let mut bytes = good_bytes();
        bytes[TIME_AT..TIME_AT + 8].copy_from_slice(&time.to_bits().to_le_bytes());
        match resume_err(&bytes) {
            CheckpointError::InvalidTime(found) => {
                assert_eq!(found.to_bits(), time.to_bits());
            }
            other => panic!("expected InvalidTime, got {other:?}"),
        }
    }

    // Unnormalized or non-finite compensation (e.g. comp = -100.0 or NaN) must be rejected.
    for comp in [-100.0_f64, 1.0_f64, f64::NAN, f64::INFINITY] {
        let mut bytes = good_bytes();
        bytes[COMP_AT..COMP_AT + 8].copy_from_slice(&comp.to_bits().to_le_bytes());
        assert!(matches!(
            resume_err(&bytes),
            CheckpointError::InvalidCompensation { .. }
        ));
    }
}

#[test]
fn different_parameters_are_rejected() {
    let bytes = good_bytes();
    assert!(matches!(
        Simulation::resume(ring_with(2.0), &bytes),
        Err(CheckpointError::ParamsMismatch)
    ));
}

#[test]
fn invalid_state_is_rejected() {
    let mut bytes = good_bytes();
    let at = bytes.len() - 8;
    bytes[at..].copy_from_slice(&99_u64.to_le_bytes());
    assert!(matches!(
        resume_err(&bytes),
        CheckpointError::InvalidState(_)
    ));
}

#[test]
fn overflowing_rng_word_pos_is_rejected() {
    use okrates_core::IncrementalSimulation;

    let mut bytes = good_bytes();
    let overflow_pos: u128 = 1_u128 << 68;
    bytes[76..92].copy_from_slice(&overflow_pos.to_le_bytes());
    assert!(matches!(
        Simulation::resume(ring(), &bytes),
        Err(CheckpointError::InvalidState(_))
    ));
    assert!(matches!(
        IncrementalSimulation::resume(ring(), &bytes),
        Err(CheckpointError::InvalidState(_))
    ));
}

#[test]
fn nonzero_rng_stream_round_trips_across_direct_and_incremental() {
    use okrates_core::{IncrementalSimulation, KmcRng};

    let mut direct_ref = Simulation::with_rng(ring(), 0, KmcRng::with_stream(SEED, 5));
    let mut stream0_ref = Simulation::with_rng(ring(), 0, KmcRng::with_stream(SEED, 0));
    let expected_direct = advance(&mut direct_ref, 40);
    let stream0_traj = advance(&mut stream0_ref, 40);
    assert_ne!(expected_direct, stream0_traj);

    let mut direct_part = Simulation::with_rng(ring(), 0, KmcRng::with_stream(SEED, 5));
    let mut direct_got = advance(&mut direct_part, 17);
    let direct_ckpt = direct_part.checkpoint();
    let mut direct_resumed = Simulation::resume(ring(), &direct_ckpt).unwrap();
    direct_got.extend(advance(&mut direct_resumed, 23));
    assert_eq!(direct_got, expected_direct);
    assert_eq!(direct_resumed.checkpoint(), direct_ref.checkpoint());

    let mut inc_ref =
        IncrementalSimulation::with_rng(ring(), 0, KmcRng::with_stream(SEED, 5)).unwrap();
    for _ in 0..40 {
        inc_ref.step().unwrap();
    }
    let mut inc_part =
        IncrementalSimulation::with_rng(ring(), 0, KmcRng::with_stream(SEED, 5)).unwrap();
    for _ in 0..17 {
        inc_part.step().unwrap();
    }
    let inc_ckpt = inc_part.checkpoint();
    let mut inc_resumed = IncrementalSimulation::resume(ring(), &inc_ckpt).unwrap();
    for _ in 0..23 {
        inc_resumed.step().unwrap();
    }
    assert_eq!(inc_resumed.checkpoint(), inc_ref.checkpoint());
}

#[test]
fn custom_checkpointable_replacing_or_clearing_buffer_round_trips() {
    use okrates_core::{Checkpointable, Model};
    use std::convert::Infallible;
    use std::error::Error;

    #[derive(Clone)]
    struct BufferReplacingWalk {
        rate: f64,
        pad_len: usize,
        clear_state: bool,
    }

    impl Model for BufferReplacingWalk {
        type State = u64;
        type Event = u64;
        type Error = Infallible;

        fn enumerate_events(&self, state: &u64, emit: &mut dyn FnMut(u64, f64)) {
            emit((state + 1) % 4, self.rate);
            emit((state + 3) % 4, 0.5 * self.rate);
        }

        fn apply(&self, state: &mut u64, &next: &u64) -> Result<(), Infallible> {
            *state = next;
            Ok(())
        }
    }

    impl Checkpointable for BufferReplacingWalk {
        const MODEL_ID: &'static str = "test.buffer_replacing_walk";

        fn encode_params(&self, out: &mut Vec<u8>) {
            let mut fresh = vec![0xA5_u8; self.pad_len];
            fresh.extend_from_slice(&self.rate.to_bits().to_le_bytes());
            *out = fresh;
        }

        fn encode_state(&self, state: &u64, out: &mut Vec<u8>) {
            if self.clear_state {
                out.clear();
                out.resize(self.pad_len, 0x5A);
                out.extend_from_slice(&state.to_le_bytes());
            } else {
                let mut fresh = vec![0x5A_u8; self.pad_len];
                fresh.extend_from_slice(&state.to_le_bytes());
                *out = fresh;
            }
        }

        fn decode_state(&self, bytes: &[u8]) -> Result<u64, Box<dyn Error + Send + Sync>> {
            if bytes.len() != self.pad_len + 8 || bytes[..self.pad_len].iter().any(|&b| b != 0x5A) {
                return Err("corrupted state payload".into());
            }
            let mut tail = [0_u8; 8];
            tail.copy_from_slice(&bytes[self.pad_len..]);
            Ok(u64::from_le_bytes(tail))
        }
    }

    // Exercise both short payloads (< header length, previously triggered `assert!`)
    // and oversized payloads (> header length, previously overwrote header framing).
    for (pad_len, clear_state) in [(0_usize, false), (0_usize, true), (256_usize, false)] {
        let model = BufferReplacingWalk {
            rate: 2.5,
            pad_len,
            clear_state,
        };
        let mut full = Simulation::new(model.clone(), 0, SEED);
        for _ in 0..12 {
            full.step().unwrap();
        }

        let mut split = Simulation::new(model.clone(), 0, SEED);
        for _ in 0..5 {
            split.step().unwrap();
        }
        let ckpt = split.checkpoint();
        assert_eq!(&ckpt[..8], b"OKRCKPT\0");

        let mut resumed = Simulation::resume(model, &ckpt).unwrap();
        for _ in 0..7 {
            resumed.step().unwrap();
        }
        assert_eq!(resumed.state(), full.state());
        assert_eq!(resumed.time().to_bits(), full.time().to_bits());
        assert_eq!(
            resumed.clock().compensation().to_bits(),
            full.clock().compensation().to_bits()
        );
        assert_eq!(resumed.steps(), full.steps());
        assert_eq!(resumed.checkpoint(), full.checkpoint());
    }
}
