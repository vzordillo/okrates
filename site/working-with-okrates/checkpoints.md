(checkpoints)=
# Checkpoints and restart

A long run on a shared machine is interrupted sooner or later. A
checkpoint stores everything needed to continue the same trajectory: the
model state, the clock, the step count and the position in the
random-number stream. Resuming from it and running on produces the same
events, times and states, bit for bit on the same platform, as a run that
was never stopped.

## Using checkpoints

Any engine whose model implements `Checkpointable` has

```rust
let bytes: Vec<u8> = sim.checkpoint();
let sim = Simulation::resume(model, &bytes)?;          // or IncrementalSimulation / Engine
```

`resume` takes the model by value. The model is not stored in the
checkpoint: the caller rebuilds it from the same parameters, and
`resume` checks that it is the same model with the same parameters.
The catalog is not stored either; it is rebuilt from the restored state.

```{literalinclude} ../../crates/okrates-core/examples/checkpoint_resume.rs
:language: rust
:start-after: "// docs:start"
:end-before: "// docs:end"
:dedent:
```

```{literalinclude} ../_generated/checkpoint_resume.summary
:language: text
```

The example runs a walk for 2000 steps in one go, and again with a
checkpoint and resume after 1000 steps; the step count, the time bits and
the final state agree. It then shows two rejections described below.
The test `checkpoint_resume_example_matches_uninterrupted` runs it.

## What a model provides

```rust
pub trait Checkpointable: Model {
    const MODEL_ID: &'static str;
    fn encode_params(&self, out: &mut Vec<u8>);
    fn legacy_params(&self) -> Vec<Vec<u8>> { Vec::new() }
    fn encode_state(&self, state: &Self::State, out: &mut Vec<u8>);
    fn decode_state(&self, bytes: &[u8])
        -> Result<Self::State, Box<dyn Error + Send + Sync>>;
}
```

`MODEL_ID` names the model type. `encode_params` writes every parameter
that affects the dynamics; `resume` accepts these bytes or any earlier
encoding returned by `legacy_params()` (writing `encode_params` on
subsequent checkpoints), so parameter encodings must be deterministic.
`decode_state` must reject malformed input with an error rather than
panic. Randomness owned by the model, such as the defect-creation
generator of the radiation-induced segregation model, belongs in the
state.

## Format, version 2

All integers are little-endian; floating-point values are stored as their
IEEE-754 bit patterns, so they round-trip exactly.

| Offset | Bytes | Field |
|---|---|---|
| 0 | 8 | magic `OKRCKPT\0` |
| 8 | 4 | schema version, `u32` = 2 |
| 12 | 8 | step count, `u64` |
| 20 | 8 | clock time $t$, `f64` bits |
| 28 | 8 | clock compensation $c$, `f64` bits |
| 36 | 32 | ChaCha12 key |
| 68 | 8 | stream number, `u64` |
| 76 | 16 | word position in the stream, `u128` |
| 92 | 4 | length $n$ of the model id, `u32` |
| 96 | $n$ | model id (`MODEL_ID`, UTF-8) |
| $96+n$ | 8 + $p$ | parameter section: length `u64`, then $p$ bytes |
| … | 8 + $q$ | state section: length `u64`, then $q$ bytes |

Version 2 added the clock compensation $c$ ({eq}`eq-clock-advance`).
Version 1 checkpoints, which lacked it, are rejected; there is no
migration, because continuing without $c$ would not reproduce the
original trajectory.

## Checks on resume

`resume` reads the fields in the order of the table above and stops at
the first failure. A field or section that ends before its stated length
gives `Truncated` wherever it occurs; the other checks run in this order:

| Check | `CheckpointError` |
|---|---|
| first 8 bytes are the magic | `BadMagic` |
| version is 2 | `UnsupportedVersion(v)` |
| nothing follows the state section | `TrailingBytes` |
| $t$ is finite and not negative | `InvalidTime(t)` |
| $(t, c)$ is a valid normalised clock | `InvalidCompensation { time, comp }` |
| model id equals `MODEL_ID` | `ModelMismatch` |
| parameter bytes equal `encode_params` or an entry in `legacy_params()` | `ParamsMismatch` |
| word position is within the stream | `InvalidState` |
| `decode_state` accepts the state bytes | `InvalidState(source)` |

The decoder is tested against mutated and hostile inputs
(`checkpoint_decoder_never_panics_or_ooms_on_mutated_and_hostile_bytes`)
and against a stored byte string (`golden_checkpoint_bytes`), which fixes
the format.

## What a checkpoint does not cover

- **Code and platform.** A checkpoint fixes the inputs of the
  trajectory, not the code that computes it. Resuming with a different
  okrates version, compiler or platform maths library gives a valid
  continuation of the same Markov chain, but not necessarily the same
  path ({ref}`clock-and-rng`).
- **Observers.** Accumulators that live outside the engine, such as a
  running time average or a list of samples, are the caller's to save.
- **Provenance.** Record the code revision, the parameters, the units
  and the analysis settings next to the checkpoint; the run manifest in
  the [reference](../reference/index.md) is meant for this.
