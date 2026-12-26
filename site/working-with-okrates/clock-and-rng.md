(clock-and-rng)=
# Clock and random numbers

Two pieces of numerical machinery decide whether a long trajectory is
correct and repeatable: the sum of the waiting times {eq}`eq-residence`,
and the stream of uniform numbers that drives selection and waiting.
This chapter gives the exact definitions okrates uses for both.

## Compensated clock

A run of $n$ steps adds $n$ waiting times to the clock. In binary64
arithmetic each addition $t + \Delta t$ is rounded to the nearest
representable number, and when $\Delta t$ is far smaller than $t$ part or
all of it is lost. The errors accumulate over many steps, and an increment
below half a unit in the last place of $t$ is dropped entirely, so late in
a long run with fast events elapsed time is biased downward. okrates keeps the clock as an
unevaluated pair $(t, c)$ whose exact sum is the elapsed time, and adds
with the error-free transformation TwoSum {cite:p}`moller1965`. For
floating-point numbers $a, b$, with $\mathrm{fl}$ denoting rounded
binary64 operations,

```{math}
:label: eq-twosum
\begin{aligned}
s &= \mathrm{fl}(a + b),\quad
a' = \mathrm{fl}(s - b),\quad
b' = \mathrm{fl}(s - a'), \\
e &= \mathrm{fl}\bigl(\mathrm{fl}(a - a') + \mathrm{fl}(b - b')\bigr),
\end{aligned}
```

and $s + e = a + b$ exactly, provided no overflow occurs. `Clock::advance`
applies {eq}`eq-twosum` twice:

```{math}
:label: eq-clock-advance
\begin{aligned}
(s, e) &= \mathrm{TwoSum}(t, \Delta t), \\
(t_{\text{new}}, c_{\text{new}}) &= \mathrm{TwoSum}\bigl(s, \mathrm{fl}(c + e)\bigr).
\end{aligned}
```

The first call captures the rounding error of the main addition; the
second folds it into the compensation and renormalises the pair so that
$t$ is the binary64 number nearest to $t + c$. The idea of carrying the
lost low-order part forward is compensated summation {cite:p}`kahan1965`.
`time()` returns $t$; `compensation()` returns $c$;
`cmp_f64(target)` compares $t + c$ with a target without rounding the pair
to one number first, which the sampler uses to decide on which side of a
grid time an event falls.

`advance` refuses an increment and leaves the clock unchanged when

| `ClockError` | Condition |
|---|---|
| `InvalidIncrement(dt)` | $\Delta t$ is NaN, infinite, zero or negative |
| `Overflow` | $s$, $c + e$ or the renormalised pair is not finite |
| `Stagnation { time, dt }` | neither $t$ nor $c$ changes: $\Delta t$ is below the resolution of the pair (about 106 significant bits) |
| `InvalidState { time, comp }` | `from_parts` was given a pair that is negative, not finite or not normalised (used when a checkpoint is read) |

The engine draws $\Delta t = -\ln u / R$ with $u \in (0, 1)$, so
$\Delta t$ is positive; it can still be infinite when $R$ is extremely
small, or too small to register when $R$ is extremely large. These cases
are reported as errors instead of being silently ignored.

## Uniform numbers

`KmcRng` wraps the ChaCha stream cipher with 12 rounds as implemented by
the `rand_chacha` crate. The generator is defined by a 256-bit key, a
64-bit stream number and a position in the stream; given these three
values, the output is the same on every platform.

Each 64-bit output word $b$ is mapped to the open interval $(0,1)$ by

```{math}
:label: eq-open01
u = \Bigl(\bigl\lfloor b / 2^{12} \bigr\rfloor + \tfrac12\Bigr)\, 2^{-52},
```

that is, the top 52 bits pick one of $2^{52}$ equal bins and $u$ is the
centre of that bin. The smallest value is $2^{-53}$ and the largest is
$1 - 2^{-53}$, so $\ln u$ in the waiting time is always finite and
nonzero. `index(len)` returns
$\min(\lfloor u \cdot \mathrm{len} \rfloor, \mathrm{len} - 1)$ and
panics for `len = 0`.

## Seeds, streams and replicas

The key determines which sequence a generator produces. okrates fills it
in two ways.

| Constructor | Key bytes 0–7 | 8–15 | 16–23 | 24–31 | Stream |
|---|---|---|---|---|---|
| `KmcRng::from_seed(seed)` | `seed` | 0 | 0 | 0 | 0 |
| `KmcRng::with_stream(seed, s)` | `seed` | 0 | 0 | 0 | `s` |
| `KmcRng::for_replica(base, id, role)` | `base` | `id` | role tag | 0 | 0 |

All integers are little-endian. The role tags are 1 for
`StreamRole::Dynamics`, 2 for `InitialState`, 3 for `Equilibration` and
$2^{16} + k$ for `Custom(k)`. Different `(base, id, role)` triples give
different keys, so a replica's dynamics, its random initial
configuration and its equilibration never share a sequence, and replica
$i$ of one ensemble never shares one with replica $j \ne i$.
`Simulation::new(model, state, seed)` uses `from_seed(seed)`.

```{raw} html
<figure class="ok-figure">
```

```{raw} html
:file: ../_generated/rng-keys.svg
```

```{raw} html
<figcaption>How a generator is keyed. One base seed fans out into
replicas, each with separate streams for dynamics, the initial state and
equilibration. Schematic.</figcaption></figure>
```

### Two ways to run replicas

`run_ensemble(base, count, f)` calls `f(ReplicaContext { id, base_seed })`
for `id` in `0..count` on the Rayon thread pool and returns the results
in `id` order. `ctx.rng(role)` is `KmcRng::for_replica(base, id, role)`.
Because each replica owns its keys and results are collected by `id`, the
returned vector does not depend on the number of threads; the tests
`run_ensemble_is_identical_for_one_and_four_threads` and
`results_are_identical_for_one_and_four_threads` check this.

`run_replicas(base, count, f)` is deprecated and kept only so results
recorded with it stay reproducible. It calls
`f(id, base + id)` and returns `Replica { id, seed, value }`, checking that
`base + count − 1` does not overflow (`EnsembleError::SeedOverflow`).
Its seeds are consecutive integers, so ensembles with nearby base seeds
reuse each other's seeds (base 10, replica 1 and base 11, replica 0 both
get seed 11), and two such ensembles are partly the same experiment.
Use `run_ensemble` for new work.

### Streams inside one model

A model that needs its own randomness, independent of the selection and
waiting draws, takes a separate generator. The radiation-induced
segregation model draws Frenkel-pair creation from ChaCha12 stream 1 of
the run's seed while the engine uses stream 0, and its pilot example
places Cr atoms with stream 2. The creation generator is part of the
model state, so its key, stream and position are written into the
checkpoint with the rest of the state ({ref}`checkpoints`).

## Limitations

- Reproducibility is bitwise only for the same inputs, the same code and
  the same platform. `ln` and `exp` in the platform's maths library can
  differ in the last bit, which changes $\Delta t$ and eventually the
  path; this is why some regression pins in okrates are per target.
- The compensated clock removes the accumulation of rounding error in
  $t$; it does not change $\Delta t$ itself, and it cannot recover an
  event whose rate was lost when the catalog summed rates
  ([algorithms](../fundamentals/algorithms.md)).
- ChaCha12 is a cryptographic-quality generator; okrates relies on its
  statistical quality and does not use its security properties.
