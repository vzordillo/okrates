"""First simulation: the diffusivity of a single vacancy on a BCC lattice, with a jackknife error.

Illustrative Fe parameters (nu = 1e13 s^-1, Em = 0.65 eV, T = 800 K, a = 2.8665e-10 m),
not a validated parameterization. Mirrors crates/okrates-models/examples/first_simulation.rs.
Run: python examples/python/first_simulation.py
"""

import math

import okrates

REPLICAS = 200
JUMPS = 1000
A = 2.8665e-10  # lattice parameter, m

# Arrhenius jump rate per direction, from the library.
rate = okrates.jump_rate(1e13, 0.65, 800.0)
# Exact vacancy diffusivity D = rate * a^2.
d_exact = rate * A * A

# One run per seed 1..=REPLICAS: JUMPS jumps from site 0 of a 4x4x4-cell periodic lattice.
squared, times = [], []
for seed in range(1, REPLICAS + 1):
    t, s = okrates.vacancy_trajectory(
        cells=(4, 4, 4), jump_rate=rate, lattice_parameter_m=A, seed=seed, steps=JUMPS
    )
    squared.append(float(s[-1]))
    times.append(float(t[-1]))

# Totals over replicas, summed in replica order.
s_sum = t_sum = 0.0
for s, t in zip(squared, times):
    s_sum += s
    t_sum += t
# Estimate D = sum(s) / (6 sum(t)).
d_hat = s_sum / (6.0 * t_sum)

# Delete-one jackknife: recompute D without each replica in turn.
leave_one_out = [(s_sum - s) / (6.0 * (t_sum - t)) for s, t in zip(squared, times)]
d_bar = 0.0
for d in leave_one_out:
    d_bar += d
d_bar /= REPLICAS
# Jackknife standard error and the deviation from the exact value in standard errors.
spread = 0.0
for d in leave_one_out:
    spread += (d - d_bar) * (d - d_bar)
se = math.sqrt((REPLICAS - 1) / REPLICAS * spread)
z = (d_hat - d_exact) / se

print(f"rate={rate!r}")
print(f"d_exact={d_exact!r}")
print(f"d_hat={d_hat!r}")
print(f"se={se!r}")
print(f"z={z!r}")
print(f"replicas={REPLICAS}")
print(f"jumps={JUMPS}")
