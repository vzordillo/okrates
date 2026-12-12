"""Finite-difference sensitivities of the Martinez 2012 Fe-Cr tracer diffusivities.

Wraps the Rust `fecr_martinez_fd` module (R-0008 setup, 6x6x6 cells). Usage:
    python examples/python/fecr_martinez_sensitivity.py <temperature_k> <cr_count> <replicas> <jumps>
        [<delta_scale>=1] [<seed_base>=8000000] [<theta>=all] [<horizon>=seconds|jumps]

Prints d ln R / d theta for R = D_Fe, D_Cr and D_Cr/D_Fe with delete-1 jackknife standard errors
and the floored barrier evaluations of the + and - runs, in the format of the Rust example
`fecr_martinez_sensitivity`.
"""

import sys

import okrates

USAGE = (
    "usage: fecr_martinez_sensitivity.py <temperature_k> <cr_count> <replicas> <jumps> "
    "[<delta_scale>=1] [<seed_base>=8000000] [<theta>=all] [<horizon>=seconds|jumps]"
)

args = sys.argv[1:]
if not 4 <= len(args) <= 8:
    sys.exit(USAGE)
try:
    temperature_k = float(args[0])
    cr_count = int(args[1])
    replicas = int(args[2])
    jumps = float(args[3])
    delta_scale = float(args[4]) if len(args) > 4 else 1.0
    seed_base = int(args[5]) if len(args) > 5 else 8_000_000
except ValueError:
    sys.exit(USAGE)
theta = args[6] if len(args) > 6 else "all"
horizon = args[7] if len(args) > 7 else "seconds"

try:
    result = okrates.fecr_martinez_sensitivity(
        temperature_k, cr_count, replicas, jumps, delta_scale, seed_base, theta, horizon
    )
except ValueError as error:
    sys.exit(f"error: {error}")

print(
    f"# T = {temperature_k}, cr_count = {cr_count}, replicas = {replicas}, jumps = {jumps:e}, "
    f"delta_scale = {delta_scale}, seed_base = {seed_base}, horizon = {horizon}"
)
print("# theta delta observable dlnR_dtheta se floored_plus floored_minus")
for name, entry in result.items():
    for observable, fd in entry["observables"].items():
        print(
            f"{name} {entry['delta']} {observable} {fd['value']:.9e} {fd['se']:.9e} "
            f"{entry['floored_plus']} {entry['floored_minus']}"
        )
