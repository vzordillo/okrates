"""Finite-difference sensitivities of the Martinez 2012 Fe-Cr tracer diffusivities.

Wraps the Rust `fecr_martinez_fd` module (R-0008 setup, 6x6x6 cells). Usage:
    python examples/python/fecr_martinez_sensitivity.py <temperature_k> <cr_count> <replicas> <jumps>
        [<delta_scale>=1] [<seed_base>=8000000] [<theta>=all] [<horizon>=seconds|jumps]

Prints d ln R / d theta for R = D_Fe, D_Cr and D_Cr/D_Fe with delete-1 jackknife standard errors
and the floored barrier evaluations of the + and - runs, in the format of the Rust example
`fecr_martinez_sensitivity`.
"""

import math
import sys
from typing import NoReturn

import okrates

USAGE = (
    "usage: fecr_martinez_sensitivity.py <temperature_k> <cr_count> <replicas> <jumps> "
    "[<delta_scale>=1] [<seed_base>=8000000] [<theta>=all] [<horizon>=seconds|jumps]"
)
_U64_LIMIT = 1 << 64


def usage() -> NoReturn:
    print(USAGE, file=sys.stderr)
    sys.exit(2)


def _valid_theta(theta: str) -> bool:
    if theta == "all":
        return True
    seen: set[int] = set()
    for part in theta.split(","):
        token = part.strip()
        if token not in ("0", "1", "2", "3", "4", "5"):
            return False
        idx = int(token)
        if idx in seen:
            return False
        seen.add(idx)
    return bool(seen)


def main() -> None:
    args = sys.argv[1:]
    if any(arg in ("-h", "--help") for arg in args) or not 4 <= len(args) <= 8:
        usage()
    try:
        temperature_k = float(args[0])
        cr_count = int(args[1])
        replicas = int(args[2])
        jumps = float(args[3])
        delta_scale = float(args[4]) if len(args) > 4 else 1.0
        seed_base = int(args[5]) if len(args) > 5 else 8_000_000
    except ValueError:
        usage()
    theta = args[6] if len(args) > 6 else "all"
    horizon = args[7] if len(args) > 7 else "seconds"

    if (
        not math.isfinite(temperature_k)
        or temperature_k <= 0.0
        or cr_count < 0
        or cr_count >= _U64_LIMIT
        or replicas < 2
        or replicas >= _U64_LIMIT
        or not math.isfinite(jumps)
        or jumps <= 0.0
        or not math.isfinite(delta_scale)
        or delta_scale <= 0.0
        or seed_base < 0
        or seed_base >= _U64_LIMIT
        or not _valid_theta(theta)
        or horizon not in ("seconds", "jumps")
    ):
        usage()

    try:
        result = okrates.fecr_martinez_sensitivity(
            temperature_k, cr_count, replicas, jumps, delta_scale, seed_base, theta, horizon
        )
    except (ValueError, OverflowError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)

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


if __name__ == "__main__":
    main()
