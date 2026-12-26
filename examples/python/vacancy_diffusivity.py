"""Estimate the vacancy diffusivity in BCC Fe from okrates trajectories.

Illustrative parameters, not a validated Fe parameterization. Usage:
    python examples/python/vacancy_diffusivity.py [RUNS] [STEPS]
"""

import sys
from typing import NoReturn

import okrates

USAGE = "usage: vacancy_diffusivity.py [RUNS] [STEPS]"
_U64_LIMIT = 1 << 64


def usage() -> NoReturn:
    print(USAGE, file=sys.stderr)
    sys.exit(2)


def main() -> None:
    args = sys.argv[1:]
    if any(arg in ("-h", "--help") for arg in args) or len(args) > 2:
        usage()
    try:
        runs = int(args[0]) if len(args) > 0 else 200
        steps = int(args[1]) if len(args) > 1 else 1000
    except ValueError:
        usage()
    if runs < 1 or runs >= _U64_LIMIT or steps < 1 or steps >= _U64_LIMIT:
        usage()

    a = 2.8665e-10  # m
    try:
        rate = okrates.jump_rate(1e13, 0.65, 800.0)  # s^-1
        sum_sq = sum_t = 0.0
        for seed in range(runs):
            times, sq = okrates.vacancy_trajectory(
                cells=(4, 4, 4), jump_rate=rate, lattice_parameter_m=a, seed=seed, steps=steps
            )
            sum_sq += sq[-1]
            sum_t += times[-1]
    except (ValueError, OverflowError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)

    # E[R^2] / (6 E[t]) after a fixed number of jumps equals D = r a^2.
    d_hat = sum_sq / (6.0 * sum_t)
    d_theory = rate * a * a
    print(f"jump rate r = {rate:.6e} s^-1")
    print(f"D_hat    = {d_hat:.6e} m^2/s ({runs} runs x {steps} jumps)")
    print(f"D_theory = {d_theory:.6e} m^2/s")
    print(f"D_hat / D_theory = {d_hat / d_theory:.4f}")


if __name__ == "__main__":
    main()
