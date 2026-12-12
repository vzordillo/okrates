"""End-to-end test of the Python example script.

The expected output was produced by running the script; never edit it by hand.
"""

import math
import subprocess
import sys
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "python" / "vacancy_diffusivity.py"


def test_vacancy_diffusivity_example_small():
    out = subprocess.run(
        [sys.executable, str(EXAMPLE), "3", "10"],
        check=True, capture_output=True, text=True,
    )
    assert out.stdout == (
        "jump rate r = 8.038596e+08 s^-1\n"
        "D_hat    = 5.505709e-11 m^2/s (3 runs x 10 jumps)\n"
        "D_theory = 6.605172e-11 m^2/s\n"
        "D_hat / D_theory = 0.8335\n"
    )


FECR_EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "python" / "fecr_martinez_comparison.py"


def test_fecr_martinez_comparison_example_small():
    out = subprocess.run(
        [sys.executable, str(FECR_EXAMPLE), "1e3", "2", "1"],
        check=True, capture_output=True, text=True,
    )
    lines = out.stdout.splitlines()
    assert len(lines) == 3
    assert lines[0] == "# N=432 anneal_sweeps=200 jumps/replica~1000 runs=2 k_count=20"
    assert lines[1].startswith("# cr T 1000/T  Gamma0  D_Fe/a2 se")
    assert lines[1].endswith("mean_jumps floor_activations wall_s")
    row = lines[2].split()
    assert len(row) == 20
    assert row[:3] == ["2", "1000.00", "1.00"]
    assert float(row[4]) > 0 and float(row[6]) > 0  # D_Fe, D_Cr


def test_fecr_martinez_comparison_zero_diffusivities():
    # 2 expected jumps in 432 sites (2 Cr): Fe moves (D_Fe > 0), Cr stays unmoved (D_Cr == 0).
    unmoved_cr = subprocess.run(
        [sys.executable, str(FECR_EXAMPLE), "2", "2", "1"],
        check=True, capture_output=True, text=True,
    )
    row = unmoved_cr.stdout.splitlines()[2].split()
    assert len(row) == 20
    assert float(row[4]) > 0.0 and float(row[6]) == 0.0
    assert float(row[12]) == 0.0 and float(row[13]) == 0.0

    # Negligible window: neither species moves (D_Fe == 0, D_Cr == 0), ratio is NaN.
    unmoved_all = subprocess.run(
        [sys.executable, str(FECR_EXAMPLE), "1e-9", "2", "1"],
        check=True, capture_output=True, text=True,
    )
    row_zero = unmoved_all.stdout.splitlines()[2].split()
    assert len(row_zero) == 20
    assert float(row_zero[4]) == 0.0
    assert math.isnan(float(row_zero[12])) and math.isnan(float(row_zero[13]))


SENSITIVITY_EXAMPLE = (
    Path(__file__).resolve().parents[2] / "examples" / "python" / "fecr_martinez_sensitivity.py"
)
SENSITIVITY_DATA = (
    Path(__file__).resolve().parents[2]
    / "crates" / "okrates-models" / "tests" / "data" / "fecr_martinez_sensitivity_small.txt"
)


def test_fecr_martinez_sensitivity_example_small():
    out = subprocess.run(
        [sys.executable, str(SENSITIVITY_EXAMPLE), "909.1", "2", "4", "2e3", "1", "7", "all", "seconds"],
        check=True, capture_output=True, text=True,
    )
    got = [line.split() for line in out.stdout.splitlines() if not line.startswith("#")]
    want = [
        line.split()
        for line in SENSITIVITY_DATA.read_text().splitlines()
        if line and not line.startswith("#")
    ]
    assert got == [
        row[:3] + [f"{float(row[3]):.9e}", f"{float(row[4]):.9e}"] + row[5:] for row in want
    ]


FIRST_EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "python" / "first_simulation.py"


def _parse(stdout):
    return dict(line.split("=", 1) for line in stdout.splitlines())


def test_first_simulation_example_matches_rust():
    import okrates

    py_out = subprocess.run(
        [sys.executable, str(FIRST_EXAMPLE)], check=True, capture_output=True, text=True
    ).stdout
    rust_out = subprocess.run(
        ["cargo", "run", "--locked", "-q", "-p", "okrates-models", "--example", "first_simulation"],
        cwd=FIRST_EXAMPLE.parents[2], check=True, capture_output=True, text=True,
    ).stdout
    py, rust = _parse(py_out), _parse(rust_out)
    assert len(py_out.splitlines()) == 7
    assert py["replicas"] == "200" and py["jumps"] == "1000"
    assert rust["replicas"] == "200" and rust["jumps"] == "1000"
    rate = okrates.jump_rate(1e13, 0.65, 800.0)
    assert float(py["rate"]) == rate
    assert float(py["d_exact"]) == rate * 2.8665e-10 * 2.8665e-10
    assert abs(float(py["z"])) < 3
    for key in ("rate", "d_exact", "d_hat", "se", "z"):
        assert math.isclose(float(py[key]), float(rust[key]), rel_tol=1e-12), key
    print("bitwise equal Rust/Python:", all(float(py[k]) == float(rust[k]) for k in py))
