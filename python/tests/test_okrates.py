"""Rust/Python parity and error tests for single-vacancy bindings."""

import ast
import subprocess
from pathlib import Path

import numpy as np
import pytest

import okrates

ROOT = Path(__file__).resolve().parents[2]
# Must match the constants in crates/okrates-models/examples/vacancy_trajectory.rs.
CELLS = (4, 4, 4)
NU, EM, T, A = 1e13, 0.65, 800.0, 2.8665e-10


def rust_trajectory(seed, steps):
    out = subprocess.run(
        ["cargo", "run", "--locked", "-q", "-p", "okrates-models",
         "--example", "vacancy_trajectory", "--", str(seed), str(steps)],
        cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout.splitlines()
    rate = float(out[0].split()[1])
    rows = [tuple(map(float, line.split())) for line in out[1:]]
    return rate, [r[0] for r in rows], [r[1] for r in rows]


@pytest.mark.parametrize("seed", [0, 7, 20261117])
def test_parity_with_rust_example(seed):
    steps = 500
    rate, times, sq = rust_trajectory(seed, steps)
    assert okrates.jump_rate(NU, EM, T) == rate
    py_times, py_sq = okrates.vacancy_trajectory(
        cells=CELLS, jump_rate=rate, lattice_parameter_m=A, seed=seed, steps=steps
    )
    assert len(py_times) == steps + 1
    for array in (py_times, py_sq):
        assert isinstance(array, np.ndarray)
        assert array.dtype == np.float64
        assert array.ndim == 1
        assert array.flags.c_contiguous
        assert array.flags.writeable
        assert array.flags.owndata
    assert py_times.tolist() == times
    assert py_sq.tolist() == sq
    py_times[0] = -1.0
    py_sq[0] = -1.0
    assert py_times[0] == -1.0 and py_sq[0] == -1.0


@pytest.mark.parametrize("kwargs", [
    {"jump_rate": 0.0}, {"jump_rate": float("nan")}, {"jump_rate": 1e308},
    {"lattice_parameter_m": -1.0}, {"lattice_parameter_m": 1e200}, {"lattice_parameter_m": 1e-200},
    {"cells": (0, 4, 4)},
    {"cells": (2**62, 2, 2)}, {"steps": 2**62},
])
def test_invalid_arguments_raise_value_error(kwargs):
    args = dict(cells=CELLS, jump_rate=1.0, lattice_parameter_m=A, seed=1, steps=1)
    args.update(kwargs)
    with pytest.raises(ValueError):
        okrates.vacancy_trajectory(**args)


def test_invalid_rate_parameters_raise_value_error():
    with pytest.raises(ValueError):
        okrates.jump_rate(1e13, 0.65, -1.0)


def test_negative_seed_raises_overflow_error():
    with pytest.raises(OverflowError):
        okrates.vacancy_trajectory(cells=CELLS, jump_rate=1.0, lattice_parameter_m=A, seed=-1, steps=1)


# --- sensitivity and uncertainty bindings (E3 bindings spec, B1-B3) ---

SENSITIVITY_DATA = (
    Path(__file__).resolve().parents[2]
    / "crates" / "okrates-models" / "tests" / "data" / "fecr_martinez_sensitivity_small.txt"
)


def test_b1_fecr_martinez_sensitivity_matches_rust_data_file():
    result = okrates.fecr_martinez_sensitivity(909.1, 2, 4, 2e3, 1.0, 7, "all", "seconds")
    rows = [
        line.split()
        for line in SENSITIVITY_DATA.read_text().splitlines()
        if line and not line.startswith("#")
    ]
    assert len(rows) == 18
    assert list(result) == ["DH0_FE", "DH2_CR", "DH0_CR", "DH2_FE", "ln_nu_Fe", "ln_nu_Cr"]
    for theta, delta, observable, value, se, floored_plus, floored_minus in rows:
        entry = result[theta]
        fd = entry["observables"][observable]
        assert entry["delta"] == float(delta)
        # The data file holds 9 significant decimals; compare after the same rounding.
        assert float(f"{fd['value']:.9e}") == float(value)
        assert float(f"{fd['se']:.9e}") == float(se)
        assert entry["floored_plus"] == int(floored_plus)
        assert entry["floored_minus"] == int(floored_minus)


def test_fecr_martinez_sensitivity_rejects_bad_arguments():
    for kwargs in (
        {"replicas": 1},
        {"temperature_k": -1.0},
        {"jumps": 0.0},
        {"delta_scale": 0.0},
        {"theta": "6"},
        {"theta": "x"},
        {"horizon": "steps"},
    ):
        args = {"temperature_k": 909.1, "cr_count": 2, "replicas": 4, "jumps": 2e3, **kwargs}
        with pytest.raises(ValueError):
            okrates.fecr_martinez_sensitivity(**args)


# Expected values printed by the Rust `okrates_core::uncertainty::first_order` on this case
# (a temporary Rust test, 2026-12-12): never edit by hand.
B2_J = [0.5, -1.25, 2.0]
B2_SIGMA = [[1.0, 0.2, 0.0], [0.2, 2.0, -0.3], [0.0, -0.3, 0.5]]
B2_J_COV = [[0.1, 0.01, 0.0], [0.03, 0.2, 0.02], [0.0, 0.07, 0.3]]  # not symmetric on purpose
B2_RUST = (6.625, 0.631)


def test_b2_first_order_variance_matches_rust():
    assert okrates.first_order_variance(B2_J, B2_SIGMA, B2_J_COV) == B2_RUST
    assert okrates.first_order_variance(
        np.array(B2_J), np.array(B2_SIGMA), np.array(B2_J_COV)
    ) == B2_RUST


def test_b2_first_order_variance_rejects_invalid_input():
    asymmetric = [[1.0, 0.2, 0.0], [0.5, 2.0, -0.3], [0.0, -0.3, 0.5]]
    with pytest.raises(ValueError, match="symmetric"):
        okrates.first_order_variance(B2_J, asymmetric, B2_J_COV)
    with pytest.raises(ValueError):
        okrates.first_order_variance(B2_J, B2_SIGMA[:2], B2_J_COV)
    with pytest.raises(ValueError):
        okrates.first_order_variance(B2_J, B2_SIGMA, [row[:2] for row in B2_J_COV])
    with pytest.raises(ValueError):
        okrates.first_order_variance(B2_J, B2_J, B2_J_COV)


def test_b3_stub_covers_native_functions():
    stub = ast.parse((Path(okrates.__file__).parent / "_okrates.pyi").read_text())
    stubbed = {n.name for n in stub.body if isinstance(n, ast.FunctionDef)}
    native = {
        name
        for name in dir(okrates._okrates)
        if not name.startswith("_") and callable(getattr(okrates._okrates, name))
    }
    assert native <= stubbed
    assert {"fecr_martinez_sensitivity", "first_order_variance"} <= stubbed
