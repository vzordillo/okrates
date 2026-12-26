"""Rust/Python parity and error tests for single-vacancy bindings."""

import ast
import inspect
import re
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
        {"replicas": 2**62},
        {"temperature_k": -1.0},
        {"jumps": 0.0},
        {"delta_scale": 0.0},
        {"theta": "6"},
        {"theta": "x"},
        {"theta": ""},
        {"theta": "0,0"},
        {"theta": "1, 2, 1"},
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
    # Singular and zero positive semi-definite covariance matrices remain valid.
    assert okrates.first_order_variance(
        [1.0, 2.0], [[0.0, 0.0], [0.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]]
    ) == (0.0, 0.0)
    assert okrates.first_order_variance(
        [1.0, -1.0], [[1.0, 1.0], [1.0, 1.0]], [[0.0, 0.0], [0.0, 0.0]]
    ) == (0.0, 0.0)
    # Small-scale rank-1 PSD matrices (where unscaled d_i * d_j would underflow binary64) remain valid.
    for small in (1e-170, 1e-200):
        quad, bias = okrates.first_order_variance(
            [1.0, 1.0], [[small, small], [small, small]], np.zeros((2, 2))
        )
        assert quad == pytest.approx(4.0 * small, rel=1e-12)
        assert bias == 0.0
    # Mixed-unit Arrhenius covariance (nu_0 in Hz, E_a in eV) with 27 orders of magnitude diagonal spread.
    arrh_sigma = [[1e24, 2e10], [2e10, 2.5e-3]]
    arrh_j = [1e-13, -15.0]
    arrh_j_cov = [[1e-28, 0.0], [0.0, 0.04]]
    quad_arrh, bias_arrh = okrates.first_order_variance(arrh_j, arrh_sigma, arrh_j_cov)
    assert quad_arrh == pytest.approx(0.5125, rel=1e-12)
    assert bias_arrh == pytest.approx(2e-4, rel=1e-12)
    # Rank-1 mixed-unit Arrhenius covariance (rho = 1.0) also passes dimensionless correlation PSD check.
    rank1_arrh_sigma = [[1e24, 5e10], [5e10, 2.5e-3]]
    quad_r1, bias_r1 = okrates.first_order_variance([1e-12, -20.0], rank1_arrh_sigma, np.zeros((2, 2)))
    assert quad_r1 == pytest.approx(0.0, abs=1e-15)
    assert bias_r1 == 0.0


def test_b2_first_order_variance_rejects_invalid_input():
    asymmetric = [[1.0, 0.2, 0.0], [0.5, 2.0, -0.3], [0.0, -0.3, 0.5]]
    with pytest.raises(ValueError, match="symmetric"):
        okrates.first_order_variance(B2_J, asymmetric, B2_J_COV)
    # Mixed-scale skew-symmetric off-diagonal masked by global max(|Sigma|) must be rejected per pair.
    mixed_skew = [[1e24, 0.0, 0.0], [0.0, 0.01, 1e10], [0.0, -1e10, 0.01]]
    mixed_j_cov = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    with pytest.raises(ValueError, match="symmetric"):
        okrates.first_order_variance([1e-12, 1.0, 1.0], mixed_skew, mixed_j_cov)
    with pytest.raises(ValueError):
        okrates.first_order_variance(B2_J, B2_SIGMA[:2], B2_J_COV)
    with pytest.raises(ValueError):
        okrates.first_order_variance(B2_J, B2_SIGMA, [row[:2] for row in B2_J_COV])
    with pytest.raises(ValueError):
        okrates.first_order_variance(B2_J, B2_J, B2_J_COV)
    # Empty (p = 0) input rejected.
    with pytest.raises(ValueError, match="non-empty"):
        okrates.first_order_variance([], np.zeros((0, 0)), np.zeros((0, 0)))
    # Non-finite entries in j, sigma (including off-diagonal NaN/Inf and diagonal-Inf bypass), or j_cov
    # raise ValueError rather than panicking across FFI or silently returning NaN/Inf.
    eye2 = [[1.0, 0.0], [0.0, 1.0]]
    for bad_j, bad_sigma, bad_cov in (
        ([1.0, 1.0], [[1.0, float("nan")], [0.0, 1.0]], eye2),
        ([1.0, 1.0], [[1.0, float("inf")], [float("inf"), 1.0]], eye2),
        ([1.0, 1.0], [[float("inf"), 0.0], [999.0, 1.0]], eye2),
        ([float("nan")], [[1.0]], [[1.0]]),
        ([float("inf")], [[1.0]], [[1.0]]),
        ([1.0], [[float("nan")]], [[1.0]]),
        ([1.0], [[1.0]], [[float("nan")]]),
        ([1.0, 1.0], eye2, [[1.0, float("-inf")], [0.0, 1.0]]),
    ):
        with pytest.raises(ValueError):
            okrates.first_order_variance(bad_j, bad_sigma, bad_cov)
    # Indefinite / negative-variance sigma rejected as non-PSD (never panicking across FFI).
    for non_psd in (
        [[-1.0, 0.0], [0.0, 1.0]],
        [[1.0, 2.0], [2.0, 1.0]],
        [[0.0, 1.0], [1.0, 0.0]],
        [[0.0, 2e-6], [2e-6, 1.0]],
        [[1.0, 0.8, 0.8], [0.8, 1.0, -0.8], [0.8, -0.8, 1.0]],
        [[1.0, 0.0, 0.0], [0.0, 9e-13, 1.05e-12], [0.0, 1.05e-12, 9e-13]],
        [[1.0, 0.0, 0.0], [0.0, 5e-15, 1.004e-12], [0.0, 1.004e-12, 5e-15]],
        [[1e308, 0.0, 0.0], [0.0, 1e200, 1e307], [0.0, 1e307, 1e200]],
        [[1e24, 0.0, 0.0], [0.0, 0.01, 0.02], [0.0, 0.02, 0.01]],
        [[1e24, 0.0], [0.0, -0.01]],
        [[1e24, 0.0, 0.0], [0.0, 0.0, 1e-6], [0.0, 1e-6, 0.01]],
        [[4.52, 12.471295041019415], [12.471295041019415, 34.41]],
        [[1.006259765625, 1.0893310546880446], [1.0893310546880446, 1.17926025390625]],
        [[0.0, 5e-324], [5e-324, 5e-324]],
    ):
        dim = len(non_psd)
        j_vec = [1e-12, 100.0, -100.0][:dim]
        with pytest.raises(ValueError, match="positive semi-definite"):
            okrates.first_order_variance(
                j_vec, non_psd, np.zeros((dim, dim))
            )


def _stub_param_specs(fn_node: ast.FunctionDef):
    pos_args = [
        (arg.arg, inspect.Parameter.POSITIONAL_ONLY) for arg in fn_node.args.posonlyargs
    ] + [
        (arg.arg, inspect.Parameter.POSITIONAL_OR_KEYWORD) for arg in fn_node.args.args
    ]
    n_no_default = len(pos_args) - len(fn_node.args.defaults)
    pos_defaults = [inspect.Parameter.empty] * n_no_default + [
        ast.literal_eval(d) for d in fn_node.args.defaults
    ]
    specs = []
    for (name, kind), default in zip(pos_args, pos_defaults):
        has_def = default is not inspect.Parameter.empty
        val = None if not has_def else default
        specs.append((name, kind, has_def, val, type(val)))
    assert fn_node.args.vararg is None and fn_node.args.kwarg is None
    for arg, d_node in zip(fn_node.args.kwonlyargs, fn_node.args.kw_defaults):
        if d_node is None:
            specs.append((arg.arg, inspect.Parameter.KEYWORD_ONLY, False, None, type(None)))
        else:
            val = ast.literal_eval(d_node)
            specs.append((arg.arg, inspect.Parameter.KEYWORD_ONLY, True, val, type(val)))
    return specs


def test_b3_stub_covers_native_functions():
    stub = ast.parse((Path(okrates.__file__).parent / "_okrates.pyi").read_text())
    fn_nodes = [n for n in stub.body if isinstance(n, ast.FunctionDef)]
    assert len(fn_nodes) == len({n.name for n in fn_nodes})
    stubbed = {n.name: n for n in fn_nodes}
    native = {
        name
        for name in dir(okrates._okrates)
        if not name.startswith("_") and callable(getattr(okrates._okrates, name))
    }
    assert set(stubbed) == native
    for name in sorted(native):
        sig = inspect.signature(getattr(okrates._okrates, name))
        native_specs = []
        for param in sig.parameters.values():
            has_def = param.default is not inspect.Parameter.empty
            val = None if not has_def else param.default
            native_specs.append((param.name, param.kind, has_def, val, type(val)))
        assert _stub_param_specs(stubbed[name]) == native_specs, name


def test_public_docstrings_use_rest_double_backticks_and_document_sensitivity():
    docs = [("okrates", okrates.__doc__)]
    for name in okrates.__all__:
        obj = getattr(okrates, name)
        if isinstance(obj.__doc__, str):
            docs.append((name, obj.__doc__))
        if inspect.isclass(obj):
            for attr_name, attr in vars(obj).items():
                if attr_name.startswith("_"):
                    continue
                attr_doc = getattr(attr, "__doc__", None)
                if isinstance(attr_doc, str) and attr_doc:
                    docs.append((f"{name}.{attr_name}", attr_doc))
    for label, doc in docs:
        assert doc, f"missing docstring on {label}"
        stripped = re.sub(r"``[^`\n]+``", "", doc)
        assert "`" not in stripped, f"unpaired or single-backtick span in {label}: {stripped!r}"

    sens_doc = okrates.fecr_martinez_sensitivity.__doc__
    assert sens_doc is not None
    for required in ("eV", "0.05", "0.5", "200", "20", '"seconds"', '"jumps"'):
        assert required in sens_doc, required
