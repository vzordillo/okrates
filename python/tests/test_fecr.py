"""Rust/Python parity, typed object-model, provenance, and error tests for Fe–Cr bindings."""

from concurrent.futures import ThreadPoolExecutor
import dataclasses
import inspect
import json
import math
import subprocess
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

import okrates
from okrates import _okrates

ROOT = Path(__file__).resolve().parents[2]
CELLS, NU, T, K_COUNT, LATTICE_PARAMETER = (6, 6, 6), 1e13, 800.0, 10, 1.0


def rust_observables(cr_count, seed, runs, anneal_sweeps, example="fecr_observables"):
    out = subprocess.run(
        [
            "cargo",
            "run",
            "--locked",
            "-q",
            "-p",
            "okrates-models",
            "--example",
            example,
            "--",
            str(cr_count),
            str(seed),
            str(runs),
            str(anneal_sweeps),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    rows = {}
    for line in out:
        key, *values = line.split()
        rows[key] = tuple(float(v) for v in values)
    return rows


def assert_matches_rust(rust, result):
    scalar_keys = {
        "vacancy": "D_v",
        "tracer_fe": "D_Fe",
        "tracer_cr": "D_Cr",
        "tracer_all": "D_all",
        "f": "f",
    }
    for rust_key, name in scalar_keys.items():
        mean, se = rust[rust_key]
        assert result[name] == mean, name
        assert result[name + "_se"] == se, name + "_se"
    lambdas = {"lambda_fefe": (0, 0), "lambda_fecr": (0, 1), "lambda_crcr": (1, 1)}
    for rust_key, (i, j) in lambdas.items():
        mean, se = rust[rust_key]
        assert result["Lambda"][i, j] == mean, rust_key
        assert result["Lambda_se"][i, j] == se, rust_key + " se"
    assert result["Lambda"][1, 0] == rust["lambda_fecr"][0]
    assert result["Lambda_se"][1, 0] == rust["lambda_fecr"][1]
    assert result["mean_jumps"] == rust["mean_jumps"][0]


PARITY_CASES = [(22, 7, 2, 20), (43, 11, 3, 0)]


@pytest.mark.parametrize("cr_count, seed, runs, anneal_sweeps", PARITY_CASES)
def test_parity_with_rust_example(cr_count, seed, runs, anneal_sweeps):
    rust = rust_observables(cr_count, seed, runs, anneal_sweeps)
    result = okrates.fecr_diffusion(
        cells=CELLS,
        cr_count=cr_count,
        temperature_k=T,
        attempt_frequency=NU,
        t_end=rust["t_end"][0],
        k_count=K_COUNT,
        lattice_parameter_m=LATTICE_PARAMETER,
        seed=seed,
        runs=runs,
        anneal_sweeps=anneal_sweeps,
    )
    assert_matches_rust(rust, result)


@pytest.mark.parametrize("cr_count, seed, runs, anneal_sweeps", PARITY_CASES)
def test_martinez_parity_with_rust_example(cr_count, seed, runs, anneal_sweeps):
    rust = rust_observables(
        cr_count, seed, runs, anneal_sweeps, "fecr_observables_martinez"
    )
    result = okrates.fecr_diffusion(
        cells=CELLS,
        cr_count=cr_count,
        temperature_k=T,
        t_end=rust["t_end"][0],
        k_count=K_COUNT,
        lattice_parameter_m=LATTICE_PARAMETER,
        seed=seed,
        runs=runs,
        anneal_sweeps=anneal_sweeps,
        energetics="martinez2012",
    )
    assert_matches_rust(rust, result)


SMALL = dict(
    cells=(3, 3, 3),
    cr_count=5,
    temperature_k=800.0,
    attempt_frequency=1e13,
    t_end=1e-8,
    k_count=4,
    lattice_parameter_m=2.8665e-10,
    seed=3,
    runs=2,
    anneal_sweeps=5,
)
FLOAT_KEYS = [
    "D_v",
    "D_v_se",
    "D_Fe",
    "D_Fe_se",
    "D_Cr",
    "D_Cr_se",
    "D_all",
    "D_all_se",
    "f",
    "f_se",
    "D_Cr_over_D_Fe",
    "D_Cr_over_D_Fe_se",
    "mean_jumps",
    "window_drift_ratio",
]


def test_explicit_illustrative_energetics_match_defaults():
    energetics = okrates.fecr_illustrative_energetics()
    pair = energetics["pair_energies_ev"]
    assert isinstance(pair, np.ndarray)
    assert pair.dtype == np.float64
    assert pair.shape == (3, 3)
    assert len(energetics["kra_ev"]) == 2
    default = okrates.fecr_diffusion(**SMALL)
    explicit = okrates.fecr_diffusion(
        **SMALL, pair_energies_ev=pair, kra_ev=energetics["kra_ev"]
    )
    assert set(default) == set(FLOAT_KEYS) | {
        "Lambda",
        "Lambda_se",
        "barrier_floor_activations",
        "mean_final_sro_alpha1",
    }
    for key in FLOAT_KEYS:
        assert type(default[key]) is float
    assert type(default["mean_final_sro_alpha1"]) is float
    for key in ("Lambda", "Lambda_se"):
        assert default[key].dtype == np.float64
        assert default[key].shape == (2, 2)
        assert default[key][0, 1] == default[key][1, 0]
    for key in default:
        np.testing.assert_array_equal(default[key], explicit[key])


def test_typed_diffusion_manifest_and_u64_max_seed():
    lattice = okrates.LatticeConfig(cells=(3, 3, 3), lattice_parameter_m=2.8665e-10)
    energetics = okrates.PairEnergeticsConfig(attempt_frequency_hz=1e13)
    sampling = okrates.SamplingConfig(t_end=1e-8, sample_count=6, fit_method="windowed_ols")
    result = okrates.run_fecr_diffusion(
        lattice=lattice,
        energetics=energetics,
        cr_count=8,
        temperature_k=900.0,
        sampling=sampling,
        runs=3,
        seed=2**64 - 1,
        anneal=okrates.AnnealConfig(sweeps=4),
    )
    assert isinstance(result, okrates.DiffusionResult)
    assert math.isfinite(result.f) and result.f > 0.0
    assert math.isfinite(result.f_se) and result.f_se >= 0.0
    assert result.mean_final_sro_alpha1 is not None
    manifest = result.manifest
    assert manifest.schema_version == 1
    assert manifest.reproducibility_tier == "bitwise_same_crate_same_fp"
    assert manifest.model_id == "okrates.fecr_pair"
    assert len(manifest.params_sha256) == 64
    assert isinstance(manifest.rng, okrates.RngPolicy)
    assert manifest.rng.base_seed == 2**64 - 1
    assert isinstance(manifest.conditions, okrates.ManifestConditions)
    assert manifest.conditions.cells == (3, 3, 3)
    assert isinstance(manifest.conditions.composition, MappingProxyType)
    assert manifest.conditions.composition["Cr"] == 8
    assert isinstance(manifest.estimator, okrates.EstimatorSpec)
    assert manifest.estimator.fit_method == "windowed_ols"
    assert json.loads(manifest.to_json())["params_sha256"] == manifest.params_sha256


def test_run_anneal_tracks_sro_and_diagnostics():
    res = okrates.run_anneal(
        cells=(4, 4, 4),
        energetics=okrates.Martinez2012Config(),
        cr_count=25,
        temperature_k=600.0,
        sweeps=12,
        seed=42,
    )
    assert isinstance(res, okrates.AnnealResult)
    assert res.energy.shape == (13,)
    assert res.sro_alpha1.shape == (13,)
    for arr in (res.energy, res.sro_alpha1):
        assert arr.dtype == np.float64
        assert arr.flags.c_contiguous
        assert arr.flags.writeable
        assert arr.flags.owndata
    assert 0.0 <= res.acceptance_rate <= 1.0
    assert res.final_sro_alpha1 == res.sro_alpha1[-1]
    assert math.isfinite(res.tail_energy_drift_ev)


def test_dft_barrier_adapters_and_tabulated_diffusion():
    vasp_payload = json.dumps(
        {
            "name": "vasp-test",
            "tolerance_ev": 1e-3,
            "tasks": [
                {
                    "task_id": "fe_star",
                    "migrating_specie": "Fe",
                    "env_key": "*",
                    "image_energies_ev": [-100.0, -99.65, -99.35, -99.65, -100.0],
                    "v0_hz": 1.0e13,
                    "functional": "PBE",
                },
                {
                    "task_id": "cr_star",
                    "migrating_specie": "Cr",
                    "env_key": "*",
                    "image_energies_ev": [-98.0, -97.70, -97.42, -97.70, -98.0],
                    "v0_hz": 1.2e13,
                    "functional": "PBE",
                },
            ],
        }
    )
    table_cfg = okrates.import_pymatgen_vasp_barriers(vasp_payload)
    sha = okrates.validate_barrier_set(table_cfg.barrier_set_json, temperature_k=800.0)
    assert len(sha) == 64

    res = okrates.run_fecr_diffusion(
        lattice=okrates.LatticeConfig(cells=(3, 3, 3), lattice_parameter_m=2.8665e-10),
        energetics=table_cfg,
        cr_count=6,
        temperature_k=800.0,
        sampling=okrates.SamplingConfig(t_end=1e-8, sample_count=4),
        runs=2,
        seed=19,
    )
    assert res.manifest.barrier_set_sha256 == sha
    assert res.manifest.model_id == "okrates.fecr_tabulated"

    with pytest.raises(ValueError, match="equilibration unsupported"):
        okrates.run_anneal(
            cells=(3, 3, 3),
            energetics=table_cfg,
            cr_count=6,
            temperature_k=800.0,
            sweeps=4,
            seed=19,
        )
    with pytest.raises(ValueError, match="equilibration unsupported"):
        okrates.run_fecr_diffusion(
            lattice=okrates.LatticeConfig(cells=(3, 3, 3), lattice_parameter_m=2.8665e-10),
            energetics=table_cfg,
            cr_count=6,
            temperature_k=800.0,
            sampling=okrates.SamplingConfig(t_end=1e-8, sample_count=4),
            runs=2,
            seed=19,
            anneal=okrates.AnnealConfig(sweeps=2),
        )

    qe_payload = json.dumps(
        {
            "workchain_uuid": "00000000-0000-0000-0000-000000000001",
            "name": "qe-test",
            "dft_functional": "PBEsol",
            "tolerance_ev": 1e-3,
            "paths": [
                {
                    "label": "qe-fe",
                    "species": "Fe",
                    "env_key": "*",
                    "forward_barrier_ev": 0.65,
                    "reverse_barrier_ev": 0.65,
                    "reaction_energy_ev": 0.0,
                    "attempt_frequency_thz": 10.0,
                    "barrier_uncertainty_ev": 0.01,
                }
            ],
        }
    )
    qe_cfg = okrates.import_aiida_qe_barriers(qe_payload)
    assert len(okrates.validate_barrier_set(qe_cfg.barrier_set_json)) == 64

    broken = json.loads(qe_cfg.barrier_set_json)
    broken["records"][0]["delta_energy_ev"] = 0.25
    with pytest.raises(ValueError, match="detailed balance"):
        okrates.validate_barrier_set(json.dumps(broken))


def test_martinez_strict_policy_raises_runtime_error_without_panic():
    with pytest.raises(RuntimeError):
        okrates.run_fecr_diffusion(
            lattice=okrates.LatticeConfig(cells=(4, 4, 4), lattice_parameter_m=2.8665e-10),
            energetics=okrates.Martinez2012Config(
                barrier_policy="strict",
                saddle_shift_ev=-0.15,
            ),
            cr_count=63,
            temperature_k=800.0,
            sampling=okrates.SamplingConfig(t_end=1e-8, sample_count=4),
            runs=2,
            seed=9000,
        )


def test_zero_cr_gives_nan_cr_diffusivity():
    result = okrates.fecr_diffusion(**{**SMALL, "cr_count": 0})
    assert math.isnan(result["D_Cr"])


def test_pure_cr_gives_nan_fe_diffusivity_and_paired_tracer_ratio_is_exposed():
    pure_cr = okrates.run_fecr_diffusion(
        lattice=okrates.LatticeConfig(cells=(2, 2, 2), lattice_parameter_m=2.8665e-10),
        energetics=okrates.PairEnergeticsConfig(attempt_frequency_hz=1e13),
        cr_count=15,
        temperature_k=800.0,
        sampling=okrates.SamplingConfig(t_end=1e-8, sample_count=4),
        runs=3,
        seed=17,
    )
    assert math.isnan(pure_cr.D_Fe) and math.isnan(pure_cr.D_Fe_se)
    assert math.isfinite(pure_cr.D_Cr) and math.isfinite(pure_cr.D_Cr_se)
    assert math.isnan(pure_cr.D_Cr_over_D_Fe) and math.isnan(pure_cr.D_Cr_over_D_Fe_se)
    pure_cr_dict = pure_cr.to_dict()
    assert math.isnan(pure_cr_dict["D_Cr_over_D_Fe"]) and math.isnan(
        pure_cr_dict["D_Cr_over_D_Fe_se"]
    )
    pure_cr_kw = okrates.fecr_diffusion(**{**SMALL, "cells": (2, 2, 2), "cr_count": 15, "anneal_sweeps": 0})
    assert math.isnan(pure_cr_kw["D_Fe"]) and math.isnan(pure_cr_kw["D_Fe_se"])
    assert math.isnan(pure_cr_kw["D_Cr_over_D_Fe"]) and math.isnan(
        pure_cr_kw["D_Cr_over_D_Fe_se"]
    )

    pure_fe = okrates.run_fecr_diffusion(
        lattice=okrates.LatticeConfig(cells=(3, 3, 3), lattice_parameter_m=2.8665e-10),
        energetics=okrates.PairEnergeticsConfig(attempt_frequency_hz=1e13),
        cr_count=0,
        temperature_k=800.0,
        sampling=okrates.SamplingConfig(t_end=1e-8, sample_count=4),
        runs=3,
        seed=17,
    )
    assert math.isnan(pure_fe.D_Cr_over_D_Fe) and math.isnan(pure_fe.D_Cr_over_D_Fe_se)
    pure_fe_dict = pure_fe.to_dict()
    assert math.isnan(pure_fe_dict["D_Cr_over_D_Fe"]) and math.isnan(
        pure_fe_dict["D_Cr_over_D_Fe_se"]
    )

    alloy = okrates.run_fecr_diffusion(
        lattice=okrates.LatticeConfig(cells=(3, 3, 3), lattice_parameter_m=2.8665e-10),
        energetics=okrates.PairEnergeticsConfig(attempt_frequency_hz=1e13),
        cr_count=8,
        temperature_k=800.0,
        sampling=okrates.SamplingConfig(t_end=1e-7, sample_count=6),
        runs=6,
        seed=17,
    )
    assert alloy.D_Cr_over_D_Fe == pytest.approx(alloy.D_Cr / alloy.D_Fe, rel=1e-12)
    assert math.isfinite(alloy.D_Cr_over_D_Fe_se) and alloy.D_Cr_over_D_Fe_se >= 0.0
    alloy_dict = alloy.to_dict()
    assert alloy_dict["D_Cr_over_D_Fe"] == alloy.D_Cr_over_D_Fe
    assert alloy_dict["D_Cr_over_D_Fe_se"] == alloy.D_Cr_over_D_Fe_se

    alloy_kw = okrates.fecr_diffusion(
        cells=(3, 3, 3),
        cr_count=8,
        temperature_k=800.0,
        attempt_frequency=1e13,
        t_end=1e-7,
        k_count=6,
        lattice_parameter_m=2.8665e-10,
        seed=17,
        runs=6,
        fit_method="windowed_ols",
        t_equil=0.2 * 1e-7,
        max_steps=1_000_000,
    )
    assert alloy_kw["D_Cr_over_D_Fe"] == alloy.D_Cr_over_D_Fe
    assert alloy_kw["D_Cr_over_D_Fe_se"] == alloy.D_Cr_over_D_Fe_se
    with pytest.raises(RuntimeError, match="max_steps=1"):
        okrates.fecr_diffusion(**{**SMALL, "t_end": 1.0, "max_steps": 1})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"runs": 1},
        {"cells": (0, 6, 6)},
        {"cells": (6, 6, 6), "cr_count": 432},
        {"pair_energies_ev": np.zeros((3, 3))},
        {"kra_ev": (0.6, 0.55)},
        {"pair_energies_ev": np.zeros((3, 3)), "kra_ev": (-1.0, 0.55)},
        {"temperature_k": 0},
    ],
)
def test_invalid_arguments_raise_value_error(kwargs):
    with pytest.raises(ValueError):
        okrates.fecr_diffusion(**{**SMALL, **kwargs})


MARTINEZ = {k: v for k, v in SMALL.items() if k != "attempt_frequency"}
MARTINEZ["energetics"] = "martinez2012"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"attempt_frequency": 1e13},
        {"pair_energies_ev": np.zeros((3, 3)), "kra_ev": (0.6, 0.55)},
        {"cells": (2, 2, 2)},
        {"energetics": "bogus"},
    ],
)
def test_invalid_martinez_arguments_raise_value_error(kwargs):
    with pytest.raises(ValueError):
        okrates.fecr_diffusion(**{**MARTINEZ, **kwargs})


def test_illustrative_without_attempt_frequency_raises_value_error():
    kwargs = {k: v for k, v in SMALL.items() if k != "attempt_frequency"}
    with pytest.raises(ValueError):
        okrates.fecr_diffusion(**kwargs)


def test_negative_kra_and_negative_barrier_raise_value_error():
    pair = okrates.fecr_illustrative_energetics()["pair_energies_ev"]
    for kra in [(-1.0, 0.55), (0.0, 0.0)]:
        with pytest.raises(ValueError):
            okrates.fecr_diffusion(**SMALL, pair_energies_ev=pair, kra_ev=kra)


def test_negative_seed_raises_overflow_error():
    with pytest.raises(OverflowError):
        okrates.fecr_diffusion(**{**SMALL, "seed": -1})


def test_barrier_floor_activations_is_an_int():
    martinez = okrates.fecr_diffusion(**MARTINEZ)
    assert isinstance(martinez["barrier_floor_activations"], int)
    assert martinez["barrier_floor_activations"] >= 0
    assert okrates.fecr_diffusion(**SMALL)["barrier_floor_activations"] == 0

    shifted = okrates.run_fecr_diffusion(
        lattice=okrates.LatticeConfig(cells=(4, 4, 4), lattice_parameter_m=2.8665e-10),
        energetics=okrates.Martinez2012Config(
            barrier_policy="symmetric_floor",
            saddle_shift_ev=-0.15,
        ),
        cr_count=63,
        temperature_k=800.0,
        sampling=okrates.SamplingConfig(t_end=5e-12, sample_count=4),
        runs=2,
        seed=9000,
    )
    assert shifted.barrier_floor_evaluations == shifted.barrier_floor_activations
    assert shifted.barrier_floor_evaluations > 0


def test_run_manifest_immutability_and_schema_validation():
    res = okrates.run_fecr_diffusion(
        lattice=okrates.LatticeConfig(cells=(3, 3, 3), lattice_parameter_m=2.8665e-10),
        energetics=okrates.PairEnergeticsConfig(attempt_frequency_hz=1e13),
        cr_count=5,
        temperature_k=800.0,
        sampling=okrates.SamplingConfig(t_end=1e-8, sample_count=4),
        runs=2,
        seed=7,
    )
    manifest = res.manifest
    with pytest.raises(dataclasses.FrozenInstanceError):
        manifest.rng.base_seed = 0
    with pytest.raises(dataclasses.FrozenInstanceError):
        manifest.conditions.temperature_k = 0.0
    with pytest.raises(TypeError):
        manifest.conditions.composition["Fe"] = 999
    assert manifest.estimator is not None
    with pytest.raises(dataclasses.FrozenInstanceError):
        manifest.estimator.fit_method = "origin_slope"

    backing = {"Fe": 48, "Cr": 5, "Vacancy": 1}
    cond = okrates.ManifestConditions(
        cells=(3, 3, 3),
        lattice_parameter=2.8665e-10,
        temperature_k=800.0,
        composition=backing,
    )
    backing["Fe"] = 0
    assert cond.composition["Fe"] == 48

    base_doc = json.loads(manifest.to_json())
    assert manifest.build_target is not None
    no_est_doc = {**base_doc, "estimator": None}
    no_est_doc.pop("git_dirty", None)
    no_est_doc.pop("build_target", None)
    legacy_manifest = okrates.RunManifest.from_json(json.dumps(no_est_doc))
    assert legacy_manifest.estimator is None
    assert legacy_manifest.git_dirty is None
    assert legacy_manifest.build_target is None

    for bad_ver in (0, 2, -1, 999, True, "1"):
        with pytest.raises(ValueError, match="schema"):
            okrates.RunManifest.from_json(
                json.dumps({**base_doc, "schema_version": bad_ver})
            )
    for bad_raw in (
        "[]",
        "123",
        "null",
        "{}",
        json.dumps({**base_doc, "rng": "bad"}),
        json.dumps({**base_doc, "rng": {**base_doc["rng"], "base_seed": 2**64}}),
        json.dumps(
            {**base_doc, "conditions": {**base_doc["conditions"], "cells": [3, 3]}}
        ),
        json.dumps(
            {**base_doc, "conditions": {**base_doc["conditions"], "cells": [0, 3, 3]}}
        ),
        json.dumps(
            {
                **base_doc,
                "conditions": {**base_doc["conditions"], "lattice_parameter": 0.0},
            }
        ),
        json.dumps(
            {
                **base_doc,
                "conditions": {**base_doc["conditions"], "temperature_k": -1.0},
            }
        ),
        json.dumps(
            {**base_doc, "conditions": {**base_doc["conditions"], "composition": {}}}
        ),
        json.dumps(
            {
                **base_doc,
                "conditions": {**base_doc["conditions"], "composition": {"  ": 1}},
            }
        ),
        json.dumps({**base_doc, "params_sha256": "not-hex"}),
        json.dumps({**base_doc, "barrier_set_sha256": "abcd"}),
        json.dumps({**base_doc, "parent_checkpoint_sha256": "z" * 64}),
        json.dumps({**base_doc, "model_id": "   "}),
        json.dumps({**base_doc, "build_target": ""}),
        json.dumps(
            {**base_doc, "rng": {**base_doc["rng"], "algorithm": "   "}}
        ),
        json.dumps(
            {
                **base_doc,
                "estimator": {**base_doc["estimator"], "fit_method": "bogus"},
            }
        ),
        json.dumps(
            {**base_doc, "estimator": {**base_doc["estimator"], "t_equil": -0.1}}
        ),
        json.dumps(
            {
                **base_doc,
                "estimator": {
                    **base_doc["estimator"],
                    "t_equil": 1e-8,
                    "t_end": 1e-8,
                },
            }
        ),
        json.dumps(
            {
                **base_doc,
                "estimator": {
                    **base_doc["estimator"],
                    "fit_method": "windowed_ols",
                    "sample_count": 1,
                },
            }
        ),
        json.dumps(
            {**base_doc, "estimator": {**base_doc["estimator"], "replicas": 0}}
        ),
        json.dumps({**base_doc, "estimator": "bad"}),
        json.dumps({**base_doc, "git_dirty": "yes"}),
        manifest.to_json().replace(
            f'"lattice_parameter": {base_doc["conditions"]["lattice_parameter"]}',
            '"lattice_parameter": NaN',
        ),
        manifest.to_json().replace(
            f'"lattice_parameter": {base_doc["conditions"]["lattice_parameter"]}',
            '"lattice_parameter": Infinity',
        ),
        manifest.to_json().replace(
            f'"lattice_parameter": {base_doc["conditions"]["lattice_parameter"]}',
            '"lattice_parameter": 1e400',
        ),
    ):
        with pytest.raises(ValueError):
            okrates.RunManifest.from_json(bad_raw)


def test_tabulated_dead_knob_removed_and_each_invalid_kwarg_rejected_independently():
    assert [f.name for f in dataclasses.fields(okrates.BarrierTableConfig)] == [
        "barrier_set_json"
    ]
    assert (
        "default_attempt_frequency_hz"
        not in inspect.signature(okrates.import_pymatgen_vasp_barriers).parameters
    )
    assert (
        "default_attempt_frequency_hz"
        not in inspect.signature(okrates.import_aiida_qe_barriers).parameters
    )

    with pytest.raises(ValueError, match="not valid for pair energetics"):
        _okrates.run_fecr_transport(
            cells=(3, 3, 3),
            cr_count=5,
            temperature_k=800.0,
            t_equil=0.0,
            t_end=1e-8,
            sample_count=4,
            lattice_parameter_m=2.8665e-10,
            seed=1,
            runs=2,
            energetics="pair",
            attempt_frequency=1e13,
            barrier_policy="strict",
        )

    vasp_payload = json.dumps(
        {
            "name": "vasp-policy-check",
            "tolerance_ev": 1e-3,
            "tasks": [
                {
                    "task_id": "fe_star",
                    "migrating_specie": "Fe",
                    "env_key": "*",
                    "image_energies_ev": [-10.0, -9.35, -10.0],
                    "v0_hz": 1.0e13,
                }
            ],
        }
    )
    table_cfg = okrates.import_pymatgen_vasp_barriers(vasp_payload)

    with pytest.raises(
        ValueError,
        match="pair and martinez2012 parameters do not apply to tabulated",
    ):
        _okrates.run_fecr_transport(
            cells=(3, 3, 3),
            cr_count=0,
            temperature_k=800.0,
            t_equil=0.0,
            t_end=1e-8,
            sample_count=4,
            lattice_parameter_m=2.8665e-10,
            seed=1,
            runs=2,
            energetics="tabulated",
            barrier_set_json=table_cfg.barrier_set_json,
            barrier_policy="unfloored",
        )

    with pytest.raises(
        ValueError,
        match="attempt_frequency does not apply to tabulated",
    ):
        _okrates.run_fecr_transport(
            cells=(3, 3, 3),
            cr_count=0,
            temperature_k=800.0,
            t_equil=0.0,
            t_end=1e-8,
            sample_count=4,
            lattice_parameter_m=2.8665e-10,
            seed=1,
            runs=2,
            energetics="tabulated",
            attempt_frequency=1e13,
            barrier_set_json=table_cfg.barrier_set_json,
        )

    with pytest.raises(
        ValueError,
        match="attempt_frequency does not apply to tabulated",
    ):
        _okrates.run_kawasaki_anneal(
            cells=(3, 3, 3),
            cr_count=0,
            temperature_k=800.0,
            sweeps=1,
            seed=1,
            energetics="tabulated",
            attempt_frequency=1e13,
            barrier_set_json=table_cfg.barrier_set_json,
        )


def test_pre_lattice_validation_order_and_u64_max_overflow_guards():
    lattice = okrates.LatticeConfig(cells=(3, 3, 3), lattice_parameter_m=2.8665e-10)
    energetics = okrates.PairEnergeticsConfig(attempt_frequency_hz=1e13)
    sampling = okrates.SamplingConfig(t_end=1e-8, sample_count=4)

    with pytest.raises(ValueError, match="cr_count"):
        okrates.run_fecr_diffusion(
            lattice=lattice,
            energetics=energetics,
            cr_count=2**64 - 1,
            temperature_k=800.0,
            sampling=sampling,
            runs=2,
            seed=1,
        )
    with pytest.raises(ValueError, match="cr_count"):
        okrates.run_anneal(
            cells=(3, 3, 3),
            energetics=energetics,
            cr_count=2**64 - 1,
            temperature_k=800.0,
            sweeps=1,
            seed=1,
        )
    with pytest.raises(ValueError, match="cannot allocate anneal trace"):
        okrates.run_anneal(
            cells=(3, 3, 3),
            energetics=energetics,
            cr_count=5,
            temperature_k=800.0,
            sweeps=2**64 - 1,
            seed=1,
        )

    huge_base = dict(
        cells=(2**57, 2, 2),
        cr_count=0,
        temperature_k=800.0,
        t_equil=0.0,
        t_end=1e-8,
        sample_count=4,
        fit_method="windowed_ols",
        lattice_parameter_m=2.8665e-10,
        seed=1,
        runs=2,
        energetics="illustrative",
        attempt_frequency=1e13,
    )
    with pytest.raises(ValueError, match="at least 2 replicas"):
        _okrates.run_fecr_transport(**{**huge_base, "runs": 1})
    with pytest.raises(ValueError, match="replica"):
        _okrates.run_fecr_transport(**{**huge_base, "runs": 2**62})
    with pytest.raises(ValueError, match="max_steps"):
        _okrates.run_fecr_transport(**{**huge_base, "max_steps": 0})
    with pytest.raises(ValueError, match="max_steps"):
        okrates.run_fecr_diffusion(
            lattice=lattice,
            energetics=energetics,
            cr_count=5,
            temperature_k=800.0,
            sampling=okrates.SamplingConfig(t_end=1e-8, sample_count=4, max_steps=0),
            runs=2,
            seed=1,
            anneal=okrates.AnnealConfig(sweeps=200),
        )
    with pytest.raises(ValueError, match="max_steps"):
        okrates.fecr_diffusion(**{**SMALL, "max_steps": 0})
    with pytest.raises(ValueError, match="lattice_parameter"):
        _okrates.run_fecr_transport(**{**huge_base, "lattice_parameter_m": -1.0})
    for extreme_a in (1e200, 1e-200):
        with pytest.raises(ValueError, match="lattice_parameter"):
            _okrates.run_fecr_transport(**{**huge_base, "lattice_parameter_m": extreme_a})
        with pytest.raises(ValueError, match="lattice_parameter"):
            okrates.fecr_diffusion(**{**SMALL, "lattice_parameter_m": extreme_a})
    with pytest.raises(ValueError, match="fit_method"):
        _okrates.run_fecr_transport(**{**huge_base, "fit_method": "bogus"})
    with pytest.raises(ValueError, match="requires more samples"):
        _okrates.run_fecr_transport(**{**huge_base, "sample_count": 1})
    with pytest.raises(ValueError, match="sample window"):
        _okrates.run_fecr_transport(**{**huge_base, "t_equil": 5.0, "t_end": 1.0})
    with pytest.raises(ValueError, match="cannot allocate sample grid"):
        _okrates.run_fecr_transport(**{**huge_base, "sample_count": 2**62})
    with pytest.raises(ValueError, match="exceed addressable capacity"):
        _okrates.run_fecr_transport(**huge_base)

    with pytest.raises(ValueError, match="trajectory"):
        okrates.vacancy_trajectory(
            cells=(2**57, 2, 2),
            jump_rate=1.0,
            lattice_parameter_m=2.8665e-10,
            seed=1,
            steps=2**62,
        )


def test_large_valid_cells_reject_invalid_run_bounds_before_lattice_allocation():
    import time

    big_cells = (256, 256, 256)
    big_sites = 2 * 256**3
    big_lattice = okrates.LatticeConfig(cells=big_cells, lattice_parameter_m=2.8665e-10)
    pair_cfg = okrates.PairEnergeticsConfig(attempt_frequency_hz=1e13)
    mart_cfg = okrates.Martinez2012Config()
    sampling = okrates.SamplingConfig(t_end=1e-8, sample_count=4)
    vasp_payload = json.dumps(
        {
            "name": "vasp-pre-lattice-guard",
            "tolerance_ev": 1e-3,
            "tasks": [
                {
                    "task_id": "fe_star",
                    "migrating_specie": "Fe",
                    "env_key": "*",
                    "image_energies_ev": [-10.0, -9.35, -10.0],
                    "v0_hz": 1.0e13,
                }
            ],
        }
    )
    table_cfg = okrates.import_pymatgen_vasp_barriers(vasp_payload)

    t0 = time.perf_counter()
    for ener in (pair_cfg, mart_cfg):
        for bad_cr in (big_sites, 2**62):
            with pytest.raises(ValueError, match="cr_count"):
                okrates.run_anneal(
                    cells=big_cells,
                    energetics=ener,
                    cr_count=bad_cr,
                    temperature_k=800.0,
                    sweeps=1,
                    seed=1,
                )
            with pytest.raises(ValueError, match="cr_count"):
                okrates.run_fecr_diffusion(
                    lattice=big_lattice,
                    energetics=ener,
                    cr_count=bad_cr,
                    temperature_k=800.0,
                    sampling=sampling,
                    runs=2,
                    seed=1,
                )
        with pytest.raises(ValueError, match="cannot allocate anneal trace"):
            okrates.run_anneal(
                cells=big_cells,
                energetics=ener,
                cr_count=5,
                temperature_k=800.0,
                sweeps=2**62,
                seed=1,
            )
        with pytest.raises(ValueError, match="cannot allocate anneal trace"):
            okrates.run_fecr_diffusion(
                lattice=big_lattice,
                energetics=ener,
                cr_count=5,
                temperature_k=800.0,
                sampling=sampling,
                runs=2,
                seed=1,
                anneal=okrates.AnnealConfig(sweeps=2**62),
            )

    for bad_sweeps in (0, 2):
        with pytest.raises(ValueError, match="equilibration unsupported"):
            okrates.run_anneal(
                cells=big_cells,
                energetics=table_cfg,
                cr_count=5,
                temperature_k=800.0,
                sweeps=bad_sweeps,
                seed=1,
            )
    with pytest.raises(ValueError, match="equilibration unsupported"):
        okrates.run_fecr_diffusion(
            lattice=big_lattice,
            energetics=table_cfg,
            cr_count=5,
            temperature_k=800.0,
            sampling=sampling,
            runs=2,
            seed=1,
            anneal=okrates.AnnealConfig(sweeps=2),
        )
    with pytest.raises(ValueError, match="at least 3 cells"):
        okrates.run_anneal(
            cells=(2, 256, 256),
            energetics=mart_cfg,
            cr_count=5,
            temperature_k=800.0,
            sweeps=1,
            seed=1,
        )
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"pre-lattice validation unexpectedly slow ({elapsed:.3f} s)"


def test_imported_dft_temp_range_k_enforced_in_diffusion():
    qe_payload = json.dumps(
        {
            "workchain_uuid": "00000000-0000-0000-0000-000000000002",
            "name": "qe-temp-window",
            "dft_functional": "PBE",
            "tolerance_ev": 1e-3,
            "paths": [
                {
                    "label": "qe-fe-star",
                    "species": "Fe",
                    "env_key": "*",
                    "forward_barrier_ev": 0.65,
                    "reverse_barrier_ev": 0.65,
                    "reaction_energy_ev": 0.0,
                    "attempt_frequency_thz": 10.0,
                    "barrier_uncertainty_ev": 0.01,
                    "temp_range_k": [500.0, 1100.0],
                },
                {
                    "label": "qe-cr-star",
                    "species": "Cr",
                    "env_key": "*",
                    "forward_barrier_ev": 0.58,
                    "reverse_barrier_ev": 0.58,
                    "reaction_energy_ev": 0.0,
                    "attempt_frequency_thz": 12.0,
                    "barrier_uncertainty_ev": 0.01,
                    "temp_range_k": [500.0, 1100.0],
                },
            ],
        }
    )
    qe_cfg = okrates.import_aiida_qe_barriers(qe_payload)
    lattice = okrates.LatticeConfig(cells=(3, 3, 3), lattice_parameter_m=2.8665e-10)
    sampling = okrates.SamplingConfig(t_end=1e-6, sample_count=4)

    with pytest.raises(ValueError, match=r"outside \[500, 1100\] K"):
        okrates.run_fecr_diffusion(
            lattice=lattice,
            energetics=qe_cfg,
            cr_count=5,
            temperature_k=300.0,
            sampling=sampling,
            runs=2,
            seed=11,
        )
    for temp_k in (500.0, 773.0):
        ok_qe = okrates.run_fecr_diffusion(
            lattice=lattice,
            energetics=qe_cfg,
            cr_count=5,
            temperature_k=temp_k,
            sampling=sampling,
            runs=2,
            seed=11,
        )
        assert math.isfinite(ok_qe.D_v) and ok_qe.D_v >= 0.0

    vasp_payload = json.dumps(
        {
            "name": "vasp-temp-window",
            "tolerance_ev": 1e-3,
            "tasks": [
                {
                    "task_id": "vasp-fe-star",
                    "migrating_specie": "Fe",
                    "env_key": "*",
                    "image_energies_ev": [-100.0, -99.35, -100.0],
                    "v0_hz": 1.0e13,
                    "temp_range_k": [500.0, 1100.0],
                },
                {
                    "task_id": "vasp-cr-star",
                    "migrating_specie": "Cr",
                    "env_key": "*",
                    "image_energies_ev": [-98.0, -97.42, -98.0],
                    "v0_hz": 1.2e13,
                    "temp_range_k": [500.0, 1100.0],
                },
            ],
        }
    )
    vasp_cfg = okrates.import_pymatgen_vasp_barriers(vasp_payload)
    with pytest.raises(ValueError, match=r"outside \[500, 1100\] K"):
        okrates.run_fecr_diffusion(
            lattice=lattice,
            energetics=vasp_cfg,
            cr_count=5,
            temperature_k=300.0,
            sampling=sampling,
            runs=2,
            seed=13,
        )
    for temp_k in (500.0, 773.0):
        ok_vasp = okrates.run_fecr_diffusion(
            lattice=lattice,
            energetics=vasp_cfg,
            cr_count=5,
            temperature_k=temp_k,
            sampling=sampling,
            runs=2,
            seed=13,
        )
        assert math.isfinite(ok_vasp.D_v) and ok_vasp.D_v >= 0.0


def test_fecr_diffusion_tabulated_and_martinez_kwargs_parity():
    vasp_payload = json.dumps(
        {
            "name": "vasp-kwarg-parity",
            "tolerance_ev": 1e-3,
            "tasks": [
                {
                    "task_id": "fe_star",
                    "migrating_specie": "Fe",
                    "env_key": "*",
                    "image_energies_ev": [-100.0, -99.35, -100.0],
                    "v0_hz": 1.0e13,
                },
                {
                    "task_id": "cr_star",
                    "migrating_specie": "Cr",
                    "env_key": "*",
                    "image_energies_ev": [-98.0, -97.42, -98.0],
                    "v0_hz": 1.2e13,
                },
            ],
        }
    )
    table_cfg = okrates.import_pymatgen_vasp_barriers(vasp_payload)
    typed_tab = okrates.run_fecr_diffusion(
        lattice=okrates.LatticeConfig(cells=(3, 3, 3), lattice_parameter_m=2.8665e-10),
        energetics=table_cfg,
        cr_count=5,
        temperature_k=800.0,
        sampling=okrates.SamplingConfig(
            t_end=1e-6, sample_count=4, t_equil=0.0, fit_method="origin_slope"
        ),
        runs=2,
        seed=23,
    ).to_dict()
    kw_tab = okrates.fecr_diffusion(
        cells=(3, 3, 3),
        cr_count=5,
        temperature_k=800.0,
        t_end=1e-6,
        k_count=4,
        lattice_parameter_m=2.8665e-10,
        seed=23,
        runs=2,
        energetics="tabulated",
        barrier_set_json=table_cfg.barrier_set_json,
    )
    for key in typed_tab:
        np.testing.assert_array_equal(typed_tab[key], kw_tab[key])

    typed_mart = okrates.run_fecr_diffusion(
        lattice=okrates.LatticeConfig(cells=(4, 4, 4), lattice_parameter_m=2.8665e-10),
        energetics=okrates.Martinez2012Config(
            barrier_policy="symmetric_floor",
            attempt_frequencies_hz=(1.0e13, 1.2e13),
            saddle_shift_ev=-0.15,
        ),
        cr_count=32,
        temperature_k=800.0,
        sampling=okrates.SamplingConfig(
            t_end=5e-12, sample_count=4, t_equil=0.0, fit_method="origin_slope"
        ),
        runs=2,
        seed=77,
    ).to_dict()
    kw_mart = okrates.fecr_diffusion(
        cells=(4, 4, 4),
        cr_count=32,
        temperature_k=800.0,
        t_end=5e-12,
        k_count=4,
        lattice_parameter_m=2.8665e-10,
        seed=77,
        runs=2,
        energetics="martinez2012",
        barrier_policy="symmetric_floor",
        attempt_frequencies_hz=(1.0e13, 1.2e13),
        saddle_shift_ev=-0.15,
    )
    assert typed_mart["barrier_floor_activations"] > 0
    for key in typed_mart:
        np.testing.assert_array_equal(typed_mart[key], kw_mart[key])


def test_sampling_config_negative_t_end_error_message():
    sampling = okrates.SamplingConfig(t_end=-1.0, sample_count=4)
    assert sampling.resolved_t_equil() == 0.0
    assert okrates.SamplingConfig(t_end=0.0, sample_count=4).resolved_t_equil() == 0.0
    with pytest.raises(ValueError, match=r"got \[0, -1\]"):
        okrates.run_fecr_diffusion(
            lattice=okrates.LatticeConfig(cells=(3, 3, 3), lattice_parameter_m=2.8665e-10),
            energetics=okrates.PairEnergeticsConfig(attempt_frequency_hz=1e13),
            cr_count=5,
            temperature_k=800.0,
            sampling=sampling,
            runs=2,
            seed=1,
        )


def test_concurrent_thread_pool_gil_release_and_floor_counter_isolation():
    cases = [
        (32, 9001, -0.15),
        (48, 9002, -0.15),
        (63, 9003, -0.15),
        (20, 9004, -0.12),
    ]

    def run_case(params: tuple[int, int, float]) -> okrates.DiffusionResult:
        cr_count, seed, shift = params
        return okrates.run_fecr_diffusion(
            lattice=okrates.LatticeConfig(cells=(4, 4, 4), lattice_parameter_m=2.8665e-10),
            energetics=okrates.Martinez2012Config(
                barrier_policy="symmetric_floor",
                saddle_shift_ev=shift,
            ),
            cr_count=cr_count,
            temperature_k=800.0,
            sampling=okrates.SamplingConfig(t_end=5e-12, sample_count=4),
            runs=2,
            seed=seed,
        )

    sequential = [run_case(c) for c in cases]
    with ThreadPoolExecutor(max_workers=4) as pool:
        concurrent = list(pool.map(run_case, cases))

    for seq_res, par_res in zip(sequential, concurrent):
        assert seq_res.barrier_floor_activations > 0
        assert par_res.barrier_floor_activations == seq_res.barrier_floor_activations
        seq_dict = seq_res.to_dict()
        par_dict = par_res.to_dict()
        for key in seq_dict:
            np.testing.assert_array_equal(par_dict[key], seq_dict[key])



