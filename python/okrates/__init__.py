"""Python interface to the okrates kinetic Monte Carlo framework.

Workflow: configure lattice, energetics, and sampling window -> run a single
trajectory or parallel replica ensemble -> inspect typed diffusivity/anneal
results and a SHA-256 ``RunManifest``.

Quick start
-----------
Single-vacancy trajectory (illustrative parameters)::

    import okrates

    rate = okrates.jump_rate(1e13, 0.65, 800.0)
    times, sq = okrates.vacancy_trajectory(
        cells=(4, 4, 4),
        jump_rate=rate,
        lattice_parameter_m=2.8665e-10,
        seed=42,
        steps=1000,
    )

Fe-Cr vacancy diffusion ensemble (Martinez et al. 2012 energetics)::

    result = okrates.run_fecr_diffusion(
        lattice=okrates.LatticeConfig(cells=(6, 6, 6), lattice_parameter_m=1.0),
        energetics=okrates.Martinez2012Config(),
        cr_count=2,
        temperature_k=909.09,
        sampling=okrates.SamplingConfig(t_end=1e-6, sample_count=10),
        runs=8,
        seed=42,
    )
    ratio = result.D_Cr_over_D_Fe

Note
----
Fe-Cr radiation-induced segregation (``fecr_ris``), non-BCC periodic ionic
hopping (``lattice_hopping``), surface lattice-gas catalysis (``lattice_gas``), and
mass-action reaction networks (``reaction_network``) currently live in the Rust
``okrates-models`` crate and its ``cargo run --example ...`` drivers.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
from types import MappingProxyType
from typing import Any, Literal, NoReturn, TypeAlias, TypedDict

import numpy as np
import numpy.typing as npt

from okrates import _okrates

FitMethodName: TypeAlias = Literal["windowed_ols", "origin_slope"]
BarrierPolicyName: TypeAlias = Literal["symmetric_floor", "unfloored", "strict"]
EnergeticsName: TypeAlias = Literal["illustrative", "pair", "martinez2012", "tabulated"]


class IllustrativeEnergeticsDict(TypedDict):
    """Symmetric 3x3 pair energies ordered ``(Fe, Cr, Vacancy)`` on both axes and ``(Fe, Cr)`` KRA barriers in eV."""

    pair_energies_ev: npt.NDArray[np.float64]
    kra_ev: tuple[float, float]


@dataclass(frozen=True, slots=True)
class LatticeConfig:
    """Periodic BCC supercell dimensions and lattice constant in metres."""

    cells: tuple[int, int, int]
    lattice_parameter_m: float


@dataclass(frozen=True, slots=True)
class PairEnergeticsConfig:
    """First-nearest-neighbor (1NN) broken-bond + kinetically resolved activation (KRA) Fe–Cr energetics (defaults to round illustrative values, not DFT)."""

    attempt_frequency_hz: float
    pair_energies_ev: npt.ArrayLike | None = None
    kra_ev: tuple[float, float] | None = None


@dataclass(frozen=True, slots=True)
class Martinez2012Config:
    """Martínez et al., PRB 86, 224109 (2012), doi:10.1103/PhysRevB.86.224109 Fe–Cr energetics
    with Levesque et al., PRB 84, 184205 (2011), doi:10.1103/PhysRevB.84.184205 mixing (cells >= 3)."""

    barrier_policy: BarrierPolicyName = "symmetric_floor"
    attempt_frequencies_hz: tuple[float, float] | None = None
    saddle_shift_ev: float = 0.0


@dataclass(frozen=True, slots=True)
class BarrierTableConfig:
    """Tabulated Fe–Cr NEB barrier set validated for pairwise forward/reverse reciprocity (CI-NEB: Henkelman et al., J. Chem. Phys. 113, 9901 (2000), doi:10.1063/1.1329672)."""

    barrier_set_json: str


EnergeticsConfig: TypeAlias = (
    PairEnergeticsConfig | Martinez2012Config | BarrierTableConfig
)


@dataclass(frozen=True, slots=True)
class AnnealConfig:
    """Pre-dynamics Kawasaki (Phys. Rev. 145, 224 (1966), doi:10.1103/PhysRev.145.224) Metropolis (J. Chem. Phys. 21, 1087 (1953), doi:10.1063/1.1699114) equilibration (``N_Fe + N_Cr`` swap proposals per sweep)."""

    sweeps: int = 0


@dataclass(frozen=True, slots=True)
class SamplingConfig:
    """Trajectory observation window ``[t_equil, t_end]`` in seconds (``t_equil`` defaults to ``0.2 * t_end`` for ``windowed_ols``)."""

    t_end: float
    sample_count: int = 20
    t_equil: float | None = None
    fit_method: FitMethodName = "windowed_ols"
    max_steps: int | None = None

    def resolved_t_equil(self) -> float:
        if self.t_equil is not None:
            return self.t_equil
        if self.fit_method == "windowed_ols" and self.t_end > 0.0:
            return 0.2 * self.t_end
        return 0.0


def _req_obj(obj: dict[str, Any], key: str, ctx: str) -> dict[str, Any]:
    val = obj.get(key)
    if not isinstance(val, dict):
        raise ValueError(f"{ctx}.{key} must be a JSON object")
    return val


def _req_str(obj: dict[str, Any], key: str, ctx: str) -> str:
    val = obj.get(key)
    if not isinstance(val, str):
        raise ValueError(f"{ctx}.{key} must be a string")
    return val


def _opt_str(obj: dict[str, Any], key: str, ctx: str) -> str | None:
    if key not in obj or obj[key] is None:
        return None
    val = obj[key]
    if not isinstance(val, str):
        raise ValueError(f"{ctx}.{key} must be a string or null")
    return val


_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_U64_LIMIT = 1 << 64


def _req_nonneg_int(obj: dict[str, Any], key: str, ctx: str) -> int:
    val = obj.get(key)
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"{ctx}.{key} must be a non-negative integer")
    return val


def _req_nonempty_str(obj: dict[str, Any], key: str, ctx: str) -> str:
    val = _req_str(obj, key, ctx)
    if not val.strip():
        raise ValueError(f"{ctx}.{key} must be non-empty")
    return val


def _opt_nonempty_str(obj: dict[str, Any], key: str, ctx: str) -> str | None:
    val = _opt_str(obj, key, ctx)
    if val is not None and not val.strip():
        raise ValueError(f"{ctx}.{key} must be non-empty when present")
    return val


def _check_sha256(val: str, label: str) -> str:
    if len(val) != 64 or any(ch not in _HEX_DIGITS for ch in val):
        raise ValueError(f"{label} must be a 64-character hexadecimal SHA-256 digest")
    return val


def _req_u64(obj: dict[str, Any], key: str, ctx: str) -> int:
    val = _req_nonneg_int(obj, key, ctx)
    if val >= _U64_LIMIT:
        raise ValueError(f"{ctx}.{key} must be < 2**64")
    return val


def _reject_non_finite_json(token: str) -> NoReturn:
    raise ValueError(f"non-finite JSON constant {token!r} is not allowed")


def _req_float(obj: dict[str, Any], key: str, ctx: str) -> float:
    val = obj.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{ctx}.{key} must be a number")
    parsed = float(val)
    if not math.isfinite(parsed):
        raise ValueError(f"{ctx}.{key} must be finite")
    return parsed


@dataclass(frozen=True, slots=True)
class RngPolicy:
    """Deterministic RNG algorithm, base seed, and 256-bit key domain-separation policy."""

    algorithm: str
    base_seed: int
    stream_policy: str


@dataclass(frozen=True, slots=True)
class ManifestConditions:
    """Supercell dimensions, lattice constant in metres, temperature in kelvin, and site counts by species."""

    cells: tuple[int, int, int]
    lattice_parameter: float
    temperature_k: float
    composition: Mapping[str, int]

    def __post_init__(self) -> None:
        object.__setattr__(self, "composition", MappingProxyType(dict(self.composition)))


@dataclass(frozen=True, slots=True)
class EstimatorSpec:
    """Trajectory window ``[t_equil, t_end]`` in seconds, sample/replica counts, and pre-run Kawasaki sweeps."""

    fit_method: str
    t_equil: float
    t_end: float
    sample_count: int
    replicas: int
    anneal_sweeps: int


@dataclass(frozen=True, slots=True)
class RunManifest:
    """Provenance record capturing model parameter SHA-256, optional barrier SHA-256, RNG streams, and estimator settings."""

    schema_version: int
    crate_version: str
    git_sha: str
    reproducibility_tier: str
    model_id: str
    params_sha256: str
    barrier_set_sha256: str | None
    parent_checkpoint_sha256: str | None
    catalog_backend: str
    rng: RngPolicy
    conditions: ManifestConditions
    estimator: EstimatorSpec | None
    raw_json: str
    git_dirty: bool | None = None
    build_target: str | None = None

    @classmethod
    def from_json(cls, raw_json: str) -> RunManifest:
        if not isinstance(raw_json, str):
            raise ValueError("manifest input must be a JSON string")
        data = json.loads(raw_json, parse_constant=_reject_non_finite_json)
        if not isinstance(data, dict):
            raise ValueError("manifest JSON root must be an object")
        version = data.get("schema_version")
        if isinstance(version, bool) or not isinstance(version, int):
            raise ValueError("manifest.schema_version must be an integer")
        if version != 1:
            raise ValueError(f"unsupported manifest schema version {version}, expected 1")

        rng_obj = _req_obj(data, "rng", "manifest")
        rng = RngPolicy(
            algorithm=_req_nonempty_str(rng_obj, "algorithm", "rng"),
            base_seed=_req_u64(rng_obj, "base_seed", "rng"),
            stream_policy=_req_nonempty_str(rng_obj, "stream_policy", "rng"),
        )

        cond_obj = _req_obj(data, "conditions", "manifest")
        raw_cells = cond_obj.get("cells")
        if (
            not isinstance(raw_cells, list)
            or len(raw_cells) != 3
            or any(
                isinstance(c, bool) or not isinstance(c, int) or c <= 0 or c >= _U64_LIMIT
                for c in raw_cells
            )
        ):
            raise ValueError("conditions.cells must be a 3-element positive integer list")
        lattice_parameter = _req_float(cond_obj, "lattice_parameter", "conditions")
        if lattice_parameter <= 0.0:
            raise ValueError("conditions.lattice_parameter must be positive")
        temperature_k = _req_float(cond_obj, "temperature_k", "conditions")
        if temperature_k <= 0.0:
            raise ValueError("conditions.temperature_k must be positive")
        raw_comp = _req_obj(cond_obj, "composition", "conditions")
        if not raw_comp:
            raise ValueError("conditions.composition must contain at least one species")
        comp: dict[str, int] = {}
        for sp, count in raw_comp.items():
            if (
                not isinstance(sp, str)
                or not sp.strip()
                or isinstance(count, bool)
                or not isinstance(count, int)
                or count < 0
                or count >= _U64_LIMIT
            ):
                raise ValueError(
                    "conditions.composition must map non-empty species names to non-negative integers"
                )
            comp[sp] = count
        conditions = ManifestConditions(
            cells=(raw_cells[0], raw_cells[1], raw_cells[2]),
            lattice_parameter=lattice_parameter,
            temperature_k=temperature_k,
            composition=MappingProxyType(comp),
        )

        est_raw = data.get("estimator")
        if est_raw is None:
            estimator = None
        elif isinstance(est_raw, dict):
            fit_method = _req_str(est_raw, "fit_method", "estimator")
            if fit_method == "windowed_ols":
                min_samples = 2
            elif fit_method == "origin_slope":
                min_samples = 1
            else:
                raise ValueError(
                    'estimator.fit_method must be "windowed_ols" or "origin_slope"'
                )
            t_equil = _req_float(est_raw, "t_equil", "estimator")
            if t_equil < 0.0:
                raise ValueError("estimator.t_equil must be non-negative")
            t_end = _req_float(est_raw, "t_end", "estimator")
            if t_end <= t_equil:
                raise ValueError("estimator.t_end must be strictly greater than t_equil")
            sample_count = _req_u64(est_raw, "sample_count", "estimator")
            if sample_count < min_samples:
                raise ValueError(f"estimator.sample_count must be at least {min_samples}")
            replicas = _req_u64(est_raw, "replicas", "estimator")
            if replicas < 1:
                raise ValueError("estimator.replicas must be at least 1")
            estimator = EstimatorSpec(
                fit_method=fit_method,
                t_equil=t_equil,
                t_end=t_end,
                sample_count=sample_count,
                replicas=replicas,
                anneal_sweeps=_req_u64(est_raw, "anneal_sweeps", "estimator"),
            )
        else:
            raise ValueError("manifest.estimator must be a JSON object or null")

        raw_dirty = data.get("git_dirty")
        if raw_dirty is not None and not isinstance(raw_dirty, bool):
            raise ValueError("manifest.git_dirty must be a boolean or null")

        params_sha = _check_sha256(
            _req_str(data, "params_sha256", "manifest"),
            "manifest.params_sha256",
        )
        raw_barrier_sha = _opt_str(data, "barrier_set_sha256", "manifest")
        barrier_sha = (
            _check_sha256(raw_barrier_sha, "manifest.barrier_set_sha256")
            if raw_barrier_sha is not None
            else None
        )
        raw_parent_sha = _opt_str(data, "parent_checkpoint_sha256", "manifest")
        parent_sha = (
            _check_sha256(raw_parent_sha, "manifest.parent_checkpoint_sha256")
            if raw_parent_sha is not None
            else None
        )

        return cls(
            schema_version=version,
            crate_version=_req_nonempty_str(data, "crate_version", "manifest"),
            git_sha=_req_nonempty_str(data, "git_sha", "manifest"),
            reproducibility_tier=_req_nonempty_str(data, "reproducibility_tier", "manifest"),
            model_id=_req_nonempty_str(data, "model_id", "manifest"),
            params_sha256=params_sha,
            barrier_set_sha256=barrier_sha,
            parent_checkpoint_sha256=parent_sha,
            catalog_backend=_req_nonempty_str(data, "catalog_backend", "manifest"),
            rng=rng,
            conditions=conditions,
            estimator=estimator,
            raw_json=raw_json,
            git_dirty=raw_dirty,
            build_target=_opt_nonempty_str(data, "build_target", "manifest"),
        )

    def to_json(self) -> str:
        return self.raw_json


@dataclass(frozen=True, slots=True)
class DiffusionResult:
    """Fe-Cr transport coefficients (``m^2/s``), correlation factor, and provenance manifest.

    ``D_v`` is single-vacancy diffusivity; ``D_Fe``, ``D_Cr``, ``D_all`` are species and all-atom
    tracer diffusivities; ``f`` is the ratio-of-means correlation factor with delete-1 jackknife
    standard error ``f_se`` (Quenouille, J. R. Stat. Soc. B 11, 68 (1949), doi:10.1111/j.2517-6161.1949.tb00023.x; Biometrika 43, 353 (1956), doi:10.1093/biomet/43.3-4.353; Tukey, Ann. Math. Stat. 29, 614 (1958), doi:10.1214/aoms/1177706647),
    and ``D_Cr_over_D_Fe`` (``D_Cr_over_D_Fe_se``) is the paired ratio-of-means tracer diffusivity
    ratio ``mean(D_Cr) / mean(D_Fe)`` with delete-1 jackknife standard error.
    ``Lambda`` (``Lambda_se``) is the 2x2 symmetric collective Onsager transport matrix ordered
    ``(Fe, Cr)`` (``L k_B T Omega / c_v``, ``m^2/s``). ``window_drift_ratio`` is the normalized
    first- vs second-half slope difference across the sampling window, ``mean_final_sro_alpha1``
    is the mean final Warren–Cowley 1NN short-range order (``None`` when ``anneal.sweeps == 0``),
    and ``barrier_floor_activations`` (``barrier_floor_evaluations``) counts candidate barrier
    evaluations where ``E_saddle - E_initial < max(0, dE)`` during neighbor enumeration.
    """

    D_v: float
    D_v_se: float
    D_Fe: float
    D_Fe_se: float
    D_Cr: float
    D_Cr_se: float
    D_all: float
    D_all_se: float
    f: float
    f_se: float
    D_Cr_over_D_Fe: float
    D_Cr_over_D_Fe_se: float
    Lambda: npt.NDArray[np.float64]
    Lambda_se: npt.NDArray[np.float64]
    mean_jumps: float
    window_drift_ratio: float
    barrier_floor_activations: int
    mean_final_sro_alpha1: float | None
    manifest: RunManifest

    @property
    def barrier_floor_evaluations(self) -> int:
        """Candidate barrier evaluations where ``raw < max(0, dE)`` across neighbor enumeration (alias of ``barrier_floor_activations``, not executed jumps)."""
        return self.barrier_floor_activations

    def to_dict(self) -> dict[str, float | int | None | npt.NDArray[np.float64]]:
        return {
            "D_v": self.D_v,
            "D_v_se": self.D_v_se,
            "D_Fe": self.D_Fe,
            "D_Fe_se": self.D_Fe_se,
            "D_Cr": self.D_Cr,
            "D_Cr_se": self.D_Cr_se,
            "D_all": self.D_all,
            "D_all_se": self.D_all_se,
            "f": self.f,
            "f_se": self.f_se,
            "D_Cr_over_D_Fe": self.D_Cr_over_D_Fe,
            "D_Cr_over_D_Fe_se": self.D_Cr_over_D_Fe_se,
            "Lambda": self.Lambda.copy(),
            "Lambda_se": self.Lambda_se.copy(),
            "mean_jumps": self.mean_jumps,
            "window_drift_ratio": self.window_drift_ratio,
            "barrier_floor_activations": self.barrier_floor_activations,
            "mean_final_sro_alpha1": self.mean_final_sro_alpha1,
        }


@dataclass(frozen=True, slots=True)
class AnnealResult:
    """Kawasaki equilibration energy trajectory (eV), Warren–Cowley 1NN ``alpha_1`` trajectory (Cowley, Phys. Rev. 77, 669 (1950), doi:10.1103/PhysRev.77.669; Warren, 1969), and diagnostics."""

    energy: npt.NDArray[np.float64]
    sro_alpha1: npt.NDArray[np.float64]
    attempts: int
    accepted: int
    acceptance_rate: float
    final_sro_alpha1: float
    tail_energy_drift_ev: float


def _coerce_pair_matrix(pair_energies_ev: npt.ArrayLike | None) -> list[list[float]] | None:
    if pair_energies_ev is None:
        return None
    arr = np.asarray(pair_energies_ev, dtype=np.float64)
    if arr.shape != (3, 3):
        raise ValueError(f"pair_energies_ev must have shape (3, 3), got {arr.shape}")
    return arr.tolist()


def _unpack_energetics(config: EnergeticsConfig) -> dict[str, Any]:
    if isinstance(config, PairEnergeticsConfig):
        return {
            "energetics": "pair",
            "attempt_frequency": config.attempt_frequency_hz,
            "pair_energies_ev": _coerce_pair_matrix(config.pair_energies_ev),
            "kra_ev": config.kra_ev,
        }
    if isinstance(config, Martinez2012Config):
        return {
            "energetics": "martinez2012",
            "barrier_policy": config.barrier_policy,
            "attempt_frequencies_hz": config.attempt_frequencies_hz,
            "saddle_shift_ev": config.saddle_shift_ev,
        }
    if isinstance(config, BarrierTableConfig):
        return {
            "energetics": "tabulated",
            "barrier_set_json": config.barrier_set_json,
        }
    raise TypeError(f"unsupported energetics config: {type(config)!r}")


def _bytes_to_f64_array(buf: bytes) -> npt.NDArray[np.float64]:
    return np.frombuffer(buf, dtype=np.float64).copy()


def _symmetric_2x2(v: list[float]) -> npt.NDArray[np.float64]:
    return np.array([[v[0], v[1]], [v[1], v[2]]], dtype=np.float64)


def _decode_diffusion_result(
    raw: tuple[
        list[float],
        list[float],
        list[float],
        float,
        float,
        int,
        float | None,
        str,
    ],
) -> DiffusionResult:
    (
        scalars,
        lam,
        lam_se,
        mean_jumps,
        window_drift_ratio,
        floor_activations,
        mean_final_sro,
        manifest_json,
    ) = raw
    return DiffusionResult(
        D_v=scalars[0],
        D_v_se=scalars[1],
        D_Fe=scalars[2],
        D_Fe_se=scalars[3],
        D_Cr=scalars[4],
        D_Cr_se=scalars[5],
        D_all=scalars[6],
        D_all_se=scalars[7],
        f=scalars[8],
        f_se=scalars[9],
        D_Cr_over_D_Fe=scalars[10],
        D_Cr_over_D_Fe_se=scalars[11],
        Lambda=_symmetric_2x2(lam),
        Lambda_se=_symmetric_2x2(lam_se),
        mean_jumps=mean_jumps,
        window_drift_ratio=window_drift_ratio,
        barrier_floor_activations=floor_activations,
        mean_final_sro_alpha1=mean_final_sro,
        manifest=RunManifest.from_json(manifest_json),
    )


def jump_rate(
    attempt_frequency: float,
    migration_energy_ev: float,
    temperature_k: float,
) -> float:
    """Compute Arrhenius rate ``nu * exp(-E_m / (k_B T))`` in ``s^-1``."""
    return _okrates.jump_rate(attempt_frequency, migration_energy_ev, temperature_k)


def vacancy_trajectory(
    *,
    cells: tuple[int, int, int],
    jump_rate: float,
    lattice_parameter_m: float,
    seed: int,
    steps: int,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Run a BCC single-vacancy trajectory and return ``(times_s, squared_displacements_m2)``."""
    times, squared = _okrates.vacancy_trajectory(
        cells=cells,
        jump_rate=jump_rate,
        lattice_parameter_m=lattice_parameter_m,
        seed=seed,
        steps=steps,
    )
    return _bytes_to_f64_array(times), _bytes_to_f64_array(squared)


def fecr_illustrative_energetics() -> IllustrativeEnergeticsDict:
    """Return round illustrative Fe–Cr pair energies (3x3 eV array) and ``(kra_fe, kra_cr)`` in eV."""
    pair, kra_fe, kra_cr = _okrates.fecr_illustrative_energetics()
    return {
        "pair_energies_ev": np.array(pair, dtype=np.float64),
        "kra_ev": (kra_fe, kra_cr),
    }


def run_fecr_diffusion(
    *,
    lattice: LatticeConfig,
    energetics: EnergeticsConfig,
    cr_count: int,
    temperature_k: float,
    sampling: SamplingConfig,
    runs: int,
    seed: int,
    anneal: AnnealConfig = AnnealConfig(),
) -> DiffusionResult:
    """Run an ensemble Fe–Cr diffusion calculation and return transport coefficients in ``m^2/s``.

    Choose ``Martinez2012Config`` for published Fe–Cr energetics, ``BarrierTableConfig`` for
    validated/imported NEB tables, or ``PairEnergeticsConfig`` for simple 1NN pair-bond models
    (``temperature_k`` in K, ``lattice.lattice_parameter_m`` in m, ``sampling.t_end`` in s).
    ``SamplingConfig`` defaults to ``fit_method="windowed_ols"`` with ``t_equil = 0.2 * t_end``,
    whereas the keyword wrapper ``fecr_diffusion`` defaults to ``"origin_slope"`` and ``t_equil=0.0``.
    """
    kwargs = _unpack_energetics(energetics)
    raw = _okrates.run_fecr_transport(
        cells=lattice.cells,
        cr_count=cr_count,
        temperature_k=temperature_k,
        t_equil=sampling.resolved_t_equil(),
        t_end=sampling.t_end,
        sample_count=sampling.sample_count,
        fit_method=sampling.fit_method,
        max_steps=sampling.max_steps,
        lattice_parameter_m=lattice.lattice_parameter_m,
        seed=seed,
        runs=runs,
        anneal_sweeps=anneal.sweeps,
        **kwargs,
    )
    return _decode_diffusion_result(raw)


def run_anneal(
    *,
    cells: tuple[int, int, int],
    energetics: EnergeticsConfig,
    cr_count: int,
    temperature_k: float,
    sweeps: int,
    seed: int,
) -> AnnealResult:
    """Run Kawasaki Fe↔Cr Metropolis equilibration (Kawasaki, Phys. Rev. 145, 224 (1966), doi:10.1103/PhysRev.145.224; Metropolis et al., J. Chem. Phys. 21, 1087 (1953), doi:10.1063/1.1699114) and return energy, 1NN SRO ``alpha_1``, and diagnostics."""
    kwargs = _unpack_energetics(energetics)
    (
        energy,
        sro_alpha1,
        attempts,
        accepted,
        acceptance_rate,
        final_sro_alpha1,
        tail_energy_drift_ev,
    ) = _okrates.run_kawasaki_anneal(
        cells=cells,
        cr_count=cr_count,
        temperature_k=temperature_k,
        sweeps=sweeps,
        seed=seed,
        **kwargs,
    )
    return AnnealResult(
        energy=_bytes_to_f64_array(energy),
        sro_alpha1=_bytes_to_f64_array(sro_alpha1),
        attempts=attempts,
        accepted=accepted,
        acceptance_rate=acceptance_rate,
        final_sro_alpha1=final_sro_alpha1,
        tail_energy_drift_ev=tail_energy_drift_ev,
    )


def validate_barrier_set(
    barrier_set_json: str,
    *,
    temperature_k: float | None = None,
) -> str:
    """Validate a ``BarrierSet`` JSON document and return its canonical SHA-256 hex digest."""
    return _okrates.validate_barrier_set_json(
        barrier_set_json,
        temperature_k=temperature_k,
    )


def import_pymatgen_vasp_barriers(payload_json: str) -> BarrierTableConfig:
    """Convert pymatgen/atomate2 VASP NEB JSON into a validated ``BarrierTableConfig``."""
    return BarrierTableConfig(
        barrier_set_json=_okrates.import_pymatgen_vasp_barriers_json(payload_json)
    )


def import_aiida_qe_barriers(payload_json: str) -> BarrierTableConfig:
    """Convert AiiDA-QuantumESPRESSO NEB JSON into a validated ``BarrierTableConfig``."""
    return BarrierTableConfig(
        barrier_set_json=_okrates.import_aiida_qe_barriers_json(payload_json)
    )


def fecr_martinez_sensitivity(
    temperature_k: float,
    cr_count: int,
    replicas: int,
    jumps: float,
    delta_scale: float = 1.0,
    seed_base: int = 8_000_000,
    theta: str = "all",
    horizon: Literal["seconds", "jumps"] = "seconds",
) -> dict[str, dict[str, Any]]:
    """Central finite-difference ``d ln R / d theta`` of the Martínez 2012 tracer diffusivities.

    Binding of the Rust ``fecr_martinez_fd`` module using the R-0008 setup: ``6x6x6`` BCC
    cells (432 sites, one vacancy), ``200`` pre-run Kawasaki anneal sweeps, ``20`` samples
    with ``origin_slope`` from ``t = 0`` at unit lattice parameter ``a = 1``, and common
    random numbers (``+`` and ``-`` runs share replica seeds starting at ``seed_base``).

    ``theta`` is ``"all"`` or comma-separated unique indices ``0`` to ``5`` into
    ``(DH0_FE, DH2_CR, DH0_CR, DH2_FE, ln_nu_Fe, ln_nu_Cr)``. The four migration enthalpies
    ``DH*`` are in ``eV`` (derivatives in ``eV^-1``) with base step ``0.05`` eV, and
    ``ln_nu_Fe``, ``ln_nu_Cr`` are dimensionless log attempt frequencies (``nu`` in ``s^-1``,
    derivatives dimensionless) with base step ``0.5``; ``delta_scale`` multiplies these base
    steps. ``horizon="seconds"`` ends every run at ``jumps / (8 * Gamma0(M12))`` seconds using
    the unshifted Martínez 2012 pure-Fe jump rate ``Gamma0``, whereas ``horizon="jumps"`` ends
    each shifted run at ``jumps / (8 * Gamma0(theta_shifted))`` seconds (fixed nominal jump
    count per parameter set).

    Returns, per selected theta name,
    ``{"delta", "floored_plus", "floored_minus", "observables": {name: {"value", "se"}}}``
    for ``name`` in ``("D_Fe", "D_Cr", "D_Cr/D_Fe")``, where ``se`` is a paired delete-1
    jackknife standard error over replicas.
    """
    return _okrates.fecr_martinez_sensitivity(
        temperature_k,
        cr_count,
        replicas,
        jumps,
        delta_scale,
        seed_base,
        theta,
        horizon,
    )


def first_order_variance(
    j: npt.ArrayLike,
    sigma: npt.ArrayLike,
    j_cov: npt.ArrayLike,
) -> tuple[float, float]:
    """Return ``(J^T Sigma J, tr(Sigma Cov(J_hat)))`` from the Rust ``uncertainty::first_order``.

    ``j`` has non-empty shape ``(p,)`` (``p >= 1``); ``sigma`` (symmetric positive
    semi-definite) and ``j_cov`` have shape ``(p, p)``, with all entries finite.
    Raises ``ValueError`` on empty/non-finite inputs, a shape mismatch, or a non-symmetric
    or non-positive-semidefinite ``sigma``.
    """
    j_arr = np.asarray(j, dtype=np.float64)
    sigma_arr = np.asarray(sigma, dtype=np.float64)
    cov_arr = np.asarray(j_cov, dtype=np.float64)
    if j_arr.ndim != 1 or sigma_arr.ndim != 2 or cov_arr.ndim != 2:
        raise ValueError("j must be 1-D and sigma, j_cov 2-D")
    return _okrates.first_order_variance(
        j_arr.tolist(), sigma_arr.tolist(), cov_arr.tolist()
    )


def fecr_diffusion(
    *,
    cells: tuple[int, int, int],
    cr_count: int,
    temperature_k: float,
    attempt_frequency: float | None = None,
    t_end: float,
    k_count: int,
    lattice_parameter_m: float,
    seed: int,
    runs: int,
    anneal_sweeps: int = 0,
    pair_energies_ev: npt.ArrayLike | None = None,
    kra_ev: tuple[float, float] | None = None,
    energetics: EnergeticsName = "illustrative",
    t_equil: float = 0.0,
    fit_method: FitMethodName = "origin_slope",
    max_steps: int | None = None,
    barrier_policy: BarrierPolicyName = "symmetric_floor",
    attempt_frequencies_hz: tuple[float, float] | None = None,
    saddle_shift_ev: float = 0.0,
    barrier_set_json: str | None = None,
) -> dict[str, float | int | None | npt.NDArray[np.float64]]:
    """Keyword convenience wrapper returning Fe–Cr transport observables as a dictionary.

    Defaults to ``fit_method="origin_slope"`` and ``t_equil=0.0``, unlike ``run_fecr_diffusion`` /
    ``SamplingConfig`` which default to ``"windowed_ols"`` with ``t_equil = 0.2 * t_end``.
    """
    pair = _coerce_pair_matrix(pair_energies_ev)
    raw = _okrates.run_fecr_transport(
        cells=cells,
        cr_count=cr_count,
        temperature_k=temperature_k,
        t_equil=t_equil,
        t_end=t_end,
        sample_count=k_count,
        fit_method=fit_method,
        max_steps=max_steps,
        lattice_parameter_m=lattice_parameter_m,
        seed=seed,
        runs=runs,
        anneal_sweeps=anneal_sweeps,
        energetics=energetics,
        attempt_frequency=attempt_frequency,
        pair_energies_ev=pair,
        kra_ev=kra_ev,
        barrier_policy=barrier_policy,
        attempt_frequencies_hz=attempt_frequencies_hz,
        saddle_shift_ev=saddle_shift_ev,
        barrier_set_json=barrier_set_json,
    )
    return _decode_diffusion_result(raw).to_dict()


__all__ = [
    "AnnealConfig",
    "AnnealResult",
    "BarrierPolicyName",
    "BarrierTableConfig",
    "DiffusionResult",
    "EnergeticsConfig",
    "EnergeticsName",
    "EstimatorSpec",
    "FitMethodName",
    "IllustrativeEnergeticsDict",
    "LatticeConfig",
    "ManifestConditions",
    "Martinez2012Config",
    "PairEnergeticsConfig",
    "RngPolicy",
    "RunManifest",
    "SamplingConfig",
    "fecr_diffusion",
    "fecr_illustrative_energetics",
    "fecr_martinez_sensitivity",
    "first_order_variance",
    "import_aiida_qe_barriers",
    "import_pymatgen_vasp_barriers",
    "jump_rate",
    "run_anneal",
    "run_fecr_diffusion",
    "vacancy_trajectory",
    "validate_barrier_set",
]
