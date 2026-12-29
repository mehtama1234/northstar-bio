"""NorthStar-Bio v1.0.0 — Zero-dependency Python ctypes SDK."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path


class _FBAWildtypeResult(ctypes.Structure):
    _fields_ = [
        ("wildtype_growth", ctypes.c_double),
        ("duality_gap", ctypes.c_double),
        ("max_mass_residual", ctypes.c_double),
        ("num_metabolites", ctypes.c_int32),
        ("num_reactions", ctypes.c_int32),
        ("oracle_pass", ctypes.c_int32),
    ]


class _FBAKnockoutResult(ctypes.Structure):
    _fields_ = [
        ("wildtype_growth", ctypes.c_double),
        ("elapsed_ms", ctypes.c_double),
        ("total_reactions", ctypes.c_int32),
        ("essential_count", ctypes.c_int32),
        ("non_essential_count", ctypes.c_int32),
        ("oracle_pass_count", ctypes.c_int32),
        ("all_oracle_pass", ctypes.c_int32),
    ]


class _PKPDResult(ctypes.Structure):
    _fields_ = [
        ("optimal_dose_mg", ctypes.c_double),
        ("optimal_interval_h", ctypes.c_double),
        ("nominal_c_max", ctypes.c_double),
        ("nominal_trough_c_min", ctypes.c_double),
        ("nominal_titw", ctypes.c_double),
        ("population_mean_titw", ctypes.c_double),
        ("rk4_measured_order", ctypes.c_double),
        ("population_size", ctypes.c_int32),
        ("toxicity_violations", ctypes.c_int32),
        ("oracle_pass", ctypes.c_int32),
        ("rk4_pass", ctypes.c_int32),
    ]


class _FoldResult(ctypes.Structure):
    _fields_ = [
        ("initial_energy", ctypes.c_double),
        ("final_energy", ctypes.c_double),
        ("initial_rg", ctypes.c_double),
        ("final_rg", ctypes.c_double),
        ("max_force_err", ctypes.c_double),
        ("max_fd_err", ctypes.c_double),
        ("elapsed_ms", ctypes.c_double),
        ("chain_length", ctypes.c_int32),
        ("oracle_pass", ctypes.c_int32),
    ]


@dataclass(frozen=True)
class FBAWildtypeResult:
    wildtype_growth: float
    duality_gap: float
    max_mass_residual: float
    num_metabolites: int
    num_reactions: int
    oracle_pass: bool


@dataclass(frozen=True)
class FBAKnockoutResult:
    wildtype_growth: float
    elapsed_ms: float
    total_reactions: int
    essential_count: int
    non_essential_count: int
    oracle_pass_count: int
    all_oracle_pass: bool


@dataclass(frozen=True)
class PKPDOptResult:
    optimal_dose_mg: float
    optimal_interval_h: float
    nominal_c_max: float
    nominal_trough_c_min: float
    nominal_titw: float
    population_mean_titw: float
    rk4_measured_order: float
    population_size: int
    toxicity_violations: int
    oracle_pass: bool
    rk4_pass: bool


@dataclass(frozen=True)
class ProteinFoldResult:
    initial_energy: float
    final_energy: float
    initial_rg: float
    final_rg: float
    max_force_err: float
    max_fd_err: float
    elapsed_ms: float
    chain_length: int
    oracle_pass: bool


class NorthStarBio:
    def __init__(self, lib_path: str | Path | None = None) -> None:
        if lib_path is None:
            repo_root = Path(__file__).resolve().parents[2]
            lib_path = repo_root / "lib" / "libnorthstar_bio.so"
        self._lib = ctypes.CDLL(str(lib_path))

        self._lib.ns_bio_version.argtypes = []
        self._lib.ns_bio_version.restype = ctypes.c_char_p

        self._lib.ns_bio_abi_version.argtypes = []
        self._lib.ns_bio_abi_version.restype = ctypes.c_int32

        self._lib.ns_bio_fba_wildtype.argtypes = [ctypes.POINTER(_FBAWildtypeResult)]
        self._lib.ns_bio_fba_wildtype.restype = ctypes.c_int32

        self._lib.ns_bio_fba_knockout_screen.argtypes = [
            ctypes.c_double,
            ctypes.POINTER(_FBAKnockoutResult),
        ]
        self._lib.ns_bio_fba_knockout_screen.restype = ctypes.c_int32

        self._lib.ns_bio_pkpd_optimize.argtypes = [
            ctypes.c_int32,
            ctypes.POINTER(_PKPDResult),
        ]
        self._lib.ns_bio_pkpd_optimize.restype = ctypes.c_int32

        self._lib.ns_bio_fold_protein_32.argtypes = [
            ctypes.c_int32,
            ctypes.POINTER(_FoldResult),
        ]
        self._lib.ns_bio_fold_protein_32.restype = ctypes.c_int32

    def version(self) -> str:
        return self._lib.ns_bio_version().decode("utf-8")

    def abi_version(self) -> int:
        return int(self._lib.ns_bio_abi_version())

    def fba_wildtype(self) -> FBAWildtypeResult:
        raw = _FBAWildtypeResult()
        rc = self._lib.ns_bio_fba_wildtype(ctypes.byref(raw))
        if rc != 0:
            raise RuntimeError(f"ns_bio_fba_wildtype failed with rc={rc}")
        return FBAWildtypeResult(
            wildtype_growth=raw.wildtype_growth,
            duality_gap=raw.duality_gap,
            max_mass_residual=raw.max_mass_residual,
            num_metabolites=raw.num_metabolites,
            num_reactions=raw.num_reactions,
            oracle_pass=bool(raw.oracle_pass),
        )

    def fba_knockout_screen(self, essential_threshold: float = 0.10) -> FBAKnockoutResult:
        raw = _FBAKnockoutResult()
        rc = self._lib.ns_bio_fba_knockout_screen(float(essential_threshold), ctypes.byref(raw))
        if rc != 0:
            raise RuntimeError(f"ns_bio_fba_knockout_screen failed with rc={rc}")
        return FBAKnockoutResult(
            wildtype_growth=raw.wildtype_growth,
            elapsed_ms=raw.elapsed_ms,
            total_reactions=raw.total_reactions,
            essential_count=raw.essential_count,
            non_essential_count=raw.non_essential_count,
            oracle_pass_count=raw.oracle_pass_count,
            all_oracle_pass=bool(raw.all_oracle_pass),
        )

    def pkpd_optimize(self, n_patients: int = 100) -> PKPDOptResult:
        raw = _PKPDResult()
        rc = self._lib.ns_bio_pkpd_optimize(int(n_patients), ctypes.byref(raw))
        if rc != 0:
            raise RuntimeError(f"ns_bio_pkpd_optimize failed with rc={rc}")
        return PKPDOptResult(
            optimal_dose_mg=raw.optimal_dose_mg,
            optimal_interval_h=raw.optimal_interval_h,
            nominal_c_max=raw.nominal_c_max,
            nominal_trough_c_min=raw.nominal_trough_c_min,
            nominal_titw=raw.nominal_titw,
            population_mean_titw=raw.population_mean_titw,
            rk4_measured_order=raw.rk4_measured_order,
            population_size=raw.population_size,
            toxicity_violations=raw.toxicity_violations,
            oracle_pass=bool(raw.oracle_pass),
            rk4_pass=bool(raw.rk4_pass),
        )

    def fold_protein_32(self, n_starts: int = 12) -> ProteinFoldResult:
        raw = _FoldResult()
        rc = self._lib.ns_bio_fold_protein_32(int(n_starts), ctypes.byref(raw))
        if rc != 0:
            raise RuntimeError(f"ns_bio_fold_protein_32 failed with rc={rc}")
        return ProteinFoldResult(
            initial_energy=raw.initial_energy,
            final_energy=raw.final_energy,
            initial_rg=raw.initial_rg,
            final_rg=raw.final_rg,
            max_force_err=raw.max_force_err,
            max_fd_err=raw.max_fd_err,
            elapsed_ms=raw.elapsed_ms,
            chain_length=raw.chain_length,
            oracle_pass=bool(raw.oracle_pass),
        )


__all__ = [
    "NorthStarBio",
    "FBAWildtypeResult",
    "FBAKnockoutResult",
    "PKPDOptResult",
    "ProteinFoldResult",
]
