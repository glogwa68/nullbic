"""Public Python API for nullbic — symbolic regression with auto-falsification."""
from __future__ import annotations

import ctypes
import json
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Union

from ._bindings import _take_string, lib

_lib = lib()


class Verdict(IntEnum):
    """Falsification verdict assigned to every discovery run."""

    NOISE = 0
    """Doesn't meaningfully beat F=const or F=linear baselines. Don't trust the formula."""

    WEAK = 1
    """Beats F=const but not F=linear. The formula adds non-linearity worth a marginal look."""

    STRONG = 2
    """Beats F=const AND F=linear by ≥10 BIC AND > 2σ below the shuffled-target distribution."""


@dataclass
class DiscoverReport:
    """One symbolic-regression run with full auto-falsification context."""

    formula: str
    verdict: Verdict
    bic: float
    mse_train: float
    mse_test: float
    delta_bic_const: float
    delta_bic_linear: float
    z_vs_shuffled: float
    n_train: int = 0
    n_test: int = 0
    wall_clock_ms: int = 0
    raw_json: str = ""

    def is_real_signal(self) -> bool:
        """True iff the verdict is STRONG."""
        return self.verdict == Verdict.STRONG

    def summary(self) -> str:
        """Compact one-block textual summary."""
        return (
            f"formula : {self.formula}\n"
            f"verdict : {self.verdict.name}\n"
            f"MSE     : train={self.mse_train:.6g}  test={self.mse_test:.6g}\n"
            f"BIC     : {self.bic:.2f}\n"
            f"ΔBIC    : vs const = {self.delta_bic_const:+.2f}   "
            f"vs linear = {self.delta_bic_linear:+.2f}   "
            f"z vs shuffled = {self.z_vs_shuffled:+.2f}"
        )

    def __str__(self) -> str:
        return self.summary()


@dataclass
class DiscoverConfig:
    """Knobs for the GA. Defaults are sensible for ≤10k-row tabular data."""

    n_generations: int = 40
    pop_size: int = 200
    max_depth: int = 4
    seed: int = 42
    test_frac: float = 0.2


# ---------------------------------------------------------------------------
# Dataset wrapper
# ---------------------------------------------------------------------------

class Dataset:
    """Rust-backed tabular dataset. Use the `from_*` constructors."""

    def __init__(self, target_name: str):
        ptr = _lib.nullbic_dataset_new(target_name.encode("utf-8"))
        if not ptr:
            raise MemoryError("nullbic_dataset_new returned NULL")
        self._ptr = ctypes.c_void_p(ptr)
        self._target_name = target_name
        self._feature_names: list[str] = []

    def add_feature(self, name: str) -> None:
        """Register a feature name. Must be called for every column before `push_row`."""
        rc = _lib.nullbic_dataset_add_feature(self._ptr, name.encode("utf-8"))
        if rc != 0:
            raise ValueError(f"could not add feature '{name}'")
        self._feature_names.append(name)

    def push_row(self, features: Sequence[float], target: float) -> None:
        """Push one row. `features` order must match `add_feature` order."""
        if len(features) != len(self._feature_names):
            raise ValueError(
                f"row has {len(features)} features, expected {len(self._feature_names)}"
            )
        arr = (ctypes.c_double * len(features))(*features)
        rc = _lib.nullbic_dataset_push_row(self._ptr, arr, float(target))
        if rc != 0:
            raise ValueError("nullbic_dataset_push_row failed")

    @property
    def n_rows(self) -> int:
        return int(_lib.nullbic_dataset_n_rows(self._ptr))

    @property
    def feature_names(self) -> list[str]:
        return list(self._feature_names)

    @property
    def target_name(self) -> str:
        return self._target_name

    def __len__(self) -> int:
        return self.n_rows

    def __repr__(self) -> str:
        return (
            f"Dataset(target={self._target_name!r}, n={self.n_rows}, "
            f"features={self._feature_names})"
        )

    # ------- constructors -------

    @classmethod
    def from_records(
        cls,
        records: Iterable[Mapping[str, Any]],
        target: str,
        feature_names: Optional[Sequence[str]] = None,
    ) -> "Dataset":
        """Build from an iterable of dicts. Non-numeric values are dropped."""
        recs = list(records)
        if not recs:
            raise ValueError("empty records")
        if feature_names is None:
            keys = list(recs[0].keys())
            feature_names = [k for k in keys if k != target]
        ds = cls(target)
        for f in feature_names:
            ds.add_feature(f)
        n_rejected = 0
        for r in recs:
            try:
                t = float(r[target])
                row = [float(r.get(f, 0.0)) for f in feature_names]
            except (TypeError, ValueError, KeyError):
                n_rejected += 1
                continue
            ds.push_row(row, t)
        if ds.n_rows == 0:
            raise ValueError(f"all {n_rejected} rows rejected (non-numeric data?)")
        return ds

    @classmethod
    def from_pandas(cls, df: "pandas.DataFrame", target: str) -> "Dataset":
        """Build from a pandas DataFrame. Non-numeric columns are skipped."""
        try:
            import pandas as pd  # noqa: F401
        except ImportError as e:
            raise ImportError("pandas is not installed; `pip install nullbic[pandas]`") from e
        if target not in df.columns:
            raise ValueError(f"target column '{target}' not in DataFrame")
        numeric = df.select_dtypes(include="number").copy()
        if target not in numeric.columns:
            raise ValueError(f"target column '{target}' is not numeric")
        features = [c for c in numeric.columns if c != target]
        ds = cls(target)
        for f in features:
            ds.add_feature(f)
        for _, row in numeric.iterrows():
            ds.push_row([float(row[f]) for f in features], float(row[target]))
        return ds

    @classmethod
    def from_csv(cls, path: Union[str, Path], target: str) -> "Dataset":
        """Build from a CSV file. First row must be the header."""
        path = Path(path)
        try:
            import pandas as pd
            df = pd.read_csv(path)
            return cls.from_pandas(df, target)
        except ImportError:
            pass
        # Fallback: stdlib csv
        import csv as _csv

        with open(path, newline="") as fh:
            reader = _csv.DictReader(fh)
            rows = list(reader)
        # Coerce numeric where possible
        def coerce(v):
            try:
                return float(v)
            except (TypeError, ValueError):
                return None
        clean = []
        for r in rows:
            r2 = {k: coerce(v) for k, v in r.items()}
            if r2.get(target) is not None:
                clean.append({k: (v if v is not None else 0.0) for k, v in r2.items()})
        feature_names = [k for k in clean[0].keys() if k != target] if clean else []
        return cls.from_records(clean, target, feature_names)

    # ------- cleanup -------

    def close(self) -> None:
        if getattr(self, "_ptr", None):
            _lib.nullbic_dataset_free(self._ptr)
            self._ptr = ctypes.c_void_p(0)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        self.close()


# ---------------------------------------------------------------------------
# Discover
# ---------------------------------------------------------------------------

def discover(
    dataset: Dataset,
    config: Optional[DiscoverConfig] = None,
    **kwargs: Any,
) -> DiscoverReport:
    """Run symbolic regression with auto-falsification.

    Parameters
    ----------
    dataset : Dataset
        The data to fit.
    config : DiscoverConfig, optional
        GA configuration. If None, defaults are used (40 gens, 200 pop, depth 4).
    **kwargs
        Override any DiscoverConfig field inline (`seed=7`, `n_generations=100`, etc.).

    Returns
    -------
    DiscoverReport
        Includes formula, verdict, BIC, and all baseline ΔBIC values.
    """
    cfg = config or DiscoverConfig()
    for k, v in kwargs.items():
        if not hasattr(cfg, k):
            raise TypeError(f"unknown config field: {k}")
        setattr(cfg, k, v)

    rep_ptr = _lib.nullbic_discover(
        dataset._ptr,
        ctypes.c_uint(cfg.n_generations),
        ctypes.c_size_t(cfg.pop_size),
        ctypes.c_uint(cfg.max_depth),
        ctypes.c_uint64(cfg.seed),
        ctypes.c_double(cfg.test_frac),
    )
    if not rep_ptr:
        raise RuntimeError("nullbic_discover returned NULL")
    rep_ptr = ctypes.c_void_p(rep_ptr)

    try:
        formula = _take_string(_lib.nullbic_report_formula(rep_ptr))
        raw_json = _take_string(_lib.nullbic_report_json(rep_ptr))
        verdict = Verdict(_lib.nullbic_report_verdict(rep_ptr))
        bic = _lib.nullbic_report_bic(rep_ptr)
        mse_tr = _lib.nullbic_report_mse_train(rep_ptr)
        mse_te = _lib.nullbic_report_mse_test(rep_ptr)
        d_const = _lib.nullbic_report_delta_bic_const(rep_ptr)
        d_lin = _lib.nullbic_report_delta_bic_linear(rep_ptr)
        z_sh = _lib.nullbic_report_z_vs_shuffled(rep_ptr)

        n_train = n_test = wall = 0
        if raw_json:
            try:
                obj = json.loads(raw_json)
                n_train = int(obj.get("n_train", 0))
                n_test = int(obj.get("n_test", 0))
                wall = int(obj.get("wall_clock_ms", 0))
            except json.JSONDecodeError:
                pass

        return DiscoverReport(
            formula=formula,
            verdict=verdict,
            bic=bic,
            mse_train=mse_tr,
            mse_test=mse_te,
            delta_bic_const=d_const,
            delta_bic_linear=d_lin,
            z_vs_shuffled=z_sh,
            n_train=n_train,
            n_test=n_test,
            wall_clock_ms=wall,
            raw_json=raw_json,
        )
    finally:
        _lib.nullbic_report_free(rep_ptr)


__all__ = ["Dataset", "DiscoverConfig", "DiscoverReport", "Verdict", "discover"]
