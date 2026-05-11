"""ctypes bindings to the nullbic Rust DLL. Private — use `nullbic.core` instead."""
from __future__ import annotations

import ctypes
import os
import platform
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# DLL location
# ---------------------------------------------------------------------------

def _find_dll() -> Path:
    """Locate the bundled DLL/SO/dylib for the current platform."""
    here = Path(__file__).resolve().parent / "_dll"
    candidates = []
    sysname = platform.system()
    if sysname == "Windows":
        candidates = ["nullbic.dll"]
    elif sysname == "Linux":
        candidates = ["libnullbic.so", "nullbic.so"]
    elif sysname == "Darwin":
        candidates = ["libnullbic.dylib", "nullbic.dylib"]
    for c in candidates:
        p = here / c
        if p.exists():
            return p
    raise RuntimeError(
        f"nullbic: no shared library found for {sysname} in {here}. "
        f"Build the Rust crate and copy the artifact into {here}."
    )

_DLL_PATH = _find_dll()
_lib = ctypes.CDLL(str(_DLL_PATH))


# ---------------------------------------------------------------------------
# ctypes signatures
# ---------------------------------------------------------------------------

# Dataset
_lib.nullbic_dataset_new.restype = ctypes.c_void_p
_lib.nullbic_dataset_new.argtypes = [ctypes.c_char_p]

_lib.nullbic_dataset_add_feature.restype = ctypes.c_int
_lib.nullbic_dataset_add_feature.argtypes = [ctypes.c_void_p, ctypes.c_char_p]

_lib.nullbic_dataset_push_row.restype = ctypes.c_int
_lib.nullbic_dataset_push_row.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_double,
]

_lib.nullbic_dataset_n_rows.restype = ctypes.c_size_t
_lib.nullbic_dataset_n_rows.argtypes = [ctypes.c_void_p]

_lib.nullbic_dataset_free.argtypes = [ctypes.c_void_p]

# Discover
_lib.nullbic_discover.restype = ctypes.c_void_p
_lib.nullbic_discover.argtypes = [
    ctypes.c_void_p,
    ctypes.c_uint,
    ctypes.c_size_t,
    ctypes.c_uint,
    ctypes.c_uint64,
    ctypes.c_double,
]

# Report accessors
_lib.nullbic_report_formula.restype = ctypes.c_void_p
_lib.nullbic_report_formula.argtypes = [ctypes.c_void_p]

_lib.nullbic_report_pretty.restype = ctypes.c_void_p
_lib.nullbic_report_pretty.argtypes = [ctypes.c_void_p]

_lib.nullbic_report_json.restype = ctypes.c_void_p
_lib.nullbic_report_json.argtypes = [ctypes.c_void_p]

_lib.nullbic_report_verdict.restype = ctypes.c_int
_lib.nullbic_report_verdict.argtypes = [ctypes.c_void_p]

for fn in (
    "nullbic_report_mse_train",
    "nullbic_report_mse_test",
    "nullbic_report_bic",
    "nullbic_report_delta_bic_const",
    "nullbic_report_delta_bic_linear",
    "nullbic_report_z_vs_shuffled",
):
    f = getattr(_lib, fn)
    f.restype = ctypes.c_double
    f.argtypes = [ctypes.c_void_p]

_lib.nullbic_report_free.argtypes = [ctypes.c_void_p]
_lib.nullbic_string_free.argtypes = [ctypes.c_void_p]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _take_string(ptr: int) -> str:
    """Copy a Rust-allocated C string into a Python str and free the Rust buf."""
    if not ptr:
        return ""
    s = ctypes.string_at(ptr).decode("utf-8", errors="replace")
    _lib.nullbic_string_free(ptr)
    return s


def lib():
    """Return the loaded shared library handle (for advanced/debug use)."""
    return _lib


__all__ = ["lib", "_take_string"]
