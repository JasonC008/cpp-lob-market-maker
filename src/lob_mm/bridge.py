"""Zero-copy ctypes bridge into the compiled C++20 `mm_engine` shared library."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from lob_mm.data import PROJECT_ROOT, TickDataset


class CSimConfig(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_int32),
        ("tick_size", ctypes.c_double),
        ("order_qty", ctypes.c_double),
        ("max_inventory", ctypes.c_double),
        ("fixed_half_spread_bps", ctypes.c_double),
        ("gamma", ctypes.c_double),
        ("kappa", ctypes.c_double),
        ("horizon_sec", ctypes.c_double),
        ("min_half_spread_bps", ctypes.c_double),
        ("max_half_spread_bps", ctypes.c_double),
        ("tfi_skew_bps", ctypes.c_double),
        ("toxicity_widen", ctypes.c_double),
        ("tfi_halflife_sec", ctypes.c_double),
        ("vol_halflife_sec", ctypes.c_double),
        ("queue_ahead_qty", ctypes.c_double),
        ("quote_interval_us", ctypes.c_int64),
        ("latency_us", ctypes.c_int64),
        ("maker_fee_bps", ctypes.c_double),
    ]


class CFillRecord(ctypes.Structure):
    _fields_ = [
        ("timestamp_us", ctypes.c_int64),
        ("tick_index", ctypes.c_int32),
        ("side", ctypes.c_int32),
        ("fill_price", ctypes.c_double),
        ("mid_at_fill", ctypes.c_double),
        ("qty", ctypes.c_double),
        ("inventory_after", ctypes.c_double),
        ("tfi_at_fill", ctypes.c_double),
    ]


class CSimSummary(ctypes.Structure):
    _fields_ = [
        ("total_pnl", ctypes.c_double),
        ("gross_pnl", ctypes.c_double),
        ("total_fees", ctypes.c_double),
        ("spread_pnl", ctypes.c_double),
        ("inventory_pnl", ctypes.c_double),
        ("max_drawdown", ctypes.c_double),
        ("mean_abs_inventory", ctypes.c_double),
        ("max_abs_inventory", ctypes.c_double),
        ("volume_traded", ctypes.c_double),
        ("n_fills", ctypes.c_int64),
        ("n_buy_fills", ctypes.c_int64),
        ("n_sell_fills", ctypes.c_int64),
        ("n_quote_updates", ctypes.c_int64),
        ("elapsed_ms", ctypes.c_double),
    ]


@dataclass
class SimulationOutput:
    """Python wrapper around C++20 market-making simulation results."""

    name: str
    summary: dict[str, float]
    fills: pd.DataFrame
    equity_curve: pd.DataFrame
    mids: np.ndarray


def _load_shared_lib() -> ctypes.CDLL:
    build_dir = PROJECT_ROOT / "build"
    candidates = [
        build_dir / "mm_engine.dll",
        build_dir / "libmm_engine.dll",
        build_dir / "libmm_engine.so",
        build_dir / "libmm_engine.dylib",
    ]
    lib_path = next((p for p in candidates if p.exists()), None)
    if lib_path is None:
        raise FileNotFoundError(f"Compiled C++20 library not found in {build_dir}. Build via CMake first.")

    # Ensure MinGW/WinLibs runtime DLLs (libstdc++-6.dll, libgcc_s_seh-1.dll) are discoverable on Windows
    if os.name == "nt":
        for p in os.environ.get("PATH", "").split(os.pathsep):
            if not p:
                continue
            try:
                if (Path(p) / "libstdc++-6.dll").exists():
                    os.add_dll_directory(p)
                    break
            except OSError:
                continue

    lib = ctypes.CDLL(str(lib_path))
    lib.run_mm_simulation_c.argtypes = [
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int64,
        ctypes.POINTER(CSimConfig),
        ctypes.POINTER(CFillRecord),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
        ctypes.POINTER(CSimSummary),
    ]
    lib.run_mm_simulation_c.restype = ctypes.c_int32
    return lib


_LIB_CACHE: ctypes.CDLL | None = None


def get_cpp_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is None:
        _LIB_CACHE = _load_shared_lib()
    return _LIB_CACHE


def run_cpp_simulation(
    dataset: TickDataset,
    cfg: CSimConfig,
    name: str = "sim",
    max_fills: int = 300_000,
    sample_stride: int = 500,
) -> SimulationOutput:
    """Execute the compiled C++20 matching & quoting engine directly on NumPy tick buffers."""
    lib = get_cpp_lib()
    n = len(dataset.timestamps_us)
    max_eq = n // max(sample_stride, 1) + 4

    fills_arr = (CFillRecord * max_fills)()
    out_n_fills = ctypes.c_int64(0)
    eq_ts = np.empty(max_eq, dtype=np.int64)
    eq_pnl = np.empty(max_eq, dtype=np.float64)
    eq_inv = np.empty(max_eq, dtype=np.float64)
    out_n_eq = ctypes.c_int64(0)
    mids = np.empty(n, dtype=np.float64)
    c_summary = CSimSummary()

    rc = lib.run_mm_simulation_c(
        dataset.timestamps_us.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        dataset.prices.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        dataset.qtys.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        dataset.is_buyer_maker.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_int64(n),
        ctypes.byref(cfg),
        fills_arr,
        ctypes.c_int64(max_fills),
        ctypes.byref(out_n_fills),
        eq_ts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        eq_pnl.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        eq_inv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int64(max_eq),
        ctypes.byref(out_n_eq),
        mids.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int64(sample_stride),
        ctypes.byref(c_summary),
    )
    if rc != 0:
        raise RuntimeError(f"C++ mm_engine returned error code {rc}")

    nf = int(out_n_fills.value)
    if nf > 0:
        # Zero-copy structured NumPy view of CFillRecord buffer
        fill_dtype = np.dtype(
            [
                ("timestamp_us", np.int64),
                ("tick_index", np.int32),
                ("side", np.int32),
                ("fill_price", np.float64),
                ("mid_at_fill", np.float64),
                ("qty", np.float64),
                ("inventory_after", np.float64),
                ("tfi_at_fill", np.float64),
            ],
            align=True,
        )
        fills_np = np.frombuffer(fills_arr, dtype=fill_dtype, count=nf).copy()
        fills_df = pd.DataFrame(fills_np)
    else:
        fills_df = pd.DataFrame(
            columns=[
                "timestamp_us", "tick_index", "side", "fill_price",
                "mid_at_fill", "qty", "inventory_after", "tfi_at_fill",
            ]
        )

    neq = int(out_n_eq.value)
    eq_df = pd.DataFrame(
        {
            "timestamp_us": eq_ts[:neq],
            "datetime": pd.to_datetime(eq_ts[:neq], unit="us", utc=True),
            "mtm_pnl": eq_pnl[:neq],
            "inventory": eq_inv[:neq],
        }
    )

    summary = {
        "name": name,
        "total_pnl": float(c_summary.total_pnl),
        "gross_pnl": float(c_summary.gross_pnl),
        "total_fees": float(c_summary.total_fees),
        "spread_pnl": float(c_summary.spread_pnl),
        "inventory_pnl": float(c_summary.inventory_pnl),
        "max_drawdown": float(c_summary.max_drawdown),
        "mean_abs_inventory": float(c_summary.mean_abs_inventory),
        "max_abs_inventory": float(c_summary.max_abs_inventory),
        "volume_traded": float(c_summary.volume_traded),
        "n_fills": int(c_summary.n_fills),
        "n_buy_fills": int(c_summary.n_buy_fills),
        "n_sell_fills": int(c_summary.n_sell_fills),
        "n_quote_updates": int(c_summary.n_quote_updates),
        "elapsed_ms": float(c_summary.elapsed_ms),
        "throughput_mticks_s": float((n / 1e6) / max(c_summary.elapsed_ms / 1000.0, 1e-9)),
    }
    return SimulationOutput(
        name=name,
        summary=summary,
        fills=fills_df,
        equity_curve=eq_df,
        mids=mids,
    )
