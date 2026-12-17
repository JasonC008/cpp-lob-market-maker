"""Binance Vision tick-by-tick aggTrades downloader (Parquet-cached) and live L2 depth snapshots."""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_CACHE_DIR = PROJECT_ROOT / "data_cache"

BINANCE_VISION_AGG_URL = (
    "https://data.binance.vision/data/spot/daily/aggTrades/{symbol}/{symbol}-aggTrades-{date}.zip"
)
BINANCE_DEPTH_URL = "https://api.binance.com/api/v3/depth"


@dataclass
class TickDataset:
    """Contiguous C-ordered tick arrays ready for zero-copy C++20 replay."""

    symbol: str
    dates: list[str]
    timestamps_us: np.ndarray   # int64 microseconds (monotonic non-decreasing)
    prices: np.ndarray          # float64
    qtys: np.ndarray            # float64
    is_buyer_maker: np.ndarray  # uint8 (1 = aggressive SELL hit bid, 0 = aggressive BUY lifted ask)
    tick_size: float


def _normalize_timestamps_to_us(ts: np.ndarray) -> np.ndarray:
    """Normalize Binance timestamps (either 13-digit ms or 16-digit us) cleanly to int64 microseconds."""
    ts = ts.astype(np.int64, copy=False)
    if len(ts) == 0:
        return ts
    med = int(np.median(ts))
    if med < 10**14:
        # Milliseconds -> microseconds
        return ts * 1000
    if med > 10**17:
        # Nanoseconds -> microseconds
        return ts // 1000
    return ts


def download_binance_aggtrades_day(
    symbol: str,
    date_str: str,
    cache_dir: Path = DATA_CACHE_DIR,
) -> pd.DataFrame:
    """Download and cache one day of real Binance spot aggTrades to Parquet."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = cache_dir / f"{symbol.lower()}_aggtrades_{date_str}.parquet"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)

    url = BINANCE_VISION_AGG_URL.format(symbol=symbol.upper(), date=date_str)
    resp = requests.get(url, timeout=45)
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        csv_name = zf.namelist()[0]
        with zf.open(csv_name) as f:
            df = pd.read_csv(
                f,
                header=None,
                names=[
                    "agg_id",
                    "price",
                    "qty",
                    "first_trade_id",
                    "last_trade_id",
                    "timestamp",
                    "is_buyer_maker",
                    "is_best_match",
                ],
                usecols=["timestamp", "price", "qty", "is_buyer_maker"],
            )

    # Guard against occasional header row in newer Binance Vision files
    if str(df["price"].iloc[0]).lower() == "price":
        df = df.iloc[1:].reset_index(drop=True)

    df["timestamp_us"] = _normalize_timestamps_to_us(pd.to_numeric(df["timestamp"]).to_numpy())
    df["price"] = pd.to_numeric(df["price"], errors="coerce").astype(np.float64)
    df["qty"] = pd.to_numeric(df["qty"], errors="coerce").astype(np.float64)
    ibm = df["is_buyer_maker"]
    if ibm.dtype == object:
        df["is_buyer_maker"] = (ibm.astype(str).str.lower() == "true").astype(np.uint8)
    else:
        df["is_buyer_maker"] = ibm.astype(np.uint8)

    out = df[["timestamp_us", "price", "qty", "is_buyer_maker"]].dropna().sort_values("timestamp_us").reset_index(drop=True)
    out.to_parquet(parquet_path, index=False)
    return out


def load_tick_dataset(
    symbol: str,
    dates: list[str],
    tick_size: float = 0.01,
    cache_dir: Path = DATA_CACHE_DIR,
) -> TickDataset:
    """Load multiple days of real Binance aggTrades into contiguous C-ordered NumPy arrays."""
    frames = [download_binance_aggtrades_day(symbol, d, cache_dir=cache_dir) for d in dates]
    full = pd.concat(frames, ignore_index=True).sort_values("timestamp_us", kind="mergesort")
    return TickDataset(
        symbol=symbol.upper(),
        dates=dates,
        timestamps_us=np.ascontiguousarray(full["timestamp_us"].to_numpy(dtype=np.int64)),
        prices=np.ascontiguousarray(full["price"].to_numpy(dtype=np.float64)),
        qtys=np.ascontiguousarray(full["qty"].to_numpy(dtype=np.float64)),
        is_buyer_maker=np.ascontiguousarray(full["is_buyer_maker"].to_numpy(dtype=np.uint8)),
        tick_size=tick_size,
    )


def fetch_l2_depth_calibration(
    symbol: str,
    n_snapshots: int = 8,
    limit: int = 20,
    cache_dir: Path = DATA_CACHE_DIR,
) -> dict[str, float]:
    """Capture live Binance L2 order-book snapshots to calibrate real BBO depth and spread."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{symbol.lower()}_l2_calibration.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    spreads_bps: list[float] = []
    bbo_qtys: list[float] = []
    top5_qtys: list[float] = []
    imbalances: list[float] = []
    micro_diffs_bps: list[float] = []

    for _ in range(n_snapshots):
        resp = requests.get(
            BINANCE_DEPTH_URL,
            params={"symbol": symbol.upper(), "limit": limit},
            timeout=10,
        )
        resp.raise_for_status()
        book = resp.json()
        bids = np.array([[float(p), float(q)] for p, q in book["bids"]], dtype=float)
        asks = np.array([[float(p), float(q)] for p, q in book["asks"]], dtype=float)
        bb, bq = bids[0, 0], bids[0, 1]
        ba, aq = asks[0, 0], asks[0, 1]
        mid = 0.5 * (bb + ba)
        micro = (bb * aq + ba * bq) / max(bq + aq, 1e-12)
        spreads_bps.append((ba - bb) / mid * 10_000.0)
        bbo_qtys.append(0.5 * (bq + aq))
        top5_qtys.append(0.5 * (bids[:5, 1].sum() + asks[:5, 1].sum()))
        imbalances.append((bq - aq) / max(bq + aq, 1e-12))
        micro_diffs_bps.append((micro - mid) / mid * 10_000.0)

    cal = {
        "symbol": symbol.upper(),
        "n_snapshots": n_snapshots,
        "median_spread_bps": float(np.median(spreads_bps)),
        "median_bbo_qty": float(np.median(bbo_qtys)),
        "median_top5_qty": float(np.median(top5_qtys)),
        "mean_abs_bbo_imbalance": float(np.mean(np.abs(imbalances))),
        "mean_abs_micro_shift_bps": float(np.mean(np.abs(micro_diffs_bps))),
    }
    cache_path.write_text(json.dumps(cal, indent=2), encoding="utf-8")
    return cal
