"""Empirical Avellaneda-Stoikov (2008) parameter calibration on real Binance tick data.

Fits the exponential passive fill-intensity law:
    lambda(delta) = A * exp(-kappa * delta)
where delta is passive quote distance from midprice (in bps), strictly on an in-sample
calibration day to avoid lookahead when simulating out-of-sample days.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from lob_mm.data import TickDataset


@dataclass
class ASCalibrationResult:
    """Empirically calibrated Avellaneda-Stoikov microstructure parameters."""

    symbol: str
    A: float                       # Baseline arrival intensity at delta=0 (fills/sec)
    kappa: float                   # Exponential arrival decay rate (1 / bps)
    r_squared: float               # Log-linear fit R^2
    sigma_bps_sqrt_sec: float      # Realized volatility (bps / sqrt(sec))
    ann_vol: float                 # Implied annualized volatility
    intensity_curve: pd.DataFrame  # Observed vs fitted lambda(delta) table


def calibrate_avellaneda_stoikov(
    dataset: TickDataset,
    deltas_bps: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0),
    window_sec: float = 5.0,
    sample_step_sec: float = 5.0,
) -> ASCalibrationResult:
    """Estimate A, kappa (in 1/bps), and realized volatility strictly on `dataset`."""
    ts = dataset.timestamps_us
    px = dataset.prices
    ibm = dataset.is_buyer_maker

    t_start = int(ts[0])
    t_end = int(ts[-1])
    step_us = int(sample_step_sec * 1e6)
    win_us = int(window_sec * 1e6)

    grid_ts = np.arange(t_start + step_us, t_end - win_us, step_us, dtype=np.int64)
    idx_start = np.searchsorted(ts, grid_ts, side="right") - 1
    idx_end = np.searchsorted(ts, grid_ts + win_us, side="right")
    valid = (idx_start >= 0) & (idx_end > idx_start)
    idx_start = idx_start[valid]
    idx_end = idx_end[valid]

    # Sampled mid prices for 5-second realized volatility
    mids_grid = px[idx_start]
    log_rets_bps = np.diff(np.log(mids_grid)) * 10_000.0
    sigma_bps_sqrt_sec = float(np.std(log_rets_bps, ddof=1) / np.sqrt(sample_step_sec))
    ann_vol = float((sigma_bps_sqrt_sec / 10_000.0) * np.sqrt(365.25 * 86400.0))

    # Measure empirical passive fill probability at each half-spread distance delta_bps
    n_win = len(idx_start)
    min_sell_px = np.full(n_win, np.inf)
    max_buy_px = np.full(n_win, -np.inf)
    for k in range(n_win):
        s0, s1 = int(idx_start[k]) + 1, int(idx_end[k])
        if s1 <= s0:
            continue
        p_slice = px[s0:s1]
        ibm_slice = ibm[s0:s1]
        sells = p_slice[ibm_slice == 1]
        buys = p_slice[ibm_slice == 0]
        if len(sells) > 0:
            min_sell_px[k] = float(np.min(sells))
        if len(buys) > 0:
            max_buy_px[k] = float(np.max(buys))

    rows: list[dict] = []
    for d in deltas_bps:
        bid_lvl = mids_grid * (1.0 - d / 10_000.0)
        ask_lvl = mids_grid * (1.0 + d / 10_000.0)
        bid_filled = min_sell_px <= bid_lvl
        ask_filled = max_buy_px >= ask_lvl
        p_fill = 0.5 * (float(np.mean(bid_filled)) + float(np.mean(ask_filled)))
        p_clip = float(np.clip(p_fill, 1e-5, 0.9999))
        # Poisson relationship: P(N(dt) >= 1) = 1 - exp(-lambda * dt)
        lam = -np.log(1.0 - p_clip) / window_sec
        rows.append(
            {
                "delta_bps": d,
                "fill_prob": p_fill,
                "empirical_lambda": lam,
            }
        )

    curve = pd.DataFrame(rows)
    fit_df = curve[(curve["fill_prob"] > 0.002) & (curve["fill_prob"] < 0.98)].copy()
    if len(fit_df) < 3:
        fit_df = curve.copy()

    x = fit_df["delta_bps"].to_numpy(dtype=float)
    y = np.log(fit_df["empirical_lambda"].to_numpy(dtype=float))
    # Linear regression: log(lambda) = log(A) - kappa * delta
    slope, intercept = np.polyfit(x, y, 1)
    kappa = float(max(-slope, 0.05))
    A = float(np.exp(intercept))
    y_hat = intercept + slope * x
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))

    curve["fitted_lambda"] = A * np.exp(-kappa * curve["delta_bps"])
    return ASCalibrationResult(
        symbol=dataset.symbol,
        A=A,
        kappa=kappa,
        r_squared=r2,
        sigma_bps_sqrt_sec=sigma_bps_sqrt_sec,
        ann_vol=ann_vol,
        intensity_curve=curve,
    )
