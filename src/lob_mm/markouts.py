"""Exact post-fill markout curves, adverse-selection decomposition, and intraday Sharpe analytics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from lob_mm.bridge import SimulationOutput
from lob_mm.data import TickDataset


def compute_markout_curve(
    dataset: TickDataset,
    sim: SimulationOutput,
    horizons_sec: tuple[float, ...] = (1.0, 5.0, 15.0, 30.0, 60.0),
) -> pd.DataFrame:
    """Decompose every passive fill into Half-Spread Captured - Adverse Selection(tau) = Markout(tau).

    Exact identity (in bps):
      HalfSpread_j     = side_j * (mid_t - fill_px_j) / mid_t * 1e4
      AdvSelection_j   = side_j * (mid_t - mid_{t+tau}) / mid_t * 1e4
      RealizedMarkout  = side_j * (mid_{t+tau} - fill_px_j) / mid_t * 1e4
                       == HalfSpread_j - AdvSelection_j
    """
    fills = sim.fills
    if fills.empty:
        return pd.DataFrame(
            columns=["horizon_sec", "half_spread_bps", "adverse_selection_bps", "realized_markout_bps", "n_fills"]
        )

    ts = dataset.timestamps_us
    mids = sim.mids
    f_ts = fills["timestamp_us"].to_numpy(dtype=np.int64)
    f_side = fills["side"].to_numpy(dtype=np.float64)
    f_px = fills["fill_price"].to_numpy(dtype=np.float64)
    f_mid = fills["mid_at_fill"].to_numpy(dtype=np.float64)

    half_spread = f_side * (f_mid - f_px) / f_mid * 10_000.0
    rows: list[dict] = []

    for h in horizons_sec:
        target_ts = f_ts + int(h * 1e6)
        valid = target_ts <= ts[-1]
        if not np.any(valid):
            continue
        pos = np.searchsorted(ts, target_ts[valid], side="right") - 1
        pos = np.clip(pos, 0, len(mids) - 1)
        mid_future = mids[pos]
        s_v = f_side[valid]
        m0_v = f_mid[valid]
        px_v = f_px[valid]
        hs_v = half_spread[valid]

        adv_sel = s_v * (m0_v - mid_future) / m0_v * 10_000.0
        markout = s_v * (mid_future - px_v) / m0_v * 10_000.0

        rows.append(
            {
                "horizon_sec": h,
                "half_spread_bps": float(np.mean(hs_v)),
                "adverse_selection_bps": float(np.mean(adv_sel)),
                "realized_markout_bps": float(np.mean(markout)),
                "n_fills": int(valid.sum()),
            }
        )

    return pd.DataFrame(rows)


def compute_strategy_metrics(
    sim: SimulationOutput,
    markouts: pd.DataFrame,
    bar_freq: str = "5min",
) -> dict[str, float]:
    """Compute risk-adjusted intraday PnL Sharpe, PnL/vol bps, drawdown, and markout summary."""
    eq = sim.equity_curve.set_index("datetime")["mtm_pnl"]
    bars = eq.resample(bar_freq).last().ffill()
    d_pnl = bars.diff().dropna()

    periods_per_year = (365.25 * 24.0 * 60.0) / 5.0  # 5-minute bars in 24/7 crypto market
    if len(d_pnl) >= 10 and d_pnl.std(ddof=1) > 1e-12:
        sharpe = float((d_pnl.mean() / d_pnl.std(ddof=1)) * np.sqrt(periods_per_year))
    else:
        sharpe = np.nan

    vol_notional = max(sim.summary["volume_traded"], 1.0)
    pnl_bps_per_vol = float(sim.summary["total_pnl"] / vol_notional * 10_000.0)
    spread_bps_per_vol = float(sim.summary["spread_pnl"] / vol_notional * 10_000.0)
    inv_bps_per_vol = float(sim.summary["inventory_pnl"] / vol_notional * 10_000.0)

    mk5 = markouts.loc[markouts["horizon_sec"] == 5.0]
    mk30 = markouts.loc[markouts["horizon_sec"] == 30.0]

    out = dict(sim.summary)
    out.update(
        {
            "sharpe_5m_ann": sharpe,
            "pnl_per_notional_bps": pnl_bps_per_vol,
            "spread_capture_bps": spread_bps_per_vol,
            "inventory_drag_bps": inv_bps_per_vol,
            "markout_5s_bps": float(mk5["realized_markout_bps"].iloc[0]) if not mk5.empty else np.nan,
            "adv_sel_5s_bps": float(mk5["adverse_selection_bps"].iloc[0]) if not mk5.empty else np.nan,
            "markout_30s_bps": float(mk30["realized_markout_bps"].iloc[0]) if not mk30.empty else np.nan,
            "adv_sel_30s_bps": float(mk30["adverse_selection_bps"].iloc[0]) if not mk30.empty else np.nan,
        }
    )
    return out
