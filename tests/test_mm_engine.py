"""Python verification tests for C++20 ctypes bridge, markout identities, causality, and AS calibration."""

from __future__ import annotations

import numpy as np

from lob_mm.bridge import CSimConfig, run_cpp_simulation
from lob_mm.calibration import calibrate_avellaneda_stoikov
from lob_mm.data import TickDataset
from lob_mm.markouts import compute_markout_curve


def _make_synthetic_ticks(n: int = 30_000, seed: int = 42) -> TickDataset:
    rng = np.random.default_rng(seed)
    dt_us = rng.integers(5_000, 60_000, size=n, dtype=np.int64)
    ts = np.cumsum(dt_us) + 1_700_000_000_000_000
    steps = rng.normal(0.0, 1.0, size=n)
    px = np.maximum(50000.0 + np.cumsum(steps), 1000.0)
    qtys = rng.uniform(0.01, 0.25, size=n)
    ibm = (steps < 0.0).astype(np.uint8)
    return TickDataset(
        symbol="SYNTH",
        dates=["2026-01-01"],
        timestamps_us=np.ascontiguousarray(ts, dtype=np.int64),
        prices=np.ascontiguousarray(np.round(px, 2), dtype=np.float64),
        qtys=np.ascontiguousarray(qtys, dtype=np.float64),
        is_buyer_maker=np.ascontiguousarray(ibm, dtype=np.uint8),
        tick_size=0.01,
    )


def _base_cfg(mode: int = 1, latency_us: int = 5_000) -> CSimConfig:
    return CSimConfig(
        mode=mode,
        tick_size=0.01,
        order_qty=0.01,
        max_inventory=0.10,
        fixed_half_spread_bps=1.5,
        gamma=0.03,
        kappa=0.8,
        horizon_sec=30.0,
        min_half_spread_bps=0.5,
        max_half_spread_bps=25.0,
        tfi_skew_bps=1.5,
        toxicity_widen=0.4,
        tfi_halflife_sec=5.0,
        vol_halflife_sec=60.0,
        queue_ahead_qty=0.02,
        quote_interval_us=1_000_000,
        latency_us=latency_us,
        maker_fee_bps=0.0,
    )


def test_markout_exact_accounting_identity() -> None:
    """Verify Realized Markout(tau) == Half-Spread Captured - Adverse Selection(tau) to machine precision."""
    ds = _make_synthetic_ticks(n=40_000, seed=7)
    out = run_cpp_simulation(ds, _base_cfg(mode=2), name="test_mk")
    assert out.summary["n_fills"] > 20
    # Verify exact C++ gross PnL decomposition
    assert abs((out.summary["spread_pnl"] + out.summary["inventory_pnl"]) - out.summary["gross_pnl"]) < 1e-6

    mk = compute_markout_curve(ds, out, horizons_sec=(1.0, 5.0, 30.0))
    assert len(mk) == 3
    for row in mk.itertuples(index=False):
        diff = abs(row.realized_markout_bps - (row.half_spread_bps - row.adverse_selection_bps))
        assert diff < 1e-9, f"Markout identity violated: diff={diff}"


def test_zero_lookahead_tick_perturbation() -> None:
    """Corrupting all ticks strictly after t0 must produce bit-identical fills before t0."""
    ds = _make_synthetic_ticks(n=25_000, seed=19)
    cut = 15_000
    t0 = int(ds.timestamps_us[cut])

    px_c = ds.prices.copy()
    px_c[cut + 1 :] *= 3.5
    ds_c = TickDataset(
        symbol=ds.symbol,
        dates=ds.dates,
        timestamps_us=ds.timestamps_us.copy(),
        prices=np.ascontiguousarray(px_c),
        qtys=ds.qtys.copy(),
        is_buyer_maker=ds.is_buyer_maker.copy(),
        tick_size=ds.tick_size,
    )

    out1 = run_cpp_simulation(ds, _base_cfg(mode=2, latency_us=15_000), name="base")
    out2 = run_cpp_simulation(ds_c, _base_cfg(mode=2, latency_us=15_000), name="corrupt")

    f1 = out1.fills[out1.fills["timestamp_us"] <= t0].reset_index(drop=True)
    f2 = out2.fills[out2.fills["timestamp_us"] <= t0].reset_index(drop=True)
    assert len(f1) == len(f2) and len(f1) > 10
    np.testing.assert_allclose(f1["fill_price"].to_numpy(), f2["fill_price"].to_numpy(), atol=1e-12)
    np.testing.assert_array_equal(f1["side"].to_numpy(), f2["side"].to_numpy())


def test_as_calibration_positive_decay() -> None:
    """Empirical Avellaneda-Stoikov fill intensity lambda(delta) must decay exponentially (kappa > 0)."""
    ds = _make_synthetic_ticks(n=35_000, seed=11)
    cal = calibrate_avellaneda_stoikov(ds, window_sec=5.0, sample_step_sec=5.0)
    assert cal.kappa > 0.05
    assert cal.A > 0.0
    assert cal.r_squared > 0.70
    assert cal.sigma_bps_sqrt_sec > 0.0
