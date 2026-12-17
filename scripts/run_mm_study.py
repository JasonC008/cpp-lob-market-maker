"""End-to-end C++20 / Python Market-Making & Microstructure Study on Real Binance Tick Data.

Runs on BTCUSDT and ETHUSDT:
  1. Downloads/caches 4 days of real microsecond Binance Vision aggTrades (Day 1 = IS Calibration, Days 2-4 = OOS)
     plus live Binance L2 order-book depth snapshots for FIFO queue calibration.
  2. Fits empirical Avellaneda-Stoikov fill-intensity lambda(delta) = A * exp(-kappa * delta) strictly on Day 1.
  3. Runs controlled 4-stage OOS ablation (Fixed Spread -> Avellaneda-Stoikov -> AS + Toxicity Skew -> Fee Sensitivity)
     via the compiled C++20 engine (~25M ticks/sec).
  4. Runs latency sensitivity sweep (0ms -> 5ms -> 15ms -> 50ms -> 150ms -> 500ms) measuring PnL, Sharpe,
     and 5s/30s Adverse Selection markout erosion.
  5. Exports summary tables and 4 publication figures.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lob_mm.bridge import CSimConfig, run_cpp_simulation
from lob_mm.calibration import calibrate_avellaneda_stoikov
from lob_mm.data import PROJECT_ROOT, fetch_l2_depth_calibration, load_tick_dataset
from lob_mm.markouts import compute_markout_curve, compute_strategy_metrics

REPORTS_DIR = PROJECT_ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

CALIB_DATES = ["2026-12-12"]
OOS_DATES = ["2026-12-13", "2026-12-14", "2026-12-15"]


def _set_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 180,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "legend.frameon": False,
        }
    )


def _run_symbol_study(symbol: str, order_qty: float, tick_size: float) -> dict:
    print(f"\n{'=' * 72}\nRUNNING {symbol} C++20 MICROSTRUCTURE & MARKET-MAKING STUDY\n{'=' * 72}", flush=True)
    l2_cal = fetch_l2_depth_calibration(symbol, n_snapshots=8, limit=20)
    print(
        f"[{symbol}] Live L2 Calibration: median_spread={l2_cal['median_spread_bps']:.3f} bps, "
        f"median_BBO_qty={l2_cal['median_bbo_qty']:.3f}, mean_|imbalance|={l2_cal['mean_abs_bbo_imbalance']:.3f}",
        flush=True,
    )

    ds_cal = load_tick_dataset(symbol, CALIB_DATES, tick_size=tick_size)
    ds_oos = load_tick_dataset(symbol, OOS_DATES, tick_size=tick_size)
    print(
        f"[{symbol}] Loaded real Binance aggTrades: IS={len(ds_cal.prices):,} ticks ({CALIB_DATES[0]}), "
        f"OOS={len(ds_oos.prices):,} ticks ({OOS_DATES[0]}..{OOS_DATES[-1]})",
        flush=True,
    )

    # 1. Empirical Avellaneda-Stoikov calibration strictly on IS Day 1
    as_cal = calibrate_avellaneda_stoikov(ds_cal, window_sec=5.0, sample_step_sec=5.0)
    as_cal.intensity_curve.to_csv(TABLES_DIR / f"{symbol.lower()}_as_calibration.csv", index=False)
    print(
        f"[{symbol}] IS Avellaneda-Stoikov Fit: A={as_cal.A:.4f} fills/s, kappa={as_cal.kappa:.4f} /bps "
        f"(R^2={as_cal.r_squared:.4f}), sigma={as_cal.sigma_bps_sqrt_sec:.3f} bps/sqrt(s) "
        f"(ann_vol={as_cal.ann_vol*100:.1f}%)",
        flush=True,
    )

    # Queue depth calibrated conservatively to 25% of live median BBO depth (realistic queue priority)
    queue_ahead = max(0.25 * l2_cal["median_bbo_qty"], order_qty * 2.0)

    # Baseline fixed spread set to analytical AS neutral spread (1/gamma)*ln(1+gamma/kappa) + 0.5*gamma*sigma^2*tau
    gamma_base = 0.04
    horizon_sec = 30.0
    var_hor = (as_cal.sigma_bps_sqrt_sec ** 2) * horizon_sec
    as_neutral_half_spread = float(
        np.clip(
            0.5 * gamma_base * var_hor + (1.0 / gamma_base) * np.log(1.0 + gamma_base / as_cal.kappa),
            1.0,
            12.0,
        )
    )
    print(
        f"[{symbol}] Calibrated AS neutral half-spread={as_neutral_half_spread:.2f} bps, "
        f"queue_ahead={queue_ahead:.3f}",
        flush=True,
    )

    def _make_cfg(
        mode: int,
        latency_ms: float = 5.0,
        maker_fee_bps: float = 0.0,
        tfi_skew_bps: float = 2.5,
        toxicity_widen: float = 0.6,
    ) -> CSimConfig:
        return CSimConfig(
            mode=mode,
            tick_size=tick_size,
            order_qty=order_qty,
            max_inventory=order_qty * 12.0,
            fixed_half_spread_bps=as_neutral_half_spread,
            gamma=gamma_base,
            kappa=as_cal.kappa,
            horizon_sec=horizon_sec,
            min_half_spread_bps=0.75,
            max_half_spread_bps=25.0,
            tfi_skew_bps=tfi_skew_bps,
            toxicity_widen=toxicity_widen,
            tfi_halflife_sec=5.0,
            vol_halflife_sec=60.0,
            queue_ahead_qty=queue_ahead,
            quote_interval_us=250_000,  # 250ms quote refresh cycle
            latency_us=int(latency_ms * 1000.0),
            maker_fee_bps=maker_fee_bps,
        )

    # 2. Controlled 4-Stage OOS Ablation (5ms realistic exchange latency)
    ablation_specs = [
        ("1_Symmetric_Fixed", _make_cfg(mode=0, latency_ms=5.0, maker_fee_bps=0.0)),
        ("2_Avellaneda_Stoikov", _make_cfg(mode=1, latency_ms=5.0, maker_fee_bps=0.0)),
        ("3_AS_Plus_ToxicitySkew", _make_cfg(mode=2, latency_ms=5.0, maker_fee_bps=0.0)),
        ("4_AS_Tox_MakerRebate_-0.5bps", _make_cfg(mode=2, latency_ms=5.0, maker_fee_bps=-0.5)),
        ("5_AS_Tox_MakerFee_+1.0bps", _make_cfg(mode=2, latency_ms=5.0, maker_fee_bps=1.0)),
    ]

    ablation_sims: dict[str, object] = {}
    ablation_markouts: dict[str, pd.DataFrame] = {}
    ablation_rows: list[dict] = []

    for name, cfg in ablation_specs:
        sim = run_cpp_simulation(ds_oos, cfg, name=name, sample_stride=500)
        mk = compute_markout_curve(ds_oos, sim)
        metrics = compute_strategy_metrics(sim, mk)
        ablation_sims[name] = sim
        ablation_markouts[name] = mk
        ablation_rows.append(metrics)

    ablation_df = pd.DataFrame(ablation_rows).set_index("name")
    ablation_df.to_csv(TABLES_DIR / f"{symbol.lower()}_ablation_oos.csv")
    cols_show = [
        "total_pnl", "spread_pnl", "inventory_pnl", "max_drawdown",
        "sharpe_5m_ann", "mean_abs_inventory", "n_fills",
        "pnl_per_notional_bps", "markout_5s_bps", "adv_sel_5s_bps", "throughput_mticks_s",
    ]
    print(f"\n[{symbol}] OOS 3-DAY MARKET-MAKING ABLATION (5ms latency):")
    print(ablation_df[cols_show].round(3).to_string(), flush=True)

    # 3. Latency Sensitivity Curve (0ms -> 500ms) on AS + Toxicity Skew
    latencies_ms = [0.0, 5.0, 15.0, 50.0, 150.0, 500.0]
    lat_rows: list[dict] = []
    for lat in latencies_ms:
        sim = run_cpp_simulation(
            ds_oos,
            _make_cfg(mode=2, latency_ms=lat, maker_fee_bps=0.0),
            name=f"lat_{int(lat)}ms",
            sample_stride=1000,
        )
        mk = compute_markout_curve(ds_oos, sim, horizons_sec=(1.0, 5.0, 30.0))
        m = compute_strategy_metrics(sim, mk)
        m["latency_ms"] = lat
        lat_rows.append(m)

    lat_df = pd.DataFrame(lat_rows)
    lat_df.to_csv(TABLES_DIR / f"{symbol.lower()}_latency_sweep_oos.csv", index=False)
    print(f"\n[{symbol}] OOS LATENCY DECAY SWEEP (AS + Toxicity Skew):")
    print(
        lat_df[
            ["latency_ms", "total_pnl", "sharpe_5m_ann", "n_fills", "pnl_per_notional_bps", "markout_5s_bps", "adv_sel_5s_bps"]
        ].round(3).to_string(index=False),
        flush=True,
    )

    return {
        "symbol": symbol,
        "l2_cal": l2_cal,
        "as_cal": as_cal,
        "n_ticks_is": len(ds_cal.prices),
        "n_ticks_oos": len(ds_oos.prices),
        "ablation_df": ablation_df,
        "ablation_sims": ablation_sims,
        "ablation_markouts": ablation_markouts,
        "latency_df": lat_df,
    }


def _generate_figures(btc: dict, eth: dict) -> None:
    _set_plot_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # --- Fig 1: Empirical Avellaneda-Stoikov Fill Intensity Calibration ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for ax, res in zip(axes, (btc, eth)):
        c = res["as_cal"].intensity_curve
        ax.scatter(c["delta_bps"], c["empirical_lambda"], color="#1d4ed8", s=45, label="Empirical Fill Intensity", zorder=3)
        ax.plot(c["delta_bps"], c["fitted_lambda"], color="#dc2626", linewidth=2.0,
                label=f"AS Fit: A={res['as_cal'].A:.2f}/s, κ={res['as_cal'].kappa:.2f}/bps (R²={res['as_cal'].r_squared:.3f})")
        ax.set_yscale("log")
        ax.set_xlabel("Passive Quote Distance from Mid δ (bps)")
        ax.set_ylabel("Arrival Intensity λ(δ) (fills / sec, log scale)")
        ax.set_title(f"{res['symbol']}: Empirical Avellaneda–Stoikov Calibration (IS)")
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_as_calibration.png")
    plt.close(fig)

    # --- Fig 2: OOS Cumulative MtM PnL & Inventory Control (BTC & ETH) ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))
    plot_keys = [
        ("1_Symmetric_Fixed", "Symmetric Fixed Spread", "#94a3b8", "--"),
        ("2_Avellaneda_Stoikov", "Avellaneda–Stoikov (Inv Skew)", "#1d4ed8", "-"),
        ("3_AS_Plus_ToxicitySkew", "AS + TFI Toxicity Skew", "#059669", "-"),
    ]
    for col, res in enumerate((btc, eth)):
        sym = res["symbol"]
        for key, lbl, clr, ls in plot_keys:
            eq = res["ablation_sims"][key].equity_curve
            axes[0, col].plot(eq["datetime"], eq["mtm_pnl"], label=lbl, color=clr, linestyle=ls, linewidth=1.6)
            axes[1, col].plot(eq["datetime"], eq["inventory"], label=lbl, color=clr, linestyle=ls, linewidth=1.1, alpha=0.85)
        axes[0, col].axhline(0.0, color="black", linewidth=0.8)
        axes[0, col].set_title(f"{sym}: OOS 3-Day Net MtM PnL (USDT, 5ms Latency)")
        axes[0, col].set_ylabel("Cumulative PnL (USDT)")
        axes[0, col].legend(fontsize=8)
        axes[1, col].axhline(0.0, color="black", linewidth=0.8)
        axes[1, col].set_title(f"{sym}: OOS Inventory Trajectory (Base Units)")
        axes[1, col].set_ylabel("Inventory q(t)")
        axes[1, col].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_pnl_and_inventory.png")
    plt.close(fig)

    # --- Fig 3: Post-Fill Markout & Adverse-Selection Decomposition ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, res in zip(axes, (btc, eth)):
        sym = res["symbol"]
        for key, lbl, clr, ls in plot_keys:
            mk = res["ablation_markouts"][key]
            ax.plot(mk["horizon_sec"], mk["realized_markout_bps"], marker="o", color=clr, linestyle=ls, linewidth=1.8, label=f"{lbl} (Markout)")
            ax.plot(mk["horizon_sec"], -mk["adverse_selection_bps"], marker="x", color=clr, linestyle=":", linewidth=1.2, alpha=0.75)
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_xlabel("Post-Fill Horizon τ (seconds)")
        ax.set_ylabel("bps per Fill (Solid = Realized Markout, Dotted = −Adverse Selection)")
        ax.set_title(f"{sym}: Post-Fill Markout Curve (Spread Capture − Adverse Selection)")
        ax.legend(fontsize=7.8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_markout_decomposition.png")
    plt.close(fig)

    # --- Fig 4: Latency Decay Curve (0ms -> 500ms) ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, res in zip(axes, (btc, eth)):
        ldf = res["latency_df"]
        x = np.arange(len(ldf))
        ax.plot(x, ldf["pnl_per_notional_bps"], marker="o", color="#1d4ed8", linewidth=2.0, label="Net PnL / Volume (bps)")
        ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
        ax2 = ax.twinx()
        ax2.plot(x, ldf["adv_sel_5s_bps"], marker="s", color="#dc2626", linewidth=1.8, linestyle="-.", label="5s Adverse Selection (bps)")
        ax2.spines["top"].set_visible(False)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{int(v)}ms" for v in ldf["latency_ms"]])
        ax.set_xlabel("Order Update Round-Trip Latency Δt")
        ax.set_ylabel("Net Edge per Traded Volume (bps)", color="#1d4ed8")
        ax2.set_ylabel("5s Adverse Selection Cost (bps)", color="#dc2626")
        ax.set_title(f"{res['symbol']}: Latency Erosion of Edge & Adverse Selection")
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_latency_decay.png")
    plt.close(fig)
    print(f"\nSaved 4 publication figures to {FIG_DIR}", flush=True)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    btc = _run_symbol_study("BTCUSDT", order_qty=0.01, tick_size=0.01)
    eth = _run_symbol_study("ETHUSDT", order_qty=0.25, tick_size=0.01)
    _generate_figures(btc, eth)

    meta = {
        "calib_dates": CALIB_DATES,
        "oos_dates": OOS_DATES,
        "btc_ticks_oos": btc["n_ticks_oos"],
        "eth_ticks_oos": eth["n_ticks_oos"],
        "btc_l2": btc["l2_cal"],
        "eth_l2": eth["l2_cal"],
    }
    (REPORTS_DIR / "study_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("\nProject 1 Market-Making Study completed successfully.")


if __name__ == "__main__":
    main()
