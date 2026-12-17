#include "mm_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <limits>

namespace lob_mm {

namespace {

struct PendingQuote {
    int64_t activate_ts;
    double bid_price;
    double ask_price;
    bool bid_active;
    bool ask_active;
};

inline double floor_to_tick(double px, double tick) {
    return std::floor(px / tick + 1e-12) * tick;
}

inline double ceil_to_tick(double px, double tick) {
    return std::ceil(px / tick - 1e-12) * tick;
}

} // namespace

SimSummary run_mm_simulation(
    const int64_t* timestamps_us,
    const double* prices,
    const double* qtys,
    const uint8_t* is_buyer_maker,
    std::size_t n_ticks,
    const SimConfig& cfg,
    std::vector<FillRecord>& fills_out,
    std::vector<int64_t>& equity_ts_out,
    std::vector<double>& equity_pnl_out,
    std::vector<double>& equity_inv_out,
    double* mid_out,
    std::size_t sample_stride
) {
    const auto t_wall_start = std::chrono::steady_clock::now();

    fills_out.clear();
    equity_ts_out.clear();
    equity_pnl_out.clear();
    equity_inv_out.clear();

    SimSummary summary{};
    if (n_ticks == 0) {
        return summary;
    }

    const double tick = std::max(cfg.tick_size, 1e-8);
    const double order_qty = std::max(cfg.order_qty, 1e-9);
    const double max_inv = std::max(cfg.max_inventory, order_qty);
    const double fee_rate = cfg.maker_fee_bps / 10000.0;
    const double ln2 = 0.6931471805599453;
    const double tfi_tau_us = std::max(cfg.tfi_halflife_sec, 0.1) * 1e6;
    const double vol_tau_us = std::max(cfg.vol_halflife_sec, 1.0) * 1e6;

    // Causal synthetic BBO & midprice state
    double est_bid = prices[0] - 0.5 * tick;
    double est_ask = prices[0] + 0.5 * tick;
    double mid = prices[0];
    int64_t prev_ts = timestamps_us[0];

    // Causal microstructure state: EWMA Trade-Flow Imbalance & 1-sec sampled realized variance (bps^2 / sec)
    double ewma_signed_vol = 0.0;
    double ewma_total_vol = 0.0;
    double ewma_var_bps2_per_sec = 0.64; // ~0.8 bps / sqrt(s) initial prior (~45% ann vol)
    int64_t last_vol_sample_ts = timestamps_us[0];
    double last_vol_sample_mid = mid;

    // Resting exchange quotes & FIFO queue-ahead state
    double live_bid_px = 0.0;
    double live_ask_px = 0.0;
    bool live_bid_active = false;
    bool live_ask_active = false;
    double bid_queue_ahead = cfg.queue_ahead_qty;
    double ask_queue_ahead = cfg.queue_ahead_qty;

    // Latency delay queue
    std::deque<PendingQuote> pending_quotes;

    // Portfolio accounting
    double cash = 0.0;
    double inventory = 0.0;
    double total_fees = 0.0;
    double spread_pnl = 0.0;
    double volume_traded = 0.0;
    double peak_pnl = 0.0;
    double max_dd = 0.0;
    double abs_inv_sum = 0.0;
    double max_abs_inv = 0.0;
    int64_t n_fills = 0;
    int64_t n_buy_fills = 0;
    int64_t n_sell_fills = 0;
    int64_t n_quote_updates = 0;

    int64_t last_quote_ts = timestamps_us[0] - cfg.quote_interval_us;
    const std::size_t stride = std::max<std::size_t>(sample_stride, 1);
    equity_ts_out.reserve(n_ticks / stride + 2);
    equity_pnl_out.reserve(n_ticks / stride + 2);
    equity_inv_out.reserve(n_ticks / stride + 2);

    auto apply_quote_update = [&](const PendingQuote& pq) {
        if (pq.bid_active) {
            if (!live_bid_active || std::abs(pq.bid_price - live_bid_px) > 0.5 * tick) {
                // New price level => join back of FIFO queue
                bid_queue_ahead = cfg.queue_ahead_qty;
            }
            live_bid_px = pq.bid_price;
            live_bid_active = true;
        } else {
            live_bid_active = false;
        }

        if (pq.ask_active) {
            if (!live_ask_active || std::abs(pq.ask_price - live_ask_px) > 0.5 * tick) {
                ask_queue_ahead = cfg.queue_ahead_qty;
            }
            live_ask_px = pq.ask_price;
            live_ask_active = true;
        } else {
            live_ask_active = false;
        }
    };

    for (std::size_t i = 0; i < n_ticks; ++i) {
        const int64_t ts = timestamps_us[i];
        const double px = prices[i];
        const double qty = qtys[i];
        const bool agg_sell = (is_buyer_maker[i] != 0);

        // 1. Activate any quote updates whose latency delay elapsed at or before ts
        while (!pending_quotes.empty() && pending_quotes.front().activate_ts <= ts) {
            apply_quote_update(pending_quotes.front());
            pending_quotes.pop_front();
        }

        // Compute current TFI strictly from state prior to matching tick i
        const double tfi_before = (ewma_total_vol > 1e-12)
            ? std::clamp(ewma_signed_vol / ewma_total_vol, -1.0, 1.0)
            : 0.0;

        // 2. Match incoming aggressive tick against our currently resting passive quotes
        if (agg_sell && live_bid_active && (inventory + order_qty <= max_inv + 1e-12)) {
            bool filled = false;
            if (px < live_bid_px - 0.1 * tick) {
                // Market traded strictly through our bid => deterministic FIFO fill
                filled = true;
            } else if (std::abs(px - live_bid_px) <= 0.5 * tick) {
                // Trade touched our exact level => deplete FIFO queue ahead of us
                bid_queue_ahead -= qty;
                if (bid_queue_ahead <= 0.0) {
                    filled = true;
                }
            }
            if (filled) {
                const double notional = order_qty * live_bid_px;
                const double fee = notional * fee_rate;
                cash -= (notional + fee);
                inventory += order_qty;
                total_fees += fee;
                volume_traded += notional;
                spread_pnl += (mid - live_bid_px) * order_qty;
                ++n_fills;
                ++n_buy_fills;

                fills_out.push_back(FillRecord{
                    ts, static_cast<int32_t>(i), +1, live_bid_px, mid, order_qty, inventory, tfi_before
                });
                // Consumed passive quote is inactive until next strategy refresh arrives
                live_bid_active = false;
            }
        } else if (!agg_sell && live_ask_active && (inventory - order_qty >= -max_inv - 1e-12)) {
            bool filled = false;
            if (px > live_ask_px + 0.1 * tick) {
                // Market traded strictly through our ask => deterministic FIFO fill
                filled = true;
            } else if (std::abs(px - live_ask_px) <= 0.5 * tick) {
                ask_queue_ahead -= qty;
                if (ask_queue_ahead <= 0.0) {
                    filled = true;
                }
            }
            if (filled) {
                const double notional = order_qty * live_ask_px;
                const double fee = notional * fee_rate;
                cash += (notional - fee);
                inventory -= order_qty;
                total_fees += fee;
                volume_traded += notional;
                spread_pnl += (live_ask_px - mid) * order_qty;
                ++n_fills;
                ++n_sell_fills;

                fills_out.push_back(FillRecord{
                    ts, static_cast<int32_t>(i), -1, live_ask_px, mid, order_qty, inventory, tfi_before
                });
                live_ask_active = false;
            }
        }

        // 3. Update causal synthetic BBO, midprice, EWMA TFI, and EWMA realized variance
        if (agg_sell) {
            est_bid = px;
            if (est_ask <= est_bid) {
                est_ask = est_bid + tick;
            }
        } else {
            est_ask = px;
            if (est_bid >= est_ask) {
                est_bid = est_ask - tick;
            }
        }
        mid = 0.5 * (est_bid + est_ask);
        if (mid_out != nullptr) {
            mid_out[i] = mid;
        }

        const int64_t dt_us = std::max<int64_t>(ts - prev_ts, 0);
        if (dt_us > 0) {
            const double decay_tfi = std::exp(-ln2 * static_cast<double>(dt_us) / tfi_tau_us);
            ewma_signed_vol *= decay_tfi;
            ewma_total_vol *= decay_tfi;
        }
        // Sample realized variance on >= 1-second intervals to avoid tick-level bid-ask bounce inflation
        const int64_t dt_vol_us = ts - last_vol_sample_ts;
        if (dt_vol_us >= 1000000) {
            const double dt_vol_sec = static_cast<double>(dt_vol_us) * 1e-6;
            const double ret_bps = (mid - last_vol_sample_mid) / std::max(last_vol_sample_mid, 1e-8) * 10000.0;
            const double inst_var_per_sec = std::min((ret_bps * ret_bps) / dt_vol_sec, 400.0);
            const double decay_vol = std::exp(-ln2 * static_cast<double>(dt_vol_us) / vol_tau_us);
            ewma_var_bps2_per_sec = decay_vol * ewma_var_bps2_per_sec + (1.0 - decay_vol) * inst_var_per_sec;
            last_vol_sample_ts = ts;
            last_vol_sample_mid = mid;
        }
        const double signed_q = agg_sell ? -qty : qty;
        ewma_signed_vol += signed_q;
        ewma_total_vol += qty;
        prev_ts = ts;

        // Track MtM PnL & inventory stats
        const double mtm_pnl = cash + inventory * mid;
        if (mtm_pnl > peak_pnl) peak_pnl = mtm_pnl;
        const double dd = peak_pnl - mtm_pnl;
        if (dd > max_dd) max_dd = dd;
        const double ainv = std::abs(inventory);
        abs_inv_sum += ainv;
        if (ainv > max_abs_inv) max_abs_inv = ainv;

        if ((i % stride) == 0 || i + 1 == n_ticks) {
            equity_ts_out.push_back(ts);
            equity_pnl_out.push_back(mtm_pnl);
            equity_inv_out.push_back(inventory);
        }

        // 4. Refresh quotes if quote_interval_us elapsed
        if (ts - last_quote_ts >= cfg.quote_interval_us) {
            last_quote_ts = ts;
            const double tfi = (ewma_total_vol > 1e-12)
                ? std::clamp(ewma_signed_vol / ewma_total_vol, -1.0, 1.0)
                : 0.0;
            const double q_lots = inventory / order_qty;
            const double var_horizon_bps2 = std::max(ewma_var_bps2_per_sec, 0.01) * std::max(cfg.horizon_sec, 1.0);

            double res_shift_bps = 0.0;
            double half_spread_bps = cfg.fixed_half_spread_bps;

            const auto mode = static_cast<StrategyMode>(cfg.mode);
            if (mode == StrategyMode::AvellanedaStoikov || mode == StrategyMode::ASPlusToxicitySkew) {
                const double g = std::max(cfg.gamma, 1e-6);
                const double k = std::max(cfg.kappa, 1e-6);
                // Avellaneda-Stoikov / GLFT stationary reservation price & optimal half-spread (bps)
                res_shift_bps = -q_lots * g * var_horizon_bps2;
                half_spread_bps = 0.5 * g * var_horizon_bps2 + (1.0 / g) * std::log(1.0 + g / k);

                if (mode == StrategyMode::ASPlusToxicitySkew) {
                    res_shift_bps += cfg.tfi_skew_bps * tfi;
                    half_spread_bps *= (1.0 + cfg.toxicity_widen * std::abs(tfi));
                }
            }

            half_spread_bps = std::clamp(half_spread_bps, cfg.min_half_spread_bps, cfg.max_half_spread_bps);
            const double res_px = mid * (1.0 + res_shift_bps / 10000.0);
            const double half_px = mid * (half_spread_bps / 10000.0);

            // Strictly non-crossing passive limit prices
            const double raw_bid = floor_to_tick(res_px - half_px, tick);
            const double raw_ask = ceil_to_tick(res_px + half_px, tick);
            const double target_bid = std::min(raw_bid, est_ask - tick);
            const double target_ask = std::max(raw_ask, est_bid + tick);

            const bool want_bid = (inventory + order_qty <= max_inv + 1e-12);
            const bool want_ask = (inventory - order_qty >= -max_inv - 1e-12);

            PendingQuote pq{ts + cfg.latency_us, target_bid, target_ask, want_bid, want_ask};
            ++n_quote_updates;
            if (cfg.latency_us <= 0) {
                apply_quote_update(pq);
            } else {
                // Keep pending queue bounded & ordered
                pending_quotes.push_back(pq);
            }
        }
    }

    const double final_net_pnl = cash + inventory * mid;
    const double final_gross_pnl = final_net_pnl + total_fees;
    const auto t_wall_end = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(t_wall_end - t_wall_start).count();

    summary.total_pnl = final_net_pnl;
    summary.gross_pnl = final_gross_pnl;
    summary.total_fees = total_fees;
    summary.spread_pnl = spread_pnl;
    summary.inventory_pnl = final_gross_pnl - spread_pnl;
    summary.max_drawdown = max_dd;
    summary.mean_abs_inventory = abs_inv_sum / static_cast<double>(n_ticks);
    summary.max_abs_inventory = max_abs_inv;
    summary.volume_traded = volume_traded;
    summary.n_fills = n_fills;
    summary.n_buy_fills = n_buy_fills;
    summary.n_sell_fills = n_sell_fills;
    summary.n_quote_updates = n_quote_updates;
    summary.elapsed_ms = elapsed_ms;
    return summary;
}

} // namespace lob_mm

extern "C" {

int32_t run_mm_simulation_c(
    const int64_t* timestamps_us,
    const double* prices,
    const double* qtys,
    const uint8_t* is_buyer_maker,
    int64_t n_ticks,
    const lob_mm::SimConfig* cfg,
    lob_mm::FillRecord* fills_buf,
    int64_t max_fills,
    int64_t* out_n_fills,
    int64_t* eq_ts_buf,
    double* eq_pnl_buf,
    double* eq_inv_buf,
    int64_t max_eq_points,
    int64_t* out_n_eq_points,
    double* mid_out,
    int64_t sample_stride,
    lob_mm::SimSummary* summary_out
) {
    if (!timestamps_us || !prices || !qtys || !is_buyer_maker || !cfg || !summary_out) {
        return -1;
    }
    if (n_ticks < 0) {
        return -2;
    }

    std::vector<lob_mm::FillRecord> fills;
    std::vector<int64_t> eq_ts;
    std::vector<double> eq_pnl;
    std::vector<double> eq_inv;

    const lob_mm::SimSummary summary = lob_mm::run_mm_simulation(
        timestamps_us,
        prices,
        qtys,
        is_buyer_maker,
        static_cast<std::size_t>(n_ticks),
        *cfg,
        fills,
        eq_ts,
        eq_pnl,
        eq_inv,
        mid_out,
        static_cast<std::size_t>(std::max<int64_t>(sample_stride, 1))
    );

    *summary_out = summary;

    const int64_t n_copy_fills = std::min<int64_t>(static_cast<int64_t>(fills.size()), std::max<int64_t>(max_fills, 0));
    if (fills_buf && n_copy_fills > 0) {
        std::copy(fills.begin(), fills.begin() + n_copy_fills, fills_buf);
    }
    if (out_n_fills) {
        *out_n_fills = n_copy_fills;
    }

    const int64_t n_copy_eq = std::min<int64_t>(static_cast<int64_t>(eq_ts.size()), std::max<int64_t>(max_eq_points, 0));
    if (eq_ts_buf && eq_pnl_buf && eq_inv_buf && n_copy_eq > 0) {
        std::copy(eq_ts.begin(), eq_ts.begin() + n_copy_eq, eq_ts_buf);
        std::copy(eq_pnl.begin(), eq_pnl.begin() + n_copy_eq, eq_pnl_buf);
        std::copy(eq_inv.begin(), eq_inv.begin() + n_copy_eq, eq_inv_buf);
    }
    if (out_n_eq_points) {
        *out_n_eq_points = n_copy_eq;
    }

    return 0;
}

} // extern "C"
