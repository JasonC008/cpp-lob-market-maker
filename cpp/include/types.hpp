#pragma once

#include <cstdint>

namespace lob_mm {

// Packed market tick (matches contiguous NumPy arrays passed via C ABI)
struct TickEvent {
    int64_t timestamp_us;   // Exchange timestamp in microseconds
    double price;           // Executed trade price
    double qty;             // Executed trade quantity (base asset)
    uint8_t is_buyer_maker; // 1 = aggressive SELL hit bid; 0 = aggressive BUY lifted ask
};

// Quoting strategy modes
enum class StrategyMode : int32_t {
    SymmetricFixed = 0,       // Naive symmetric fixed half-spread around mid
    AvellanedaStoikov = 1,    // Inventory-skewed AS reservation price & optimal spread
    ASPlusToxicitySkew = 2    // AS + Trade-Flow Imbalance (TFI) alpha skew & dynamic toxicity widening
};

// Engine configuration parameters (C-ABI compatible)
struct SimConfig {
    int32_t mode;                 // StrategyMode cast to int32_t
    double tick_size;             // Exchange price tick size (e.g. 0.01 for BTCUSDT)
    double order_qty;             // Passive quote size per side (base asset)
    double max_inventory;         // Hard inventory limit |q| <= max_inventory
    double fixed_half_spread_bps; // Baseline half-spread in bps (Mode 0)
    double gamma;                 // Avellaneda-Stoikov inventory risk aversion
    double kappa;                 // Empirically calibrated arrival decay (per bps or fractional distance)
    double horizon_sec;           // Stationary effective risk horizon tau_eff (seconds)
    double min_half_spread_bps;   // Floor on half-spread (bps)
    double max_half_spread_bps;   // Cap on half-spread (bps)
    double tfi_skew_bps;          // Max reservation price shift from Trade-Flow Imbalance (bps)
    double toxicity_widen;        // Multiplicative spread widening factor on |TFI|
    double tfi_halflife_sec;      // EWMA half-life for Trade-Flow Imbalance (seconds)
    double vol_halflife_sec;      // EWMA half-life for realized volatility (seconds)
    double queue_ahead_qty;       // Initial FIFO queue depth ahead of our passive limit order
    int64_t quote_interval_us;    // Minimum quote refresh interval (microseconds)
    int64_t latency_us;           // One-way/round-trip order update latency delay (microseconds)
    double maker_fee_bps;         // Maker fee in bps (negative = rebate, 0 = VIP0/institutional)
};

// Recorded passive fill event (for exact post-fill markout & adverse-selection analysis)
struct FillRecord {
    int64_t timestamp_us;   // Fill timestamp (microseconds)
    int32_t tick_index;     // Index into input tick array
    int32_t side;           // +1 = passive BUY filled, -1 = passive SELL filled
    double fill_price;      // Executed passive limit price
    double mid_at_fill;     // Midprice immediately at fill
    double qty;             // Filled base quantity
    double inventory_after; // Inventory after fill
    double tfi_at_fill;     // Trade-Flow Imbalance at fill
};

// Aggregate simulation summary returned across C ABI
struct SimSummary {
    double total_pnl;           // Final mark-to-market net PnL (quote currency)
    double gross_pnl;           // PnL before maker fees
    double total_fees;          // Total maker fees paid (quote currency)
    double spread_pnl;          // Instantaneous half-spread captured at fill times
    double inventory_pnl;       // Mark-to-market inventory drift PnL (gross_pnl - spread_pnl)
    double max_drawdown;        // Peak-to-trough MtM PnL drawdown (quote currency)
    double mean_abs_inventory;  // Time-weighted / tick-weighted mean |q|
    double max_abs_inventory;   // Peak |q|
    double volume_traded;       // Total traded quote notional
    int64_t n_fills;            // Total passive fills
    int64_t n_buy_fills;        // Passive buy fills
    int64_t n_sell_fills;       // Passive sell fills
    int64_t n_quote_updates;    // Total quote updates dispatched
    double elapsed_ms;          // C++ engine wall-clock runtime (milliseconds)
};

} // namespace lob_mm
