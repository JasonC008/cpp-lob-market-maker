#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace lob_mm {

// Lightweight L2 order-book analytics for real exchange depth snapshots
struct Level {
    double price;
    double qty;
};

struct L2SnapshotMetrics {
    double best_bid;
    double best_ask;
    double mid;
    double spread_bps;
    double microprice;        // Volume-weighted microprice at BBO
    double bbo_imbalance;     // (Q_bid - Q_ask) / (Q_bid + Q_ask) in [-1, 1]
    double depth5_imbalance;  // Top-5 level volume imbalance
    double bbo_avg_qty;       // Mean BBO queue depth (used to calibrate FIFO queue_ahead_qty)
};

inline L2SnapshotMetrics compute_l2_metrics(
    const double* bid_prices,
    const double* bid_qtys,
    const double* ask_prices,
    const double* ask_qtys,
    std::size_t n_levels
) {
    L2SnapshotMetrics m{};
    if (n_levels == 0) return m;

    m.best_bid = bid_prices[0];
    m.best_ask = ask_prices[0];
    m.mid = 0.5 * (m.best_bid + m.best_ask);
    m.spread_bps = (m.mid > 0.0) ? ((m.best_ask - m.best_bid) / m.mid * 10000.0) : 0.0;

    const double qb = std::max(bid_qtys[0], 0.0);
    const double qa = std::max(ask_qtys[0], 0.0);
    const double qsum = qb + qa;
    if (qsum > 1e-12) {
        // Stoikov microprice: shifts toward the thinner side
        m.microprice = (m.best_bid * qa + m.best_ask * qb) / qsum;
        m.bbo_imbalance = (qb - qa) / qsum;
    } else {
        m.microprice = m.mid;
        m.bbo_imbalance = 0.0;
    }
    m.bbo_avg_qty = 0.5 * qsum;

    const std::size_t k = std::min<std::size_t>(n_levels, 5);
    double sum_b = 0.0;
    double sum_a = 0.0;
    for (std::size_t i = 0; i < k; ++i) {
        sum_b += std::max(bid_qtys[i], 0.0);
        sum_a += std::max(ask_qtys[i], 0.0);
    }
    const double tot5 = sum_b + sum_a;
    m.depth5_imbalance = (tot5 > 1e-12) ? ((sum_b - sum_a) / tot5) : 0.0;
    return m;
}

} // namespace lob_mm
