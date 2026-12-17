#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "mm_engine.hpp"
#include "order_book.hpp"

using namespace lob_mm;

#define REQUIRE(cond)                                                              \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::cerr << "FAILED: " #cond " at line " << __LINE__ << std::endl;    \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

static SimConfig default_cfg() {
    SimConfig c{};
    c.mode = static_cast<int32_t>(StrategyMode::SymmetricFixed);
    c.tick_size = 0.01;
    c.order_qty = 0.01;
    c.max_inventory = 0.10;
    c.fixed_half_spread_bps = 2.0;
    c.gamma = 0.05;
    c.kappa = 0.8;
    c.horizon_sec = 30.0;
    c.min_half_spread_bps = 0.5;
    c.max_half_spread_bps = 25.0;
    c.tfi_skew_bps = 2.0;
    c.toxicity_widen = 0.5;
    c.tfi_halflife_sec = 5.0;
    c.vol_halflife_sec = 60.0;
    c.queue_ahead_qty = 0.0;
    c.quote_interval_us = 100000;
    c.latency_us = 0;
    c.maker_fee_bps = 0.0;
    return c;
}

void test_l2_microprice() {
    double bp[2] = {100.0, 99.9};
    double bq[2] = {3.0, 5.0};
    double ap[2] = {100.1, 100.2};
    double aq[2] = {1.0, 5.0};
    auto m = compute_l2_metrics(bp, bq, ap, aq, 2);
    REQUIRE(std::abs(m.microprice - 100.075) < 1e-9);
    REQUIRE(std::abs(m.bbo_imbalance - 0.5) < 1e-9);
}

void test_fifo_queue_priority() {
    std::vector<int64_t> ts = {0, 200000, 300000, 400000};
    std::vector<double> px = {100.00, 99.98, 99.98, 99.98};
    std::vector<double> q = {0.1, 0.4, 0.4, 0.5};
    std::vector<uint8_t> ibm = {1, 1, 1, 1};

    SimConfig cfg = default_cfg();
    cfg.queue_ahead_qty = 1.0;
    cfg.quote_interval_us = 1000000;

    std::vector<FillRecord> fills;
    std::vector<int64_t> eq_ts;
    std::vector<double> eq_pnl, eq_inv;
    auto res = run_mm_simulation(ts.data(), px.data(), q.data(), ibm.data(), ts.size(), cfg, fills, eq_ts, eq_pnl, eq_inv);

    REQUIRE(res.n_fills == 1);
    REQUIRE(fills[0].tick_index == 3);
    REQUIRE(fills[0].side == +1);
}

void test_latency_and_accounting_identity() {
    std::vector<int64_t> ts = {0, 100000, 200000, 300000};
    std::vector<double> px = {100.00, 100.00, 99.90, 99.50};
    std::vector<double> q = {0.1, 0.1, 0.5, 0.5};
    std::vector<uint8_t> ibm = {0, 0, 1, 1};

    SimConfig cfg_fast = default_cfg();
    cfg_fast.quote_interval_us = 50000;
    cfg_fast.latency_us = 0;

    SimConfig cfg_slow = cfg_fast;
    cfg_slow.latency_us = 150000;

    std::vector<FillRecord> f_fast, f_slow;
    std::vector<int64_t> et1, et2;
    std::vector<double> ep1, ei1, ep2, ei2;
    auto r_fast = run_mm_simulation(ts.data(), px.data(), q.data(), ibm.data(), ts.size(), cfg_fast, f_fast, et1, ep1, ei1);
    auto r_slow = run_mm_simulation(ts.data(), px.data(), q.data(), ibm.data(), ts.size(), cfg_slow, f_slow, et2, ep2, ei2);

    REQUIRE(std::abs((r_fast.spread_pnl + r_fast.inventory_pnl) - r_fast.gross_pnl) < 1e-9);
    REQUIRE(std::abs((r_slow.spread_pnl + r_slow.inventory_pnl) - r_slow.gross_pnl) < 1e-9);
}

void benchmark_throughput() {
    const std::size_t N = 1'000'000;
    std::vector<int64_t> ts(N);
    std::vector<double> px(N), q(N);
    std::vector<uint8_t> ibm(N);

    double cur = 90000.0;
    uint32_t rng = 123456789u;
    for (std::size_t i = 0; i < N; ++i) {
        rng = 1664525u * rng + 1013904223u;
        const bool sell = ((rng >> 16) & 1u) != 0;
        cur += sell ? -1.5 : 1.5;
        ts[i] = static_cast<int64_t>(i) * 5000;
        px[i] = cur;
        q[i] = 0.05;
        ibm[i] = sell ? 1 : 0;
    }

    SimConfig cfg = default_cfg();
    cfg.mode = static_cast<int32_t>(StrategyMode::ASPlusToxicitySkew);
    cfg.quote_interval_us = 1000000; // 1s refresh so benchmark exercises fill & inventory paths
    cfg.latency_us = 10000;

    std::vector<FillRecord> fills;
    std::vector<int64_t> et;
    std::vector<double> ep, ei;
    auto res = run_mm_simulation(ts.data(), px.data(), q.data(), ibm.data(), N, cfg, fills, et, ep, ei);

    const double mticks_per_sec = (static_cast<double>(N) / 1e6) / (res.elapsed_ms / 1000.0);
    const double ns_per_tick = (res.elapsed_ms * 1e6) / static_cast<double>(N);
    std::cout << "[C++20 Benchmark] 1,000,000 ticks processed in " << res.elapsed_ms
              << " ms (" << mticks_per_sec << " M ticks/sec, " << ns_per_tick
              << " ns/tick, fills=" << res.n_fills << ")\n";
    REQUIRE(res.n_fills > 100);
    REQUIRE(mticks_per_sec > 2.0);
}

int main() {
    test_l2_microprice();
    test_fifo_queue_priority();
    test_latency_and_accounting_identity();
    benchmark_throughput();
    std::cout << "All C++20 engine unit tests PASSED (Release -O3).\n";
    return 0;
}
