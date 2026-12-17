#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "types.hpp"

namespace lob_mm {

// Run the event-driven C++20 market-making simulation over a contiguous tick stream.
// Outputs:
//   - fills_out: all passive fills (capped at max_fills if caller provides fixed buffer)
//   - equity_ts_out / equity_pnl_out / equity_inv_out: sampled MtM trajectory (every sample_stride ticks)
//   - mid_out (optional): causal reconstructed midprice per tick for exact markout alignment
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
    double* mid_out = nullptr,
    std::size_t sample_stride = 500
);

} // namespace lob_mm

// C ABI exported for zero-copy Python ctypes integration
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
);

} // extern "C"
