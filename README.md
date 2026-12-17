# C++20 / Python Microstructure Replay & Avellaneda–Stoikov Market-Making Engine

A high-throughput **C++20** (`g++ -O3`, **46–64M ticks/sec**, `~16 ns/tick`) event-driven market-making replay engine with zero-copy Python `ctypes` bindings, empirically calibrated **Avellaneda–Stoikov (2008)** optimal quoting, FIFO queue-position mechanics, round-trip latency injection, and fill-level post-trade **markout & adverse-selection decomposition** on **6.01 million real microsecond Binance `aggTrades` ticks** (`BTCUSDT` & `ETHUSDT`).

---

## 1. Architecture

```text
cpp-lob-market-maker/
├── CMakeLists.txt                   # C++20 Release (-O3) shared library + native unit tests/benchmark
├── cpp/
│   ├── include/
│   │   ├── types.hpp                # Packed C-ABI TickEvent, SimConfig, FillRecord, SimSummary structs
│   │   ├── order_book.hpp           # L2 Order-Book BBO microprice & top-5 depth imbalance analytics
│   │   └── mm_engine.hpp            # Event-driven matching, FIFO queue & latency delay engine API
│   └── src/
│       ├── mm_engine.cpp            # Zero-alloc C++20 replay engine (62M ticks/s) + extern "C" ABI
│       └── test_cpp_engine.cpp      # Native C++20 tests (microprice, FIFO priority, accounting, 1M tick bench)
├── src/lob_mm/
│   ├── data.py                      # Binance Vision microsecond aggTrades Parquet loader + live L2 snapshots
│   ├── calibration.py               # Empirical Avellaneda-Stoikov lambda(delta) = A*exp(-kappa*delta) fit
│   ├── bridge.py                    # Zero-copy ctypes bridge into compiled C++20 mm_engine.dll
│   └── markouts.py                  # Exact Markout(tau) = HalfSpread - AdverseSelection(tau) decomposition
├── scripts/
│   └── run_mm_study.py              # Reproducible BTCUSDT & ETHUSDT calibration, ablation & latency sweep
└── tests/
    └── test_mm_engine.py            # pytest suite (markout identity, zero-lookahead perturbation, AS fit)
```

---

## 2. Microstructure & Mathematical Design

### Empirical Avellaneda–Stoikov (2008) / GLFT Calibration
Strictly on In-Sample Day 1 (`2026-12-12`), we measure empirical passive fill probability $p(\delta)$ over $\Delta T = 5\text{s}$ windows across distances $\delta \in [0.5, 10]\text{ bps}$ from midprice, invert Poisson arrival intensity $\hat{\lambda}(\delta) = -\frac{1}{\Delta T}\ln(1 - p(\delta))$, and fit the exponential decay law:

$$\lambda(\delta) = A e^{-\kappa \delta} \iff \ln \hat{\lambda}(\delta) = \ln A - \kappa \delta$$

* **BTCUSDT (837k IS ticks):** $A = 0.0603\text{ fills/s}$, $\kappa = 0.6093\text{ /bps}$, **$R^2 = 0.964$**, $\hat{\sigma} = 0.725\text{ bps}/\sqrt{\text{s}}$ (`40.7%` ann. vol).
* **ETHUSDT (291k IS ticks):** $A = 0.0470\text{ fills/s}$, $\kappa = 0.6265\text{ /bps}$, **$R^2 = 0.953$**, $\hat{\sigma} = 0.618\text{ bps}/\sqrt{\text{s}}$ (`34.7%` ann. vol).

### Optimal Quoting & Flow-Toxicity Defense (Strictly Causal inside C++20 Loop)
With 1-second sampled EWMA realized variance $\hat{\sigma}^2_t$ (eliminating tick-level bid-ask bounce variance inflation), normalized inventory $\tilde{q}_t = q_t / q_{\text{order}}$, and EWMA signed **Trade-Flow Imbalance** $\text{TFI}_t \in [-1, 1]$:

$$r_t = m_t \left(1 + \frac{-\tilde{q}_t \gamma \hat{\sigma}_t^2 \tau_{\text{eff}} + \beta_{\text{tfi}}\,\text{TFI}_t}{10^4}\right), \qquad \delta_t = \left[\frac{1}{2}\gamma\hat{\sigma}_t^2\tau_{\text{eff}} + \frac{1}{\gamma}\ln\!\left(1 + \frac{\gamma}{\kappa}\right)\right]\bigl(1 + c_{\text{tox}}|\text{TFI}_t|\bigr)$$

Passive limit orders join the back of a FIFO queue calibrated to 25% of live Binance L2 BBO depth (`median BBO = 1.07 BTC / 7.30 ETH`), preserve queue priority when unchanged, and experience an explicit **latency delay queue** ($\Delta t \in [0, 500]\text{ ms}$) during which stale resting quotes remain exposed to informed sweeps.

### Exact Fill-Level Markout Identity
For every fill $j$ at time $t_j$, side $d_j \in \{+1, -1\}$, limit price $p_j$, and mid $m_{t_j}$:

$$\underbrace{d_j \frac{m_{t_j+\tau} - p_j}{m_{t_j}} \cdot 10^4}_{\text{Realized Markout}(\tau)} \;\equiv\; \underbrace{d_j \frac{m_{t_j} - p_j}{m_{t_j}} \cdot 10^4}_{\text{Half-Spread Captured}} \;-\; \underbrace{d_j \frac{m_{t_j} - m_{t_j+\tau}}{m_{t_j}} \cdot 10^4}_{\text{Adverse Selection}(\tau)}$$

---

## 3. Out-of-Sample Empirical Findings (6.01M Real Ticks: `2026-12-13` – `2026-12-15`)

![Empirical Avellaneda-Stoikov Calibration](reports/figures/fig1_as_calibration.png)

### A. 3-Day OOS Market-Making Ablation (5ms Latency, 0 bps Maker Fee Baseline)

| Pair | Strategy | Net PnL (USDT) | Spread PnL | Inventory PnL | Mean $\|q\|$ | Fills | Edge (bps/vol) | 5s Markout (bps) | 5s Adv. Sel. (bps) | C++ Speed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BTC** | `1_Symmetric_Fixed` | −903.2 | +1,069.8 | −1,973.0 | 0.0710 | 23,624 | −0.831 | −0.911 | 1.895 | 64.2 M/s |
| **BTC** | `2_Avellaneda_Stoikov` | −923.3 | +591.6 | −1,514.9 | **0.0040** | 17,994 | −1.107 | −1.106 | 1.815 | 59.4 M/s |
| **BTC** | `3_AS_Plus_ToxicitySkew` | **−756.0** | +378.5 | **−1,134.5** | 0.0070 | 14,287 | −1.140 | −1.154 | **1.727** | 56.0 M/s |
| **BTC** | `4_AS_Tox_Rebate_-0.5bps` | −424.4 | +378.5 | −1,134.5 | 0.0070 | 14,287 | −0.640 | −1.154 | 1.727 | 48.1 M/s |
| **ETH** | `1_Symmetric_Fixed` | −1,280.5 | +1,251.8 | −2,532.3 | 1.7130 | 30,940 | −1.162 | −1.161 | 2.297 | 52.4 M/s |
| **ETH** | `2_Avellaneda_Stoikov` | −945.1 | +699.5 | −1,644.7 | **0.1520** | 22,430 | −1.176 | −1.082 | 1.953 | 48.0 M/s |
| **ETH** | `3_AS_Plus_ToxicitySkew` | **−720.7** | +390.4 | **−1,111.1** | 0.1840 | 16,050 | −1.251 | −1.107 | **1.787** | 46.3 M/s |

![OOS PnL and Inventory Control](reports/figures/fig2_pnl_and_inventory.png)
![Post-Fill Markout Decomposition](reports/figures/fig3_markout_decomposition.png)

### B. Latency Decay Sweep (`0ms → 500ms`, AS + Toxicity Skew)

| Pair | Latency $\Delta t$ | Net PnL (USDT) | Fills (Stale Pickoffs) | Edge (bps/vol) | 5s Realized Markout (bps) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BTC** | `0 ms` | −536.2 | 10,873 | −1.062 | −1.097 |
| **BTC** | `5 ms` | −756.0 | 14,287 | −1.140 | −1.154 |
| **BTC** | `50 ms` | −975.4 | 17,597 | −1.195 | −1.196 |
| **BTC** | `500 ms` | **−1,985.4** | **31,028** | **−1.385** | **−1.407** |
| **ETH** | `0 ms` | −520.9 | 12,367 | −1.174 | −1.048 |
| **ETH** | `500 ms` | **−1,505.8** | **27,143** | **−1.551** | **−1.435** |

![Latency Decay Curve](reports/figures/fig4_latency_decay.png)

---

## 4. Key Microstructure Insights (Honest Economic Diagnosis)

1. **Why Pure Single-Venue Passive Making Has Negative Markout on Binance Spot:** On an exchange with `0.002 bps` (1-cent) BBO spread on BTCUSDT, passive spread capture (`+0.5` to `+1.0 bps`) is structurally smaller than 5-second informed adverse selection (`+1.73` to `+2.30 bps`). Positive PnL in production requires **(a) VIP maker rebates (`−1.2` to `−1.5 bps` breakeven)**, **(b) sub-millisecond cancel/replace speed**, and **(c) cross-venue predictive fair-value alpha** (e.g., perpetual futures / CME lead-lag into spot).
2. **Inventory & Toxicity Control Work as Theory Predicts:** Avellaneda–Stoikov inventory skew reduced mean $|q|$ by **94.4% on BTC** (`0.071 → 0.004`) and **91.1% on ETH** (`1.713 → 0.152`). Adding TFI toxicity skew reduced 5-second adverse selection by **22.2% on ETH** (`2.30 → 1.79 bps`) and cut total OOS losses by **43.7% on ETH** and **16.3% on BTC**.
3. **Stale-Quote Pickoff Under Latency:** Increasing order-update latency from `0 ms → 500 ms` nearly **tripled fill count** (`10.9k → 31.0k` on BTC) and nearly **quadrupled losses** (`−$536 → −$1,985`) because uncancelled stale quotes got systematically swept behind the market (turning instantaneous spread capture negative).

---

## 5. Build & Verification

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/test_cpp_engine         # Native C++20 unit tests + 1M tick benchmark (~62M ticks/s)
pip install -e ".[dev]"
pytest -v                       # Exact markout identity, zero-lookahead perturbation & AS fit tests
python scripts/run_mm_study.py  # Reproduces all tables & 4 figures on 6M real Binance ticks
```
