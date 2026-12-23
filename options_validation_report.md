# US Options Small-Account ($2,500) Quantitative Validation & Risk-of-Ruin Report

- **Generated:** `2026-12-20 01:32:00 UTC`
- **Starting Hard Capital:** `$2,500.00 USD` (strict integer contract sizing; zero fractional options; zero naked short legs)
- **Pricing & Data Transparency Notice:** **SYNTHETIC BLACK-SCHOLES SCREENING APPROXIMATION** (Not OPRA Ground Truth). Alpaca historical option bars start in Feb 2024 (~2.8 years) and free tier uses the `indicative` feed (Account Level: `3`). Multi-regime validation uses 10+ years of split/dividend-adjusted daily OHLCV (`2016-2026`), `^VIX`-anchored Variance Risk Premium, log-moneyness volatility skew, overnight gap-through stop repricing, and mandatory 2-DTE exits.
- **Brutal Friction Model (1x Base):** Entry pays `mid + 40% of spread`, exit sells `mid - 40% of spread`, plus `$0.65/contract` per leg fill (2x Stress Test = `mid +/- 80% of spread` + `$1.30/contract`; Alpaca Regulatory Fee Diagnostic = `$0.05/contract`).
- **Overall Promotion Gate Verdict:** **NO STRATEGY PROMOTED (0 / 3 PASSED HARD GATE)**

---

## 1. Walk-Forward Out-of-Sample Summary (`2019-01-02` to `2025-06-17`)

| Strategy / Benchmark | Ending Equity ($2,500) | Total Return | CAGR | Profit Factor | Expectancy (R) | Max DD | Win Rate | Avg Win/Loss | Trades | MC Ruin (<$700) | Gate Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Buy-and-Hold SPY | $6,694.42 | +167.8% | +16.5% | 99.00 | +1.678R | 33.7% | 100.0% | 99.00 | 1 | N/A | **BENCHMARK** |
| Strategy A Walk-Forward OOS (1x) | $862.02 | -65.5% | -41.3% | 0.41 | -0.212R | 70.3% | 27.0% | 1.11 | 63 | 0.0% | **REJECT** |
| Strategy B Walk-Forward OOS (1x) | $1,787.34 | -28.5% | -5.1% | 0.98 | +0.001R | 84.0% | 28.2% | 2.48 | 446 | 0.0% | **REJECT** |
| Strategy C Walk-Forward OOS (1x) | $2,179.28 | -12.8% | -2.1% | 0.93 | -0.004R | 37.7% | 78.5% | 0.26 | 303 | 0.0% | **REJECT** |

## 2. Untouched 18-Month Blind Holdout Evaluated ONCE (`2025-06-18` to `2026-12-18`)

| Strategy / Benchmark | Ending Equity ($2,500) | Total Return | CAGR | Profit Factor | Expectancy (R) | Max DD | Win Rate | Avg Win/Loss | Trades | MC Ruin (<$700) | Gate Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Buy-and-Hold SPY | $3,099.17 | +24.0% | +15.4% | 99.00 | +0.240R | 11.6% | 100.0% | 99.00 | 1 | N/A | **BENCHMARK** |
| Strategy A 18m Blind Holdout (1x) | $840.60 | -66.4% | -51.6% | 0.38 | -0.211R | 69.6% | 27.0% | 1.02 | 63 | 0.0% | **REJECT** |
| Strategy B 18m Blind Holdout (1x) | $1,196.16 | -52.1% | -38.8% | 0.40 | -0.165R | 53.3% | 30.6% | 0.90 | 62 | 0.0% | **REJECT** |
| Strategy C 18m Blind Holdout (1x) | $2,428.30 | -2.9% | -1.9% | 0.94 | +0.005R | 23.0% | 80.8% | 0.22 | 73 | 0.0% | **REJECT** |

---

## 3. Monte Carlo 12-Month Survival Simulation (1,000 IID & Block-Bootstrapped Runs)

| Strategy | Annualized OOS Trades | Prob of Ruin (<$700) [Conservative / IID / Block] | Prob of Halt (<$900) | 10th-Pct Equity | Median 12m Equity (Return) | 90th-Pct Equity | Max Consec Losses (Med / 95th) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Strategy A: Vol-Squeeze Breakout Debit Spread | 16 | **0.0%** (0.0% / 0.0%) | 0.0% | $1,350.05 | **$1,612.40** (-35.5%) | **$2,345.05** | 6 / 11 |
| Strategy B: Asymmetric Momentum Long Option | 64 | **0.0%** (0.0% / 0.0%) | 11.7% | $895.38 | **$1,882.05** (-24.7%) | **$4,438.96** | 9 / 16 |
| Strategy C: High-IV Regime Credit Spread | 47 | **0.0%** (0.0% / 0.0%) | 0.0% | $2,156.52 | **$2,483.99** (-0.6%) | **$2,804.48** | 2 / 4 |

---

## 4. Friction Stress Tests, Fee Attribution & ETF-Only Breakdown

| Strategy | Window | 1x Base ($0.65/leg) | 2x Brutal Stress ($1.30/leg) | Alpaca Actual Fee ($0.05/leg) | ETF-Only Universe (1x) | Days < $2,000 Reg T Floor |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Strategy A | Pre-Holdout (`2019-01-02`..`2020-12-31`) | -0.212R (CAGR -41.3%) | -0.348R (CAGR -15.5%) | -0.215R (CAGR -16.8%) | -0.248R (CAGR -15.5%) | 89.3% |
| Strategy A | 18m Holdout (`2025-06-18`..`2026-12-18`) | -0.211R (CAGR -51.6%) | -0.323R (CAGR -52.0%) | -0.173R (CAGR -51.0%) | -0.215R (CAGR -51.3%) | 91.8% |
| Strategy B | Pre-Holdout (`2019-01-02`..`2025-06-17`) | +0.001R (CAGR -5.1%) | -0.044R (CAGR -15.2%) | +0.026R (CAGR +4.2%) | -0.012R (CAGR -5.5%) | 21.6% |
| Strategy B | 18m Holdout (`2025-06-18`..`2026-12-18`) | -0.165R (CAGR -38.8%) | -0.188R (CAGR -42.8%) | -0.152R (CAGR -36.9%) | -0.165R (CAGR -38.8%) | 91.0% |
| Strategy C | Pre-Holdout (`2019-01-02`..`2025-06-17`) | -0.004R (CAGR -2.1%) | -0.055R (CAGR -7.6%) | +0.011R (CAGR +4.0%) | +0.002R (CAGR +0.4%) | 0.0% |
| Strategy C | 18m Holdout (`2025-06-18`..`2026-12-18`) | +0.005R (CAGR -1.9%) | -0.065R (CAGR -21.9%) | +0.017R (CAGR +6.4%) | +0.011R (CAGR +0.1%) | 0.0% |

---

## 5. Walk-Forward Regime Breakdown & Parameter Stability (+/-15%)

### Strategy A: Vol-Squeeze Breakout Debit Spread
- **Locked Pre-Holdout Parameters (<=3):** `{"kc_mult": 1.35, "tp_multiple": 2.0, "max_hold_days": 6}`
- **Parameter Sensitivity (+/-15%):** **FAIL** — Baseline pre-holdout expectancy is non-positive.
- **Holdout Exit Reason Distribution:** `{"time_stop": 17, "stop_loss": 37, "profit_target": 9}`

| Fold | Market Regime | Test Window | Selected Params | Return | PF | Expectancy | Max DD | Trades |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Fold 1 | Late Bull + 2020 COVID High-Vol Crash | `2019-01-01`..`2020-12-31` | `{"kc_mult": 1.75, "tp_multiple": 2.4, "max_hold_days": 9}` | -65.5% | 0.41 | -0.212R | 70.3% | 63 |
| Fold 2 | 2021 Low-Vol Trending Bull | `2021-01-01`..`2021-12-31` | `{"kc_mult": 1.75, "tp_multiple": 2.4, "max_hold_days": 9}` | -50.5% | 0.63 | -0.166R | 62.5% | 72 |
| Fold 3 | 2022 Inflationary Bear Market | `2022-01-01`..`2022-12-31` | `{"kc_mult": 1.75, "tp_multiple": 2.0, "max_hold_days": 6}` | -52.7% | 0.68 | -0.167R | 59.9% | 61 |
| Fold 4 | 2023-2025H1 Choppy & AI-Led Bull | `2023-01-01`..`2025-06-17` | `{"kc_mult": 1.35, "tp_multiple": 2.4, "max_hold_days": 9}` | -70.3% | 0.58 | -0.194R | 77.6% | 96 |

| Perturbed Param | Shift | Base -> Perturbed | Expectancy (R) | Profit Factor | CAGR |
| :--- | :---: | :---: | ---: | ---: | ---: |
| `kc_mult` | -15% | `1.35` -> `1.1475` | -0.235R | 0.32 | -15.7% |
| `kc_mult` | +15% | `1.35` -> `1.5525` | -0.235R | 0.32 | -15.7% |
| `tp_multiple` | -15% | `2.0` -> `1.7` | -0.226R | 0.40 | -15.5% |
| `tp_multiple` | +15% | `2.0` -> `2.3` | -0.246R | 0.34 | -16.9% |
| `max_hold_days` | -15% | `6` -> `5` | -0.220R | 0.35 | -15.0% |
| `max_hold_days` | +15% | `6` -> `7` | -0.213R | 0.36 | -15.7% |

- **Promotion Verdict:** **REJECTED / NOT PROMOTED** — Exact Failure Modes:
  - THETA_AND_STOP_BLEED_OOS: Walk-Forward OOS net expectancy is non-positive (-0.212R, PF=0.41).
  - NEGATIVE_BLIND_HOLDOUT_EXPECTANCY: Untouched 18m holdout expectancy is -0.211R (PF=0.38).
  - PARAMETER_FRAGILITY: Baseline pre-holdout expectancy is non-positive.
  - INSUFFICIENT_ASYMMETRIC_UPSIDE: Strategy CAGR (WF OOS -41.3%, Holdout -51.6%, MC Median 12m -35.5%) did not achieve >2x SPY CAGR (16.5% WF / 15.4% Holdout).

### Strategy B: Asymmetric Momentum Long Option
- **Locked Pre-Holdout Parameters (<=3):** `{"breakout_len": 25, "entry_delta": 0.44, "trail_pct": 0.34}`
- **Parameter Sensitivity (+/-15%):** **FAIL** — Fragile parameter peak: breakout_len (+15% -> 29) flipped expectancy negative (-0.006R).
- **Holdout Exit Reason Distribution:** `{"stop_loss": 37, "time_stop": 7, "trailing_stop": 17, "profit_target": 1}`

| Fold | Market Regime | Test Window | Selected Params | Return | PF | Expectancy | Max DD | Trades |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Fold 1 | Late Bull + 2020 COVID High-Vol Crash | `2019-01-01`..`2020-12-31` | `{"breakout_len": 15, "entry_delta": 0.44, "trail_pct": 0.34}` | +62.5% | 1.15 | +0.095R | 61.1% | 143 |
| Fold 2 | 2021 Low-Vol Trending Bull | `2021-01-01`..`2021-12-31` | `{"breakout_len": 15, "entry_delta": 0.44, "trail_pct": 0.34}` | -40.3% | 0.72 | -0.166R | 65.7% | 65 |
| Fold 3 | 2022 Inflationary Bear Market | `2022-01-01`..`2022-12-31` | `{"breakout_len": 20, "entry_delta": 0.44, "trail_pct": 0.34}` | +38.3% | 1.12 | +0.020R | 58.6% | 84 |
| Fold 4 | 2023-2025H1 Choppy & AI-Led Bull | `2023-01-01`..`2025-06-17` | `{"breakout_len": 20, "entry_delta": 0.44, "trail_pct": 0.34}` | -33.9% | 0.79 | -0.022R | 52.0% | 126 |

| Perturbed Param | Shift | Base -> Perturbed | Expectancy (R) | Profit Factor | CAGR |
| :--- | :---: | :---: | ---: | ---: | ---: |
| `breakout_len` | -15% | `25` -> `21` | +0.032R | 1.03 | +4.2% |
| `breakout_len` | +15% | `25` -> `29` | -0.006R | 0.96 | -5.5% |
| `entry_delta` | -15% | `0.44` -> `0.374` | -0.018R | 0.96 | -9.4% |
| `entry_delta` | +15% | `0.44` -> `0.506` | -0.001R | 0.91 | -8.0% |
| `trail_pct` | -15% | `0.34` -> `0.289` | +0.008R | 1.01 | +2.1% |
| `trail_pct` | +15% | `0.34` -> `0.391` | +0.004R | 0.95 | -5.6% |

- **Promotion Verdict:** **REJECTED / NOT PROMOTED** — Exact Failure Modes:
  - NEGATIVE_BLIND_HOLDOUT_EXPECTANCY: Untouched 18m holdout expectancy is -0.165R (PF=0.40).
  - PARAMETER_FRAGILITY: Fragile parameter peak: breakout_len (+15% -> 29) flipped expectancy negative (-0.006R).
  - INSUFFICIENT_ASYMMETRIC_UPSIDE: Strategy CAGR (WF OOS -5.1%, Holdout -38.8%, MC Median 12m -24.7%) did not achieve >2x SPY CAGR (16.5% WF / 15.4% Holdout).

### Strategy C: High-IV Regime Credit Spread
- **Locked Pre-Holdout Parameters (<=3):** `{"ivr_min": 65.0, "short_delta": 0.19, "spread_width": 2.0}`
- **Parameter Sensitivity (+/-15%):** **FAIL** — Baseline pre-holdout expectancy is non-positive.
- **Holdout Exit Reason Distribution:** `{"stop_loss": 10, "profit_target": 59, "window_end_close": 4}`

| Fold | Market Regime | Test Window | Selected Params | Return | PF | Expectancy | Max DD | Trades |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Fold 1 | Late Bull + 2020 COVID High-Vol Crash | `2019-01-01`..`2020-12-31` | `{"ivr_min": 65.0, "short_delta": 0.23, "spread_width": 2.0}` | +1.4% | 1.05 | -0.000R | 11.4% | 49 |
| Fold 2 | 2021 Low-Vol Trending Bull | `2021-01-01`..`2021-12-31` | `{"ivr_min": 65.0, "short_delta": 0.23, "spread_width": 2.0}` | -4.1% | 0.65 | -0.007R | 11.9% | 16 |
| Fold 3 | 2022 Inflationary Bear Market | `2022-01-01`..`2022-12-31` | `{"ivr_min": 55.0, "short_delta": 0.23, "spread_width": 2.0}` | +19.6% | 1.41 | +0.031R | 15.0% | 81 |
| Fold 4 | 2023-2025H1 Choppy & AI-Led Bull | `2023-01-01`..`2025-06-17` | `{"ivr_min": 55.0, "short_delta": 0.23, "spread_width": 2.0}` | -32.5% | 0.64 | -0.032R | 35.5% | 132 |

| Perturbed Param | Shift | Base -> Perturbed | Expectancy (R) | Profit Factor | CAGR |
| :--- | :---: | :---: | ---: | ---: | ---: |
| `ivr_min` | -15% | `65.0` -> `55.25` | -0.012R | 0.81 | -5.0% |
| `ivr_min` | +15% | `65.0` -> `74.75` | +0.004R | 0.98 | -0.2% |
| `short_delta` | -15% | `0.19` -> `0.1615` | -0.009R | 0.82 | -2.4% |
| `short_delta` | +15% | `0.19` -> `0.2185` | +0.002R | 1.03 | +0.7% |
| `spread_width` | -15% | `2.0` -> `1.7` | -0.005R | 0.94 | -1.0% |
| `spread_width` | +15% | `2.0` -> `2.3` | -0.002R | 0.95 | -0.8% |

- **Promotion Verdict:** **REJECTED / NOT PROMOTED** — Exact Failure Modes:
  - SPREAD_AND_FEE_DRAG: Walk-Forward OOS expectancy is -0.004R despite 78.5% win rate ($936 fee drag + 2-leg bid-ask crossing erodes capped credit/spread gains).
  - PARAMETER_FRAGILITY: Baseline pre-holdout expectancy is non-positive.
  - INSUFFICIENT_ASYMMETRIC_UPSIDE: Strategy CAGR (WF OOS -2.1%, Holdout -1.9%, MC Median 12m -0.6%) did not achieve >2x SPY CAGR (16.5% WF / 15.4% Holdout).
