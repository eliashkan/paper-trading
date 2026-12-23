# Round 2 Research Report: 45–90 DTE Options & Proven ETF Strategies ($2,500 Base)

- **Generated:** `2026-12-22 23:43:09 UTC`
- **Starting Hard Capital:** `$2,500.00 USD`
- **Holdout-Reuse & Multiple-Testing Disclosure:** The `2025-06-18`..`2026-12-18` holdout window was previously viewed in Round 1 for Strategies A/B/C. Round 2 tests structurally distinct, practitioner-proven hypotheses (45–90 DTE options & cross-asset ETF trend/mean-reversion) with strictly ≤ 3 tunable parameters each—treat pre-holdout Walk-Forward OOS (`2019–2025H1`) and sensitivity stability as the primary unbiased signal.
- **Friction Modeling:** Options use Round 1's brutal `mid +/- 40% spread` + `$0.65/leg` retail fees (plus Alpaca `$0.05/leg` actual fee column & 2x stress test). ETFs use `$0` commission, `5 bps` slippage (`8 bps` on 2x `SSO`/`QLD`), `0.3 bps` sell-side regulatory fee, next-day Open fills (zero lookahead), and optional actual `BIL` T-bill cash sweep.
- **Strict `>2x SPY` Gate Winners:** **None (0 / 7)**
- **Risk-Adjusted Outperformers (Positive OOS & HO, Stable +/-15%, <15% Ruin, Beats SPY):** **None (0 / 7)**

---

## 1. Walk-Forward Out-of-Sample Summary (`2019-01-02` to `2025-06-17`)

| Strategy | Family | Ending $ | CAGR | Sharpe | Max DD | PF | Expectancy (R) | Win Rate | Trades | Alt Mode CAGR | MC Ruin | Strict 2x | Risk-Adj |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| Buy-and-Hold SPY | Benchmark | $6,694.42 | +16.5% | 0.84 | 33.7% | — | +1.678R | — | 1 | — | — | — | BASE |
| **D**: 45-75 DTE High-IV Credit Spread (21-DTE Manage) | Options 45-90 DTE | $1,343.65 | **-9.2%** | -0.56 | 48.1% | 0.65 | -0.032R | 66.1% | 186 | +1.7% ($0.05) | 0.0% | **NO** | **NO** |
| **E**: 60-90 DTE Trend-Pullback Debit Spread | Options 45-90 DTE | $1,301.27 | **-9.6%** | -0.24 | 71.0% | 0.86 | -0.029R | 44.1% | 213 | -6.1% ($0.05) | 0.0% | **NO** | **NO** |
| **F**: 60-90 DTE Momentum Long Option | Options 45-90 DTE | $1,597.41 | **-6.7%** | 0.00 | 65.8% | 0.91 | +0.007R | 37.8% | 209 | -4.1% ($0.05) | 0.0% | **NO** | **NO** |
| **G**: Dual Momentum ETF Rotation (Antonacci/Faber) | Underlying ETF | $3,934.46 | **+7.3%** | 0.42 | 22.3% | 1.42 | +0.048R | 64.8% | 108 | +9.2% (BIL) | 0.0% | **NO** | **NO** |
| **H**: Trend-Filtered RSI(2) Mean Reversion (Connors) | Underlying ETF | $2,657.98 | **+0.9%** | 0.16 | 12.7% | 1.07 | +0.001R | 61.0% | 387 | +4.0% (BIL) | 0.0% | **NO** | **NO** |
| **I**: Cross-Asset Vol-Targeted Trend (Donchian/ATR) | Underlying ETF | $3,996.05 | **+7.5%** | 0.68 | 15.6% | 1.51 | +0.030R | 69.4% | 517 | +10.1% (BIL) | 0.0% | **NO** | **NO** |
| **J**: SMA-Gated 2x Leveraged ETF Trend (SSO/QLD) | Underlying ETF | $11,354.87 | **+26.4%** | 0.97 | 37.2% | 3.57 | +0.193R | 66.7% | 24 | +31.1% (BIL) | 0.0% | **NO** | **NO** |

### Direct Comparison vs Round 1 (14–30 DTE Options)

| Round 1 Strategy | WF OOS CAGR | WF Expectancy (R) | 18m Holdout CAGR | MC Ruin | MC 90th-Pct |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **R1-A**: Vol-Squeeze Breakout Debit Spread | -41.3% | -0.212R | -51.6% | 0.0% | $2,345.05 |
| **R1-B**: Asymmetric Momentum Long Option | -5.1% | +0.001R | -38.8% | 0.0% | $4,438.96 |
| **R1-C**: High-IV Regime Credit Spread | -2.1% | -0.004R | -1.9% | 0.0% | $2,804.48 |

---

## 2. 18-Month Evaluation Window (`2025-06-18` to `2026-12-18`)

| Strategy | Ending $ | CAGR | Sharpe | Max DD | PF | Expectancy (R) | Trades | Alt Mode CAGR | 2x Friction CAGR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Buy-and-Hold SPY | $3,099.17 | +15.4% | 1.08 | 11.6% | — | +0.240R | 1 | — | — |
| **D**: 45-75 DTE High-IV Credit Spread (21-DTE Manage) | $2,279.80 | **-6.0%** | -0.19 | 30.5% | 0.85 | -0.010R | 49 | +8.0% ($0.05) | -17.5% |
| **E**: 60-90 DTE Trend-Pullback Debit Spread | $2,884.67 | **+10.0%** | 0.49 | 26.7% | 1.15 | +0.053R | 46 | +12.8% ($0.05) | -11.2% |
| **F**: 60-90 DTE Momentum Long Option | $2,184.09 | **-8.6%** | -0.11 | 38.7% | 0.87 | -0.021R | 45 | -14.2% ($0.05) | -4.1% |
| **G**: Dual Momentum ETF Rotation (Antonacci/Faber) | $3,332.72 | **+21.1%** | 0.73 | 39.3% | 2.31 | +0.157R | 21 | +21.2% (BIL) | +20.8% |
| **H**: Trend-Filtered RSI(2) Mean Reversion (Connors) | $2,708.34 | **+5.5%** | 0.73 | 8.7% | 1.39 | +0.003R | 122 | +8.9% (BIL) | +3.3% |
| **I**: Cross-Asset Vol-Targeted Trend (Donchian/ATR) | $3,134.72 | **+16.3%** | 1.19 | 10.9% | 2.15 | +0.067R | 120 | +17.2% (BIL) | +15.3% |
| **J**: SMA-Gated 2x Leveraged ETF Trend (SSO/QLD) | $3,596.95 | **+27.4%** | 0.94 | 19.6% | 43.87 | +0.149R | 5 | +28.1% (BIL) | +27.1% |

---

## 3. Monte Carlo 12-Month Survival Simulation (1,000 IID & Block Runs)

| Strategy | Ruin (<$700) [Cons / IID / Block] | Halt (<$900) | 10th-Pct $ | Median 12m $ | 90th-Pct $ | Med / 95th Max DD |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **D**: 45-75 DTE High-IV Credit Spread (21-DTE Manage) | **0.0%** (0.0% / 0.0%) | 0.0% | $1,978.33 | **$2,404.81** (-3.8%) | **$2,702.55** | 10.8% / 24.5% |
| **E**: 60-90 DTE Trend-Pullback Debit Spread | **0.0%** (0.0% / 0.0%) | 0.0% | $1,619.26 | **$2,290.94** (-8.4%) | **$3,452.39** | 25.5% / 38.0% |
| **F**: 60-90 DTE Momentum Long Option | **0.0%** (0.0% / 0.0%) | 0.0% | $1,625.90 | **$2,292.48** (-8.3%) | **$3,647.65** | 27.3% / 37.0% |
| **G**: Dual Momentum ETF Rotation (Antonacci/Faber) | **0.0%** (0.0% / 0.0%) | 0.0% | $2,070.94 | **$2,732.99** (+9.3%) | **$3,671.14** | 20.5% / 38.5% |
| **H**: Trend-Filtered RSI(2) Mean Reversion (Connors) | **0.0%** (0.0% / 0.0%) | 0.0% | $2,308.88 | **$2,557.98** (+2.3%) | **$2,786.66** | 6.5% / 13.9% |
| **I**: Cross-Asset Vol-Targeted Trend (Donchian/ATR) | **0.0%** (0.0% / 0.0%) | 0.0% | $2,355.21 | **$2,724.93** (+9.0%) | **$3,219.44** | 9.3% / 18.3% |
| **J**: SMA-Gated 2x Leveraged ETF Trend (SSO/QLD) | **0.0%** (0.0% / 0.0%) | 0.0% | $2,196.75 | **$3,155.35** (+26.2%) | **$4,508.01** | 20.8% / 37.7% |

---

## 4. Fixed, Unoptimized Portfolio Combination Diagnostics (Core + Overlay)

| Portfolio Blend | Description | WF Ending $ | WF CAGR | WF Max DD | WF Sharpe | HO CAGR | HO Max DD | MC Ruin | MC Med 12m $ | MC 90th-Pct $ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Combo K1: 50% G + 50% H (BIL Sweep)** | Unlevered diversified blend: Dual Momentum + Connors RSI(2) + T-bill idle cash. | $3,558.22 | **+5.6%** | 12.8% | 0.48 | +16.6% | 20.6% | 0.0% | $2,697.05 | $3,194.40 |
| **Combo K2: BIL T-Bills + D Overlay ($0.05 fee)** | 100% cash parked in BIL T-bills + 45-75 DTE Credit Spreads on top (Alpaca fees). | $2,334.23 | **-1.1%** | 35.7% | 0.01 | +12.1% | 22.8% | 0.0% | $2,570.90 | $3,189.77 |
| **Combo K3: 50% J + 25% G + 25% H (BIL Sweep)** | Asymmetric barbell: SMA-gated 2x core + Dual Momentum + RSI(2) + T-bill cash. | $6,814.68 | **+16.8%** | 20.8% | 0.95 | +23.8% | 13.6% | 0.0% | $2,947.48 | $3,694.68 |

---

## 5. Regime-by-Regime Folds & +/-15% Parameter Stability

### Strategy D: 45-75 DTE High-IV Credit Spread (21-DTE Manage) (Options 45-90 DTE)
- **Locked Params (<=3):** `{"ivr_min": 50.0, "short_delta": 0.28, "target_dte": 75}`
- **Parameter Sensitivity (+/-15%):** **FAIL** — Baseline pre-holdout expectancy is non-positive.
- **WF 2x Stress CAGR:** `-8.0%` (`-0.143R`) | **WF Alpaca $0.05/leg Fee CAGR:** `+1.7%` | **WF Days < $2,000:** `83.6%`

| Fold | Regime | Selected Params | Return | PF | Expectancy | Max DD | Trades |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Fold 1 | Late Bull + 2020 COVID Crash | `{"ivr_min": 50.0, "short_delta": 0.28, "target_dte": 75}` | -38.0% | 0.31 | -0.134R | 38.0% | 37 |
| Fold 2 | 2021 Low-Vol Bull | `{"ivr_min": 35.0, "short_delta": 0.28, "target_dte": 45}` | -2.2% | 0.92 | -0.010R | 10.4% | 45 |
| Fold 3 | 2022 Bear Market | `{"ivr_min": 35.0, "short_delta": 0.28, "target_dte": 45}` | -28.5% | 0.58 | -0.051R | 31.3% | 61 |
| Fold 4 | 2023-2025H1 Chop/AI Bull | `{"ivr_min": 35.0, "short_delta": 0.22, "target_dte": 75}` | -2.4% | 0.96 | -0.003R | 18.1% | 110 |

| Perturbed Param | Shift | Base -> Perturbed | Expectancy (R) | PF | CAGR |
| :--- | :---: | :---: | ---: | ---: | ---: |
| `ivr_min` | -15% | `50.0` -> `42.5` | -0.129R | 0.33 | -8.1% |
| `ivr_min` | +15% | `50.0` -> `57.5` | +0.018R | 1.23 | +3.9% |
| `short_delta` | -15% | `0.28` -> `0.238` | +0.013R | 1.12 | +2.3% |
| `short_delta` | +15% | `0.28` -> `0.322` | -0.126R | 0.37 | -6.6% |
| `target_dte` | -15% | `75` -> `64` | -0.010R | 0.89 | -3.0% |
| `target_dte` | +15% | `75` -> `86` | +0.003R | 1.01 | +0.1% |

- **Strict 2x SPY Verdict:** **REJECTED** — Exact failure modes:
  - NON_POSITIVE_WF_EXPECTANCY (-0.032R, CAGR -9.2%).
  - NON_POSITIVE_HOLDOUT_EXPECTANCY (-0.010R, CAGR -6.0%).
  - PARAMETER_FRAGILITY: Baseline pre-holdout expectancy is non-positive.
  - BELOW_2X_SPY_CAGR_HURDLE (WF -9.2%, HO -6.0%, MC Med -3.8% vs 2x SPY 33.0%).

### Strategy E: 60-90 DTE Trend-Pullback Debit Spread (Options 45-90 DTE)
- **Locked Params (<=3):** `{"rsi_entry": 12.0, "target_dte": 75, "tp_multiple": 1.65}`
- **Parameter Sensitivity (+/-15%):** **FAIL** — Baseline pre-holdout expectancy is non-positive.
- **WF 2x Stress CAGR:** `-11.9%` (`-0.111R`) | **WF Alpaca $0.05/leg Fee CAGR:** `-6.1%` | **WF Days < $2,000:** `45.5%`

| Fold | Regime | Selected Params | Return | PF | Expectancy | Max DD | Trades |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Fold 1 | Late Bull + 2020 COVID Crash | `{"rsi_entry": 22.0, "target_dte": 75, "tp_multiple": 1.65}` | +12.4% | 1.09 | +0.051R | 37.9% | 82 |
| Fold 2 | 2021 Low-Vol Bull | `{"rsi_entry": 22.0, "target_dte": 75, "tp_multiple": 1.65}` | -0.1% | 1.00 | +0.016R | 18.6% | 41 |
| Fold 3 | 2022 Bear Market | `{"rsi_entry": 22.0, "target_dte": 75, "tp_multiple": 1.65}` | -36.5% | 0.29 | -0.232R | 37.4% | 22 |
| Fold 4 | 2023-2025H1 Chop/AI Bull | `{"rsi_entry": 22.0, "target_dte": 75, "tp_multiple": 1.65}` | -36.6% | 0.68 | -0.077R | 48.0% | 78 |

| Perturbed Param | Shift | Base -> Perturbed | Expectancy (R) | PF | CAGR |
| :--- | :---: | :---: | ---: | ---: | ---: |
| `rsi_entry` | -15% | `12.0` -> `10.2` | -0.025R | 0.80 | -7.7% |
| `rsi_entry` | +15% | `12.0` -> `13.8` | -0.015R | 0.89 | -6.3% |
| `target_dte` | -15% | `75` -> `64` | -0.024R | 0.82 | -7.5% |
| `target_dte` | +15% | `75` -> `86` | -0.000R | 0.87 | -5.1% |
| `tp_multiple` | -15% | `1.65` -> `1.4025` | -0.042R | 0.73 | -8.4% |
| `tp_multiple` | +15% | `1.65` -> `1.8975` | -0.035R | 0.88 | -6.7% |

- **Strict 2x SPY Verdict:** **REJECTED** — Exact failure modes:
  - NON_POSITIVE_WF_EXPECTANCY (-0.029R, CAGR -9.6%).
  - PARAMETER_FRAGILITY: Baseline pre-holdout expectancy is non-positive.
  - BELOW_2X_SPY_CAGR_HURDLE (WF -9.6%, HO +10.0%, MC Med -8.4% vs 2x SPY 33.0%).

### Strategy F: 60-90 DTE Momentum Long Option (Options 45-90 DTE)
- **Locked Params (<=3):** `{"breakout_len": 22, "target_dte": 90, "trail_pct": 0.28}`
- **Parameter Sensitivity (+/-15%):** **FAIL** — Fragile peak: trail_pct (-15% -> 0.238) flipped expectancy negative (-0.010R).
- **WF 2x Stress CAGR:** `+0.6%` (`-0.010R`) | **WF Alpaca $0.05/leg Fee CAGR:** `-4.1%` | **WF Days < $2,000:** `50.5%`

| Fold | Regime | Selected Params | Return | PF | Expectancy | Max DD | Trades |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Fold 1 | Late Bull + 2020 COVID Crash | `{"breakout_len": 15, "target_dte": 90, "trail_pct": 0.36}` | -8.4% | 0.91 | +0.034R | 46.8% | 62 |
| Fold 2 | 2021 Low-Vol Bull | `{"breakout_len": 15, "target_dte": 90, "trail_pct": 0.36}` | +27.5% | 1.24 | +0.076R | 30.9% | 46 |
| Fold 3 | 2022 Bear Market | `{"breakout_len": 22, "target_dte": 75, "trail_pct": 0.28}` | -17.0% | 0.79 | -0.030R | 39.4% | 41 |
| Fold 4 | 2023-2025H1 Chop/AI Bull | `{"breakout_len": 22, "target_dte": 75, "trail_pct": 0.36}` | -35.1% | 0.62 | -0.054R | 48.5% | 52 |

| Perturbed Param | Shift | Base -> Perturbed | Expectancy (R) | PF | CAGR |
| :--- | :---: | :---: | ---: | ---: | ---: |
| `breakout_len` | -15% | `22` -> `19` | +0.008R | 0.93 | -4.0% |
| `breakout_len` | +15% | `22` -> `25` | +0.020R | 0.91 | -4.8% |
| `target_dte` | -15% | `90` -> `76` | +0.007R | 0.91 | -5.4% |
| `target_dte` | +15% | `90` -> `103` | +0.014R | 1.05 | +5.9% |
| `trail_pct` | -15% | `0.28` -> `0.238` | -0.010R | 0.82 | -5.6% |
| `trail_pct` | +15% | `0.28` -> `0.322` | +0.021R | 0.92 | -4.0% |

- **Strict 2x SPY Verdict:** **REJECTED** — Exact failure modes:
  - NON_POSITIVE_HOLDOUT_EXPECTANCY (-0.021R, CAGR -8.6%).
  - PARAMETER_FRAGILITY: Fragile peak: trail_pct (-15% -> 0.238) flipped expectancy negative (-0.010R).
  - BELOW_2X_SPY_CAGR_HURDLE (WF -6.7%, HO -8.6%, MC Med -8.3% vs 2x SPY 33.0%).

### Strategy G: Dual Momentum ETF Rotation (Antonacci/Faber) (Underlying ETF)
- **Locked Params (<=3):** `{"mom_lookback": 210, "top_k": 3, "trend_sma": 200}`
- **Parameter Sensitivity (+/-15%):** **PASS** — Stable across all +/-15% parameter perturbations.
- **WF 2x Stress CAGR:** `+8.5%` (`+0.053R`) | **WF BIL T-Bill Cash Sweep CAGR:** `+9.2%` | **WF Days < $2,000:** `0.0%`

| Fold | Regime | Selected Params | Return | PF | Expectancy | Max DD | Trades |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Fold 1 | Late Bull + 2020 COVID Crash | `{"mom_lookback": 63, "top_k": 2, "trend_sma": 120}` | +36.2% | 2.09 | +0.045R | 22.3% | 31 |
| Fold 2 | 2021 Low-Vol Bull | `{"mom_lookback": 210, "top_k": 3, "trend_sma": 120}` | +8.6% | 1.99 | +0.044R | 11.8% | 18 |
| Fold 3 | 2022 Bear Market | `{"mom_lookback": 210, "top_k": 3, "trend_sma": 200}` | +2.9% | 1.15 | +0.138R | 21.8% | 17 |
| Fold 4 | 2023-2025H1 Chop/AI Bull | `{"mom_lookback": 210, "top_k": 3, "trend_sma": 200}` | +3.4% | 1.08 | +0.015R | 18.3% | 42 |

| Perturbed Param | Shift | Base -> Perturbed | Expectancy (R) | PF | CAGR |
| :--- | :---: | :---: | ---: | ---: | ---: |
| `mom_lookback` | -15% | `210` -> `178` | +0.040R | 1.11 | +2.3% |
| `mom_lookback` | +15% | `210` -> `241` | +0.044R | 1.27 | +4.4% |
| `top_k` | -15% | `3` -> `2` | +0.038R | 1.27 | +3.9% |
| `top_k` | +15% | `3` -> `4` | +0.045R | 1.31 | +4.3% |
| `trend_sma` | -15% | `200` -> `170` | +0.041R | 1.40 | +5.7% |
| `trend_sma` | +15% | `200` -> `230` | +0.034R | 1.11 | +1.9% |

- **Strict 2x SPY Verdict:** **REJECTED** — Exact failure modes:
  - BELOW_2X_SPY_CAGR_HURDLE (WF +7.3%, HO +21.1%, MC Med +9.3% vs 2x SPY 33.0%).

### Strategy H: Trend-Filtered RSI(2) Mean Reversion (Connors) (Underlying ETF)
- **Locked Params (<=3):** `{"trend_len": 150, "rsi_entry": 10.0, "exit_sma_len": 3}`
- **Parameter Sensitivity (+/-15%):** **FAIL** — Fragile peak: exit_sma_len (-15% -> 2) flipped expectancy negative (-0.000R).
- **WF 2x Stress CAGR:** `+0.3%` (`+0.000R`) | **WF BIL T-Bill Cash Sweep CAGR:** `+4.0%` | **WF Days < $2,000:** `0.0%`

| Fold | Regime | Selected Params | Return | PF | Expectancy | Max DD | Trades |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Fold 1 | Late Bull + 2020 COVID Crash | `{"trend_len": 200, "rsi_entry": 5.0, "exit_sma_len": 3}` | -3.6% | 0.75 | -0.002R | 9.9% | 66 |
| Fold 2 | 2021 Low-Vol Bull | `{"trend_len": 200, "rsi_entry": 5.0, "exit_sma_len": 5}` | +7.5% | 2.11 | +0.006R | 3.8% | 46 |
| Fold 3 | 2022 Bear Market | `{"trend_len": 200, "rsi_entry": 5.0, "exit_sma_len": 5}` | -3.6% | 0.54 | -0.009R | 6.8% | 15 |
| Fold 4 | 2023-2025H1 Chop/AI Bull | `{"trend_len": 150, "rsi_entry": 18.0, "exit_sma_len": 5}` | +6.4% | 1.12 | +0.001R | 11.7% | 260 |

| Perturbed Param | Shift | Base -> Perturbed | Expectancy (R) | PF | CAGR |
| :--- | :---: | :---: | ---: | ---: | ---: |
| `trend_len` | -15% | `150` -> `127` | +0.002R | 1.26 | +3.1% |
| `trend_len` | +15% | `150` -> `172` | +0.002R | 1.16 | +2.0% |
| `rsi_entry` | -15% | `10.0` -> `8.5` | +0.002R | 1.19 | +2.2% |
| `rsi_entry` | +15% | `10.0` -> `11.5` | +0.002R | 1.15 | +2.3% |
| `exit_sma_len` | -15% | `3` -> `2` | -0.000R | 0.97 | -0.4% |
| `exit_sma_len` | +15% | `3` -> `4` | +0.001R | 1.10 | +1.2% |

- **Strict 2x SPY Verdict:** **REJECTED** — Exact failure modes:
  - PARAMETER_FRAGILITY: Fragile peak: exit_sma_len (-15% -> 2) flipped expectancy negative (-0.000R).
  - BELOW_2X_SPY_CAGR_HURDLE (WF +0.9%, HO +5.5%, MC Med +2.3% vs 2x SPY 33.0%).

### Strategy I: Cross-Asset Vol-Targeted Trend (Donchian/ATR) (Underlying ETF)
- **Locked Params (<=3):** `{"donchian_len": 55, "atr_mult": 3.8, "target_vol": 0.08}`
- **Parameter Sensitivity (+/-15%):** **PASS** — Stable across all +/-15% parameter perturbations.
- **WF 2x Stress CAGR:** `+8.8%` (`+0.036R`) | **WF BIL T-Bill Cash Sweep CAGR:** `+10.1%` | **WF Days < $2,000:** `0.0%`

| Fold | Regime | Selected Params | Return | PF | Expectancy | Max DD | Trades |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Fold 1 | Late Bull + 2020 COVID Crash | `{"donchian_len": 40, "atr_mult": 3.8, "target_vol": 0.05}` | +36.1% | 2.87 | +0.043R | 9.7% | 149 |
| Fold 2 | 2021 Low-Vol Bull | `{"donchian_len": 40, "atr_mult": 2.8, "target_vol": 0.05}` | +5.3% | 1.32 | +0.024R | 6.5% | 116 |
| Fold 3 | 2022 Bear Market | `{"donchian_len": 40, "atr_mult": 2.8, "target_vol": 0.08}` | +6.6% | 1.45 | +0.030R | 15.0% | 63 |
| Fold 4 | 2023-2025H1 Chop/AI Bull | `{"donchian_len": 80, "atr_mult": 2.8, "target_vol": 0.05}` | +4.5% | 1.12 | +0.024R | 12.0% | 189 |

| Perturbed Param | Shift | Base -> Perturbed | Expectancy (R) | PF | CAGR |
| :--- | :---: | :---: | ---: | ---: | ---: |
| `donchian_len` | -15% | `55` -> `47` | +0.033R | 1.50 | +7.9% |
| `donchian_len` | +15% | `55` -> `63` | +0.033R | 1.43 | +6.5% |
| `atr_mult` | -15% | `3.8` -> `3.23` | +0.033R | 1.61 | +8.9% |
| `atr_mult` | +15% | `3.8` -> `4.37` | +0.040R | 1.72 | +9.2% |
| `target_vol` | -15% | `0.08` -> `0.068` | +0.034R | 1.62 | +9.1% |
| `target_vol` | +15% | `0.08` -> `0.092` | +0.034R | 1.63 | +9.5% |

- **Strict 2x SPY Verdict:** **REJECTED** — Exact failure modes:
  - BELOW_2X_SPY_CAGR_HURDLE (WF +7.5%, HO +16.3%, MC Med +9.0% vs 2x SPY 33.0%).

### Strategy J: SMA-Gated 2x Leveraged ETF Trend (SSO/QLD) (Underlying ETF)
- **Locked Params (<=3):** `{"sma_len": 150, "vol_cap": 0.4, "qld_share": 0.75}`
- **Parameter Sensitivity (+/-15%):** **FAIL** — Fragile peak: sma_len (-15%) dropped PF 9.79 -> 5.47 (>40% drop).
- **WF 2x Stress CAGR:** `+30.3%` (`+0.231R`) | **WF BIL T-Bill Cash Sweep CAGR:** `+31.1%` | **WF Days < $2,000:** `0.0%`

| Fold | Regime | Selected Params | Return | PF | Expectancy | Max DD | Trades |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Fold 1 | Late Bull + 2020 COVID Crash | `{"sma_len": 150, "vol_cap": 0.28, "qld_share": 0.75}` | +131.7% | 99.00 | +0.325R | 25.4% | 6 |
| Fold 2 | 2021 Low-Vol Bull | `{"sma_len": 150, "vol_cap": 0.28, "qld_share": 0.75}` | +53.0% | 99.00 | +0.314R | 17.3% | 4 |
| Fold 3 | 2022 Bear Market | `{"sma_len": 230, "vol_cap": 0.28, "qld_share": 0.75}` | -25.5% | 0.00 | -0.166R | 25.5% | 3 |
| Fold 4 | 2023-2025H1 Chop/AI Bull | `{"sma_len": 230, "vol_cap": 0.28, "qld_share": 0.5}` | +72.0% | 5.00 | +0.176R | 23.4% | 11 |

| Perturbed Param | Shift | Base -> Perturbed | Expectancy (R) | PF | CAGR |
| :--- | :---: | :---: | ---: | ---: | ---: |
| `sma_len` | -15% | `150` -> `127` | +0.214R | 5.47 | +24.5% |
| `sma_len` | +15% | `150` -> `172` | +0.237R | 9.22 | +25.4% |
| `vol_cap` | -15% | `0.4` -> `0.34` | +0.226R | 5.04 | +22.6% |
| `vol_cap` | +15% | `0.4` -> `0.46` | +0.227R | 5.02 | +22.4% |
| `qld_share` | -15% | `0.75` -> `0.6375` | +0.223R | 6.68 | +24.9% |
| `qld_share` | +15% | `0.75` -> `0.8625` | +0.225R | 13.08 | +29.5% |

- **Strict 2x SPY Verdict:** **REJECTED** — Exact failure modes:
  - PARAMETER_FRAGILITY: Fragile peak: sma_len (-15%) dropped PF 9.79 -> 5.47 (>40% drop).
  - BELOW_2X_SPY_CAGR_HURDLE (WF +26.4%, HO +27.4%, MC Med +26.2% vs 2x SPY 33.0%).
