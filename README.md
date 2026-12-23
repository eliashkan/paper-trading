# Paper Trading — Small-Account Options Research & A/B ETF Paper Runner

Research, validation, Monte Carlo risk-of-ruin, and automated Alpaca Paper execution system built for a `$2,500` USD small-account capital base.

## Live A/B Paper Books (GitHub Actions Cron)
Workflow: `.github/workflows/etf_ab_paper.yml` runs Mon–Fri (dual DST-safe UTC schedule `13:40` / `14:40 UTC`, executing once per US trading day during `09:35–15:55 ET`). Ledgers persist on the `paper-state` orphan branch (`paper_etf_k3.*` and `paper_etf_cons.*`).

- **Option 1 (`k3` — Combo K3 Barbell):** `50% J` (SMA-gated 2x `SSO`/`QLD`) + `25% G` (Dual Momentum) + `25% H` (`RSI(2)` Mean Reversion) + `BIL` cash sweep.
- **Option 2 (`cons` — Conservative Barbell):** `50% J` (SMA-gated 2x `SSO`/`QLD`) + `50% I` (Vol-Targeted Donchian/ATR Trend) + `BIL` cash sweep.

## Reports
- [Round 1 Options Validation Report](options_validation_report.md)
- [Round 2 45–90 DTE Options & Proven ETF Report](round2_validation_report.md)

## Local Commands
```bash
pytest -v
python compare_ab_paper.py --data-dir data
python etf_paper_runner.py --book both --once --dry-run
```
