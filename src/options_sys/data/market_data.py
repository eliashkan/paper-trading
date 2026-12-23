"""Download, cache, and compute strictly causal 10-year OHLCV and macro volatility features."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from options_sys.config import CACHE_DIR, SYMBOL_MAP, SystemConfig

logger = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR = 252.0


def _normalize_yf_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten multi-index columns from yfinance and standardize OHLCV names."""
    if df.empty:
        return df
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [col[0] for col in out.columns]
    rename_map = {
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume",
    }
    out = out.rename(columns=rename_map)
    keep = [c for c in ("open", "high", "low", "close", "volume") if c in out.columns]
    out = out[keep].dropna(subset=["open", "high", "low", "close"])
    idx = pd.to_datetime(out.index)
    if idx.tz is not None:
        idx = idx.tz_convert("America/New_York").tz_localize(None)
    out.index = idx.normalize()
    out.index.name = "date"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def fetch_or_load_raw_ohlcv(
    ticker: str,
    start_date: str = "2016-01-01",
    end_date: str | None = None,
    cache_dir: Path = CACHE_DIR,
    refresh: bool = False,
) -> pd.DataFrame:
    """Load cached daily OHLCV Parquet or download from Yahoo Finance."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_name = ticker.replace("^", "IDX_")
    parquet_path = cache_dir / f"{safe_name}_daily.parquet"

    if parquet_path.exists() and not refresh:
        return pd.read_parquet(parquet_path)

    logger.info("Downloading daily history for %s from %s...", ticker, start_date)
    raw = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    clean = _normalize_yf_dataframe(raw)
    if clean.empty:
        raise RuntimeError(f"Failed to download non-empty history for {ticker}.")
    tmp_path = parquet_path.with_name(f"{parquet_path.name}.{os.getpid()}.tmp")
    clean.to_parquet(tmp_path)
    os.replace(tmp_path, parquet_path)
    return clean


def compute_yang_zhang_vol(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """Compute causal annualized Yang-Zhang OHLC realized volatility."""
    prev_close = df["close"].shift(1)
    log_oc_prev = np.log(df["open"] / prev_close)
    log_co = np.log(df["close"] / df["open"])
    log_ho = np.log(df["high"] / df["open"])
    log_lo = np.log(df["low"] / df["open"])

    rs = log_ho * (log_ho - log_co) + log_lo * (log_lo - log_co)
    var_open = log_oc_prev.rolling(window).var()
    var_close = log_co.rolling(window).var()
    var_rs = rs.rolling(window).mean()

    k = 0.34 / (1.34 + (window + 1.0) / (window - 1.0))
    yz_var = (var_open + k * var_close + (1.0 - k) * var_rs).clip(lower=1e-8)
    return np.sqrt(yz_var * TRADING_DAYS_PER_YEAR)


def build_feature_panel(
    config: SystemConfig | None = None,
    start_date: str = "2016-01-01",
    end_date: str | None = None,
    cache_dir: Path = CACHE_DIR,
    refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """Build strictly causal daily indicator and volatility DataFrames for all symbols."""
    cfg = config or SystemConfig()
    vix_df = fetch_or_load_raw_ohlcv("^VIX", start_date, end_date, cache_dir, refresh)
    irx_df = fetch_or_load_raw_ohlcv("^IRX", start_date, end_date, cache_dir, refresh)
    spy_raw = fetch_or_load_raw_ohlcv("SPY", start_date, end_date, cache_dir, refresh)

    spy_ret = np.log(spy_raw["close"] / spy_raw["close"].shift(1))
    spy_hv10 = spy_ret.rolling(10).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    spy_hv20 = spy_ret.rolling(20).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    spy_hv60 = spy_ret.rolling(60).std() * np.sqrt(TRADING_DAYS_PER_YEAR)

    macro = pd.DataFrame(index=spy_raw.index)
    macro["vix_close"] = vix_df["close"].reindex(macro.index).ffill().bfill()
    macro["vix_5d_chg"] = macro["vix_close"] / macro["vix_close"].shift(5) - 1.0
    # ^IRX is quoted in annualized percentage points (e.g., 4.50 -> 0.045)
    macro["risk_free_rate"] = (
        (irx_df["close"].reindex(macro.index).ffill().bfill() / 100.0).clip(lower=0.0, upper=0.12)
    )
    macro["spy_hv10"] = spy_hv10
    macro["spy_hv20"] = spy_hv20
    macro["spy_hv60"] = spy_hv60
    # Empirical market VRP ratio anchored by actual VIX vs SPY realized vol
    macro["market_vrp_ratio"] = (
        (macro["vix_close"] / 100.0) / macro["spy_hv20"].clip(lower=0.06)
    ).clip(lower=0.85, upper=1.85)

    panel: dict[str, pd.DataFrame] = {}
    for spec in cfg.universe:
        raw = (
            spy_raw.copy()
            if spec.symbol == "SPY"
            else fetch_or_load_raw_ohlcv(spec.symbol, start_date, end_date, cache_dir, refresh)
        )
        df = raw.join(macro, how="inner")
        df["log_ret"] = np.log(df["close"] / df["close"].shift(1))
        df["hv10"] = df["log_ret"].rolling(10).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
        df["hv20"] = df["log_ret"].rolling(20).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
        df["hv60"] = df["log_ret"].rolling(60).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
        df["yz_hv20"] = compute_yang_zhang_vol(df, window=20)

        # Blend short/medium realized vol with regime-calibrated VRP multiplier for synthetic ATM IV
        blended_rv = 0.65 * df[["hv20", "yz_hv20"]].max(axis=1) + 0.35 * df["hv60"]
        regime_mult = 0.55 * spec.vrp_base + 0.45 * df["market_vrp_ratio"]
        df["synth_iv_atm"] = (blended_rv * regime_mult).clip(lower=0.08, upper=1.80)

        iv_min_252 = df["synth_iv_atm"].rolling(252, min_periods=60).min()
        iv_max_252 = df["synth_iv_atm"].rolling(252, min_periods=60).max()
        iv_span = (iv_max_252 - iv_min_252).replace(0.0, np.nan)
        df["ivr_252"] = (((df["synth_iv_atm"] - iv_min_252) / iv_span) * 100.0).fillna(50.0).clip(0.0, 100.0)

        # Trend, volatility compression, and breakout features (strictly causal at close t)
        df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
        df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
        df["sma20"] = df["close"].rolling(20).mean()
        df["std20"] = df["close"].rolling(20).std()

        prev_c = df["close"].shift(1)
        tr = pd.concat(
            [
                df["high"] - df["low"],
                (df["high"] - prev_c).abs(),
                (df["low"] - prev_c).abs(),
            ],
            axis=1,
        ).max(axis=1)
        df["atr14"] = tr.rolling(14).mean()
        df["atr20"] = tr.rolling(20).mean()
        df["vol_sma20"] = df["volume"].rolling(20).mean()
        df["vol_ratio"] = df["volume"] / df["vol_sma20"].replace(0.0, np.nan)
        df["dividend_yield"] = SYMBOL_MAP[spec.symbol].dividend_yield

        panel[spec.symbol] = df.dropna(subset=["ema50", "hv60", "atr20", "synth_iv_atm"])

    return panel
