"""Brutal bid-ask friction, empirical spread calibration, and commission/regulatory fee engine."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from options_sys.config import DATA_DIR, SYMBOL_MAP, FrictionConfig, LiquidityGateConfig


@dataclass(frozen=True)
class SyntheticQuote:
    """Synthetic option bid/mid/ask quote and liquidity-gate status."""

    bid: float
    mid: float
    ask: float
    spread: float
    passes_liquidity_gate: bool


class FrictionModel:
    """Models realistic option bid-ask spreads, adverse fills, and per-contract fees."""

    def __init__(
        self,
        friction_cfg: FrictionConfig | None = None,
        liquidity_cfg: LiquidityGateConfig | None = None,
        calibration_path: Path | None = None,
        stress_factor: float = 1.0,
        use_alpaca_reg_fees: bool = False,
    ) -> None:
        self.cfg = friction_cfg or FrictionConfig()
        self.liq = liquidity_cfg or LiquidityGateConfig()
        self.stress_factor = stress_factor
        self.use_alpaca_reg_fees = use_alpaca_reg_fees
        self._calibrated_half_spreads = self._load_calibrated_spreads(
            calibration_path or (DATA_DIR / "calibration_summary.json")
        )

    @staticmethod
    def _load_calibrated_spreads(path: Path) -> dict[str, float]:
        if not path.exists():
            return {}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not payload.get("probed_during_rth", False):
                # Weekend/after-hours quotes reflect pulled MM stub quotes, not RTH NBBO
                return {}
            raw_map = payload.get("symbol_spreads", {})
            out: dict[str, float] = {}
            if isinstance(raw_map, dict):
                for sym, stats in raw_map.items():
                    if isinstance(stats, dict) and "p25_half_spread_usd" in stats:
                        # p25 of whole 14-35 DTE chain reflects liquid near-the-money strikes
                        out[sym] = max(0.01, float(stats["p25_half_spread_usd"]))
            return out
        except Exception:
            return {}

    @property
    def fee_per_contract(self) -> float:
        """Per-contract fee drag per leg fill, scaled by stress_factor."""
        base = (
            self.cfg.alpaca_reg_fee_per_contract_usd
            if self.use_alpaca_reg_fees
            else self.cfg.fee_per_contract_usd
        )
        return base * self.stress_factor

    def build_quote(self, symbol: str, theo_mid: float, vix_level: float = 18.0) -> SyntheticQuote:
        """Build a realistic bid/ask quote around theoretical mid price."""
        if theo_mid <= 0.005:
            return SyntheticQuote(
                bid=0.0,
                mid=0.0,
                ask=0.01,
                spread=0.01,
                passes_liquidity_gate=False,
            )

        spec = SYMBOL_MAP.get(symbol)
        spec_half = spec.base_half_spread if spec is not None else 0.02
        # Never allow calibrated indicative noise to undercut conservative floor
        cal_half = self._calibrated_half_spreads.get(symbol, spec_half)
        base_half = max(spec_half, min(cal_half, spec_half * 2.0))

        # Higher-dollar contracts and high-VIX regimes carry wider absolute spreads
        slope = 0.004 if (spec is None or spec.is_etf) else 0.006
        price_scaled_half = max(base_half, slope * theo_mid)
        vix_mult = 1.0 + max(0.0, (vix_level - 22.0) * 0.025)
        half_spread = max(0.005, price_scaled_half * vix_mult)

        bid = max(0.01, round(theo_mid - half_spread, 2))
        ask = max(bid + 0.01, round(theo_mid + half_spread, 2))
        mid = round(0.5 * (bid + ask), 4)
        spread = round(ask - bid, 4)

        passes = (
            bid > 0.0
            and (spread / max(mid, 0.01)) <= self.liq.max_spread_pct_of_mid
            and spread <= self.liq.max_spread_abs_usd
        )
        return SyntheticQuote(
            bid=bid,
            mid=mid,
            ask=ask,
            spread=spread,
            passes_liquidity_gate=passes,
        )

    def fill_buy_price(self, quote: SyntheticQuote) -> float:
        """Adverse fill price when buying an option leg (never mid; pays toward/past ask)."""
        cross = self.cfg.spread_cross_fraction * self.stress_factor
        adverse = max(0.01 * self.stress_factor, cross * quote.spread)
        return round(quote.mid + adverse, 4)

    def fill_sell_price(self, quote: SyntheticQuote) -> float:
        """Adverse fill price when selling an option leg (never mid; sells toward/below bid)."""
        if quote.mid <= 0.0:
            return 0.0
        cross = self.cfg.spread_cross_fraction * self.stress_factor
        adverse = max(0.01 * self.stress_factor, cross * quote.spread)
        return max(0.0, round(quote.mid - adverse, 4))
