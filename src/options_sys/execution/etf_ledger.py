"""Isolated SQLite + CSV virtual $2,500 sub-ledger for fractional-share ETF A/B paper books."""

from __future__ import annotations

import csv
import json
import sqlite3
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from options_sys.config import DATA_DIR, RiskSurvivalConfig

ETF_CSV_COLUMNS: tuple[str, ...] = (
    "timestamp_utc",
    "trade_date_et",
    "book_id",
    "symbol",
    "side",
    "shares",
    "notional_usd",
    "ref_price",
    "fill_price",
    "slippage_bps",
    "reg_fee_usd",
    "realized_pnl_usd",
    "cash_after_usd",
    "equity_after_usd",
    "client_order_id",
    "alpaca_order_id",
)


@dataclass(frozen=True)
class EtfTradeRecord:
    """Single executed fractional ETF fill persisted to SQLite and CSV."""

    timestamp_utc: str
    trade_date_et: str
    book_id: str
    symbol: str
    side: str
    shares: float
    notional_usd: float
    ref_price: float
    fill_price: float
    slippage_bps: float
    reg_fee_usd: float
    realized_pnl_usd: float
    cash_after_usd: float
    equity_after_usd: float
    client_order_id: str
    alpaca_order_id: str


@dataclass
class EtfHolding:
    """Per-book fractional share lot (isolated even when sharing one Alpaca account)."""

    symbol: str
    shares: float
    avg_cost: float
    cost_basis_usd: float
    updated_at_utc: str


class EtfPaperLedger:
    """Manages an independent virtual ETF portfolio, state hydration, and equity snapshots."""

    def __init__(
        self,
        book_id: str,
        db_path: Path | None = None,
        csv_path: Path | None = None,
        risk_cfg: RiskSurvivalConfig | None = None,
    ) -> None:
        self.book_id = book_id.lower().strip()
        self.cfg = risk_cfg or RiskSurvivalConfig()
        self.db_path = db_path or (DATA_DIR / f"paper_etf_{self.book_id}.db")
        self.csv_path = csv_path or (DATA_DIR / f"paper_etf_{self.book_id}.csv")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        now_iso = datetime.now(tz=UTC).isoformat()
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS book_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    book_id TEXT NOT NULL,
                    starting_equity REAL NOT NULL,
                    virtual_cash REAL NOT NULL,
                    running_equity REAL NOT NULL,
                    peak_equity REAL NOT NULL,
                    halted INTEGER NOT NULL DEFAULT 0,
                    trading_day_counter INTEGER NOT NULL DEFAULT 0,
                    last_rebalance_date_et TEXT NOT NULL DEFAULT '',
                    strategy_state_json TEXT NOT NULL DEFAULT '{}',
                    updated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS holdings (
                    symbol TEXT PRIMARY KEY,
                    shares REAL NOT NULL,
                    avg_cost REAL NOT NULL,
                    cost_basis_usd REAL NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS trades (
                    trade_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    trade_date_et TEXT NOT NULL,
                    book_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    shares REAL NOT NULL,
                    notional_usd REAL NOT NULL,
                    ref_price REAL NOT NULL,
                    fill_price REAL NOT NULL,
                    slippage_bps REAL NOT NULL,
                    reg_fee_usd REAL NOT NULL,
                    realized_pnl_usd REAL NOT NULL,
                    cash_after_usd REAL NOT NULL,
                    equity_after_usd REAL NOT NULL,
                    client_order_id TEXT NOT NULL UNIQUE,
                    alpaca_order_id TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS equity_snapshots (
                    snapshot_date_et TEXT PRIMARY KEY,
                    timestamp_utc TEXT NOT NULL,
                    equity_usd REAL NOT NULL,
                    cash_usd REAL NOT NULL,
                    spy_close REAL NOT NULL DEFAULT 0.0,
                    weights_json TEXT NOT NULL DEFAULT '{}'
                );
                """
            )
            cur = conn.execute("SELECT id FROM book_state WHERE id = 1").fetchone()
            if cur is None:
                eq = self.cfg.starting_equity
                conn.execute(
                    """
                    INSERT INTO book_state (
                        id, book_id, starting_equity, virtual_cash, running_equity, peak_equity,
                        halted, trading_day_counter, last_rebalance_date_et, strategy_state_json, updated_at_utc
                    ) VALUES (1, ?, ?, ?, ?, ?, 0, 0, '', '{}', ?)
                    """,
                    (self.book_id, eq, eq, eq, eq, now_iso),
                )

        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as fh:
                csv.DictWriter(fh, fieldnames=ETF_CSV_COLUMNS).writeheader()

    def get_state(self) -> dict[str, object]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM book_state WHERE id = 1").fetchone()
        return {
            "book_id": str(row["book_id"]),
            "starting_equity": float(row["starting_equity"]),
            "virtual_cash": float(row["virtual_cash"]),
            "running_equity": float(row["running_equity"]),
            "peak_equity": float(row["peak_equity"]),
            "halted": bool(row["halted"]),
            "trading_day_counter": int(row["trading_day_counter"]),
            "last_rebalance_date_et": str(row["last_rebalance_date_et"]),
            "strategy_state": json.loads(str(row["strategy_state_json"] or "{}")),
            "updated_at_utc": str(row["updated_at_utc"]),
        }

    def get_holdings(self) -> dict[str, EtfHolding]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM holdings ORDER BY symbol ASC").fetchall()
        return {str(r["symbol"]): EtfHolding(**dict(r)) for r in rows if float(r["shares"]) > 1e-8}

    def list_trades(self) -> list[EtfTradeRecord]:
        cols = ", ".join(ETF_CSV_COLUMNS)
        with self._connect() as conn:
            rows = conn.execute(f"SELECT {cols} FROM trades ORDER BY trade_id ASC").fetchall()
        return [EtfTradeRecord(**dict(r)) for r in rows]

    def list_equity_snapshots(self) -> list[dict[str, object]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM equity_snapshots ORDER BY snapshot_date_et ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def save_rebalance_checkpoint(
        self,
        trade_date_et: str,
        trading_day_counter: int,
        strategy_state: dict[str, object],
        equity_usd: float,
        cash_usd: float,
        spy_close: float,
        weights: dict[str, float],
    ) -> None:
        """Persist daily mark, sleeve state, and rebalance date for crash-safe idempotency."""
        now_iso = datetime.now(tz=UTC).isoformat()
        with self._connect() as conn:
            st = conn.execute("SELECT * FROM book_state WHERE id = 1").fetchone()
            peak_eq = max(float(st["peak_equity"]), equity_usd)
            halted = int(bool(st["halted"]) or equity_usd < self.cfg.hard_halt_equity_usd)
            conn.execute(
                """
                UPDATE book_state
                SET virtual_cash = ?, running_equity = ?, peak_equity = ?, halted = ?,
                    trading_day_counter = ?, last_rebalance_date_et = ?, strategy_state_json = ?,
                    updated_at_utc = ?
                WHERE id = 1
                """,
                (
                    round(cash_usd, 6),
                    round(equity_usd, 4),
                    round(peak_eq, 4),
                    halted,
                    trading_day_counter,
                    trade_date_et,
                    json.dumps(strategy_state),
                    now_iso,
                ),
            )
            conn.execute(
                """
                INSERT INTO equity_snapshots (
                    snapshot_date_et, timestamp_utc, equity_usd, cash_usd, spy_close, weights_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(snapshot_date_et) DO UPDATE SET
                    timestamp_utc = excluded.timestamp_utc,
                    equity_usd = excluded.equity_usd,
                    cash_usd = excluded.cash_usd,
                    spy_close = excluded.spy_close,
                    weights_json = excluded.weights_json
                """,
                (
                    trade_date_et,
                    now_iso,
                    round(equity_usd, 4),
                    round(cash_usd, 4),
                    round(spy_close, 4),
                    json.dumps({k: round(v, 4) for k, v in sorted(weights.items())}),
                ),
            )

    def record_fill(
        self,
        trade_date_et: str,
        symbol: str,
        side: str,
        shares: float,
        ref_price: float,
        fill_price: float,
        client_order_id: str,
        alpaca_order_id: str,
        equity_after_estimate: float,
        reg_fee_bps: float = 0.3,
    ) -> EtfTradeRecord:
        """Apply a filled fractional ETF buy or sell strictly to this book's lot ledger."""
        now_iso = datetime.now(tz=UTC).isoformat()
        side_u = side.upper()
        notional = round(shares * fill_price, 4)
        reg_fee = round(notional * (reg_fee_bps / 10_000.0), 4) if side_u == "SELL" else 0.0
        if side_u == "BUY":
            slip_bps = ((fill_price - ref_price) / max(ref_price, 1e-6)) * 10_000.0
        else:
            slip_bps = ((ref_price - fill_price) / max(ref_price, 1e-6)) * 10_000.0

        realized_pnl = 0.0
        with self._connect() as conn:
            st = conn.execute("SELECT * FROM book_state WHERE id = 1").fetchone()
            cash = float(st["virtual_cash"])
            h_row = conn.execute("SELECT * FROM holdings WHERE symbol = ?", (symbol,)).fetchone()

            if side_u == "BUY":
                cash = max(0.0, cash - notional)
                if h_row is None:
                    conn.execute(
                        """
                        INSERT INTO holdings (symbol, shares, avg_cost, cost_basis_usd, updated_at_utc)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (symbol, shares, fill_price, notional, now_iso),
                    )
                else:
                    new_sh = float(h_row["shares"]) + shares
                    new_basis = float(h_row["cost_basis_usd"]) + notional
                    new_avg = new_basis / max(new_sh, 1e-12)
                    conn.execute(
                        """
                        UPDATE holdings
                        SET shares = ?, avg_cost = ?, cost_basis_usd = ?, updated_at_utc = ?
                        WHERE symbol = ?
                        """,
                        (new_sh, new_avg, new_basis, now_iso, symbol),
                    )
            else:
                if h_row is None:
                    raise RuntimeError(f"Attempted to sell {symbol} in book {self.book_id} with no tracked holding.")
                held_sh = float(h_row["shares"])
                sell_sh = min(held_sh, shares)
                frac = sell_sh / max(held_sh, 1e-12)
                cost_sold = float(h_row["cost_basis_usd"]) * frac
                proceeds = sell_sh * fill_price - reg_fee
                realized_pnl = round(proceeds - cost_sold, 4)
                cash += proceeds

                rem_sh = held_sh - sell_sh
                if rem_sh <= 1e-7:
                    conn.execute("DELETE FROM holdings WHERE symbol = ?", (symbol,))
                else:
                    rem_basis = max(0.0, float(h_row["cost_basis_usd"]) - cost_sold)
                    conn.execute(
                        """
                        UPDATE holdings SET shares = ?, cost_basis_usd = ?, updated_at_utc = ?
                        WHERE symbol = ?
                        """,
                        (rem_sh, rem_basis, now_iso, symbol),
                    )
                shares = sell_sh
                notional = round(sell_sh * fill_price, 4)

            peak_eq = max(float(st["peak_equity"]), equity_after_estimate)
            conn.execute(
                """
                UPDATE book_state
                SET virtual_cash = ?, running_equity = ?, peak_equity = ?, updated_at_utc = ?
                WHERE id = 1
                """,
                (round(cash, 6), round(equity_after_estimate, 4), round(peak_eq, 4), now_iso),
            )

            rec = EtfTradeRecord(
                timestamp_utc=now_iso,
                trade_date_et=trade_date_et,
                book_id=self.book_id,
                symbol=symbol,
                side=side_u,
                shares=round(shares, 6),
                notional_usd=round(notional, 2),
                ref_price=round(ref_price, 4),
                fill_price=round(fill_price, 4),
                slippage_bps=round(slip_bps, 2),
                reg_fee_usd=round(reg_fee, 4),
                realized_pnl_usd=round(realized_pnl, 2),
                cash_after_usd=round(cash, 2),
                equity_after_usd=round(equity_after_estimate, 2),
                client_order_id=client_order_id,
                alpaca_order_id=alpaca_order_id,
            )
            payload = asdict(rec)
            cols = ", ".join(ETF_CSV_COLUMNS)
            placeholders = ", ".join("?" for _ in ETF_CSV_COLUMNS)
            conn.execute(
                f"INSERT INTO trades ({cols}) VALUES ({placeholders})",
                tuple(payload[c] for c in ETF_CSV_COLUMNS),
            )

        with self.csv_path.open("a", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=ETF_CSV_COLUMNS).writerow(payload)

        return rec
