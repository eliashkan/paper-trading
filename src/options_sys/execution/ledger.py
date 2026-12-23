"""SQLite and CSV persistence layer managing the virtual $2,500 equity sub-ledger."""

from __future__ import annotations

import csv
import json
import sqlite3
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from options_sys.config import DATA_DIR, RiskSurvivalConfig

CSV_COLUMNS: tuple[str, ...] = (
    "timestamp_utc",
    "event_type",
    "underlying",
    "occ_symbol",
    "strategy",
    "dte",
    "delta_entry",
    "iv_entry",
    "quoted_bid",
    "quoted_ask",
    "signal_mid",
    "actual_fill_price",
    "realized_slippage_pct",
    "contracts",
    "exit_reason",
    "pnl_usd",
    "running_equity",
    "feed_type",
    "order_id",
)


@dataclass(frozen=True)
class LedgerEvent:
    """Single immutable trade execution record persisted to both SQLite and CSV."""

    timestamp_utc: str
    event_type: str
    underlying: str
    occ_symbol: str
    strategy: str
    dte: int
    delta_entry: float
    iv_entry: float
    quoted_bid: float
    quoted_ask: float
    signal_mid: float
    actual_fill_price: float
    realized_slippage_pct: float
    contracts: int
    exit_reason: str
    pnl_usd: float
    running_equity: float
    feed_type: str
    order_id: str


@dataclass
class TrackedPaperPosition:
    """Active open options position stored in SQLite for multi-day lifecycle management."""

    position_id: int
    strategy_id: str
    underlying: str
    structure: str
    direction: str
    occ_legs_json: str
    contracts: int
    entry_timestamp_utc: str
    expiration_date: str
    dte_entry: int
    delta_entry: float
    iv_entry: float
    quoted_bid: float
    quoted_ask: float
    signal_mid: float
    entry_fill_price: float  # positive = debit paid per share; negative = credit received per share
    max_risk_usd: float
    spread_width: float
    tp_multiple: float
    stop_loss_param: float
    trail_pct: float | None
    max_hold_days: int
    peak_liq_price: float
    dynamic_stop_floor: float | None
    feed_type: str


class PaperLedger:
    """Manages virtual $2,500 account state, open positions, and dual SQLite/CSV audit trail."""

    def __init__(
        self,
        db_path: Path | None = None,
        csv_path: Path | None = None,
        risk_cfg: RiskSurvivalConfig | None = None,
    ) -> None:
        self.cfg = risk_cfg or RiskSurvivalConfig()
        self.db_path = db_path or (DATA_DIR / "paper_ledger.db")
        self.csv_path = csv_path or (DATA_DIR / "paper_trades.csv")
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
                CREATE TABLE IF NOT EXISTS account_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    starting_equity REAL NOT NULL,
                    virtual_cash REAL NOT NULL,
                    running_equity REAL NOT NULL,
                    peak_equity REAL NOT NULL,
                    halted INTEGER NOT NULL DEFAULT 0,
                    updated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS open_positions (
                    position_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    strategy_id TEXT NOT NULL,
                    underlying TEXT NOT NULL,
                    structure TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    occ_legs_json TEXT NOT NULL,
                    contracts INTEGER NOT NULL,
                    entry_timestamp_utc TEXT NOT NULL,
                    expiration_date TEXT NOT NULL,
                    dte_entry INTEGER NOT NULL,
                    delta_entry REAL NOT NULL,
                    iv_entry REAL NOT NULL,
                    quoted_bid REAL NOT NULL,
                    quoted_ask REAL NOT NULL,
                    signal_mid REAL NOT NULL,
                    entry_fill_price REAL NOT NULL,
                    max_risk_usd REAL NOT NULL,
                    spread_width REAL NOT NULL,
                    tp_multiple REAL NOT NULL,
                    stop_loss_param REAL NOT NULL,
                    trail_pct REAL,
                    max_hold_days INTEGER NOT NULL,
                    peak_liq_price REAL NOT NULL,
                    dynamic_stop_floor REAL,
                    feed_type TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS trade_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    underlying TEXT NOT NULL,
                    occ_symbol TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    dte INTEGER NOT NULL,
                    delta_entry REAL NOT NULL,
                    iv_entry REAL NOT NULL,
                    quoted_bid REAL NOT NULL,
                    quoted_ask REAL NOT NULL,
                    signal_mid REAL NOT NULL,
                    actual_fill_price REAL NOT NULL,
                    realized_slippage_pct REAL NOT NULL,
                    contracts INTEGER NOT NULL,
                    exit_reason TEXT NOT NULL,
                    pnl_usd REAL NOT NULL,
                    running_equity REAL NOT NULL,
                    feed_type TEXT NOT NULL,
                    order_id TEXT NOT NULL
                );
                """
            )
            cur = conn.execute("SELECT id FROM account_state WHERE id = 1").fetchone()
            if cur is None:
                eq = self.cfg.starting_equity
                conn.execute(
                    """
                    INSERT INTO account_state
                    (id, starting_equity, virtual_cash, running_equity, peak_equity, halted, updated_at_utc)
                    VALUES (1, ?, ?, ?, ?, 0, ?)
                    """,
                    (eq, eq, eq, eq, now_iso),
                )

        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
                writer.writeheader()

    def get_account_state(self) -> dict[str, float | bool | str]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM account_state WHERE id = 1").fetchone()
        return {
            "starting_equity": float(row["starting_equity"]),
            "virtual_cash": float(row["virtual_cash"]),
            "running_equity": float(row["running_equity"]),
            "peak_equity": float(row["peak_equity"]),
            "halted": bool(row["halted"]),
            "updated_at_utc": str(row["updated_at_utc"]),
        }

    def list_open_positions(self) -> list[TrackedPaperPosition]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM open_positions ORDER BY position_id ASC").fetchall()
        return [TrackedPaperPosition(**dict(r)) for r in rows]

    def list_events(self) -> list[LedgerEvent]:
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {', '.join(CSV_COLUMNS)} FROM trade_events ORDER BY event_id ASC"
            ).fetchall()
        return [LedgerEvent(**dict(r)) for r in rows]

    def _append_event(self, conn: sqlite3.Connection, event: LedgerEvent) -> None:
        payload = asdict(event)
        placeholders = ", ".join("?" for _ in CSV_COLUMNS)
        cols = ", ".join(CSV_COLUMNS)
        conn.execute(
            f"INSERT INTO trade_events ({cols}) VALUES ({placeholders})",
            tuple(payload[c] for c in CSV_COLUMNS),
        )
        with self.csv_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
            writer.writerow(payload)

    def record_entry(
        self,
        strategy_id: str,
        underlying: str,
        structure: str,
        direction: str,
        occ_legs: list[dict[str, object]],
        contracts: int,
        expiration_date: str,
        dte_entry: int,
        delta_entry: float,
        iv_entry: float,
        quoted_bid: float,
        quoted_ask: float,
        signal_mid: float,
        entry_fill_price: float,
        max_risk_usd: float,
        spread_width: float,
        tp_multiple: float,
        stop_loss_param: float,
        trail_pct: float | None,
        max_hold_days: int,
        feed_type: str,
        order_id: str,
        fee_per_leg_usd: float = 0.05,
    ) -> int:
        """Persist a newly filled position, debit/credit virtual cash, and append audit row."""
        now_iso = datetime.now(tz=UTC).isoformat()
        entry_fees = contracts * len(occ_legs) * fee_per_leg_usd
        # Adverse slippage %: paying > signal_mid on debit or receiving < |signal_mid| on credit
        denom = max(0.01, abs(signal_mid))
        slip_pct = round(((entry_fill_price - signal_mid) / denom) * 100.0, 3)
        occ_label = "/".join(f"{leg['side']}:{leg['symbol']}" for leg in occ_legs)

        with self._connect() as conn:
            st = conn.execute("SELECT * FROM account_state WHERE id = 1").fetchone()
            new_cash = float(st["virtual_cash"]) - (contracts * entry_fill_price * 100.0 + entry_fees)
            run_eq = max(0.0, float(st["running_equity"]) - entry_fees)
            peak_eq = max(float(st["peak_equity"]), run_eq)
            halted = int(bool(st["halted"]) or run_eq < self.cfg.hard_halt_equity_usd)

            conn.execute(
                """
                UPDATE account_state
                SET virtual_cash = ?, running_equity = ?, peak_equity = ?, halted = ?, updated_at_utc = ?
                WHERE id = 1
                """,
                (new_cash, run_eq, peak_eq, halted, now_iso),
            )
            cur = conn.execute(
                """
                INSERT INTO open_positions (
                    strategy_id, underlying, structure, direction, occ_legs_json, contracts,
                    entry_timestamp_utc, expiration_date, dte_entry, delta_entry, iv_entry,
                    quoted_bid, quoted_ask, signal_mid, entry_fill_price, max_risk_usd,
                    spread_width, tp_multiple, stop_loss_param, trail_pct, max_hold_days,
                    peak_liq_price, dynamic_stop_floor, feed_type
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    strategy_id,
                    underlying,
                    structure,
                    direction,
                    json.dumps(occ_legs),
                    contracts,
                    now_iso,
                    expiration_date,
                    dte_entry,
                    delta_entry,
                    iv_entry,
                    quoted_bid,
                    quoted_ask,
                    signal_mid,
                    entry_fill_price,
                    max_risk_usd,
                    spread_width,
                    tp_multiple,
                    stop_loss_param,
                    trail_pct,
                    max_hold_days,
                    max(0.0, entry_fill_price),
                    None,
                    feed_type,
                ),
            )
            pos_id = int(cur.lastrowid or 0)
            self._append_event(
                conn,
                LedgerEvent(
                    timestamp_utc=now_iso,
                    event_type="ENTRY",
                    underlying=underlying,
                    occ_symbol=occ_label,
                    strategy=strategy_id,
                    dte=dte_entry,
                    delta_entry=round(delta_entry, 4),
                    iv_entry=round(iv_entry, 4),
                    quoted_bid=round(quoted_bid, 4),
                    quoted_ask=round(quoted_ask, 4),
                    signal_mid=round(signal_mid, 4),
                    actual_fill_price=round(entry_fill_price, 4),
                    realized_slippage_pct=slip_pct,
                    contracts=contracts,
                    exit_reason="ENTRY",
                    pnl_usd=round(-entry_fees, 2),
                    running_equity=round(run_eq, 2),
                    feed_type=feed_type,
                    order_id=order_id,
                ),
            )
        return pos_id

    def update_trailing_state(
        self,
        position_id: int,
        peak_liq_price: float,
        dynamic_stop_floor: float | None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE open_positions SET peak_liq_price = ?, dynamic_stop_floor = ? WHERE position_id = ?",
                (peak_liq_price, dynamic_stop_floor, position_id),
            )

    def record_exit(
        self,
        pos: TrackedPaperPosition,
        dte_remaining: int,
        quoted_bid: float,
        quoted_ask: float,
        exit_mid: float,
        exit_fill_price: float,
        exit_reason: str,
        order_id: str,
        fee_per_leg_usd: float = 0.05,
    ) -> float:
        """Close tracked position, update virtual equity & halt state, and append audit row."""
        now_iso = datetime.now(tz=UTC).isoformat()
        legs = json.loads(pos.occ_legs_json)
        n_legs = max(1, len(legs))
        total_fees = pos.contracts * n_legs * fee_per_leg_usd * 2.0
        exit_fees = pos.contracts * n_legs * fee_per_leg_usd

        gross_pnl = pos.contracts * (exit_fill_price - pos.entry_fill_price) * 100.0
        net_pnl = max(-pos.max_risk_usd, gross_pnl - total_fees)
        denom = max(0.01, abs(exit_mid))
        # On exit, receiving less than exit_mid is positive adverse slippage %
        slip_pct = round(((exit_mid - exit_fill_price) / denom) * 100.0, 3)
        occ_label = "/".join(f"{leg['side']}:{leg['symbol']}" for leg in legs)

        with self._connect() as conn:
            st = conn.execute("SELECT * FROM account_state WHERE id = 1").fetchone()
            new_cash = float(st["virtual_cash"]) + pos.contracts * exit_fill_price * 100.0 - exit_fees
            conn.execute("DELETE FROM open_positions WHERE position_id = ?", (pos.position_id,))

            # Recompute running equity from cash + remaining open position entry basis
            rem_rows = conn.execute("SELECT contracts, entry_fill_price FROM open_positions").fetchall()
            open_mark = sum(float(r["contracts"]) * float(r["entry_fill_price"]) * 100.0 for r in rem_rows)
            run_eq = max(0.0, new_cash + open_mark)
            peak_eq = max(float(st["peak_equity"]), run_eq)
            halted = int(bool(st["halted"]) or run_eq < self.cfg.hard_halt_equity_usd)

            conn.execute(
                """
                UPDATE account_state
                SET virtual_cash = ?, running_equity = ?, peak_equity = ?, halted = ?, updated_at_utc = ?
                WHERE id = 1
                """,
                (new_cash, run_eq, peak_eq, halted, now_iso),
            )
            self._append_event(
                conn,
                LedgerEvent(
                    timestamp_utc=now_iso,
                    event_type="EXIT",
                    underlying=pos.underlying,
                    occ_symbol=occ_label,
                    strategy=pos.strategy_id,
                    dte=dte_remaining,
                    delta_entry=round(pos.delta_entry, 4),
                    iv_entry=round(pos.iv_entry, 4),
                    quoted_bid=round(quoted_bid, 4),
                    quoted_ask=round(quoted_ask, 4),
                    signal_mid=round(exit_mid, 4),
                    actual_fill_price=round(exit_fill_price, 4),
                    realized_slippage_pct=slip_pct,
                    contracts=pos.contracts,
                    exit_reason=exit_reason,
                    pnl_usd=round(net_pnl, 2),
                    running_equity=round(run_eq, 2),
                    feed_type=pos.feed_type,
                    order_id=order_id,
                ),
            )
        return round(net_pnl, 2)
