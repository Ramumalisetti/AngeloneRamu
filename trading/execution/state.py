"""State and persistence module using SQLite.

Manages persistent tracking of:
- Processed Telegram message IDs for deduplication.
- Placed and tracked orders.
- Active open positions.
- Daily realized P&L.
"""

import sqlite3
import threading
from datetime import datetime, date, timezone
from pathlib import Path
from typing import Optional, List, Dict, Any

from trading.config import STATE_DB_PATH


class StateManager:
    """Thread-safe SQLite manager for orders, positions, dedup, and P&L."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = str(db_path or STATE_DB_PATH)
        self._lock = threading.Lock()
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        """Create necessary tables if they do not exist."""
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                # Deduplication table for Telegram message IDs
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS seen_messages (
                        message_id INTEGER PRIMARY KEY,
                        source TEXT NOT NULL,
                        received_at TEXT NOT NULL
                    )
                    """
                )

                # Orders table
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS orders (
                        order_id TEXT PRIMARY KEY,
                        parent_order_id TEXT,
                        source TEXT NOT NULL,
                        symbol TEXT NOT NULL,
                        exchange TEXT NOT NULL,
                        side TEXT NOT NULL,
                        qty INTEGER NOT NULL,
                        price REAL,
                        order_type TEXT NOT NULL,
                        product TEXT NOT NULL,
                        status TEXT NOT NULL,
                        tag TEXT,
                        placed_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )

                # Open positions table
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS positions (
                        symbol TEXT NOT NULL,
                        exchange TEXT NOT NULL,
                        product TEXT NOT NULL,
                        qty INTEGER NOT NULL,
                        side TEXT NOT NULL,
                        avg_price REAL NOT NULL,
                        opened_at TEXT NOT NULL,
                        PRIMARY KEY (symbol, exchange, product)
                    )
                    """
                )

                # Daily realized P&L records
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS daily_pnl (
                        date TEXT PRIMARY KEY,
                        realized_pnl REAL NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.commit()

    # --- Message Deduplication ---

    def is_message_seen(self, message_id: int) -> bool:
        """Check if message_id has already been processed."""
        if not message_id:
            return False
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT 1 FROM seen_messages WHERE message_id = ?", (message_id,))
                return cursor.fetchone() is not None

    def mark_message_seen(self, message_id: int, source: str = "TG") -> bool:
        """Mark message_id as seen. Returns True if inserted, False if already present."""
        if not message_id:
            return True
        with self._lock:
            try:
                with self._get_connection() as conn:
                    cursor = conn.cursor()
                    now_str = datetime.now(timezone.utc).isoformat()
                    cursor.execute(
                        "INSERT INTO seen_messages (message_id, source, received_at) VALUES (?, ?, ?)",
                        (message_id, source, now_str),
                    )
                    conn.commit()
                    return True
            except sqlite3.IntegrityError:
                return False

    # --- Orders ---

    def record_order(
        self,
        order_id: str,
        source: str,
        symbol: str,
        exchange: str,
        side: str,
        qty: int,
        price: Optional[float],
        order_type: str,
        product: str,
        status: str,
        tag: str = "",
        parent_order_id: Optional[str] = None,
    ) -> None:
        """Insert or update an order record."""
        with self._lock:
            with self._get_connection() as conn:
                now_str = datetime.now(timezone.utc).isoformat()
                cursor = conn.cursor()
                cursor.execute(
                    """
                    INSERT INTO orders (
                        order_id, parent_order_id, source, symbol, exchange, side,
                        qty, price, order_type, product, status, tag, placed_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(order_id) DO UPDATE SET
                        status = excluded.status,
                        updated_at = excluded.updated_at
                    """,
                    (
                        order_id,
                        parent_order_id,
                        source,
                        symbol,
                        exchange,
                        side,
                        qty,
                        price,
                        order_type,
                        product,
                        status,
                        tag,
                        now_str,
                        now_str,
                    ),
                )
                conn.commit()

    def get_order(self, order_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve order details by order_id."""
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,))
                row = cursor.fetchone()
                return dict(row) if row else None

    # --- Positions ---

    def has_open_position(self, symbol: str, exchange: Optional[str] = None) -> bool:
        """Check if an open position already exists for the given symbol."""
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                if exchange:
                    cursor.execute(
                        "SELECT 1 FROM positions WHERE symbol = ? AND exchange = ? AND qty != 0",
                        (symbol, exchange),
                    )
                else:
                    cursor.execute("SELECT 1 FROM positions WHERE symbol = ? AND qty != 0", (symbol,))
                return cursor.fetchone() is not None

    def get_open_positions_count(self) -> int:
        """Return the total number of currently open positions."""
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT COUNT(*) FROM positions WHERE qty != 0")
                row = cursor.fetchone()
                return int(row[0]) if row else 0

    def update_position(
        self, symbol: str, exchange: str, product: str, qty: int, side: str, avg_price: float
    ) -> None:
        """Update or insert a position. If qty is 0, removes the position."""
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                if qty == 0:
                    cursor.execute(
                        "DELETE FROM positions WHERE symbol = ? AND exchange = ? AND product = ?",
                        (symbol, exchange, product),
                    )
                else:
                    now_str = datetime.now(timezone.utc).isoformat()
                    cursor.execute(
                        """
                        INSERT INTO positions (symbol, exchange, product, qty, side, avg_price, opened_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(symbol, exchange, product) DO UPDATE SET
                            qty = excluded.qty,
                            side = excluded.side,
                            avg_price = excluded.avg_price
                        """,
                        (symbol, exchange, product, qty, side, avg_price, now_str),
                    )
                conn.commit()

    # --- Daily Realized P&L ---

    def get_daily_realized_loss(self, query_date: Optional[date] = None) -> float:
        """Get the total realized loss for a given date (defaults to today).

        Returns positive float representing the loss amount (e.g. 1500.0 if loss is Rs 1500).
        If PnL is positive or zero, returns 0.0.
        """
        target_date = (query_date or date.today()).isoformat()
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT realized_pnl FROM daily_pnl WHERE date = ?", (target_date,))
                row = cursor.fetchone()
                if not row:
                    return 0.0
                pnl = float(row[0])
                return -pnl if pnl < 0 else 0.0

    def add_realized_pnl(self, amount: float, pnl_date: Optional[date] = None) -> float:
        """Add to the realized P&L for a date. Amount can be positive or negative."""
        target_date = (pnl_date or date.today()).isoformat()
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                now_str = datetime.now(timezone.utc).isoformat()
                cursor.execute(
                    """
                    INSERT INTO daily_pnl (date, realized_pnl, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(date) DO UPDATE SET
                        realized_pnl = realized_pnl + excluded.realized_pnl,
                        updated_at = excluded.updated_at
                    """,
                    (target_date, amount, now_str),
                )
                conn.commit()
                cursor.execute("SELECT realized_pnl FROM daily_pnl WHERE date = ?", (target_date,))
                return float(cursor.fetchone()[0])


# Global default instance
default_state = StateManager()
