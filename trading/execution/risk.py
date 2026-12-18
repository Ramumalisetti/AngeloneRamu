"""Risk check module for the trading system.

Validates incoming signals against pre-defined safety rules and limits
specified in `trading.config`. Any failure causes the signal to be rejected
with a clear reason logged.
"""

import logging
from dataclasses import dataclass
from datetime import datetime, time, timezone
from typing import Optional, Tuple

import pytz

from trading import config
from trading.models import Signal
from trading.execution.state import StateManager, default_state

logger = logging.getLogger("trading.risk")
IST = pytz.timezone("Asia/Kolkata")


@dataclass
class RiskCheckResult:
    """Result of risk verification.

    Attributes:
        passed: True if all checks passed, False otherwise.
        reason: Explanation of failure if passed is False.
    """

    passed: bool
    reason: str = ""


class RiskEngine:
    """Evaluates signals against configured risk limits and system states."""

    def __init__(self, state_mgr: Optional[StateManager] = None):
        self.state = state_mgr or default_state

    def check_kill_switch(self) -> Tuple[bool, str]:
        """Check if KILL switch file exists or kill flag is set."""
        if config.KILL_FILE.exists():
            return False, f"Kill switch active: file '{config.KILL_FILE}' exists"
        return True, ""

    def check_trading_window(
        self, exchange: str, current_dt: Optional[datetime] = None
    ) -> Tuple[bool, str]:
        """Check if current time is within trading window for the exchange."""
        exchange_upper = exchange.upper()
        window = config.TRADING_WINDOWS.get(exchange_upper)
        if not window:
            # Fall back to NSE window if not specifically configured
            window = config.TRADING_WINDOWS.get("NSE", ("09:15", "15:30"))

        start_str, end_str = window
        try:
            start_h, start_m = map(int, start_str.split(":"))
            end_h, end_m = map(int, end_str.split(":"))
            start_time = time(start_h, start_m)
            end_time = time(end_h, end_m)
        except Exception as e:
            return False, f"Invalid trading window configuration for {exchange}: {e}"

        now_ist = (current_dt or datetime.now(timezone.utc)).astimezone(IST).time()
        if not (start_time <= now_ist <= end_time):
            return (
                False,
                f"Outside trading window for {exchange}: current {now_ist.strftime('%H:%M:%S')} IST not between {start_str} and {end_str}",
            )
        return True, ""

    def check_daily_loss_cap(self) -> Tuple[bool, str]:
        """Check if daily realized loss has exceeded DAILY_LOSS_CAP_RS."""
        if config.DAILY_LOSS_CAP_RS <= 0:
            return True, ""

        realized_loss = self.state.get_daily_realized_loss()
        if realized_loss >= config.DAILY_LOSS_CAP_RS:
            return (
                False,
                f"Daily realized loss cap hit: Rs {realized_loss:.2f} >= Rs {config.DAILY_LOSS_CAP_RS:.2f}. New entries blocked.",
            )
        return True, ""

    def check_max_open_positions(self) -> Tuple[bool, str]:
        """Check if maximum concurrent open positions limit is reached."""
        open_count = self.state.get_open_positions_count()
        if open_count >= config.MAX_OPEN_POSITIONS:
            return (
                False,
                f"Max open positions limit reached: {open_count} >= {config.MAX_OPEN_POSITIONS}",
            )
        return True, ""

    def check_existing_position(self, symbol: str, exchange: str) -> Tuple[bool, str]:
        """Ensure no open position exists for the instrument (prevent doubling up)."""
        if self.state.has_open_position(symbol=symbol, exchange=exchange):
            return (
                False,
                f"Instrument {exchange}:{symbol} already has an open position (no doubling up allowed)",
            )
        return True, ""

    def check_duplicate_message(self, message_id: int) -> Tuple[bool, str]:
        """Check if message_id has already been processed."""
        if message_id and self.state.is_message_seen(message_id):
            return False, f"Duplicate message ID {message_id} already processed"
        return True, ""

    def check_signal_age(
        self, signal_ts: datetime, current_ts: Optional[datetime] = None
    ) -> Tuple[bool, str]:
        """Check if signal is stale (older than MAX_SIGNAL_AGE_SECONDS)."""
        now = current_ts or datetime.now(timezone.utc)
        # Ensure both are timezone aware for subtraction
        if signal_ts.tzinfo is None:
            sig_dt = signal_ts.replace(tzinfo=timezone.utc)
        else:
            sig_dt = signal_ts

        if now.tzinfo is None:
            now_dt = now.replace(tzinfo=timezone.utc)
        else:
            now_dt = now

        age_seconds = (now_dt - sig_dt).total_seconds()
        if age_seconds > config.MAX_SIGNAL_AGE_SECONDS:
            return (
                False,
                f"Signal is stale: age {age_seconds:.1f}s > max {config.MAX_SIGNAL_AGE_SECONDS}s",
            )
        if age_seconds < -60:  # Allow small clock skew up to 60s
            return False, f"Signal timestamp is in the future: {age_seconds:.1f}s ahead"
        return True, ""

    def check_stop_loss(self, signal: Signal) -> Tuple[bool, str]:
        """Reject signal if stop-loss is missing or invalid."""
        if signal.sl is None or signal.sl <= 0:
            return False, "Signal rejected: stop-loss (SL) is required and must be > 0"

        # Logical check: for BUY, SL must be below entry (if entry is given)
        if signal.entry and signal.entry > 0:
            if signal.side.upper() == "BUY" and signal.sl >= signal.entry:
                return (
                    False,
                    f"Invalid SL for BUY: SL ({signal.sl}) cannot be >= entry ({signal.entry})",
                )
            if signal.side.upper() == "SELL" and signal.sl <= signal.entry:
                return (
                    False,
                    f"Invalid SL for SELL: SL ({signal.sl}) cannot be <= entry ({signal.entry})",
                )
        return True, ""

    def check_order_size_and_value(
        self, qty: int, price: float
    ) -> Tuple[bool, str]:
        """Check quantity and total order value against configured caps."""
        if qty <= 0:
            return False, f"Invalid order quantity: {qty} (must be > 0)"

        if qty > config.MAX_QTY_PER_ORDER:
            return (
                False,
                f"Order qty {qty} exceeds MAX_QTY_PER_ORDER ({config.MAX_QTY_PER_ORDER})",
            )

        if price > 0 and config.MAX_ORDER_VALUE_RS > 0:
            order_val = qty * price
            if order_val > config.MAX_ORDER_VALUE_RS:
                return (
                    False,
                    f"Order value Rs {order_val:.2f} exceeds MAX_ORDER_VALUE_RS ({config.MAX_ORDER_VALUE_RS:.2f})",
                )
        return True, ""

    def check_slippage(self, order_price: Optional[float], ltp: float) -> Tuple[bool, str]:
        """Verify that price is not too far from Kite quote LTP."""
        if not order_price or order_price <= 0:
            # Market order with no target price specified, slippage check against reference not applicable
            return True, ""

        if ltp <= 0:
            return False, f"Invalid LTP received for slippage check: {ltp}"

        slippage_pct = abs(order_price - ltp) / ltp * 100.0
        if slippage_pct > config.MAX_SLIPPAGE_PCT:
            return (
                False,
                f"Price too far from LTP: diff is {slippage_pct:.2f}% (max allowed is {config.MAX_SLIPPAGE_PCT}%, price={order_price}, LTP={ltp})",
            )
        return True, ""

    def validate_signal(
        self,
        signal: Signal,
        ltp: Optional[float] = None,
        effective_qty: Optional[int] = None,
        current_dt: Optional[datetime] = None,
    ) -> RiskCheckResult:
        """Run all risk checks sequentially in order of priority.

        Args:
            signal: Incoming Signal object.
            ltp: Current Last Traded Price from Kite quote (if available).
            effective_qty: Resolved quantity to trade.
            current_dt: Reference datetime (defaults to now).

        Returns:
            RiskCheckResult indicating pass/fail and rejection reason.
        """
        # 1. Kill switch
        ok, reason = self.check_kill_switch()
        if not ok:
            logger.warning(f"Risk rejection: {reason}")
            return RiskCheckResult(passed=False, reason=reason)

        # 2. Duplicate message
        ok, reason = self.check_duplicate_message(signal.message_id)
        if not ok:
            logger.warning(f"Risk rejection: {reason}")
            return RiskCheckResult(passed=False, reason=reason)

        # 3. Signal freshness
        ok, reason = self.check_signal_age(signal.timestamp, current_ts=current_dt)
        if not ok:
            logger.warning(f"Risk rejection: {reason}")
            return RiskCheckResult(passed=False, reason=reason)

        # 4. Trading window
        ok, reason = self.check_trading_window(signal.exchange, current_dt=current_dt)
        if not ok:
            logger.warning(f"Risk rejection: {reason}")
            return RiskCheckResult(passed=False, reason=reason)

        # 5. Stop-loss requirement
        ok, reason = self.check_stop_loss(signal)
        if not ok:
            logger.warning(f"Risk rejection: {reason}")
            return RiskCheckResult(passed=False, reason=reason)

        # 6. Daily realized loss cap
        ok, reason = self.check_daily_loss_cap()
        if not ok:
            logger.warning(f"Risk rejection: {reason}")
            return RiskCheckResult(passed=False, reason=reason)

        # 7. Max open positions
        ok, reason = self.check_max_open_positions()
        if not ok:
            logger.warning(f"Risk rejection: {reason}")
            return RiskCheckResult(passed=False, reason=reason)

        # 8. Instrument already has open position
        ok, reason = self.check_existing_position(signal.symbol, signal.exchange)
        if not ok:
            logger.warning(f"Risk rejection: {reason}")
            return RiskCheckResult(passed=False, reason=reason)

        # 9. Quantity & Order Value
        qty_to_check = effective_qty or signal.qty or config.DEFAULT_ORDER_QTY
        ref_price = signal.entry if (signal.entry and signal.entry > 0) else (ltp or 0.0)
        ok, reason = self.check_order_size_and_value(qty_to_check, ref_price)
        if not ok:
            logger.warning(f"Risk rejection: {reason}")
            return RiskCheckResult(passed=False, reason=reason)

        # 10. Slippage from LTP
        if ltp is not None and signal.entry:
            ok, reason = self.check_slippage(signal.entry, ltp)
            if not ok:
                logger.warning(f"Risk rejection: {reason}")
                return RiskCheckResult(passed=False, reason=reason)

        return RiskCheckResult(passed=True, reason="All risk checks passed")
