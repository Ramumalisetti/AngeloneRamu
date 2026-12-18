"""Execution Gateway for Zerodha Kite Connect orders.

This is the ONLY file in the system permitted to interact with order APIs
(kite.place_order, kite.cancel_order, kite.order_history, etc.).

Features:
- Single execution point: execute(signal) -> ExecutionResult.
- Strict PAPER_MODE=True default: logs simulated orders without sending them.
- Safety & risk integration: runs risk checks before sizing or placing orders.
- Stop-loss order placement: automatically places companion SL-M or SL-L orders.
- Persistence: records orders, updates positions, and tracks seen message IDs in SQLite.
- Retry policy: retries strictly on network/connection errors, never on rejections.
  Before retrying order placement, checks order status first to avoid duplicate orders.
- Error handling: catches token expiration, insufficient margin, RMS rejections,
  market closed, and triggers Telegram alerts.
"""

import logging
import sys
import time
import types
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Dict, Any, List
import requests

# Bypass Twisted socket restriction during KiteTicker import if ticker isn't needed
if "kiteconnect.ticker" not in sys.modules:
    _mock_ticker = types.ModuleType("kiteconnect.ticker")
    _mock_ticker.KiteTicker = type("KiteTicker", (), {})  # type: ignore
    sys.modules["kiteconnect.ticker"] = _mock_ticker

from kiteconnect import KiteConnect
from kiteconnect.exceptions import (
    KiteException,
    TokenException,
    NetworkException,
    OrderException,
    InputException,
    DataException,
)

from trading import config
from trading.models import Signal
from trading.execution.risk import RiskEngine, RiskCheckResult
from trading.execution.state import StateManager, default_state

# Set up gateway logger
logger = logging.getLogger("trading.gateway")
logger.setLevel(logging.INFO)

# Ensure file handler to logs/ directory
log_dir = Path(__file__).resolve().parents[2] / "logs"
log_dir.mkdir(parents=True, exist_ok=True)
_file_handler = logging.FileHandler(log_dir / "execution.log")
_file_handler.setFormatter(
    logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s")
)
if not any(isinstance(h, logging.FileHandler) for h in logger.handlers):
    logger.addHandler(_file_handler)


@dataclass
class ExecutionResult:
    """Result of an order execution attempt.

    Attributes:
        success: Whether the signal was accepted and executed.
        main_order_id: Broker order ID (or simulated ID in paper mode).
        sl_order_id: Broker order ID for stop-loss order (if placed).
        status: Execution status (e.g. "COMPLETE", "REJECTED", "PAPER_TRADED").
        reason: Explanation of rejection or error.
        details: Additional execution metadata.
    """

    success: bool
    main_order_id: Optional[str] = None
    sl_order_id: Optional[str] = None
    status: str = "PENDING"
    reason: str = ""
    details: Optional[Dict[str, Any]] = None


class ExecutionGateway:
    """Zerodha Kite order execution gateway with integrated safety and risk guards."""

    def __init__(
        self,
        kite_client: Optional[KiteConnect] = None,
        risk_engine: Optional[RiskEngine] = None,
        state_mgr: Optional[StateManager] = None,
    ):
        self.state = state_mgr or default_state
        self.risk = risk_engine or RiskEngine(self.state)
        self.kite = kite_client or self._init_kite()

    def _init_kite(self) -> Optional[KiteConnect]:
        """Initialize KiteConnect with credentials from config."""
        if not config.KITE_API_KEY:
            logger.info("KITE_API_KEY is not set. Gateway will operate in paper/mock mode.")
            return None

        kc = KiteConnect(api_key=config.KITE_API_KEY)
        if config.KITE_ACCESS_TOKEN:
            kc.set_access_token(config.KITE_ACCESS_TOKEN)
        return kc

    def send_telegram_alert(self, message: str) -> None:
        """Send an alert message to user's Telegram chat on errors/rejections."""
        if not config.TELEGRAM_BOT_TOKEN or not config.MY_CHAT_ID:
            logger.debug(f"Telegram credentials not configured; alert not sent: {message}")
            return

        url = f"https://api.telegram.org/bot{config.TELEGRAM_BOT_TOKEN}/sendMessage"
        payload = {
            "chat_id": config.MY_CHAT_ID,
            "text": f"🚨 [TRADING ALERT]\n{message}",
            "parse_mode": "Markdown",
        }
        try:
            resp = requests.post(url, json=payload, timeout=5)
            if resp.status_code != 200:
                logger.error(f"Failed to send Telegram alert: {resp.text}")
        except Exception as e:
            logger.error(f"Error sending Telegram alert: {e}")

    def fetch_ltp(self, exchange: str, symbol: str) -> Optional[float]:
        """Fetch current Last Traded Price from Kite quote."""
        if not self.kite or not config.KITE_ACCESS_TOKEN:
            return None

        instrument_key = f"{exchange.upper()}:{symbol.upper()}"
        try:
            quote = self.kite.quote(instrument_key)
            if instrument_key in quote:
                return float(quote[instrument_key]["last_price"])
        except TokenException:
            err_msg = "Kite access token expired or invalid while fetching LTP"
            logger.error(err_msg)
            self.send_telegram_alert(err_msg)
        except Exception as e:
            logger.warning(f"Could not fetch LTP for {instrument_key}: {e}")
        return None

    def _resolve_quantity(self, signal: Signal) -> int:
        """Determine quantity to trade from signal or default config."""
        if signal.qty is not None and signal.qty > 0:
            return signal.qty
        return config.DEFAULT_ORDER_QTY

    def _build_order_tag(self, source: str) -> str:
        """Format order tag from signal.source, truncated to max 20 chars per Zerodha specs."""
        clean_tag = "".join(c for c in source if c.isalnum() or c in "_-")
        return clean_tag[:20] if clean_tag else "BOT"

    def _check_order_status_before_retry(self, tag: str, symbol: str) -> Optional[str]:
        """Check if an order with the same tag was already registered with the broker.

        Avoids duplicate order placement following network dropouts.
        """
        if not self.kite:
            return None
        try:
            orders = self.kite.orders()
            for o in reversed(orders):
                if o.get("tag") == tag and o.get("tradingsymbol") == symbol:
                    # Found an order placed in this session with this tag
                    return o.get("order_id")
        except Exception as e:
            logger.error(f"Failed to query existing orders during retry recovery: {e}")
        return None

    def execute(self, signal: Signal) -> ExecutionResult:
        """Execute a trading signal following safety, risk, and placement protocols.

        Flow:
        1. Check message deduplication.
        2. Fetch LTP for quote slippage / validation if live.
        3. Size quantity (signal.qty or config defaults).
        4. Validate all safety rules via RiskEngine.
        5. If PAPER_MODE is True: simulate order placement, record in SQLite, and return.
        6. If live: place primary entry order with retry on network error only.
        7. Place companion Stop-Loss order (SL-M or SL).
        8. Record placed orders and position in SQLite state.
        9. Send alerts on rejections or token expiration.
        """
        logger.info(
            f"Received signal for execution: {signal.source} {signal.side} {signal.symbol} "
            f"exchange={signal.exchange} msg_id={signal.message_id} entry={signal.entry} sl={signal.sl}"
        )

        # 1. Message Deduplication check upfront
        if signal.message_id and self.state.is_message_seen(signal.message_id):
            reason = f"Duplicate message ID {signal.message_id} already processed"
            logger.warning(f"REJECTED: {reason}")
            return ExecutionResult(success=False, status="REJECTED", reason=reason)

        # 2. Fetch current LTP
        ltp = self.fetch_ltp(signal.exchange, signal.symbol)

        # 3. Resolve quantity
        effective_qty = self._resolve_quantity(signal)

        # 4. Perform risk checks
        risk_result: RiskCheckResult = self.risk.validate_signal(
            signal=signal,
            ltp=ltp,
            effective_qty=effective_qty,
        )

        if not risk_result.passed:
            logger.warning(f"REJECTED: {risk_result.reason}")
            self.send_telegram_alert(
                f"❌ Order Rejected for *{signal.symbol}* ({signal.side})\n"
                f"Reason: {risk_result.reason}\n"
                f"Source: {signal.source} | Message ID: {signal.message_id}"
            )
            return ExecutionResult(
                success=False,
                status="REJECTED",
                reason=risk_result.reason,
            )

        order_tag = self._build_order_tag(signal.source)

        # 5. PAPER_MODE Execution
        if config.PAPER_MODE:
            simulated_order_id = f"PAPER_{int(time.time() * 1000)}"
            simulated_sl_id = f"PAPER_SL_{int(time.time() * 1000) + 1}"
            fill_price = signal.entry or ltp or 100.0

            logger.info(
                f"[PAPER MODE] Simulated Order Placed: ID={simulated_order_id} {signal.side} "
                f"{effective_qty}x {signal.symbol} @ {fill_price:.2f} tag={order_tag}"
            )
            logger.info(
                f"[PAPER MODE] Simulated SL Order Placed: ID={simulated_sl_id} trigger_price={signal.sl}"
            )

            # Record in SQLite state
            if signal.message_id:
                self.state.mark_message_seen(signal.message_id, source=signal.source)

            self.state.record_order(
                order_id=simulated_order_id,
                source=signal.source,
                symbol=signal.symbol,
                exchange=signal.exchange,
                side=signal.side,
                qty=effective_qty,
                price=fill_price,
                order_type=signal.order_type,
                product=signal.product,
                status="COMPLETE",
                tag=order_tag,
            )

            self.state.record_order(
                order_id=simulated_sl_id,
                parent_order_id=simulated_order_id,
                source=signal.source,
                symbol=signal.symbol,
                exchange=signal.exchange,
                side="SELL" if signal.side.upper() == "BUY" else "BUY",
                qty=effective_qty,
                price=signal.sl,
                order_type="SL-M",
                product=signal.product,
                status="TRIGGER_PENDING",
                tag=order_tag,
            )

            # Update position
            self.state.update_position(
                symbol=signal.symbol,
                exchange=signal.exchange,
                product=signal.product,
                qty=effective_qty,
                side=signal.side,
                avg_price=fill_price,
            )

            return ExecutionResult(
                success=True,
                main_order_id=simulated_order_id,
                sl_order_id=simulated_sl_id,
                status="PAPER_TRADED",
                reason="Executed successfully in paper trading mode",
                details={"fill_price": fill_price, "qty": effective_qty, "paper": True},
            )

        # 6. LIVE Execution (PAPER_MODE is False)
        if not self.kite:
            reason = "Live trading enabled (PAPER_MODE=False), but KiteConnect client is not initialized"
            logger.error(reason)
            self.send_telegram_alert(f"🚨 {reason}")
            return ExecutionResult(success=False, status="FAILED", reason=reason)

        variety = self.kite.VARIETY_REGULAR
        transaction_type = (
            self.kite.TRANSACTION_TYPE_BUY
            if signal.side.upper() == "BUY"
            else self.kite.TRANSACTION_TYPE_SELL
        )
        order_type = (
            self.kite.ORDER_TYPE_MARKET
            if signal.order_type.upper() == "MARKET" or signal.entry is None
            else self.kite.ORDER_TYPE_LIMIT
        )
        product = (
            self.kite.PRODUCT_MIS if signal.product.upper() == "MIS" else self.kite.PRODUCT_NRML
        )

        main_order_id: Optional[str] = None
        max_retries = 2
        for attempt in range(1, max_retries + 1):
            try:
                logger.info(
                    f"Placing live order (attempt {attempt}/{max_retries}): {transaction_type} "
                    f"{effective_qty}x {signal.symbol} ({signal.exchange}) type={order_type}"
                )
                main_order_id = self.kite.place_order(
                    variety=variety,
                    exchange=signal.exchange.upper(),
                    tradingsymbol=signal.symbol.upper(),
                    transaction_type=transaction_type,
                    quantity=effective_qty,
                    product=product,
                    order_type=order_type,
                    price=signal.entry if order_type == self.kite.ORDER_TYPE_LIMIT else None,
                    tag=order_tag,
                )
                break
            except NetworkException as ne:
                logger.error(f"Network error on order placement attempt {attempt}: {ne}")
                # Check if order was actually received by broker before retrying
                existing_id = self._check_order_status_before_retry(order_tag, signal.symbol)
                if existing_id:
                    logger.info(f"Order confirmed placed with ID {existing_id} despite network drop")
                    main_order_id = existing_id
                    break
                if attempt == max_retries:
                    err_msg = f"Network failure placing order after {max_retries} attempts: {ne}"
                    self.send_telegram_alert(err_msg)
                    return ExecutionResult(success=False, status="FAILED", reason=err_msg)
                time.sleep(1)
            except TokenException as te:
                err_msg = f"Kite token expired or invalid: {te}"
                logger.error(err_msg)
                self.send_telegram_alert(err_msg)
                return ExecutionResult(success=False, status="REJECTED", reason=err_msg)
            except (OrderException, InputException, DataException) as oe:
                # RMS rejection, insufficient margin, market closed, invalid input
                err_msg = f"Broker/RMS Order Rejection: {oe}"
                logger.error(err_msg)
                self.send_telegram_alert(err_msg)
                return ExecutionResult(success=False, status="REJECTED", reason=err_msg)
            except Exception as e:
                err_msg = f"Unexpected error during live order placement: {e}"
                logger.error(err_msg)
                self.send_telegram_alert(err_msg)
                return ExecutionResult(success=False, status="FAILED", reason=err_msg)

        if not main_order_id:
            return ExecutionResult(
                success=False, status="FAILED", reason="Order ID was not received from broker"
            )

        # 7. Place Stop-Loss order
        sl_order_id: Optional[str] = None
        if signal.sl:
            sl_side = (
                self.kite.TRANSACTION_TYPE_SELL
                if signal.side.upper() == "BUY"
                else self.kite.TRANSACTION_TYPE_BUY
            )
            try:
                sl_order_id = self.kite.place_order(
                    variety=self.kite.VARIETY_REGULAR,
                    exchange=signal.exchange.upper(),
                    tradingsymbol=signal.symbol.upper(),
                    transaction_type=sl_side,
                    quantity=effective_qty,
                    product=product,
                    order_type=self.kite.ORDER_TYPE_SLM,
                    trigger_price=signal.sl,
                    tag=order_tag,
                )
                logger.info(f"SL-M order placed successfully: ID={sl_order_id} @ trigger {signal.sl}")
            except Exception as e:
                err_msg = (
                    f"CRITICAL: Primary order placed ({main_order_id}), but companion SL order failed: {e}"
                )
                logger.critical(err_msg)
                self.send_telegram_alert(f"🚨 {err_msg}")

        # 8. Record in state
        if signal.message_id:
            self.state.mark_message_seen(signal.message_id, source=signal.source)

        self.state.record_order(
            order_id=main_order_id,
            source=signal.source,
            symbol=signal.symbol,
            exchange=signal.exchange,
            side=signal.side,
            qty=effective_qty,
            price=signal.entry,
            order_type=signal.order_type,
            product=signal.product,
            status="SUBMITTED",
            tag=order_tag,
        )

        if sl_order_id:
            self.state.record_order(
                order_id=sl_order_id,
                parent_order_id=main_order_id,
                source=signal.source,
                symbol=signal.symbol,
                exchange=signal.exchange,
                side="SELL" if signal.side.upper() == "BUY" else "BUY",
                qty=effective_qty,
                price=signal.sl,
                order_type="SL-M",
                product=signal.product,
                status="TRIGGER_PENDING",
                tag=order_tag,
            )

        self.state.update_position(
            symbol=signal.symbol,
            exchange=signal.exchange,
            product=signal.product,
            qty=effective_qty,
            side=signal.side,
            avg_price=signal.entry or ltp or 0.0,
        )

        return ExecutionResult(
            success=True,
            main_order_id=main_order_id,
            sl_order_id=sl_order_id,
            status="SUBMITTED",
            reason="Live order submitted to Kite",
            details={"main_order_id": main_order_id, "sl_order_id": sl_order_id},
        )
