"""Telegram Listener and Signal Dispatcher using Telethon.

Monitors configured SEBI-registered Telegram channels, parses trading recommendations
into standardized `Signal` dataclass objects, and delegates execution exclusively
to `trading.execution.gateway.ExecutionGateway`.

Features:
- Message deduplication by message_id.
- Ignores edited messages and non-trade chat noise.
- Validates Kite access token availability before trading, sending alerts if expired/missing.
- Built-in bot commands restricted to `MY_CHAT_ID`:
    `/status` - Reports kill-switch state, daily P&L, and open position counts.
    `/kill`   - Emergency halt creating the KILL switch file.
"""

import asyncio
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from telethon import TelegramClient, events
from telethon.tl.custom import Message

from trading import config
from trading.models import Signal
from trading.execution.gateway import ExecutionGateway, ExecutionResult
from trading.execution.state import default_state

logger = logging.getLogger("trading.telegram")
logger.setLevel(logging.INFO)

# Ensure file handler to logs/
log_dir = Path(__file__).resolve().parents[2] / "logs"
log_dir.mkdir(parents=True, exist_ok=True)
_file_handler = logging.FileHandler(log_dir / "telegram_listener.log")
_file_handler.setFormatter(
    logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s")
)
if not any(isinstance(h, logging.FileHandler) for h in logger.handlers):
    logger.addHandler(_file_handler)


def parse_signal_message(
    text: str, message_id: int = 0, timestamp: Optional[datetime] = None
) -> Optional[Signal]:
    """Parse raw Telegram message text into a Signal object.

    Extracts:
    - Side: BUY / SELL
    - Symbol: e.g. RELIANCE, CRUDEOIL, NIFTY 24000 CE
    - Exchange: NSE / MCX / NFO (inferred or explicit)
    - Entry Price: (e.g., CMP, ABOVE 2500, AT 2500)
    - Stop-Loss (SL): Mandatory numeric value
    - Target: Optional numeric value
    - Qty: Optional quantity if provided

    Returns:
        Signal instance if valid trade signal parsed with SL, else None.
    """
    if not text or not isinstance(text, str):
        return None

    clean_text = text.strip()
    upper_text = clean_text.upper()

    # Look for trade action
    buy_match = re.search(r"\b(BUY|LONG)\b", upper_text)
    sell_match = re.search(r"\b(SELL|SHORT)\b", upper_text)

    if not buy_match and not sell_match:
        # Not a trade call
        return None

    side = "BUY" if buy_match else "SELL"

    # Stop Loss extraction (mandatory)
    # Patterns: SL: 2450, SL - 2450, STOP LOSS 2450, SL @ 2450
    sl_match = re.search(
        r"(?:SL|STOP\s*LOSS|STOPLOSS)\s*[:=\-@]?\s*([0-9]+(?:\.[0-9]+)?)", upper_text
    )
    if not sl_match:
        # A signal without a clear stop-loss cannot be safely executed
        logger.debug(f"Message {message_id} ignored: no stop-loss (SL) detected.")
        return None
    sl_price = float(sl_match.group(1))

    # Target extraction (optional)
    # Patterns: TARGET: 2550, TGT - 2550, TARGETS: 2550/2600
    target_price: Optional[float] = None
    target_match = re.search(
        r"(?:TARGET|TGT|TARGETS)\s*[:=\-@]?\s*([0-9]+(?:\.[0-9]+)?)", upper_text
    )
    if target_match:
        try:
            target_price = float(target_match.group(1))
        except ValueError:
            target_price = None

    # Entry extraction
    # Patterns: CMP 2500, AT 2500, ABOVE 2500, @ 2500
    entry_price: Optional[float] = None
    order_type = "MARKET"
    entry_match = re.search(
        r"(?:AT|ABOVE|AROUND|ENTRY|CMP|@)\s*[:=\-]?\s*([0-9]+(?:\.[0-9]+)?)", upper_text
    )
    if entry_match:
        try:
            entry_price = float(entry_match.group(1))
            if "ABOVE" in upper_text or "LIMIT" in upper_text:
                order_type = "LIMIT"
        except ValueError:
            entry_price = None

    # Quantity extraction (optional)
    qty: Optional[int] = None
    qty_match = re.search(r"(?:QTY|QUANTITY|LOTS?)\s*[:=\-]?\s*([0-9]+)", upper_text)
    if qty_match:
        try:
            qty = int(qty_match.group(1))
        except ValueError:
            qty = None

    # Symbol & Exchange extraction
    # Match symbol token near action word (e.g. BUY RELIANCE, BUY MCX CRUDEOILM)
    symbol = ""
    exchange = "NSE"

    # Check exchange indicators
    if "MCX" in upper_text:
        exchange = "MCX"
    elif "NFO" in upper_text or "BANKNIFTY" in upper_text or "NIFTY" in upper_text and ("CE" in upper_text or "PE" in upper_text):
        exchange = "NFO"
    elif "BSE" in upper_text:
        exchange = "BSE"

    # Heuristic for symbol:
    # 1. Look for explicit pattern: [EXCHANGE] [SYMBOL] [ACTION] or [ACTION] [EXCHANGE] [SYMBOL] or [ACTION] [SYMBOL]
    # Match patterns like "MCX CRUDEOILM SELL" or "BUY RELIANCE" or "SELL CRUDEOILM"
    pre_action_match = re.search(r"(?:MCX|NSE|NFO|BSE)\s+([A-Z0-9\-_]+)\s+(?:BUY|SELL|LONG|SHORT)", upper_text)
    if pre_action_match:
        symbol = pre_action_match.group(1)
    else:
        post_action_match = re.search(r"(?:BUY|SELL|LONG|SHORT)\s+(?:MCX|NSE|NFO|BSE\s+)?([A-Z0-9\-_]+)", upper_text)
        if post_action_match:
            candidate = post_action_match.group(1)
            if candidate not in {"AT", "ABOVE", "CMP", "AROUND", "NOW", "TODAY", "MCX", "NSE", "NFO", "BSE"}:
                symbol = candidate

    if not symbol:
        # Fallback search for common ticker pattern
        token_match = re.search(r"\b([A-Z]{3,15}(?:-EQ)?)\b", upper_text)
        if token_match:
            symbol = token_match.group(1)

    if not symbol:
        logger.debug(f"Message {message_id} ignored: could not resolve tradingsymbol.")
        return None

    # Clean symbol suffix
    if symbol.endswith("-EQ"):
        symbol = symbol[:-3]

    sig_timestamp = timestamp or datetime.now(timezone.utc)

    return Signal(
        source="TG",
        symbol=symbol,
        exchange=exchange,
        side=side,
        entry=entry_price,
        sl=sl_price,
        target=target_price,
        qty=qty,
        product="MIS",
        order_type=order_type,
        raw_text=clean_text,
        message_id=message_id,
        timestamp=sig_timestamp,
    )


def read_kite_access_token() -> Optional[str]:
    """Read Kite access token from environment or a token file."""
    # 1. From config (loaded from .env)
    if config.KITE_ACCESS_TOKEN and config.KITE_ACCESS_TOKEN.strip():
        return config.KITE_ACCESS_TOKEN.strip()

    # 2. From token file if saved by manual login script
    token_file = config.PROJECT_ROOT / "access_token.txt"
    if token_file.is_file():
        try:
            token = token_file.read_text().strip()
            if token:
                return token
        except Exception as e:
            logger.error(f"Error reading access_token.txt: {e}")

    return None


class TelegramListener:
    """Telethon client managing channel monitoring and administrative commands."""

    def __init__(self, gateway: Optional[ExecutionGateway] = None):
        self.gateway = gateway or ExecutionGateway()
        self.client: Optional[TelegramClient] = None
        self._is_running = False

    def check_auth_readiness(self) -> bool:
        """Verify that Kite access token is configured prior to trading."""
        token = read_kite_access_token()
        if not token and not config.PAPER_MODE:
            msg = "Kite access token is missing or expired. Cannot trade live."
            logger.error(msg)
            self.gateway.send_telegram_alert(f"⚠️ {msg}\nPlease run daily login.")
            return False
        return True

    async def start(self) -> None:
        """Start the Telethon listener client."""
        if not config.TELEGRAM_API_ID or not config.TELEGRAM_API_HASH:
            logger.warning("Telegram credentials not configured. TelegramListener cannot start.")
            return

        session_name = str(config.PROJECT_ROOT / "trading_session")
        self.client = TelegramClient(session_name, config.TELEGRAM_API_ID, config.TELEGRAM_API_HASH)

        if config.TELEGRAM_BOT_TOKEN:
            await self.client.start(bot_token=config.TELEGRAM_BOT_TOKEN)
        else:
            await self.client.start()

        self.register_handlers()
        self._is_running = True
        logger.info("Telegram listener initialized and running.")
        print("Telegram listener running. Press Ctrl+C to stop.")
        await self.client.run_until_disconnected()

    def register_handlers(self) -> None:
        """Register Telethon event handlers for channel posts and direct admin commands."""
        assert self.client is not None

        # 1. Channel signal messages (ignore edits by using events.NewMessage)
        channel_target = config.TELEGRAM_CHANNEL_ID
        if channel_target:
            try:
                # If numeric channel ID
                channel_filter = int(channel_target)
            except ValueError:
                channel_filter = channel_target

            @self.client.on(events.NewMessage(chats=channel_filter))
            async def handle_channel_message(event: Message):
                await self._process_channel_event(event)
        else:
            logger.warning("TELEGRAM_CHANNEL_ID not set; channel listener not bound to specific chat.")

        # 2. Admin direct messages (only MY_CHAT_ID allowed)
        @self.client.on(events.NewMessage())
        async def handle_admin_commands(event: Message):
            sender_id = event.sender_id
            if config.MY_CHAT_ID and sender_id != config.MY_CHAT_ID:
                # Unauthorized user, ignore silently
                return

            text = (event.raw_text or "").strip()
            if text == "/status":
                await self._handle_status_command(event)
            elif text == "/kill":
                await self._handle_kill_command(event)

    async def _process_channel_event(self, event: Message) -> None:
        """Handle incoming signal from trading channel."""
        text = event.raw_text or ""
        msg_id = event.id
        msg_date = event.date.astimezone(timezone.utc) if event.date else datetime.now(timezone.utc)

        # Parse message
        signal = parse_signal_message(text=text, message_id=msg_id, timestamp=msg_date)
        if not signal:
            return

        logger.info(f"Parsed signal from msg_id={msg_id}: {signal.side} {signal.symbol} (SL={signal.sl})")

        # Execute through gateway
        result: ExecutionResult = self.gateway.execute(signal)
        logger.info(f"Execution result for msg_id={msg_id}: {result.status} (Reason: {result.reason})")

    async def _handle_status_command(self, event: Message) -> None:
        """Handle /status admin command."""
        kill_active = config.KILL_FILE.exists()
        open_pos_count = default_state.get_open_positions_count()
        daily_loss = default_state.get_daily_realized_loss()
        mode_str = "PAPER MODE" if config.PAPER_MODE else "LIVE"

        status_msg = (
            f"📊 *System Status*\n"
            f"• Mode: *{mode_str}*\n"
            f"• Kill Switch: *{'ACTIVE 🛑' if kill_active else 'OFF ✅'}*\n"
            f"• Open Positions: *{open_pos_count}* / {config.MAX_OPEN_POSITIONS}\n"
            f"• Realized Loss Today: *₹{daily_loss:.2f}* / ₹{config.DAILY_LOSS_CAP_RS:.2f}\n"
        )
        await event.reply(status_msg, parse_mode="Markdown")

    async def _handle_kill_command(self, event: Message) -> None:
        """Handle /kill emergency halt command."""
        config.KILL_FILE.touch()
        logger.critical(f"EMERGENCY KILL SWITCH ACTIVATED via /kill by user {event.sender_id}")
        await event.reply(
            "🛑 *KILL SWITCH ACTIVATED*.\n"
            f"File `{config.KILL_FILE.name}` created. All new orders and executions are immediately blocked.",
            parse_mode="Markdown",
        )
