"""Signal model for trading system.

Defines the data structure passed from the Telegram listener (or research
module) to the execution gateway.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional


@dataclass(frozen=True)
class Signal:
    """Data class representing a trading signal.

    Attributes:
        source: Origin ("TG" or "STRAT"). Max 20 chars for order tags.
        symbol: Trading symbol, e.g. "RELIANCE", "CRUDEOILM".
        exchange: Exchange code, e.g. "NSE", "NFO", "MCX".
        side: "BUY" or "SELL".
        entry: Optional entry price. None for immediate MARKET order.
        sl: Stop-loss price. Required for risk verification.
        target: Optional target price.
        qty: Optional quantity. If None, sized according to config.
        product: "MIS" (intraday) or "NRML".
        order_type: "MARKET" or "LIMIT".
        raw_text: Original raw text from source.
        message_id: Unique message/event ID used for deduplication.
        timestamp: Time when signal was generated (UTC datetime with timezone or naive UTC).
    """

    source: str
    symbol: str
    exchange: str
    side: str
    entry: Optional[float] = None
    sl: Optional[float] = None
    target: Optional[float] = None
    qty: Optional[int] = None
    product: str = "MIS"
    order_type: str = "MARKET"
    raw_text: str = ""
    message_id: int = 0
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
