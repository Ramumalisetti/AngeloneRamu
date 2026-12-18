"""Unit tests for Telegram message parsing."""

from datetime import datetime, timezone
import pytest

from trading.signals.telegram_listener import parse_signal_message


def test_parse_standard_buy_signal():
    msg = """
    BUY RELIANCE CMP 2500
    TARGET: 2550
    SL: 2470
    QTY: 15
    """
    signal = parse_signal_message(msg, message_id=1001)

    assert signal is not None
    assert signal.source == "TG"
    assert signal.side == "BUY"
    assert signal.symbol == "RELIANCE"
    assert signal.exchange == "NSE"
    assert signal.entry == 2500.0
    assert signal.sl == 2470.0
    assert signal.target == 2550.0
    assert signal.qty == 15
    assert signal.message_id == 1001


def test_parse_short_mcx_signal():
    msg = """
    MCX CRUDEOILM SELL @ 6120
    SL - 6180
    TGT - 6000
    """
    signal = parse_signal_message(msg, message_id=1002)

    assert signal is not None
    assert signal.side == "SELL"
    assert signal.symbol == "CRUDEOILM"
    assert signal.exchange == "MCX"
    assert signal.entry == 6120.0
    assert signal.sl == 6180.0
    assert signal.target == 6000.0


def test_parse_nfo_options_call():
    msg = """
    BUY BANKNIFTY 51000 CE AT 350
    STOP LOSS: 300
    TARGET: 450
    """
    signal = parse_signal_message(msg, message_id=1003)

    assert signal is not None
    assert signal.side == "BUY"
    assert signal.symbol == "BANKNIFTY"
    assert signal.exchange == "NFO"
    assert signal.entry == 350.0
    assert signal.sl == 300.0


def test_ignore_signal_without_stop_loss():
    # Signals without SL MUST be rejected/ignored
    msg = """
    BUY INFY AT 1500
    TARGET: 1550
    """
    signal = parse_signal_message(msg, message_id=1004)
    assert signal is None


def test_ignore_non_trading_messages():
    chatter = [
        "Good morning everyone! Markets looking bullish today.",
        "Booked 50% profit in previous call 👍",
        "Nifty crossed 24500 hurdle",
        "Join our VIP premium channel for more calls",
    ]
    for text in chatter:
        sig = parse_signal_message(text, message_id=1005)
        assert sig is None
