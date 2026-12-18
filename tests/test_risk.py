"""Unit tests for risk.py checks."""

import tempfile
from datetime import datetime, timezone, timedelta
from pathlib import Path
import pytest
import pytz

from trading import config
from trading.models import Signal
from trading.execution.state import StateManager
from trading.execution.risk import RiskEngine

IST = pytz.timezone("Asia/Kolkata")


@pytest.fixture
def temp_state(tmp_path):
    """Provide an isolated temporary StateManager instance."""
    db_file = tmp_path / "test_state.db"
    return StateManager(db_path=db_file)


@pytest.fixture
def risk_engine(temp_state):
    return RiskEngine(state_mgr=temp_state)


def create_sample_signal(
    symbol="RELIANCE",
    exchange="NSE",
    side="BUY",
    entry=2500.0,
    sl=2450.0,
    qty=10,
    message_id=101,
    age_seconds=10,
):
    now = datetime.now(timezone.utc)
    ts = now - timedelta(seconds=age_seconds)
    return Signal(
        source="TG",
        symbol=symbol,
        exchange=exchange,
        side=side,
        entry=entry,
        sl=sl,
        qty=qty,
        message_id=message_id,
        timestamp=ts,
    )


def test_kill_switch(risk_engine, tmp_path, monkeypatch):
    kill_file = tmp_path / "KILL"
    monkeypatch.setattr(config, "KILL_FILE", kill_file)

    # 1. No kill file
    ok, _ = risk_engine.check_kill_switch()
    assert ok is True

    # 2. Kill file created
    kill_file.touch()
    ok, reason = risk_engine.check_kill_switch()
    assert ok is False
    assert "Kill switch active" in reason


def test_duplicate_message_id(risk_engine, temp_state):
    sig = create_sample_signal(message_id=999)
    # First time: not seen
    ok, _ = risk_engine.check_duplicate_message(sig.message_id)
    assert ok is True

    # Mark as seen in state
    temp_state.mark_message_seen(sig.message_id)

    # Second time: should reject
    ok, reason = risk_engine.check_duplicate_message(sig.message_id)
    assert ok is False
    assert "Duplicate message ID" in reason


def test_stale_signal(risk_engine):
    # Fresh signal (10s old)
    fresh_sig = create_sample_signal(age_seconds=10)
    ok, _ = risk_engine.check_signal_age(fresh_sig.timestamp)
    assert ok is True

    # Stale signal (350s old > 300s limit)
    stale_sig = create_sample_signal(age_seconds=350)
    ok, reason = risk_engine.check_signal_age(stale_sig.timestamp)
    assert ok is False
    assert "Signal is stale" in reason


def test_stop_loss_requirement(risk_engine):
    # Valid SL for BUY
    sig_valid = create_sample_signal(side="BUY", entry=100.0, sl=95.0)
    ok, _ = risk_engine.check_stop_loss(sig_valid)
    assert ok is True

    # Missing SL
    sig_no_sl = Signal(source="TG", symbol="NIFTY", exchange="NSE", side="BUY", entry=100.0, sl=None)
    ok, reason = risk_engine.check_stop_loss(sig_no_sl)
    assert ok is False
    assert "stop-loss (SL) is required" in reason

    # Invalid SL for BUY (SL >= entry)
    sig_bad_sl = create_sample_signal(side="BUY", entry=100.0, sl=105.0)
    ok, reason = risk_engine.check_stop_loss(sig_bad_sl)
    assert ok is False
    assert "cannot be >= entry" in reason

    # Invalid SL for SELL (SL <= entry)
    sig_bad_sell = create_sample_signal(side="SELL", entry=100.0, sl=95.0)
    ok, reason = risk_engine.check_stop_loss(sig_bad_sell)
    assert ok is False
    assert "cannot be <= entry" in reason


def test_trading_window(risk_engine):
    # 11:00 AM IST on NSE (inside 09:15-15:30)
    dt_inside = IST.localize(datetime(2026, 11, 24, 11, 0, 0))
    ok, _ = risk_engine.check_trading_window("NSE", current_dt=dt_inside)
    assert ok is True

    # 08:30 AM IST (outside window)
    dt_early = IST.localize(datetime(2026, 11, 24, 8, 30, 0))
    ok, reason = risk_engine.check_trading_window("NSE", current_dt=dt_early)
    assert ok is False
    assert "Outside trading window" in reason

    # 16:00 PM IST (outside NSE window, but inside MCX window up to 23:30)
    dt_evening = IST.localize(datetime(2026, 11, 24, 16, 0, 0))
    ok_nse, _ = risk_engine.check_trading_window("NSE", current_dt=dt_evening)
    assert ok_nse is False
    ok_mcx, _ = risk_engine.check_trading_window("MCX", current_dt=dt_evening)
    assert ok_mcx is True


def test_daily_loss_cap(risk_engine, temp_state, monkeypatch):
    monkeypatch.setattr(config, "DAILY_LOSS_CAP_RS", 5000.0)

    # Initial loss is 0
    ok, _ = risk_engine.check_daily_loss_cap()
    assert ok is True

    # Realized loss of Rs 2000 (represented as negative PnL -2000)
    temp_state.add_realized_pnl(-2000.0)
    ok, _ = risk_engine.check_daily_loss_cap()
    assert ok is True

    # Realized loss hits 5000
    temp_state.add_realized_pnl(-3000.0)
    ok, reason = risk_engine.check_daily_loss_cap()
    assert ok is False
    assert "Daily realized loss cap hit" in reason


def test_max_open_positions(risk_engine, temp_state, monkeypatch):
    monkeypatch.setattr(config, "MAX_OPEN_POSITIONS", 2)

    # 0 positions
    ok, _ = risk_engine.check_max_open_positions()
    assert ok is True

    # 1 position
    temp_state.update_position("INFY", "NSE", "MIS", 10, "BUY", 1500.0)
    ok, _ = risk_engine.check_max_open_positions()
    assert ok is True

    # 2 positions (reaches max limit)
    temp_state.update_position("TCS", "NSE", "MIS", 5, "BUY", 3500.0)
    ok, reason = risk_engine.check_max_open_positions()
    assert ok is False
    assert "Max open positions limit reached" in reason


def test_existing_position_prevent_doubling(risk_engine, temp_state):
    temp_state.update_position("RELIANCE", "NSE", "MIS", 10, "BUY", 2500.0)

    # Attempt new signal for RELIANCE
    ok, reason = risk_engine.check_existing_position("RELIANCE", "NSE")
    assert ok is False
    assert "already has an open position" in reason

    # Another instrument is fine
    ok, _ = risk_engine.check_existing_position("TCS", "NSE")
    assert ok is True


def test_order_size_and_value(risk_engine, monkeypatch):
    monkeypatch.setattr(config, "MAX_QTY_PER_ORDER", 50)
    monkeypatch.setattr(config, "MAX_ORDER_VALUE_RS", 100000.0)

    # Exceed qty
    ok, reason = risk_engine.check_order_size_and_value(qty=60, price=500.0)
    assert ok is False
    assert "exceeds MAX_QTY_PER_ORDER" in reason

    # Exceed order value: 40 * 3000 = 120,000 > 100,000
    ok, reason = risk_engine.check_order_size_and_value(qty=40, price=3000.0)
    assert ok is False
    assert "exceeds MAX_ORDER_VALUE_RS" in reason

    # Valid
    ok, _ = risk_engine.check_order_size_and_value(qty=20, price=2000.0)
    assert ok is True


def test_slippage_check(risk_engine, monkeypatch):
    monkeypatch.setattr(config, "MAX_SLIPPAGE_PCT", 0.5)

    # LTP = 1000, Order Price = 1004 (diff = 0.4% <= 0.5%) -> PASS
    ok, _ = risk_engine.check_slippage(order_price=1004.0, ltp=1000.0)
    assert ok is True

    # LTP = 1000, Order Price = 1010 (diff = 1.0% > 0.5%) -> FAIL
    ok, reason = risk_engine.check_slippage(order_price=1010.0, ltp=1000.0)
    assert ok is False
    assert "Price too far from LTP" in reason


def test_full_validate_signal_pipeline(risk_engine, tmp_path, monkeypatch):
    kill_file = tmp_path / "KILL"
    monkeypatch.setattr(config, "KILL_FILE", kill_file)
    dt_inside = IST.localize(datetime(2026, 11, 24, 11, 0, 0))

    sig = Signal(
        source="TG",
        symbol="SBIN",
        exchange="NSE",
        side="BUY",
        entry=600.0,
        sl=590.0,
        qty=10,
        message_id=5001,
        timestamp=dt_inside.astimezone(timezone.utc) - timedelta(seconds=10),
    )

    # Should pass all checks with LTP = 601.0
    res = risk_engine.validate_signal(sig, ltp=601.0, current_dt=dt_inside)
    assert res.passed is True

    # If kill file is added, validate_signal fails immediately
    kill_file.touch()
    res2 = risk_engine.validate_signal(sig, ltp=601.0, current_dt=dt_inside)
    assert res2.passed is False
    assert "Kill switch active" in res2.reason
