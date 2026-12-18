"""Unit tests for execution/gateway.py."""

from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, patch
import pytest
import pytz

from trading import config
from trading.models import Signal
from trading.execution.state import StateManager
from trading.execution.risk import RiskEngine
from trading.execution.gateway import ExecutionGateway, ExecutionResult

IST = pytz.timezone("Asia/Kolkata")


@pytest.fixture
def temp_state(tmp_path):
    return StateManager(db_path=tmp_path / "test_gateway_state.db")


@pytest.fixture
def risk_engine(temp_state):
    return RiskEngine(state_mgr=temp_state)


@pytest.fixture
def mock_kite():
    kite = MagicMock()
    kite.VARIETY_REGULAR = "regular"
    kite.TRANSACTION_TYPE_BUY = "BUY"
    kite.TRANSACTION_TYPE_SELL = "SELL"
    kite.ORDER_TYPE_MARKET = "MARKET"
    kite.ORDER_TYPE_LIMIT = "LIMIT"
    kite.ORDER_TYPE_SLM = "SL-M"
    kite.PRODUCT_MIS = "MIS"
    kite.PRODUCT_NRML = "NRML"
    kite.place_order.return_value = "261124000123"
    kite.quote.return_value = {"NSE:INFY": {"last_price": 1500.0}}
    kite.orders.return_value = []
    return kite


def create_valid_signal(message_id=201):
    # During mock tests, ensure signal timestamp is fresh
    now = datetime.now(timezone.utc)
    return Signal(
        source="TG",
        symbol="INFY",
        exchange="NSE",
        side="BUY",
        entry=1500.0,
        sl=1470.0,
        qty=10,
        product="MIS",
        order_type="LIMIT",
        message_id=message_id,
        timestamp=now - timedelta(seconds=5),
    )


def test_paper_mode_execution(temp_state, risk_engine, monkeypatch):
    monkeypatch.setattr(config, "PAPER_MODE", True)
    # Mock trading window to always pass
    monkeypatch.setattr(risk_engine, "check_trading_window", lambda exchange, current_dt=None: (True, ""))

    gateway = ExecutionGateway(kite_client=None, risk_engine=risk_engine, state_mgr=temp_state)
    signal = create_valid_signal(message_id=301)

    result = gateway.execute(signal)

    assert result.success is True
    assert result.status == "PAPER_TRADED"
    assert result.main_order_id.startswith("PAPER_")
    assert result.sl_order_id.startswith("PAPER_SL_")

    # Verify state recording
    assert temp_state.is_message_seen(301) is True
    assert temp_state.has_open_position("INFY", "NSE") is True

    # Order details in SQLite
    order = temp_state.get_order(result.main_order_id)
    assert order is not None
    assert order["symbol"] == "INFY"
    assert order["qty"] == 10
    assert order["status"] == "COMPLETE"


def test_dedup_rejects_second_signal(temp_state, risk_engine, monkeypatch):
    monkeypatch.setattr(config, "PAPER_MODE", True)
    monkeypatch.setattr(risk_engine, "check_trading_window", lambda exchange, current_dt=None: (True, ""))

    gateway = ExecutionGateway(kite_client=None, risk_engine=risk_engine, state_mgr=temp_state)
    signal = create_valid_signal(message_id=302)

    res1 = gateway.execute(signal)
    assert res1.success is True

    # Attempt to execute exact same signal again
    res2 = gateway.execute(signal)
    assert res2.success is False
    assert res2.status == "REJECTED"
    assert "Duplicate message ID" in res2.reason


def test_risk_rejection_blocks_order(temp_state, risk_engine, monkeypatch):
    monkeypatch.setattr(config, "PAPER_MODE", True)
    monkeypatch.setattr(risk_engine, "check_trading_window", lambda exchange, current_dt=None: (True, ""))
    # Signal without stop-loss must fail risk check
    bad_signal = Signal(
        source="TG",
        symbol="TCS",
        exchange="NSE",
        side="BUY",
        entry=3500.0,
        sl=None,  # No SL
        message_id=303,
    )
    gateway = ExecutionGateway(kite_client=None, risk_engine=risk_engine, state_mgr=temp_state)
    result = gateway.execute(bad_signal)

    assert result.success is False
    assert result.status == "REJECTED"
    assert "stop-loss" in result.reason
    assert temp_state.has_open_position("TCS") is False


def test_live_order_flow_and_sl(temp_state, risk_engine, mock_kite, monkeypatch):
    # Live mode test with mocked Kite client
    monkeypatch.setattr(config, "PAPER_MODE", False)
    monkeypatch.setattr(risk_engine, "check_trading_window", lambda exchange, current_dt=None: (True, ""))

    gateway = ExecutionGateway(kite_client=mock_kite, risk_engine=risk_engine, state_mgr=temp_state)
    signal = create_valid_signal(message_id=304)

    result = gateway.execute(signal)

    assert result.success is True
    assert result.status == "SUBMITTED"
    assert mock_kite.place_order.call_count == 2  # 1 entry order + 1 companion SL order

    # Verify calls
    first_call = mock_kite.place_order.call_args_list[0]
    assert first_call.kwargs["tradingsymbol"] == "INFY"
    assert first_call.kwargs["transaction_type"] == "BUY"

    second_call = mock_kite.place_order.call_args_list[1]
    assert second_call.kwargs["tradingsymbol"] == "INFY"
    assert second_call.kwargs["transaction_type"] == "SELL"
    assert second_call.kwargs["trigger_price"] == 1470.0


def test_token_exception_handling(temp_state, risk_engine, mock_kite, monkeypatch):
    from kiteconnect.exceptions import TokenException

    monkeypatch.setattr(config, "PAPER_MODE", False)
    monkeypatch.setattr(risk_engine, "check_trading_window", lambda exchange, current_dt=None: (True, ""))

    mock_kite.place_order.side_effect = TokenException("Token expired")
    gateway = ExecutionGateway(kite_client=mock_kite, risk_engine=risk_engine, state_mgr=temp_state)
    signal = create_valid_signal(message_id=305)

    with patch.object(gateway, "send_telegram_alert") as mock_alert:
        result = gateway.execute(signal)
        assert result.success is False
        assert result.status == "REJECTED"
        assert "Token expired" in result.reason
        mock_alert.assert_called()
