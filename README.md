# Safe Indian Markets Algorithmic Trading & Research System

A modular, safety-first Python algorithmic trading system designed for Indian markets (NSE, NFO, MCX).
- **Execution**: Receives calls from a SEBI-registered Telegram channel (via Telethon) and executes intraday orders on **Zerodha Kite Connect** with strict risk management guards and default Paper Mode (`PAPER_MODE=True`).
- **Research**: Standalone backtester using free **Angel One SmartAPI** historical data (never touches execution).

---

## Architecture & Directory Structure

```text
trading/
  config.py              # Centralized .env loader, safety flags, and risk limits
  models.py              # Immutable Signal dataclass
  signals/
    telegram_listener.py # Telethon channel listener; emits Signal objects to gateway
  execution/
    gateway.py           # ONLY file that interacts with Kite order APIs
    risk.py              # Pre-trade risk validation rules & kill-switch guards
    state.py             # SQLite persistence: deduplication, orders, positions, daily P&L
  research/
    angel_backtest.py    # Standalone strategy backtester (never imports execution/)
logs/                    # Execution and signal logs
tests/                   # Pytest unit tests for risk, gateway, and message parser
.env.example             # Template for API secrets and limit parameters
README.md                # System documentation and setup guide
```

---

## Key Safety Features

1. **Default Paper Trading**: Orders are simulated, logged, and tracked in SQLite without placing live broker orders unless `PAPER_MODE=False` is explicitly set.
2. **Dedicated Single Point of Execution**: `trading/execution/gateway.py` is the only module allowed to place or alter orders.
3. **Multi-layer Risk Engine (`risk.py`)**:
   - **Kill Switch**: Immediate halt if `KILL` file exists or `/kill` command is triggered.
   - **Mandatory Stop-Loss**: Any signal missing a stop-loss is rejected.
   - **Deduplication**: Message IDs are tracked in SQLite to prevent duplicate trade orders.
   - **Trading Windows**: Enforces market hours per exchange (NSE: 09:15–15:30, MCX: 09:15–23:30 IST).
   - **Loss Cap**: Automatically halts new entries once daily realized loss hits `DAILY_LOSS_CAP_RS`.
   - **Position Limits**: Max concurrent positions cap and anti-doubling check per instrument.
   - **Slippage Guard**: Rejects trades if price deviates beyond `MAX_SLIPPAGE_PCT` from current Kite LTP.
   - **Signal Freshness**: Stale signals older than `MAX_SIGNAL_AGE_SECONDS` are discarded.
4. **Network Retry Recovery**: Order retries only happen on network exceptions (never on broker rejections), and query existing orders first to prevent double execution.

> [!IMPORTANT]
> **Static IP Requirement for Zerodha Kite Connect**:
> Zerodha requires all API order placement endpoints to originate from an IP address whitelisted in your Kite Connect Developer Console. Ensure the server or machine running `gateway.py` has a static public IP address or VPN matching your app's registered IP.

---

## Installation & Setup

### 1. Clone & Set Up Environment

```bash
git clone <your-repo>
cd AngeloneBacktest
python -m venv venv
.\venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

### 2. Configure Environment Secrets

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

| Environment Variable | Description |
|----------------------|-------------|
| `PAPER_MODE` | `True` for simulation (default), `False` for live orders |
| `DAILY_LOSS_CAP_RS` | Maximum allowable daily realized loss in ₹ (e.g. `5000.0`) |
| `MAX_OPEN_POSITIONS` | Maximum concurrent open positions (e.g. `3`) |
| `MAX_QTY_PER_ORDER` | Max quantity allowed per order |
| `MAX_ORDER_VALUE_RS` | Max order turnover value in ₹ |
| `MAX_SLIPPAGE_PCT` | Max allowed % deviation from LTP (e.g. `0.5`%) |
| `MAX_SIGNAL_AGE_SECONDS` | Maximum allowed age of signal (e.g. `300`s) |
| `KITE_API_KEY` | Zerodha Kite Connect API key |
| `KITE_ACCESS_TOKEN` | Daily Zerodha session access token |
| `TELEGRAM_API_ID` | Telegram API ID from my.telegram.org |
| `TELEGRAM_API_HASH` | Telegram API Hash from my.telegram.org |
| `TELEGRAM_BOT_TOKEN` | Bot token for alerts and admin commands |
| `MY_CHAT_ID` | Your Telegram User ID (authorized for alerts and commands) |
| `TELEGRAM_CHANNEL_ID` | Target channel ID or username to listen to |
| `ANGEL_API_KEY` | Angel One SmartAPI key (`pBYRQsp6`) |
| `ANGEL_CLIENT` | Angel One Client ID |
| `ANGEL_PIN` | Angel One login MPIN |
| `ANGEL_TOTP_SECRET` | Angel One TOTP authenticator secret |

---

## Running the Components

### 1. Run Unit Tests

Verify all 21 risk checks, gateway flows, and Telegram message parsers:

```powershell
python -m pytest tests/ -v
```

### 2. Run the Telegram Listener

Monitors the Telegram channel and executes parsed signals via the gateway:

```powershell
python -m trading.signals.telegram_listener
```

**Admin Commands (sent from `MY_CHAT_ID`):**
- `/status` : Displays current trading mode, kill switch status, open positions, and daily realized P&L.
- `/kill`   : Creates the `KILL` file immediately, preventing any new order execution.

To reset the kill switch manually:
```powershell
Remove-Item KILL
```

### 3. Run Standalone Research Backtest

Run the MCX CRUDEOILM 15-minute Streak-style strategy backtest:

```powershell
python trading/research/angel_backtest.py
```

This runs the backtest over 90 days of 15-minute candles, displays a performance summary table, and exports all trades to `trades.csv`.

---

## Disclaimer
This software is for educational, research, and paper-trading purposes. Live trading in financial markets involves substantial risk of loss. Always test thoroughly in `PAPER_MODE=True` before deploying live capital.
