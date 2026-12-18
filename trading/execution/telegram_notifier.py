"""Telegram 5-Minute Automated Trading Status Monitor & Notifier.

Monitors every 5 minutes:
  - MCX Live Paper Trader (CRUDEOILM & GOLDM)
  - NSE Dual-Engine (Cash Swing 75% + Intraday Options 25%)

Reports:
  1. Number of trades taken today
  2. Active positions, current price, floating P&L, trade duration
  3. Realized net profit & ROI
  4. Market status & indicators

Sends via official Telegram Bot API:
  https://api.telegram.org/bot<BOT_TOKEN>/sendMessage

Configuration (in .env):
  TELEGRAM_BOT_TOKEN=123456789:ABCdefGhIJKlmNoPQRstuVWXyz
  TELEGRAM_CHAT_ID=987654321
"""

import os
import sys
import json
import time
import logging
from pathlib import Path
from datetime import datetime, timezone, time as dtime
from zoneinfo import ZoneInfo
import requests
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Load .env
env_path = PROJECT_ROOT / ".env"
if env_path.exists():
    for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            k_clean = k.strip()
            if k_clean not in os.environ:
                os.environ[k_clean] = v.strip().strip('"').strip("'")

IST = ZoneInfo("Asia/Kolkata")
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(PROJECT_ROOT / "logs" / "telegram_notifier.log", encoding="utf-8"),
    ],
)
log = logging.getLogger("telegram_notifier")

TRADE_DIR = PROJECT_ROOT / "data" / "paper_trades"


def get_telegram_creds():
    token = os.environ.get("TELEGRAM_BOT_TOKEN") or os.environ.get("BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID") or os.environ.get("MY_CHAT_ID")
    
    # Auto-discover chat_id if user sent a message to the bot
    if token and not chat_id:
        try:
            url = f"https://api.telegram.org/bot{token}/getUpdates"
            resp = requests.get(url, timeout=5).json()
            updates = resp.get("result", [])
            if updates:
                last_msg = updates[-1].get("message") or updates[-1].get("channel_post", {})
                discovered_id = last_msg.get("chat", {}).get("id")
                if discovered_id:
                    chat_id = str(discovered_id)
                    os.environ["TELEGRAM_CHAT_ID"] = chat_id
                    env_f = PROJECT_ROOT / ".env"
                    env_content = env_f.read_text(encoding="utf-8")
                    if "TELEGRAM_CHAT_ID=" not in env_content:
                        env_f.write_text(env_content.strip() + f"\nTELEGRAM_CHAT_ID={chat_id}\n", encoding="utf-8")
                    log.info(f"🎉 Auto-discovered and saved TELEGRAM_CHAT_ID: {chat_id}")
        except Exception as e:
            log.debug(f"Auto-discover note: {e}")
            
    return token, chat_id


def send_telegram_message(message: str) -> bool:
    token, chat_id = get_telegram_creds()
    if not token or not chat_id:
        log.warning("TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID missing in .env")
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": message,
        "parse_mode": "Markdown",
        "disable_web_page_preview": True,
    }
    try:
        resp = requests.post(url, json=payload, timeout=10)
        data = resp.json()
        if data.get("ok"):
            log.info("Telegram notification sent successfully!")
            return True
        else:
            log.error(f"Telegram API error: {data.get('description')}")
            return False
    except Exception as e:
        log.error(f"Failed to send Telegram message: {e}")
        return False


def _get_paper_scoreboard() -> tuple[int, int, float]:
    """Compute overall Wins, Losses, and Net P&L across saved paper-trade CSVs."""
    wins = 0
    losses = 0
    total_pnl = 0.0
    if not TRADE_DIR.exists():
        return wins, losses, total_pnl

    for csv_path in list(TRADE_DIR.glob("mcx_trades.csv")) + list(TRADE_DIR.glob("trades_*.csv")):
        try:
            df = pd.read_csv(csv_path)
            col = "net_rs" if "net_rs" in df.columns else ("pnl_net" if "pnl_net" in df.columns else None)
            if col and not df.empty:
                vals = pd.to_numeric(df[col], errors="coerce").dropna()
                wins += int((vals > 0).sum())
                losses += int((vals <= 0).sum())
                total_pnl += float(vals.sum())
        except Exception:
            continue
    return wins, losses, total_pnl


def send_trade_signal(
    signal_type: str,          # "ENTRY", "PYRAMID", "EXIT"
    engine: str,               # "MCX", "SWING", "OPTIONS"
    symbol: str,
    side: str,
    price: float,
    sl: float = 0.0,
    tp: float = 0.0,
    pts: float = 0.0,
    pnl_rs: float = 0.0,
    lots: int = 1,
    reason: str = "",
    duration: str = "",
    notes: str = "",
    entry_price: float = 0.0,
    paper_mode: bool = True,
) -> bool:
    """Send immediate actionable entry/exit/pyramid trade signals to Telegram."""
    now_str = datetime.now(IST).strftime("%H:%M:%S")
    mode_tag = "PAPER" if paper_mode else "LIVE"

    if signal_type.upper() == "ENTRY":
        emoji = "🟢" if side.upper() == "BUY" else "🔴"
        action = f"{emoji} *[{mode_tag}] {engine} TRADE TAKEN: {symbol}*"
        msg = [
            f"{action}",
            f"🕒 *Time:* `{now_str} IST`",
            f"• *Side:* `{side}`",
            f"• *CMP (Entry):* `{price:,.2f}`",
            f"• *Stop Loss:* `{sl:,.2f}`",
            f"• *Target:* `{tp:,.2f}`" if tp > 0 else "• *Target:* `Trailing (Supertrend / 20-EMA)`",
        ]
        msg.append(f"• *Qty / Lots:* `{lots}`")
        if notes:
            msg.append(f"• *Setup:* `{notes}`")

    elif signal_type.upper() == "PYRAMID":
        msg = [
            f"🚀 *[{mode_tag}] PYRAMID ADDED (2x): {symbol}*",
            f"🕒 *Time:* `{now_str} IST`",
            f"• *Action:* `Added Lot #2 (Position Doubled)`",
            f"• *Current CMP:* `{price:,.2f}`",
            f"• *New Stop Loss:* `{sl:,.2f} (Breakeven Locked)`",
        ]
        if tp > 0:
            msg.append(f"• *Target:* `{tp:,.2f}`")

    elif signal_type.upper() == "EXIT":
        emoji = "💰" if pnl_rs > 0 else "🛑"
        wins, losses, total_pnl = _get_paper_scoreboard()
        total_trades = wins + losses
        win_rate = (wins / total_trades * 100.0) if total_trades > 0 else 0.0
        msg = [
            f"{emoji} *[{mode_tag}] {engine} TRADE CLOSED: {symbol}*",
            f"🕒 *Time:* `{now_str} IST`",
            f"• *Side:* `{side}` ({lots}x)",
        ]
        if entry_price > 0:
            msg.append(f"• *Entry CMP:* `{entry_price:,.2f}`")
        msg.extend([
            f"• *Closing CMP:* `{price:,.2f}`",
            f"• *Points Captured:* `{pts:+,.1f}`",
            f"• *Trade P&L:* `₹{pnl_rs:+,.2f}`",
            f"• *Reason:* `{reason}`",
        ])
        if duration:
            msg.append(f"• *Holding Duration:* `{duration}`")
        msg.append(f"🏆 *Scoreboard:* `{wins} Wins / {losses} Losses ({win_rate:.1f}% WR) | Total: ₹{total_pnl:+,.2f}`")
        msg.append("\n📁 _Result saved to CSV._")
    else:
        msg = [f"📢 *[{mode_tag}] {signal_type}: {symbol}* @ `{price:,.2f}`"]

    text = "\n".join(msg)
    log.info(f"Dispatching instant trade signal: {signal_type} {symbol}")
    return send_telegram_message(text)


def mcx_float_pnl(side: str, entry_price: float, live_price: float,
                  pyramid_price: float = 0.0, mult: float = 10.0) -> float:
    """Floating P&L in Rs: lot #1 from entry, lot #2 (if added) from its own fill price."""
    sign = 1.0 if side == "BUY" else -1.0
    pts = sign * (live_price - entry_price)
    if pyramid_price and pyramid_price > 0:
        pts += sign * (live_price - pyramid_price)
    return pts * mult


def build_status_report() -> str:
    now = datetime.now(IST)
    now_str = now.strftime("%Y-%m-%d %H:%M:%S")
    lines = []

    lines.append(f"📊 *ALGORITHMIC TRADING STATUS REPORT*")
    lines.append(f"🕒 *Time:* `{now_str} IST`")
    lines.append(f"🛡️ *Mode:* `PAPER TRADING (Zero Risk)`")
    lines.append("─────────────────────────")

    # 1. MCX COMMODITIES ENGINE
    mcx_state_path = TRADE_DIR / "mcx_state.json"
    mcx_trades_path = TRADE_DIR / "mcx_trades.csv"

    mcx_pos = {}
    mcx_quotes = {}
    mcx_total_pnl = 0.0
    if mcx_state_path.exists():
        try:
            with open(mcx_state_path, "r", encoding="utf-8") as f:
                s = json.load(f)
                mcx_pos = s.get("positions", {})
                mcx_quotes = s.get("live_quotes", {})
                mcx_total_pnl = s.get("total_pnl", 0.0)
        except Exception:
            pass

    mcx_trades_today = 0
    mcx_pnl_today = 0.0
    if mcx_trades_path.exists():
        try:
            df_mcx = pd.read_csv(mcx_trades_path)
            today_prefix = now.strftime("%Y-%m-%d")
            df_today = df_mcx[df_mcx["exit_time"].astype(str).str.startswith(today_prefix)]
            mcx_trades_today = len(df_today)
            mcx_pnl_today = float(pd.to_numeric(df_today["net_rs"], errors="coerce").fillna(0).sum())
        except Exception:
            pass

    # Must match the entry window in mcx_paper_trader.py (14:00 - 22:30 IST)
    now_t = now.time()
    is_weekday = now.weekday() < 5
    if is_weekday and dtime(14, 0) <= now_t <= dtime(22, 30):
        mcx_window = "LIVE Entry Window (14:00 - 22:30 IST)"
    elif is_weekday and dtime(9, 0) <= now_t < dtime(14, 0):
        mcx_window = "Monitoring (Entries open 14:00 IST)"
    elif is_weekday and dtime(22, 30) < now_t <= dtime(23, 30):
        mcx_window = "Managing open trades (No new entries, Sq-Off 23:15)"
    else:
        mcx_window = "After-hours / Standby"

    lines.append("⚡ *MCX COMMODITY ENGINE (Crude & Gold):*")
    lines.append(f"• *Session:* `{mcx_window}`")
    lines.append(
        f"• *Closed Trades Today:* `{mcx_trades_today}` | *Realized Today:* `₹{mcx_pnl_today:+,.2f}` | "
        f"*All-time:* `₹{mcx_total_pnl:+,.2f}`"
    )

    if mcx_quotes:
        for sym, q in mcx_quotes.items():
            lines.append(
                f"• *{sym}:* `₹{q.get('price', 0):,.1f}` | `ST:{q.get('st', '-')}` | "
                f"`VWAP:₹{q.get('vwap', 0):,.1f}` | `MACD:{q.get('macd_hist', 0):+.2f}`"
            )

    if mcx_pos:
        lines.append(f"• *Active Positions ({len(mcx_pos)}):*")
        for sym, p in mcx_pos.items():
            side = p.get("side", "")
            ep = p.get("entry_price", 0.0)
            sl = p.get("stop_loss", 0.0)
            etime_str = p.get("entry_time", "")
            duration_str = "Just entered"
            if etime_str:
                try:
                    et = datetime.strptime(etime_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=IST)
                    dur_mins = int((now - et).total_seconds() / 60)
                    duration_str = f"{dur_mins} mins"
                except Exception:
                    pass

            lots = p.get("lot_multiplier", 1)
            pyramid_tag = " (Pyramided 2x)" if p.get("pyramid_added") else " (1x Lot)"
            live_p = mcx_quotes.get(sym, {}).get("price", ep)
            mult = 10.0
            float_pnl = mcx_float_pnl(side, ep, live_p, p.get("pyramid_price", 0.0) if p.get("pyramid_added") else 0.0, mult)
            lines.append(f"   👉 *{sym} {side}* @ `{ep:,.1f}`{pyramid_tag}")
            lines.append(f"      LTP: `{live_p:,.1f}` | Float P&L: `₹{float_pnl:+,.0f}` | SL: `{sl:,.1f}` | Dur: `{duration_str}`")
    else:
        lines.append("• *Active Positions:* `0 (Scanning setups)`")

    lines.append("─────────────────────────")

    # 2. NSE CASH SWING & OPTIONS ENGINE
    nse_state_path = TRADE_DIR / "trader_state.json"
    today_str = now.strftime("%Y-%m-%d")
    nse_trades_path = TRADE_DIR / f"trades_{today_str}.csv"

    nse_pos = {}
    nse_total_pnl = 0.0
    if nse_state_path.exists():
        try:
            with open(nse_state_path, "r", encoding="utf-8") as f:
                s = json.load(f)
                nse_pos = s.get("swing_positions", {})
                nse_total_pnl = s.get("total_realized_pnl", 0.0)
        except Exception:
            pass

    nse_trades_today = 0
    if nse_trades_path.exists():
        try:
            df_nse = pd.read_csv(nse_trades_path)
            nse_trades_today = len(df_nse)
        except Exception:
            pass

    nse_open = (
        now.weekday() < 5
        and datetime.strptime("09:15", "%H:%M").time() <= now_t <= datetime.strptime("15:30", "%H:%M").time()
    )
    nse_status = "LIVE Market Hours (09:15 - 15:30 IST)" if nse_open else "Closed (Opens 09:15 IST)"

    lines.append("🎯 *NSE DUAL-ENGINE (Swing 75% + Options 25%):*")
    lines.append(f"• *Market Status:* `{nse_status}`")
    lines.append(f"• *Closed Trades Today:* `{nse_trades_today}` | *Cumulative P&L:* `₹{nse_total_pnl:+,.2f}`")
    lines.append(f"• *Active Swings:* `{len(nse_pos)} / 4`")

    lines.append("─────────────────────────")
    lines.append("⏱️ *Next update in 5 minutes*")

    return "\n".join(lines)


def run_telegram_loop(interval_seconds: int = 300):
    log.info(f"Starting Telegram 5-Minute Alert Daemon (Interval: {interval_seconds}s)...")
    token, chat_id = get_telegram_creds()

    # If chat_id not set, wait and auto-detect when user messages the bot
    if not chat_id:
        print("\n" + "=" * 70)
        print("  📱 WAITING FOR CONNECTION TO @DarvasRambot:")
        print("     1. Open Telegram on your phone or PC")
        print("     2. Search for: @DarvasRambot (or open https://t.me/DarvasRambot)")
        print("     3. Tap 'START' or send any message like 'hi'")
        print("=" * 70 + "\n")
        log.info("Waiting for incoming message to @DarvasRambot to auto-link chat_id...")
        while not chat_id:
            time.sleep(3)
            token, chat_id = get_telegram_creds()
            if chat_id:
                welcome_msg = (
                    "🎉 *DarvasRambot Successfully Connected!*\n\n"
                    "You will now receive automated algorithmic trading reports every 5 minutes.\n\n"
                    "Active Engines:\n"
                    "• *MCX Commodities:* CRUDEOILM & GOLDM (High-Alpha Pyramiding)\n"
                    "• *NSE Dual-Engine:* 52W High Swings (75%) + Options Spreads (25%)"
                )
                send_telegram_message(welcome_msg)
                time.sleep(1)
                send_telegram_message(build_status_report())
                log.info(f"Connected to Telegram chat_id={chat_id}! Initial reports delivered.")
                break

    # Send first message if already connected
    elif token and chat_id:
        send_telegram_message(build_status_report())

    while True:
        try:
            time.sleep(interval_seconds)
            token, chat_id = get_telegram_creds()
            if token and chat_id:
                msg = build_status_report()
                send_telegram_message(msg)
        except KeyboardInterrupt:
            log.info("Telegram notifier stopped by user.")
            break
        except Exception as e:
            log.error(f"Error in Telegram loop: {e}")
            time.sleep(10)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="5-Minute Telegram Notifier")
    parser.add_argument("--once", action="store_true", help="Send one message and exit")
    parser.add_argument("--interval", type=int, default=300, help="Interval in seconds (default 300 = 5 min)")
    args = parser.parse_args()

    if args.once:
        rep = build_status_report()
        print(rep)
        send_telegram_message(rep)
    else:
        run_telegram_loop(interval_seconds=args.interval)
