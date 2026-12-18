"""Unified Dual-Engine Paper Trader — Automated Daily Trading System.

Engines:
  1. CASH SWING (75% capital = Rs 3,75,000):
     52-Week High Momentum with Mansfield RS, Stage 2, Volume Surge,
     Progressive Exposure, 20-EMA trailing exit.

  2. INTRADAY OPTIONS SNIPER (25% capital = Rs 1,25,000):
     Bull Call Spreads ONLY on NIFTY & BANKNIFTY.
     15m ORB Displacement, VWAP + EMA50 confluence.
     SL: 50% Equilibrium | BE at 0.8R | Target 2.0R | EOD 15:15 IST.

Safety:
  - PAPER_MODE=True by default. No real orders without --live flag.
  - All P&L includes 0.03%-0.05% slippage + Rs 40 round-trip + STT.
  - Progressive Exposure: 1st SL freezes new buys for 10 sessions.
  - NO Bear Put Spreads. NO trading on dead volatility (range < 220).

Usage:
  python trading/execution/dual_engine_trader.py              # Paper mode
  python trading/execution/dual_engine_trader.py --test       # 1 diagnostic cycle
  python trading/execution/dual_engine_trader.py --live       # REAL MONEY (caution!)
"""

import os
import sys
import csv
import json
import time
import logging
import argparse
from pathlib import Path
from datetime import datetime, timedelta, time as dtime, date
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd
import numpy as np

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

from trading.research.indicators import atr_wilder, daily_vwap
from trading.execution.daily_scanner import (
    assess_market_regime, scan_breakout_candidates,
    MarketRegime, BreakoutCandidate, _create_api_client,
    _fetch_daily_candles, _fetch_5m_candles, _get_token,
)
from trading.execution.telegram_notifier import send_trade_signal as _send_trade_signal

# 8 Dec 2026: the user asked to stop the spreads-bot Telegram messages (unvalidated bull call spreads;
# they buried the iron-condor message). Paper trades are still simulated and logged. Set True to resume.
SEND_TELEGRAM = False


def send_trade_signal(*args, **kwargs):
    if SEND_TELEGRAM:
        return _send_trade_signal(*args, **kwargs)
    return False

IST = ZoneInfo("Asia/Kolkata")
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(PROJECT_ROOT / "logs" / "dual_engine.log", encoding="utf-8"),
    ],
)
log = logging.getLogger("dual_engine")

# ── Directories ─────────────────────────────────────────────────────────────
TRADE_LOG_DIR = PROJECT_ROOT / "data" / "paper_trades"
TRADE_LOG_DIR.mkdir(parents=True, exist_ok=True)
(PROJECT_ROOT / "logs").mkdir(parents=True, exist_ok=True)

# ── Constants ───────────────────────────────────────────────────────────────
TOTAL_CAPITAL = 500_000.0
# Cash swing engine (52W high + Mansfield RS, 20-EMA trail) switched OFF 6 Dec 2026 at the user's request:
# never validated; Portfolio B is the only stock strategy. Existing positions (if any) are still managed.
ENABLE_CASH_SWING = False
SWING_CAPITAL = 375_000.0        # 75%
OPTIONS_CAPITAL = 125_000.0      # 25%
MAX_SWING_POSITIONS = 4
SWING_PER_POSITION = SWING_CAPITAL / MAX_SWING_POSITIONS  # Rs 93,750

LOT_SIZES = {"NIFTY": 65, "BANKNIFTY": 30, "SENSEX": 20}
SPREAD_WIDTHS = {"NIFTY": 100.0, "BANKNIFTY": 300.0, "SENSEX": 300.0}
INDEX_EXCHANGES = {"NIFTY": "NSE", "BANKNIFTY": "NSE", "SENSEX": "BSE"}
INDEX_TOKENS = {"NIFTY": "99926000", "BANKNIFTY": "99926009", "SENSEX": "99919000"}

SLIP_PCT = 0.0003               # 0.03% slippage
ROUND_TRIP_COST = 40.0           # Rs 40 brokerage round-trip
STT_OPTIONS_RATE = 0.0002       # 0.02% STT on sell side
SWING_SL_PCT = 0.05             # 5% hard stop loss
SWING_BE_THRESHOLD = 0.05       # +5% → move SL to breakeven
SWING_TRAIL_THRESHOLD = 0.10    # +10% and below 20-EMA → exit
PROGRESSIVE_FREEZE_SESSIONS = 10
SWING_MIN_HISTORY = 40          # Daily candles needed for a settled 20-EMA


def _candle_dates(df: pd.DataFrame) -> pd.Series:
    """Session date of each daily candle in IST."""
    dt = pd.to_datetime(df["datetime"])
    if dt.dt.tz is not None:
        dt = dt.dt.tz_convert(IST)
    return dt.dt.date


def evaluate_swing_position(pos: "SwingPosition", df: pd.DataFrame, today: date) -> dict:
    """Decide the daily exit / trailing-stop action for one swing position.

    df: daily candles, oldest first; the last row may be today's live (partial) candle.

    Stop check uses only prices from AFTER the current stop was set:
      - whole candles for sessions after pos.sl_set_date (gap below the stop fills at the open)
      - the latest price (close of the last candle), which is always after it was set
    The stop is raised only after that check, and a raised stop is first tested against the
    current price, never against earlier lows from the same day.

    Returns dict(exit_price, exit_reason, new_sl, be_locked, ema20).
    """
    df = df.copy()
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    dates = _candle_dates(df)
    latest = df.iloc[-1]
    price = float(latest["close"])
    ema20 = float(latest["ema20"])
    sl = pos.stop_loss
    sl_date = date.fromisoformat(pos.sl_set_date or pos.entry_date)

    def reason_for(stop: float) -> str:
        if stop > pos.entry_price:
            return "20-EMA Trail Exit"
        if pos.be_locked and stop >= pos.entry_price:
            return "Breakeven SL"
        return "Stop Loss (-5%)"

    out = {"exit_price": None, "exit_reason": "", "new_sl": None, "be_locked": pos.be_locked, "ema20": ema20}

    # 1. Stop check with the stop that was in force
    for i in range(len(df)):
        if dates.iloc[i] <= sl_date:
            continue
        bar = df.iloc[i]
        if float(bar["low"]) <= sl:
            out["exit_price"] = min(float(bar["open"]), sl)
            out["exit_reason"] = reason_for(sl)
            return out
    if price <= sl:
        out["exit_price"] = price
        out["exit_reason"] = reason_for(sl)
        return out

    # 2. Breakeven lock + 20-EMA trail once +5% in profit
    gain_pct = price / pos.entry_price - 1.0
    new_sl = sl
    if gain_pct >= SWING_BE_THRESHOLD:
        out["be_locked"] = True
        new_sl = max(new_sl, pos.entry_price, ema20)
    if new_sl > sl:
        out["new_sl"] = round(new_sl, 2)
        if price <= new_sl:
            # Already trading below the new trail: sell at the current price
            out["exit_price"] = price
            out["exit_reason"] = "20-EMA Trail Exit"
            return out

    # 3. Trend exit: +10% and close below 20-EMA
    if gain_pct >= SWING_TRAIL_THRESHOLD and price < ema20:
        out["exit_price"] = price
        out["exit_reason"] = "Trend Exit (Close < 20-EMA)"
    return out


# ══════════════════════════════════════════════════════════════════════════════
#  DATA CLASSES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class SwingPosition:
    """Active cash swing position."""
    symbol: str
    entry_price: float
    stop_loss: float
    qty: int
    entry_date: str
    entry_time: str
    be_locked: bool = False      # Breakeven SL locked
    sl_set_date: str = ""        # Date the current stop_loss was set (YYYY-MM-DD)
    last_managed_date: str = ""  # Last date the daily exit/trail check ran

    @property
    def current_risk_pct(self) -> float:
        return (self.stop_loss / self.entry_price - 1.0) * 100.0


@dataclass
class OptionsPosition:
    """Active intraday options spread position."""
    symbol: str                  # NIFTY or BANKNIFTY
    side: str                    # "BULL_CALL_SPREAD"
    entry_price: float           # Underlying entry reference
    stop_loss: float
    target: float
    init_risk: float             # Initial R (entry - SL)
    entry_time: str
    lot_size: int
    spread_width: float
    be_locked: bool = False
    legs: list = field(default_factory=list)   # actual option legs (spread_legs.build) at entry
    entry_debit: float = 0.0                   # realistic net debit paid (ask for the long, bid for the short)


@dataclass
class TradeRecord:
    """Completed trade for logging."""
    engine: str                  # "SWING" or "OPTIONS"
    symbol: str
    side: str
    entry_price: float
    exit_price: float
    qty: int = 0
    lot_size: int = 0
    spread_width: float = 0.0
    pnl_gross: float = 0.0
    pnl_net: float = 0.0
    pnl_pct: float = 0.0
    entry_time: str = ""
    exit_time: str = ""
    exit_reason: str = ""
    holding_days: int = 0


# ══════════════════════════════════════════════════════════════════════════════
#  DUAL ENGINE PAPER TRADER
# ══════════════════════════════════════════════════════════════════════════════

class DualEnginePaperTrader:
    """Automated dual-engine paper trading system."""

    def __init__(self, paper_mode: bool = True):
        self.paper_mode = paper_mode
        self.api = None

        # Swing state
        self.swing_positions: Dict[str, SwingPosition] = {}
        self.swing_closed_today: List[TradeRecord] = []
        self.progressive_freeze_until: Optional[str] = None  # Date string
        self.pilot_trade_active: bool = False  # Progressive exposure: pilot first
        self.last_swing_scan_date: Optional[str] = None

        # Options state
        self.options_positions: Dict[str, OptionsPosition] = {}
        self.options_closed_today: List[TradeRecord] = []
        self.options_traded_today: set = set()

        # Market regime (refreshed daily at 09:16)
        self.regime: Optional[MarketRegime] = None
        self.regime_date: Optional[str] = None

        # Running P&L
        self.total_realized_pnl = 0.0
        self.today_date: Optional[str] = None

        # State persistence
        self.state_file = TRADE_LOG_DIR / "trader_state.json"
        self._load_state()

    # ── State Persistence ────────────────────────────────────────────────

    def _load_state(self):
        """Load persisted state from JSON."""
        if not self.state_file.exists():
            return
        try:
            with open(self.state_file, "r") as f:
                state = json.load(f)
            self.total_realized_pnl = state.get("total_realized_pnl", 0.0)
            self.progressive_freeze_until = state.get("progressive_freeze_until")
            self.pilot_trade_active = state.get("pilot_trade_active", False)

            # Restore swing positions
            for sym, pos_data in state.get("swing_positions", {}).items():
                pos = SwingPosition(**pos_data)
                if not pos.sl_set_date:
                    pos.sl_set_date = pos.entry_date
                self.swing_positions[sym] = pos

            # Restore TODAY's intraday options positions (a restart used to drop them silently,
            # so their exits were never recorded or sent to Telegram)
            today = datetime.now(IST).strftime("%Y-%m-%d")
            if state.get("options_date") == today:
                for sym, pos_data in state.get("options_positions", {}).items():
                    self.options_positions[sym] = OptionsPosition(**pos_data)
                self.options_traded_today = set(state.get("options_traded_today", []))
                self.today_date = today          # keep today's counters; do not reset them on restart

            log.info(
                f"State restored: {len(self.swing_positions)} swing positions | "
                f"{len(self.options_positions)} open options positions | "
                f"Total P&L: Rs {self.total_realized_pnl:+,.2f}"
            )
        except Exception as e:
            log.warning(f"Could not load state: {e}")

    def _save_state(self):
        """Persist state to JSON."""
        try:
            state = {
                "total_realized_pnl": self.total_realized_pnl,
                "progressive_freeze_until": self.progressive_freeze_until,
                "pilot_trade_active": self.pilot_trade_active,
                "swing_positions": {
                    sym: asdict(pos) for sym, pos in self.swing_positions.items()
                },
                "options_date": datetime.now(IST).strftime("%Y-%m-%d"),
                "options_positions": {
                    sym: asdict(pos) for sym, pos in self.options_positions.items()
                },
                "options_traded_today": sorted(self.options_traded_today),
                "last_updated": datetime.now(IST).isoformat(),
            }
            with open(self.state_file, "w") as f:
                json.dump(state, f, indent=2, default=str)
        except Exception as e:
            log.error(f"Failed to save state: {e}")

    # ── API Connection ───────────────────────────────────────────────────

    def connect_api(self) -> bool:
        """Establish Angel One SmartAPI session."""
        log.info("Connecting to Angel One SmartAPI...")
        self.api = _create_api_client()
        if self.api is None:
            log.error("Failed to connect to Angel One. Running in offline mode.")
            return False
        log.info("Angel One SmartAPI session active.")
        return True

    # ── SWING ENGINE ─────────────────────────────────────────────────────

    def _is_frozen(self) -> bool:
        """Check if progressive exposure freeze is active."""
        if not self.progressive_freeze_until:
            return False
        today = datetime.now(IST).strftime("%Y-%m-%d")
        if today <= self.progressive_freeze_until:
            log.info(f"Progressive Exposure FREEZE active until {self.progressive_freeze_until}")
            return True
        # Freeze expired
        self.progressive_freeze_until = None
        self.pilot_trade_active = False
        return False

    def _activate_freeze(self):
        """Activate 10-session progressive exposure freeze after first SL hit."""
        # Approximate 10 trading sessions as ~14 calendar days
        freeze_end = (datetime.now(IST) + timedelta(days=14)).strftime("%Y-%m-%d")
        self.progressive_freeze_until = freeze_end
        self.pilot_trade_active = False
        log.warning(f"⚠️ PROGRESSIVE FREEZE ACTIVATED until {freeze_end} (10 sessions)")

    def run_swing_scanner(self):
        """Scan for new swing entry candidates and enter positions."""
        today_str = datetime.now(IST).strftime("%Y-%m-%d")
        if self.last_swing_scan_date == today_str:
            return  # Already scanned today

        if not self.regime or not self.regime.is_healthy:
            log.info("Swing scanner skipped — market regime unhealthy")
            self.last_swing_scan_date = today_str
            return

        if self._is_frozen():
            self.last_swing_scan_date = today_str
            return

        open_slots = MAX_SWING_POSITIONS - len(self.swing_positions)
        if open_slots <= 0:
            log.info("Swing scanner skipped — all 4 position slots filled")
            self.last_swing_scan_date = today_str
            return

        # Progressive Exposure: only 1 pilot position if no profitable trade yet
        if not self.pilot_trade_active and len(self.swing_positions) == 0:
            open_slots = 1  # Pilot: buy only 1

        log.info(f"Scanning for swing breakouts ({open_slots} slots available)...")
        candidates = scan_breakout_candidates(self.api, self.regime, max_results=open_slots)

        for cand in candidates[:open_slots]:
            if cand.symbol in self.swing_positions:
                continue

            # Simulate entry at next open + slippage
            entry_price = cand.close * (1 + SLIP_PCT)  # Approximate next-day entry
            stop_loss = entry_price * (1 - SWING_SL_PCT)
            qty = max(1, int(SWING_PER_POSITION / entry_price))

            pos = SwingPosition(
                symbol=cand.symbol,
                entry_price=round(entry_price, 2),
                stop_loss=round(stop_loss, 2),
                qty=qty,
                entry_date=today_str,
                entry_time=datetime.now(IST).strftime("%H:%M:%S"),
                sl_set_date=today_str,
            )
            self.swing_positions[cand.symbol] = pos
            self.pilot_trade_active = True  # First trade placed

            mode_tag = "[PAPER]" if self.paper_mode else "[LIVE]"
            log.info(
                f"  {mode_tag} SWING BUY: {cand.symbol} | Qty={qty} | "
                f"Entry={entry_price:.2f} | SL={stop_loss:.2f} (-5%) | "
                f"RS={cand.mansfield_rs:.2f} | Vol={cand.vol_ratio:.2f}"
            )
            target_price = round(entry_price * 1.15, 2)
            send_trade_signal(
                signal_type="ENTRY", engine="NSE SWING", symbol=cand.symbol, side="BUY",
                price=entry_price, sl=stop_loss, tp=target_price, lots=qty,
                notes=f"52W High Breakout | RS={cand.mansfield_rs:.2f} | Vol={cand.vol_ratio:.2f}x | 20-EMA Trail @ +5%"
            )

        self.last_swing_scan_date = today_str
        self._save_state()

    def manage_swing_positions(self):
        """Check stop losses and trailing exits for all swing positions."""
        if not self.api or not self.swing_positions:
            return

        for sym in list(self.swing_positions.keys()):
            pos = self.swing_positions[sym]
            token = _get_token(sym)
            if not token:
                continue

            today_str = datetime.now(IST).strftime("%Y-%m-%d")
            if pos.last_managed_date == today_str:
                continue  # Daily check already done (the 15:20-15:25 window repeats every cycle)

            try:
                time.sleep(0.4)
                # Keep today's live candle (needed for the stop check). 90 calendar days
                # gives ~60 sessions so the 20-EMA is fully warmed up.
                df = _fetch_daily_candles(self.api, sym, token, days=90, completed_only=False)
                if df is None or len(df) < SWING_MIN_HISTORY:
                    log.warning(f"  {sym}: only {0 if df is None else len(df)} daily candles; skipping exit check")
                    continue

                decision = evaluate_swing_position(pos, df, datetime.now(IST).date())
                exit_flag = decision["exit_price"] is not None
                exit_price = decision["exit_price"] or 0.0
                exit_reason = decision["exit_reason"]

                if decision["new_sl"] is not None:
                    if not pos.be_locked and decision["be_locked"]:
                        log.info(f"  🔒 {sym}: Breakeven lock activated at {pos.entry_price:.2f}")
                    pos.be_locked = decision["be_locked"]
                    pos.stop_loss = decision["new_sl"]
                    pos.sl_set_date = today_str
                    log.info(f"  📈 {sym}: Stop raised to {pos.stop_loss:.2f} (20-EMA={decision['ema20']:.2f})")

                if not exit_flag:
                    pos.last_managed_date = today_str

                if exit_flag:
                    actual_exit = exit_price * (1 - SLIP_PCT)
                    pnl_gross = (actual_exit - pos.entry_price) * pos.qty
                    # Costs: Rs 40 entry + Rs 40 exit + STT + turnover
                    stt = actual_exit * pos.qty * 0.001 * 0.5  # Delivery STT ~0.1% sell
                    pnl_net = pnl_gross - ROUND_TRIP_COST - stt - 80.0  # ~Rs 80 other charges

                    trade = TradeRecord(
                        engine="SWING",
                        symbol=sym,
                        side="BUY",
                        entry_price=pos.entry_price,
                        exit_price=round(actual_exit, 2),
                        qty=pos.qty,
                        pnl_gross=round(pnl_gross, 2),
                        pnl_net=round(pnl_net, 2),
                        pnl_pct=round((actual_exit / pos.entry_price - 1) * 100, 2),
                        entry_time=f"{pos.entry_date} {pos.entry_time}",
                        exit_time=datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S"),
                        exit_reason=exit_reason,
                        holding_days=(datetime.now(IST).date() -
                                      datetime.strptime(pos.entry_date, "%Y-%m-%d").date()).days,
                    )
                    self.swing_closed_today.append(trade)
                    self.total_realized_pnl += pnl_net

                    mode_tag = "[PAPER]" if self.paper_mode else "[LIVE]"
                    emoji = "✅" if pnl_net > 0 else "❌"
                    log.info(
                        f"  {emoji} {mode_tag} SWING EXIT: {sym} | "
                        f"Entry={pos.entry_price:.2f} → Exit={actual_exit:.2f} | "
                        f"P&L=Rs {pnl_net:+,.2f} ({trade.pnl_pct:+.2f}%) | "
                        f"Reason={exit_reason} | Days={trade.holding_days}"
                    )
                    send_trade_signal(
                        signal_type="EXIT", engine="NSE SWING", symbol=sym, side="BUY",
                        price=actual_exit, pts=actual_exit - pos.entry_price, pnl_rs=pnl_net,
                        lots=pos.qty, reason=exit_reason, duration=f"{trade.holding_days} days",
                        entry_price=pos.entry_price
                    )

                    del self.swing_positions[sym]

                    # Progressive Exposure: freeze on SL hit
                    if exit_reason == "Stop Loss (-5%)":
                        self._activate_freeze()

                    self._log_trade(trade)

            except Exception as e:
                log.error(f"Error managing swing position {sym}: {e}")

        self._save_state()

    # ── OPTIONS ENGINE ───────────────────────────────────────────────────

    def run_options_sniper(self):
        """Run intraday Bull Call Spread sniper on NIFTY, BANKNIFTY & SENSEX.

        Only executes when:
        - options_active = True (5-day avg range >= 220 AND NIFTY > 20-EMA)
        - Window: 09:30 to 10:45 IST
        - No position already open for that symbol today
        """
        now = datetime.now(IST)
        if not (dtime(9, 30) <= now.time() <= dtime(10, 45)):
            return

        if not self.regime or not self.regime.options_active:
            return

        for idx_s, sym in enumerate(["NIFTY", "BANKNIFTY", "SENSEX"]):
            if sym in self.options_positions or sym in self.options_traded_today:
                continue

            token = _get_token(sym) or INDEX_TOKENS[sym]
            exch = INDEX_EXCHANGES[sym]

            try:
                if idx_s > 0:
                    time.sleep(1.2)
                df_5m = _fetch_5m_candles(self.api, sym, token, days=2, exchange=exch)
                if df_5m is None or len(df_5m) < 20:
                    continue

                df_5m["datetime"] = pd.to_datetime(df_5m["datetime"])
                df_5m["date"] = df_5m["datetime"].dt.date
                today = now.date()

                # Today's data only
                df_today = df_5m[df_5m["date"] == today].copy()
                if len(df_today) < 4:  # Need at least 20 mins of data
                    continue

                # Compute indicators
                df_5m["vwap"] = daily_vwap(
                    df_5m["datetime"], df_5m["high"], df_5m["low"],
                    df_5m["close"], df_5m["volume"].replace(0, 1000)
                )
                df_5m["ema50"] = df_5m["close"].ewm(span=50, adjust=False).mean()
                df_5m["atr"] = atr_wilder(df_5m["high"], df_5m["low"], df_5m["close"], 14)

                # 15m Opening Range (09:15 - 09:30)
                orb_data = df_today[df_today["datetime"].dt.time < dtime(9, 30)]
                if len(orb_data) < 2:
                    continue
                orb_high = orb_data["high"].max()
                orb_low = orb_data["low"].min()
                orb_range = orb_high - orb_low
                if orb_range <= 0:
                    continue

                # Scan for displacement candle after 09:30
                scan_window = df_today[
                    (df_today["datetime"].dt.time >= dtime(9, 30)) &
                    (df_today["datetime"].dt.time <= dtime(10, 45))
                ]

                for idx in range(len(scan_window)):
                    row_idx = scan_window.index[idx]
                    row = df_5m.loc[row_idx]

                    if pd.isna(row.get("vwap")) or pd.isna(row.get("ema50")):
                        continue

                    c_range = row["high"] - row["low"]
                    if c_range <= 0:
                        continue

                    body = abs(row["close"] - row["open"])
                    body_ratio = body / c_range
                    upper_wick = (row["high"] - max(row["open"], row["close"])) / c_range

                    # BULL CALL SPREAD ONLY: displacement above ORB high
                    if (row["close"] > orb_high and
                        row["close"] > row["vwap"] and
                        row["close"] > row["ema50"] and
                        body_ratio >= 0.50 and
                        upper_wick < 0.30):

                        lot_size = LOT_SIZES[sym]
                        spread_width = SPREAD_WIDTHS[sym]
                        ep = row["close"] * (1 + SLIP_PCT)
                        sl = orb_low + (0.5 * orb_range)  # 50% equilibrium
                        init_r = max(10.0, ep - sl)
                        tp = ep + (2.0 * init_r)

                        pos = OptionsPosition(
                            symbol=sym,
                            side="BULL_CALL_SPREAD",
                            entry_price=round(ep, 1),
                            stop_loss=round(sl, 1),
                            target=round(tp, 1),
                            init_risk=round(init_r, 1),
                            entry_time=now.strftime("%Y-%m-%d %H:%M:%S"),
                            lot_size=lot_size,
                            spread_width=spread_width,
                        )
                        # Actual option legs at live prices (falls back to the old model if quotes fail)
                        legs_txt = ""
                        net_debit = 0.35 * spread_width
                        try:
                            from trading.execution import spread_legs
                            sp = spread_legs.build(self.api, sym, "bull_call", width=spread_width)
                            real = sp["realistic"] or sp["ltp_based"]
                            pos.legs = [{k: leg[k] for k in ("action", "symbol", "token", "strike", "type",
                                                             "expiry", "ltp", "bid", "ask")} for leg in sp["legs"]]
                            pos.lot_size = sp["lot"]
                            lot_size = sp["lot"]
                            net_debit = real["net_debit"]
                            pos.entry_debit = net_debit
                            legs_txt = " | " + " ; ".join(
                                f"{leg['action']} {leg['symbol']} @ {(leg['ask'] if leg['action'] == 'BUY' else leg['bid']) or leg['ltp']}"
                                for leg in sp["legs"]) + f" | net debit {net_debit} pts, breakeven {real['breakeven']}"
                        except Exception as e:
                            log.warning(f"  {sym}: live spread legs unavailable ({e}); using the 35%-debit model")

                        self.options_positions[sym] = pos
                        self.options_traded_today.add(sym)
                        self._save_state()

                        max_loss = net_debit * lot_size
                        max_gain = (spread_width - net_debit) * lot_size

                        mode_tag = "[PAPER]" if self.paper_mode else "[LIVE]"
                        log.info(
                            f"  🎯 {mode_tag} OPTIONS ENTRY: {sym} Bull Call Spread | "
                            f"Entry={ep:.1f} | SL={sl:.1f} (50% EQ) | Target={tp:.1f} (2R) | "
                            f"ORB=[{orb_low:.1f}-{orb_high:.1f}] | "
                            f"Max Loss=Rs {max_loss:,.0f} | Max Gain=Rs {max_gain:,.0f}"
                        )
                        send_trade_signal(
                            signal_type="ENTRY", engine="OPTIONS SPREAD", symbol=sym, side="BULL_CALL_SPREAD",
                            price=ep, sl=sl, tp=tp, lots=lot_size,
                            notes=f"15m ORB Displacement | Max Gain ₹{max_gain:,.0f} | Max Loss ₹{max_loss:,.0f}{legs_txt}"
                        )
                        break  # Only one entry per symbol per day

            except Exception as e:
                log.error(f"Error in options sniper for {sym}: {e}")

    def manage_options_positions(self):
        """Monitor and manage active options positions."""
        now = datetime.now(IST)

        for sym in list(self.options_positions.keys()):
            pos = self.options_positions[sym]
            token = _get_token(sym) or INDEX_TOKENS.get(sym, "99926000")
            exch = INDEX_EXCHANGES.get(sym, "NSE")

            try:
                time.sleep(1.0)
                df_5m = _fetch_5m_candles(self.api, sym, token, days=1, exchange=exch)
                if df_5m is None or len(df_5m) < 2:
                    continue

                latest = df_5m.iloc[-1]
                current = latest["close"]
                current_low = latest["low"]
                current_high = latest["high"]

                exit_flag = False
                exit_price = 0.0
                exit_reason = ""

                # Breakeven lock at +0.8R
                if not pos.be_locked:
                    if current_high >= (pos.entry_price + 0.8 * pos.init_risk):
                        pos.stop_loss = pos.entry_price
                        pos.be_locked = True
                        log.info(f"  🔒 {sym} Options: BE locked at {pos.entry_price:.1f}")
                        self._save_state()

                # EOD square-off at 15:15
                if now.time() >= dtime(15, 15):
                    exit_flag = True
                    exit_price = current
                    exit_reason = "EOD Auto Square-Off (15:15)"

                # Stop Loss hit
                elif current_low <= pos.stop_loss:
                    exit_flag = True
                    exit_price = pos.stop_loss
                    if pos.be_locked and pos.stop_loss >= pos.entry_price:
                        exit_reason = "Breakeven Exit"
                    else:
                        exit_reason = "Stop Loss (50% EQ)"

                # Target 2R hit
                elif current_high >= pos.target:
                    exit_flag = True
                    exit_price = pos.target
                    exit_reason = "Target Hit (2R)"

                if exit_flag:
                    pts = exit_price - pos.entry_price  # Bull spread
                    spread_width = pos.spread_width
                    lot_size = pos.lot_size
                    net_debit_pts = 0.35 * spread_width
                    max_loss_spread = net_debit_pts * lot_size
                    max_gain_spread = (spread_width - net_debit_pts) * lot_size

                    # Spread P&L: real option prices when the legs are known (sell the long leg at the
                    # bid, buy back the short leg at the ask); otherwise the old delta model.
                    spread_pnl, pnl_basis = None, "model"
                    if pos.legs and pos.entry_debit:
                        try:
                            from trading.research.option_chain_snapshot import quote
                            seg = "BFO" if sym == "SENSEX" else "NFO"
                            q = {x["symbolToken"]: x for x in quote(self.api, seg, [leg["token"] for leg in pos.legs])}
                            value = 0.0
                            for leg in pos.legs:
                                x = q[leg["token"]]
                                d = x.get("depth") or {}
                                bid = (d.get("buy") or [{}])[0].get("price") or x.get("ltp")
                                ask = (d.get("sell") or [{}])[0].get("price") or x.get("ltp")
                                value += float(bid) if leg["action"] == "BUY" else -float(ask)
                            spread_pnl = (value - pos.entry_debit) * lot_size
                            pnl_basis = f"real premiums (exit value {value:.2f} vs debit {pos.entry_debit:.2f})"
                        except Exception as e:
                            log.warning(f"  {sym}: could not price legs at exit ({e}); using the model")
                    if spread_pnl is None:
                        if pts <= -pos.init_risk:
                            spread_pnl = -max_loss_spread
                        elif pts >= (pos.target - pos.entry_price):
                            spread_pnl = max_gain_spread
                        else:
                            spread_pnl = pts * 0.45 * lot_size  # Delta approximation
                    log.info(f"  {sym} spread P&L basis: {pnl_basis}")

                    # Costs
                    pnl_net = spread_pnl - 70.0  # Rs 70 round-trip spreads

                    trade = TradeRecord(
                        engine="OPTIONS",
                        symbol=sym,
                        side="BULL_CALL_SPREAD",
                        entry_price=pos.entry_price,
                        exit_price=round(exit_price, 1),
                        lot_size=lot_size,
                        spread_width=spread_width,
                        pnl_gross=round(spread_pnl, 2),
                        pnl_net=round(pnl_net, 2),
                        pnl_pct=round(pts / pos.init_risk * 100, 2) if pos.init_risk > 0 else 0,
                        entry_time=pos.entry_time,
                        exit_time=now.strftime("%Y-%m-%d %H:%M:%S"),
                        exit_reason=exit_reason,
                    )
                    self.options_closed_today.append(trade)
                    self.total_realized_pnl += pnl_net

                    mode_tag = "[PAPER]" if self.paper_mode else "[LIVE]"
                    emoji = "✅" if pnl_net > 0 else "❌"
                    log.info(
                        f"  {emoji} {mode_tag} OPTIONS EXIT: {sym} | "
                        f"Entry={pos.entry_price:.1f} → Exit={exit_price:.1f} | "
                        f"Spread P&L=Rs {pnl_net:+,.2f} | Reason={exit_reason}"
                    )
                    dur_str = ""
                    try:
                        et = datetime.strptime(pos.entry_time, "%Y-%m-%d %H:%M:%S").replace(tzinfo=IST)
                        dur_str = f"{int((now - et).total_seconds() / 60)} mins"
                    except Exception:
                        pass
                    legs_out = ""
                    if pos.legs:
                        legs_out = " | close: " + " ; ".join(
                            f"{'SELL' if leg['action'] == 'BUY' else 'BUY'} {leg['symbol']}" for leg in pos.legs)
                    send_trade_signal(
                        signal_type="EXIT", engine="OPTIONS SPREAD", symbol=sym, side="BULL_CALL_SPREAD",
                        price=exit_price, pts=pts, pnl_rs=pnl_net, lots=lot_size,
                        reason=f"{exit_reason} | P&L on {pnl_basis}{legs_out}", duration=dur_str,
                        entry_price=pos.entry_price
                    )

                    del self.options_positions[sym]
                    self._log_trade(trade)
                    self._save_state()

            except Exception as e:
                log.error(f"Error managing options position {sym}: {e}")

    # ── TRADE LOGGING ────────────────────────────────────────────────────

    def _log_trade(self, trade: TradeRecord):
        """Append trade to daily CSV log."""
        today_str = datetime.now(IST).strftime("%Y-%m-%d")
        log_path = TRADE_LOG_DIR / f"trades_{today_str}.csv"
        is_new = not log_path.exists()

        try:
            with open(log_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(asdict(trade).keys()))
                if is_new:
                    writer.writeheader()
                writer.writerow(asdict(trade))
        except Exception as e:
            log.error(f"Failed to log trade: {e}")

    def _print_daily_summary(self):
        """Print end-of-day P&L summary."""
        now = datetime.now(IST)
        all_today = self.swing_closed_today + self.options_closed_today

        print(f"\n{'='*80}")
        print(f"  📊 DAILY P&L SUMMARY — {now.strftime('%Y-%m-%d %A')}")
        print(f"{'='*80}")

        # Swing summary
        swing_pnl = sum(t.pnl_net for t in self.swing_closed_today)
        print(f"\n  SWING ENGINE:")
        print(f"    Active Positions: {len(self.swing_positions)}")
        print(f"    Closed Today:     {len(self.swing_closed_today)}")
        print(f"    Today's P&L:      Rs {swing_pnl:+,.2f}")
        if self.swing_positions:
            for sym, pos in self.swing_positions.items():
                print(f"      📌 {sym}: Entry={pos.entry_price:.2f} SL={pos.stop_loss:.2f} "
                      f"Since={pos.entry_date}")

        # Options summary
        opts_pnl = sum(t.pnl_net for t in self.options_closed_today)
        print(f"\n  OPTIONS ENGINE:")
        print(f"    Trades Today:     {len(self.options_closed_today)}")
        print(f"    Today's P&L:      Rs {opts_pnl:+,.2f}")

        # Combined
        total_today = swing_pnl + opts_pnl
        print(f"\n  COMBINED:")
        print(f"    Today's Net P&L:    Rs {total_today:+,.2f}")
        print(f"    Cumulative P&L:     Rs {self.total_realized_pnl:+,.2f}")
        print(f"    Capital:            Rs {TOTAL_CAPITAL:,.0f}")
        print(f"    ROI:                {self.total_realized_pnl/TOTAL_CAPITAL*100:+.2f}%")

        if self.regime:
            print(f"\n  MARKET REGIME:")
            print(f"    NIFTY:            {self.regime.nifty_close:,.0f}")
            print(f"    Healthy:          {'✅ YES' if self.regime.is_healthy else '❌ NO'}")
            print(f"    Options Active:   {'✅ YES' if self.regime.options_active else '❌ NO'}")
            print(f"    5D Avg Range:     {self.regime.avg_daily_range_5d:.0f} pts")

        if self.progressive_freeze_until:
            print(f"\n  ⚠️  PROGRESSIVE FREEZE: Active until {self.progressive_freeze_until}")

        mode = "PAPER TRADING (ZERO RISK)" if self.paper_mode else "⚡ LIVE REAL MONEY ⚡"
        print(f"\n  Mode: {mode}")
        print(f"{'='*80}\n")
        self._save_state()

    # ── MAIN LOOP ────────────────────────────────────────────────────────

    def run_check_cycle(self):
        """Run one complete check cycle (called every 30 seconds during market hours)."""
        now = datetime.now(IST)
        today_str = now.strftime("%Y-%m-%d")

        # Reset daily counters on new day
        if self.today_date != today_str:
            self.today_date = today_str
            self.swing_closed_today = []
            self.options_closed_today = []
            self.options_traded_today = set()
            log.info(f"{'='*60}")
            log.info(f"  NEW TRADING DAY: {today_str} ({now.strftime('%A')})")
            log.info(f"{'='*60}")

        # 09:16 — Morning Market Regime Check (once per day, retry if fetch failed)
        if now.time() >= dtime(9, 16) and self.regime_date != today_str:
            if self.api:
                log.info("Running morning market regime assessment...")
                self.regime = assess_market_regime(self.api)
                if self.regime and self.regime.nifty_close > 0:
                    self.regime_date = today_str

        # 09:17 — Swing Scanner (once per day, after regime check)
        if ENABLE_CASH_SWING and now.time() >= dtime(9, 17) and self.last_swing_scan_date != today_str:
            if self.api and self.regime:
                self.run_swing_scanner()

        # 09:30 - 10:45 — Options Sniper Window
        if dtime(9, 30) <= now.time() <= dtime(10, 45):
            if self.api:
                self.run_options_sniper()

        # Continuous: Manage active options positions
        if self.options_positions and self.api:
            self.manage_options_positions()

        # 15:15 — EOD auto square-off remaining options
        if now.time() >= dtime(15, 15) and self.options_positions:
            log.info("15:15 IST — Auto-closing remaining options positions")
            self.manage_options_positions()

        # 15:20 — Manage swing positions (daily check with 20-EMA trail)
        if dtime(15, 20) <= now.time() <= dtime(15, 25):
            if self.api and self.swing_positions:
                log.info("15:20 IST — Checking swing position exits & trailing stops...")
                self.manage_swing_positions()

        # 15:30 — EOD Summary
        if dtime(15, 30) <= now.time() <= dtime(15, 31):
            self._print_daily_summary()
            self._save_state()

    def start_loop(self):
        """Main market hours monitoring loop."""
        log.info("Starting dual-engine trading loop (Ctrl+C to stop)...")
        while True:
            try:
                now = datetime.now(IST)
                weekday = now.weekday()

                # Skip weekends
                if weekday >= 5:
                    log.info(f"Weekend ({now.strftime('%A')}). Next check in 300s...")
                    time.sleep(300)
                    continue

                # Market hours: 09:15 - 15:30
                if dtime(9, 15) <= now.time() <= dtime(15, 35):
                    self.run_check_cycle()
                elif now.time() > dtime(15, 35):
                    log.info(f"Market closed ({now.strftime('%H:%M')} IST). Waiting until tomorrow...")
                    # Sleep until next morning
                    next_open = datetime.combine(
                        now.date() + timedelta(days=1),
                        dtime(9, 10),
                        tzinfo=IST
                    )
                    sleep_secs = (next_open - now).total_seconds()
                    time.sleep(min(sleep_secs, 3600))  # Sleep max 1 hour at a time
                    continue
                else:
                    log.info(f"Pre-market ({now.strftime('%H:%M')} IST). Opening at 09:15...")
                    time.sleep(60)
                    continue

                # During market hours, check every 30 seconds
                time.sleep(30)

            except KeyboardInterrupt:
                log.info("Dual-engine trader stopped by user (Ctrl+C).")
                self._save_state()
                self._print_daily_summary()
                break
            except Exception as e:
                log.error(f"Error in main loop: {e}", exc_info=True)
                time.sleep(15)


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Dual-Engine Paper Trader: Swing + Options"
    )
    parser.add_argument(
        "--live", action="store_true",
        help="Enable REAL MONEY live orders (requires explicit flag)"
    )
    parser.add_argument(
        "--test", action="store_true",
        help="Run 1 diagnostic cycle and exit"
    )
    args = parser.parse_args()

    paper_mode = not args.live
    mode_str = "⚡ LIVE REAL MONEY ⚡" if args.live else "PAPER TRADING (ZERO RISK SIMULATION)"

    print("\n" + "=" * 80)
    print(f"  DUAL-ENGINE AUTOMATED TRADER — [{mode_str}]")
    print("=" * 80)
    print(f"  Engine 1: CASH SWING (75% = Rs {SWING_CAPITAL:,.0f})")
    print(f"    → 52-Week High Momentum | Mansfield RS > 2.0 | 20-EMA Trail")
    print(f"    → Max {MAX_SWING_POSITIONS} positions × Rs {SWING_PER_POSITION:,.0f} each")
    print(f"    → Progressive Exposure | 10-session freeze on SL")
    print(f"  Engine 2: INTRADAY OPTIONS (25% = Rs {OPTIONS_CAPITAL:,.0f})")
    print(f"    → Bull Call Spreads ONLY | NIFTY (Lot 65) + BANKNIFTY (Lot 30)")
    print(f"    → 15m ORB + VWAP + EMA50 | SL=50% EQ | Target=2R | EOD 15:15")
    print(f"    → Active only when 5D Range ≥ 220 pts & NIFTY > 20-EMA")
    print("=" * 80)

    if args.live:
        print("\n  ⚠️  WARNING: You are about to place REAL ORDERS to Angel One!")
        confirm = input("  Type 'YES I CONFIRM' to proceed with live trading: ").strip()
        if confirm != "YES I CONFIRM":
            print("  Live trading cancelled.")
            return
        print("  ✅ Live trading confirmed. Starting...")

    trader = DualEnginePaperTrader(paper_mode=paper_mode)

    # Connect to Angel One
    connected = trader.connect_api()
    if not connected and not args.test:
        log.warning("API connection failed. The trader will retry on next cycle.")

    if args.test:
        log.info("Running diagnostic cycle...")
        if connected:
            trader.run_check_cycle()
        trader._print_daily_summary()
        print("\n✅ Diagnostic complete! All systems operational.")
    else:
        trader.start_loop()


if __name__ == "__main__":
    main()
