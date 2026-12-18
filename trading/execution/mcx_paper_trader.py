"""Upgraded High-Alpha MCX Paper Trader (Asymmetric Pyramiding + MACD Momentum).

Strategy Architecture:
  1. Entry Window 14:00 - 22:30 IST (London + US sessions).
  2. Multi-Indicator Confluence:
     - 15m Supertrend(10, 3.0) + 50-EMA Trend Regime.
     - Daily Reset VWAP Directional Filter.
     - MACD Histogram Momentum Acceleration.
  3. Asymmetric Pyramiding Engine:
     - Enters 1 Pilot Lot with tight 1.2 - 1.5 ATR structural Stop Loss.
     - When floating gain reaches +1.2 ATR (Crude) or +1.5 ATR (Gold):
       -> Immediately lock Stop-Loss at Breakeven (Entry Price).
       -> Add Lot #2 (Double position on confirmed runner with zero risk on initial lot).
  4. Rate-Limit-Safe Feed:
     - Refreshes 15m getCandleData every 3 minutes (with 2s symbol spacing),
       while updating live prices every 60s via lightweight getLtpData.
     - Auto-resolves nearest active MCX contract from scrip_master.json.
  5. Instant Telegram Alerts:
     - Startup confirmation, instant ENTRY / PYRAMID / EXIT signals.
  6. Auto EOD Square-Off at 23:15 IST. State persisted to data/paper_trades/mcx_state.json.
"""

import os
import sys
import csv
import json
import time
import logging
import argparse
from pathlib import Path
from datetime import datetime, time as dtime, timedelta
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Any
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

from trading.research.indicators import atr_wilder, daily_vwap, supertrend, rsi_wilder
from trading.execution.daily_scanner import _create_api_client
from trading.execution.telegram_notifier import send_trade_signal, send_telegram_message

IST = ZoneInfo("Asia/Kolkata")
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(PROJECT_ROOT / "logs" / "mcx_trader.log", encoding="utf-8"),
    ],
)
log = logging.getLogger("mcx_trader")

MCX_LOG_DIR = PROJECT_ROOT / "data" / "paper_trades"
MCX_LOG_DIR.mkdir(parents=True, exist_ok=True)
(PROJECT_ROOT / "logs").mkdir(parents=True, exist_ok=True)

DEFAULT_MCX_SPECS: Dict[str, Dict[str, Any]] = {
    "CRUDEOILM": {
        "token": "576265",
        "tradingsymbol": "CRUDEOILM18DEC26FUT",
        "base_lot": 10,
        "slippage": 1.0,
        "fee": 60.0,
        "pt_multiplier": 10.0,
        "pyramid_trigger_atr": 1.2,
        "sl_atr_mult": 1.2,
        "tp_atr_mult": 2.5,
    },
    "GOLDM": {
        "token": "575011",
        "tradingsymbol": "GOLDM04DEC26FUT",
        "base_lot": 100,
        "slippage": 5.0,
        "fee": 80.0,
        "pt_multiplier": 10.0,  # Quoted per 10g, contract 100g -> 10x
        "pyramid_trigger_atr": 1.5,
        "sl_atr_mult": 1.5,
        "tp_atr_mult": 3.0,
    },
}


# Roll to the next contract this many calendar days before expiry. GOLDM is a compulsory-delivery
# contract (tender/delivery period before expiry, thin liquidity), so it rolls early; crude mini is
# cash-settled but liquidity also moves to the next month in the final days.
ROLL_DAYS_BEFORE_EXPIRY = {"GOLDM": 5, "CRUDEOILM": 2}


def resolve_mcx_specs() -> Dict[str, Dict[str, Any]]:
    """Resolve the MCX futures contract to trade: the nearest expiry that is not inside its roll window."""
    specs = {k: dict(v) for k, v in DEFAULT_MCX_SPECS.items()}
    scrip_path = PROJECT_ROOT / "scrip_master.json"
    if not scrip_path.exists():
        return specs

    try:
        scrips = json.loads(scrip_path.read_text(encoding="utf-8"))
        today = datetime.now(IST).date()
        for name in list(specs.keys()):
            roll_cutoff = today + timedelta(days=ROLL_DAYS_BEFORE_EXPIRY.get(name, 2))
            matches = []
            for s in scrips:
                if s.get("exch_seg") == "MCX" and s.get("instrumenttype") == "FUTCOM" and s.get("name") == name:
                    exp_str = s.get("expiry", "")
                    try:
                        exp_dt = datetime.strptime(exp_str, "%d%b%Y").date()
                        if exp_dt > roll_cutoff:
                            matches.append((exp_dt, s))
                    except Exception:
                        continue
            if matches:
                matches.sort(key=lambda x: x[0])
                chosen = matches[0][1]
                specs[name]["token"] = str(chosen["token"])
                specs[name]["tradingsymbol"] = str(chosen["symbol"])
                log.info(f"Resolved active MCX contract {name}: {chosen['symbol']} (Token: {chosen['token']}, Exp: {chosen['expiry']})")
    except Exception as e:
        log.warning(f"Could not auto-resolve MCX contracts from scrip_master.json: {e}")

    return specs


MCX_SPECS = resolve_mcx_specs()


@dataclass
class MCXPosition:
    symbol: str
    side: str
    entry_price: float
    stop_loss: float
    entry_time: str
    target_price: float = 0.0
    lot_multiplier: int = 1      # 1 = base lot, 2 = pyramided lot
    be_locked: bool = False
    pyramid_added: bool = False
    initial_risk: float = 0.0
    pyramid_price: float = 0.0   # Fill price of lot #2 (0 = not pyramided)
    sl_since: str = ""           # When the current stop_loss was set ("%Y-%m-%d %H:%M:%S")


BAR_MINUTES = 15
_TS_FMT = "%Y-%m-%d %H:%M:%S"


def _naive_ist_series(s: pd.Series) -> pd.Series:
    """Candle timestamps as naive IST, so they compare with naive IST datetimes."""
    s = pd.to_datetime(s)
    if s.dt.tz is not None:
        s = s.dt.tz_convert(IST).dt.tz_localize(None)
    return s


def _floor_bar(dt: datetime) -> datetime:
    """Start of the 15-minute bar containing dt (naive)."""
    dt = dt.replace(tzinfo=None)
    return dt.replace(minute=dt.minute - dt.minute % BAR_MINUTES, second=0, microsecond=0)


def position_points(side: str, entry_price: float, exit_price: float, pyramid_price: float = 0.0) -> float:
    """Total points across all lots: lot #1 from entry, lot #2 from its own fill price."""
    sign = 1.0 if side == "BUY" else -1.0
    pts = sign * (exit_price - entry_price)
    if pyramid_price > 0:
        pts += sign * (exit_price - pyramid_price)
    return pts


@dataclass
class MCXTradeRecord:
    symbol: str
    side: str
    entry_price: float
    exit_price: float
    pts: float
    lots: int
    net_rs: float
    entry_time: str
    exit_time: str
    exit_reason: str


class HighAlphaMCXPaperTrader:
    def __init__(self, paper_mode: bool = True):
        self.paper_mode = paper_mode
        self.api = None
        self.positions: Dict[str, MCXPosition] = {}
        self.closed_today: List[MCXTradeRecord] = []
        self.total_pnl = 0.0
        self.today_date: Optional[str] = None
        self.live_quotes: Dict[str, Dict[str, Any]] = {}
        self.candle_cache: Dict[str, pd.DataFrame] = {}
        self.last_candle_fetch: Dict[str, float] = {}
        self.last_candle_fetch_dt: Dict[str, datetime] = {}
        self.last_signal_bar: Dict[str, str] = {}   # sym -> signal bar already traded (no re-entry)
        self.candle_refresh_seconds = 180  # Refresh full 15m candles every 3 min to avoid 403 rate limits
        self.state_file = MCX_LOG_DIR / "mcx_state.json"
        self._load_state()

    def _load_state(self):
        if not self.state_file.exists():
            return
        try:
            with open(self.state_file, "r", encoding="utf-8") as f:
                state = json.load(f)
            self.total_pnl = state.get("total_pnl", 0.0)
            self.live_quotes = state.get("live_quotes", {})
            self.last_signal_bar = state.get("last_signal_bar", {})
            for sym, pos_data in state.get("positions", {}).items():
                pos = MCXPosition(**pos_data)
                if not pos.sl_since:
                    pos.sl_since = pos.entry_time
                self.positions[sym] = pos
            # The trade CSV is the source of truth for realized P&L
            csv_path = MCX_LOG_DIR / "mcx_trades.csv"
            if csv_path.exists():
                df_t = pd.read_csv(csv_path)
                if "net_rs" in df_t.columns:
                    self.total_pnl = float(pd.to_numeric(df_t["net_rs"], errors="coerce").fillna(0).sum())
            log.info(f"State loaded: {len(self.positions)} active positions | Total PnL: Rs {self.total_pnl:+,.2f}")
        except Exception as e:
            log.warning(f"Could not load state: {e}")

    def _save_state(self):
        try:
            state = {
                "total_pnl": self.total_pnl,
                "positions": {sym: asdict(pos) for sym, pos in self.positions.items()},
                "live_quotes": self.live_quotes,
                "last_signal_bar": self.last_signal_bar,
                "last_updated": datetime.now(IST).isoformat(),
            }
            with open(self.state_file, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2)
        except Exception as e:
            log.error(f"Failed to save state: {e}")

    def connect_api(self) -> bool:
        log.info("Connecting to Angel One SmartAPI for MCX...")
        self.api = _create_api_client()
        return self.api is not None

    def _recompute_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["vwap"] = daily_vwap(df["datetime"], df["high"], df["low"], df["close"], df["volume"].replace(0, 100))
        df["atr"] = atr_wilder(df["high"], df["low"], df["close"], 14)
        df["rsi"] = rsi_wilder(df["close"], 14)
        df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
        _, st_dir = supertrend(df["high"], df["low"], df["close"], 10, 3.0)
        df["st_dir"] = st_dir

        ema12 = df["close"].ewm(span=12).mean()
        ema26 = df["close"].ewm(span=26).mean()
        macd = ema12 - ema26
        signal = macd.ewm(span=9).mean()
        df["macd_hist"] = macd - signal
        df["time"] = df["datetime"].dt.time
        return df

    def fetch_live_candles(self, symbol: str, interval: str = "FIFTEEN_MINUTE", days: int = 4):
        """Return (candles_df, ltp). ltp is None when the LTP call fails.

        Only the bar that is still forming gets the LTP patched in; completed bars are
        left exactly as the API returned them.
        """
        spec = MCX_SPECS[symbol]
        token = spec["token"]
        tradingsymbol = spec["tradingsymbol"]
        now_ts = time.time()
        now_dt = datetime.now(IST).replace(tzinfo=None)
        cur_bar_start = _floor_bar(now_dt)

        # Refresh full 15m candles every 3 minutes, and also as soon as a new bar has
        # started so the bar that just closed is read with its final OHLC.
        last_dt = self.last_candle_fetch_dt.get(symbol)
        bar_closed_since_fetch = last_dt is None or _floor_bar(last_dt) < cur_bar_start
        need_candle_refresh = (
            symbol not in self.candle_cache
            or (now_ts - self.last_candle_fetch.get(symbol, 0)) >= self.candle_refresh_seconds
            or bar_closed_since_fetch
        )

        if need_candle_refresh:
            end_dt = datetime.now(IST)
            start_dt = end_dt - timedelta(days=days)
            res = self.api.get_candle_data(
                exchange="MCX",
                symbol_token=token,
                interval=interval,
                from_date=start_dt.strftime("%Y-%m-%d 09:00"),
                to_date=end_dt.strftime("%Y-%m-%d 23:30"),
            )

            # Re-authenticate once if token expired
            msg = str(res.get("message", ""))
            if not res.get("status") and ("invalid token" in msg.lower() or "expired" in msg.lower()):
                log.warning("Angel One session expired; re-authenticating...")
                if self.connect_api():
                    res = self.api.get_candle_data(
                        exchange="MCX",
                        symbol_token=token,
                        interval=interval,
                        from_date=start_dt.strftime("%Y-%m-%d 09:00"),
                        to_date=end_dt.strftime("%Y-%m-%d 23:30"),
                    )

            data = res.get("data", [])
            if data:
                df = pd.DataFrame(data, columns=["datetime", "open", "high", "low", "close", "volume"])
                df["datetime"] = pd.to_datetime(df["datetime"])
                df.sort_values("datetime", inplace=True)
                df.drop_duplicates(subset=["datetime"], inplace=True)
                df.reset_index(drop=True, inplace=True)
                self.candle_cache[symbol] = self._recompute_indicators(df)
                self.last_candle_fetch[symbol] = now_ts
                self.last_candle_fetch_dt[symbol] = now_dt
            elif res.get("rate_limited"):
                # Back off slightly before trying LTP
                self.last_candle_fetch[symbol] = now_ts - self.candle_refresh_seconds + 60

        df_cached = self.candle_cache.get(symbol)

        ltp: Optional[float] = None
        ltp_res = self.api.get_ltp_data("MCX", tradingsymbol, token)
        if ltp_res.get("status") and ltp_res.get("data"):
            val = float(ltp_res["data"].get("ltp", 0) or 0)
            if val > 0:
                ltp = val

        if df_cached is None or len(df_cached) < 15 or ltp is None:
            return df_cached, ltp

        # Patch the LTP into the last bar only if that bar is the one forming right now.
        last_idx = df_cached.index[-1]
        last_start = _naive_ist_series(df_cached["datetime"]).iloc[-1]
        if last_start == pd.Timestamp(cur_bar_start):
            df_live = df_cached.copy()
            df_live.at[last_idx, "close"] = ltp
            if ltp > df_live.at[last_idx, "high"]:
                df_live.at[last_idx, "high"] = ltp
            if ltp < df_live.at[last_idx, "low"]:
                df_live.at[last_idx, "low"] = ltp
            return self._recompute_indicators(df_live), ltp

        return df_cached, ltp

    def send_startup_alert(self):
        """Send an immediate startup confirmation with live MCX prices to Telegram."""
        now_str = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S")
        lines = [
            "🤖 *MCX COMMODITY TRADER STARTED*",
            f"🕒 *Time:* `{now_str} IST`",
            f"🛡️ *Mode:* `PAPER TRADING (Zero Risk)`",
            f"🎯 *Entry Window:* `14:00 - 22:30 IST (London + US)`",
            "─────────────────────────",
        ]
        for sym, q in self.live_quotes.items():
            lines.append(
                f"• *{sym}:* `₹{q['price']:,.1f}` | ST: `{q['st']}` | "
                f"VWAP: `₹{q['vwap']:,.1f}` | MACD: `{q['macd_hist']:+.2f}`"
            )
        lines.append("─────────────────────────")
        lines.append("📲 _You will receive instant ENTRY / PYRAMID / EXIT alerts & 5-min updates._")
        send_telegram_message("\n".join(lines))

    def _close_position(self, sym: str, pos: MCXPosition, spec: Dict[str, Any],
                        exit_price: float, exit_reason: str, now: datetime):
        """Book the exit (slippage, per-lot points and fees), log it and send the alert."""
        act_exit = exit_price - spec["slippage"] if pos.side == "BUY" else exit_price + spec["slippage"]
        pyr_price = pos.pyramid_price if pos.pyramid_added else 0.0
        pts = position_points(pos.side, pos.entry_price, act_exit, pyr_price)
        total_lots = pos.lot_multiplier
        net_rs = (pts * spec["pt_multiplier"]) - (spec["fee"] * total_lots)

        rec = MCXTradeRecord(
            symbol=sym,
            side=pos.side,
            entry_price=pos.entry_price,
            exit_price=round(act_exit, 1),
            pts=round(pts, 1),
            lots=total_lots,
            net_rs=round(net_rs, 2),
            entry_time=pos.entry_time,
            exit_time=now.strftime(_TS_FMT),
            exit_reason=exit_reason,
        )
        self.closed_today.append(rec)
        self.total_pnl += net_rs
        del self.positions[sym]
        self._save_state()
        self._log_trade(rec)

        emoji = "✅" if net_rs > 0 else "❌"
        pyr_str = f" + Lot#2 @ {pyr_price:.1f}" if pyr_price else ""
        log.info(
            f"  {emoji} [PAPER EXIT] {sym} {pos.side} ({total_lots}x lot) | "
            f"Entry={pos.entry_price:.1f}{pyr_str} → Exit={act_exit:.1f} | "
            f"Pts={pts:+.1f} | Net P&L=Rs {net_rs:+,.2f} | Reason={exit_reason}"
        )
        dur_str = ""
        try:
            et = datetime.strptime(pos.entry_time, _TS_FMT).replace(tzinfo=IST)
            dur_str = f"{int((now - et).total_seconds() / 60)} mins"
        except Exception:
            pass
        send_trade_signal(
            signal_type="EXIT", engine="MCX", symbol=sym, side=pos.side,
            price=act_exit, pts=pts, pnl_rs=net_rs, lots=total_lots,
            reason=exit_reason, duration=dur_str, entry_price=pos.entry_price
        )

    @staticmethod
    def _bars_since(df: pd.DataFrame, bar_start: pd.Series, since_str: str) -> pd.DataFrame:
        """Bars that started at or after `since_str`, i.e. contain no price from before it."""
        try:
            since = pd.Timestamp(datetime.strptime(since_str, _TS_FMT))
        except Exception:
            return df.iloc[0:0]
        return df[(bar_start >= since).values]

    def _check_stop(self, pos: MCXPosition, df: pd.DataFrame, bar_start: pd.Series,
                    ltp: float) -> Optional[float]:
        """Fill price if the stop was hit after it was set, else None."""
        sl = pos.stop_loss
        is_buy = pos.side == "BUY"
        for _, bar in self._bars_since(df, bar_start, pos.sl_since or pos.entry_time).iterrows():
            if is_buy and bar["low"] <= sl:
                return min(float(bar["open"]), sl)      # gapped below the stop -> fill at open
            if not is_buy and bar["high"] >= sl:
                return max(float(bar["open"]), sl)
        if (is_buy and ltp <= sl) or (not is_buy and ltp >= sl):
            return sl
        return None

    def _check_target(self, pos: MCXPosition, df: pd.DataFrame, bar_start: pd.Series,
                      ltp: float) -> Optional[float]:
        """Fill price if the target was reached after entry, else None."""
        tp = pos.target_price
        if tp <= 0:
            return None
        is_buy = pos.side == "BUY"
        for _, bar in self._bars_since(df, bar_start, pos.entry_time).iterrows():
            if is_buy and bar["high"] >= tp:
                return max(float(bar["open"]), tp)
            if not is_buy and bar["low"] <= tp:
                return min(float(bar["open"]), tp)
        if (is_buy and ltp >= tp) or (not is_buy and ltp <= tp):
            return tp
        return None

    def run_check_cycle(self):
        now = datetime.now(IST)
        now_naive = now.replace(tzinfo=None)
        today_str = now.strftime("%Y-%m-%d")

        if self.today_date != today_str:
            self.today_date = today_str
            self.closed_today = []

        log.info(f"--- MCX Check Cycle at {now.strftime('%H:%M:%S')} IST ---")

        for idx_sym, sym in enumerate(["CRUDEOILM", "GOLDM"]):
            if idx_sym > 0:
                time.sleep(2.0)  # Strict spacing between symbols to respect SmartAPI rate limit
            spec = MCX_SPECS[sym]
            try:
                df, ltp = self.fetch_live_candles(sym, interval="FIFTEEN_MINUTE", days=4)
                if df is None or len(df) < 15:
                    log.warning(f"  [{sym}] Waiting for candle data...")
                    continue

                bar_start = _naive_ist_series(df["datetime"])
                done_mask = (bar_start + pd.Timedelta(minutes=BAR_MINUTES)) <= pd.Timestamp(now_naive)
                done = df[done_mask.values]
                if len(done) < 15:
                    log.warning(f"  [{sym}] Waiting for completed candles...")
                    continue

                # Signals use the last COMPLETED bar only; the forming bar is for display.
                sig = done.iloc[-1]
                sig_prev = done.iloc[-2]
                sig_bar = str(bar_start[done_mask.values].iloc[-1])
                curr = df.iloc[-1]
                curr_p = float(ltp) if ltp else float(curr["close"])
                c_time = now.time()
                st_label = "BULL" if curr["st_dir"] == 1 else "BEAR"

                self.live_quotes[sym] = {
                    "symbol": spec["tradingsymbol"],
                    "price": round(curr_p, 1),
                    "vwap": round(float(curr["vwap"]), 1),
                    "ema50": round(float(curr["ema50"]), 1),
                    "st": st_label,
                    "macd_hist": round(float(curr["macd_hist"]), 2),
                    "atr": round(float(curr["atr"]), 1),
                    "rsi": round(float(curr["rsi"]), 1),
                    "updated_at": now.strftime("%H:%M:%S"),
                }

                log.info(
                    f"  [{sym}] Price: {curr_p:.1f} | VWAP: {curr['vwap']:.1f} | "
                    f"ST: {st_label} | MACD Hist: {curr['macd_hist']:+.2f} | ATR: {curr['atr']:.1f}"
                )

                # 1. Manage Active Position: EOD, Stop, Target, Supertrend flip, then Pyramiding
                if sym in self.positions:
                    pos = self.positions[sym]
                    exit_price: Optional[float] = None
                    exit_reason = ""

                    stop_fill = self._check_stop(pos, df, bar_start, curr_p)
                    target_fill = self._check_target(pos, df, bar_start, curr_p)

                    if stop_fill is not None:
                        # Checked before the target: if both were touched, assume the worse one.
                        exit_price = stop_fill
                        exit_reason = "Breakeven SL" if pos.be_locked else "Stop Loss"
                    elif target_fill is not None:
                        exit_price = target_fill
                        exit_reason = "Target Hit"
                    elif c_time >= dtime(23, 15):
                        exit_price = curr_p
                        exit_reason = "EOD Square-Off (23:15)"
                    elif pos.side == "BUY" and sig["st_dir"] == -1:
                        exit_price = curr_p
                        exit_reason = "Supertrend Flip Down"
                    elif pos.side == "SELL" and sig["st_dir"] == 1:
                        exit_price = curr_p
                        exit_reason = "Supertrend Flip Up"

                    if exit_price is not None:
                        self._close_position(sym, pos, spec, exit_price, exit_reason, now)
                        continue

                    # ASYMMETRIC PYRAMIDING: Add 2nd Lot when gain >= trigger ATR
                    gain_pts = (curr_p - pos.entry_price) if pos.side == "BUY" else (pos.entry_price - curr_p)
                    trigger_pts = spec["pyramid_trigger_atr"] * float(sig["atr"])
                    if not pos.pyramid_added and gain_pts >= trigger_pts:
                        add_price = curr_p + spec["slippage"] if pos.side == "BUY" else curr_p - spec["slippage"]
                        pos.pyramid_price = round(add_price, 1)
                        pos.stop_loss = pos.entry_price
                        pos.sl_since = now.strftime(_TS_FMT)
                        pos.be_locked = True
                        pos.lot_multiplier = 2
                        pos.pyramid_added = True
                        log.info(
                            f"  🚀 [PYRAMID ACTIVATED] {sym}: Added Lot #2 @ {add_price:.1f}! "
                            f"SL moved to Breakeven ({pos.entry_price:.1f})."
                        )
                        send_trade_signal(
                            signal_type="PYRAMID", engine="MCX", symbol=sym,
                            side=pos.side, price=add_price, sl=pos.stop_loss, tp=pos.target_price, lots=2
                        )
                        self._save_state()

                # 2. Check for New High-Alpha Entry (London + US Session 14:00 - 22:30 IST)
                #    One entry per completed signal bar, so a stop-out cannot re-enter the same signal.
                elif dtime(14, 0) <= c_time <= dtime(22, 30) and self.last_signal_bar.get(sym) != sig_bar:
                    st_up = sig["st_dir"] == 1 and sig_prev["st_dir"] == -1
                    st_dn = sig["st_dir"] == -1 and sig_prev["st_dir"] == 1
                    hist_up = sig["macd_hist"] > 0 and sig_prev["macd_hist"] <= 0
                    hist_dn = sig["macd_hist"] < 0 and sig_prev["macd_hist"] >= 0
                    vwap_up = sig["close"] > sig["vwap"] and sig_prev["close"] <= sig_prev["vwap"]
                    vwap_dn = sig["close"] < sig["vwap"] and sig_prev["close"] >= sig_prev["vwap"]
                    atr = float(sig["atr"])
                    entry_ts = now.strftime(_TS_FMT)

                    if sig["st_dir"] == 1 and sig["close"] > sig["vwap"] and sig["macd_hist"] > 0 and (st_up or hist_up or vwap_up):
                        trigger = "ST Flip" if st_up else ("MACD Zero-Cross" if hist_up else "VWAP Breakout")
                        ep = curr_p + spec["slippage"]
                        sl = ep - (spec["sl_atr_mult"] * atr)
                        tp = ep + (spec["tp_atr_mult"] * atr)
                        self.positions[sym] = MCXPosition(
                            symbol=sym, side="BUY", entry_price=round(ep, 1),
                            stop_loss=round(sl, 1), target_price=round(tp, 1),
                            entry_time=entry_ts, sl_since=entry_ts,
                            initial_risk=round(ep - sl, 1),
                        )
                        self.last_signal_bar[sym] = sig_bar
                        log.info(f"  🎯 [HIGH-ALPHA BUY] {sym} @ {ep:.1f} | SL={sl:.1f} | TP={tp:.1f} | Trigger={trigger} (bar {sig_bar})")
                        send_trade_signal("ENTRY", "MCX", sym, "BUY", ep, sl=sl, tp=tp, lots=1, notes=f"{trigger} + ST/VWAP/MACD Confluence")
                        self._save_state()

                    elif sig["st_dir"] == -1 and sig["close"] < sig["vwap"] and sig["macd_hist"] < 0 and (st_dn or hist_dn or vwap_dn):
                        trigger = "ST Flip" if st_dn else ("MACD Zero-Cross" if hist_dn else "VWAP Breakdown")
                        ep = curr_p - spec["slippage"]
                        sl = ep + (spec["sl_atr_mult"] * atr)
                        tp = ep - (spec["tp_atr_mult"] * atr)
                        self.positions[sym] = MCXPosition(
                            symbol=sym, side="SELL", entry_price=round(ep, 1),
                            stop_loss=round(sl, 1), target_price=round(tp, 1),
                            entry_time=entry_ts, sl_since=entry_ts,
                            initial_risk=round(sl - ep, 1),
                        )
                        self.last_signal_bar[sym] = sig_bar
                        log.info(f"  🎯 [HIGH-ALPHA SELL] {sym} @ {ep:.1f} | SL={sl:.1f} | TP={tp:.1f} | Trigger={trigger} (bar {sig_bar})")
                        send_trade_signal("ENTRY", "MCX", sym, "SELL", ep, sl=sl, tp=tp, lots=1, notes=f"{trigger} + ST/VWAP/MACD Confluence")
                        self._save_state()

            except Exception as e:
                log.error(f"Error checking {sym}: {e}")

        self._save_state()

    def _log_trade(self, rec: MCXTradeRecord):
        log_file = MCX_LOG_DIR / "mcx_trades.csv"
        is_new = not log_file.exists()
        try:
            with open(log_file, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(asdict(rec).keys()))
                if is_new:
                    writer.writeheader()
                writer.writerow(asdict(rec))
        except Exception as e:
            log.error(f"Failed to log trade: {e}")

    def print_summary(self):
        print("\n" + "=" * 80)
        print(f"  HIGH-ALPHA MCX PAPER TRADING SUMMARY ({datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S')} IST)")
        print("=" * 80)
        print(f"  Active Positions: {len(self.positions)}")
        for sym, pos in self.positions.items():
            pyramid_str = " (Pyramided 2x)" if pos.pyramid_added else " (Pilot 1x)"
            print(f"    📌 {sym} {pos.side}{pyramid_str}: Entry={pos.entry_price:.1f} | SL={pos.stop_loss:.1f}")
        print(f"  Closed Trades Today: {len(self.closed_today)}")
        print(f"  Total Realized P&L: Rs {self.total_pnl:+,.2f}")
        print("=" * 80 + "\n")

    def start_loop(self):
        log.info("Starting High-Alpha MCX Monitoring Loop (Ctrl+C to stop)...")
        while True:
            try:
                now = datetime.now(IST)
                if now.weekday() < 5 and dtime(9, 0) <= now.time() <= dtime(23, 35):
                    self.run_check_cycle()
                elif now.time() > dtime(23, 35):
                    log.info(f"MCX closed ({now.strftime('%H:%M')} IST). Waiting until tomorrow 09:00...")
                    time.sleep(300)
                    continue
                else:
                    log.info(f"MCX pre-market ({now.strftime('%H:%M')} IST)...")
                    time.sleep(60)
                    continue

                time.sleep(60)  # 60s loop: LTP updates every 60s, full candles refresh every 3 min
            except KeyboardInterrupt:
                log.info("MCX trader stopped by user.")
                self.print_summary()
                break
            except Exception as e:
                log.error(f"Error in MCX loop: {e}")
                time.sleep(15)


def main():
    parser = argparse.ArgumentParser(description="High-Alpha MCX Commodity Live Paper Trader")
    parser.add_argument("--test", action="store_true", help="Run 1 diagnostic check cycle and exit")
    args = parser.parse_args()

    print("\n" + "=" * 80)
    print("  HIGH-ALPHA MCX COMMODITY PAPER TRADER (CRUDEOILM + GOLDM)")
    print("  Engine: MACD Momentum + Supertrend + Asymmetric Pyramiding (2x on runners)")
    print("  Hours: 09:00 - 23:30 IST | Auto Square-off: 23:15 IST")
    print("=" * 80)

    trader = HighAlphaMCXPaperTrader(paper_mode=True)
    if not trader.connect_api():
        log.error("Failed to connect to Angel One SmartAPI")
        return

    if args.test:
        trader.run_check_cycle()
        trader.send_startup_alert()
        trader.print_summary()
    else:
        trader.start_loop()


if __name__ == "__main__":
    main()
