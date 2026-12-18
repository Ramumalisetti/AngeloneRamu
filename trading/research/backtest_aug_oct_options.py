"""Backtest Intraday Options Strategy on August, September, October 2024 (The Worst Market Phase).

Period: 01-Aug-2024 to 31-Oct-2024 (4,800 real 5m candles each for NIFTY & BANKNIFTY).
Includes:
- August 2024 (Aug 5 Black Monday Global Crash)
- September 2024 (Market peak into all-time highs of 26,277)
- October 2024 (The Historic Crash - Nifty fell -8.3%, FIIs pulled Rs 1.14 Lakh Cr)

Strategy Tested:
- ICT Anti-Trap Displacement 15m ORB
- Bull Call Spread (on Long signals) & Bear Put Spread (on Short signals)
- SEBI Revised Lot Sizes: NIFTY = 65, BANKNIFTY = 30
- Entry Window: 09:30 to 10:45 IST strictly
- Stop Loss: 50% Opening Range Mid-Point (Equilibrium SL)
- Target: 2.0R
- Auto-square off at 15:15 IST (Zero overnight gap risk)
"""

import sys
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime, time as dtime
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.research.indicators import atr_wilder, daily_vwap
from trading.research.validate import clean_candle_data

DATA_DIR = PROJECT_ROOT / "data" / "aug_oct_intraday"

LOT_SIZES = {"NIFTY": 65, "BANKNIFTY": 30}
SPREAD_WIDTHS = {"NIFTY": 100.0, "BANKNIFTY": 300.0}


@dataclass
class Trade:
    symbol: str
    entry_time: datetime
    exit_time: datetime
    side: str
    entry_price: float
    exit_price: float
    pts: float
    sl_points: float
    spread_pnl: float
    futures_net: float
    reason: str
    month: str


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df.sort_values("datetime", inplace=True)
    df.reset_index(drop=True, inplace=True)

    df["date"] = df["datetime"].dt.date
    # Synthesize volume if 0 in index data (use tick count or typical volume proxy)
    if "volume" not in df.columns or df["volume"].sum() == 0:
        df["volume"] = 1000

    df["vwap"] = daily_vwap(df["datetime"], df["high"], df["low"], df["close"], df["volume"])
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["atr"] = atr_wilder(df["high"], df["low"], df["close"], period=14)

    # 15m Opening Range
    m930 = df[df["datetime"].dt.time < dtime(9, 30)]
    df["orb_high"] = df["date"].map(m930.groupby("date")["high"].max())
    df["orb_low"] = df["date"].map(m930.groupby("date")["low"].min())
    return df


def backtest_intraday_options(sym: str):
    fpath = DATA_DIR / f"{sym}_aug_oct_5m.csv"
    if not fpath.exists():
        print(f"File not found: {fpath}")
        return

    df_raw = pd.read_csv(fpath)
    df_clean = clean_candle_data(df_raw, exchange="NSE")
    df = prepare_data(df_clean)

    lot_size = LOT_SIZES[sym]
    spread_width = SPREAD_WIDTHS[sym]
    net_debit_pts = 0.35 * spread_width
    max_loss_spread = net_debit_pts * lot_size
    max_gain_spread = (spread_width - net_debit_pts) * lot_size

    slip_pct = 0.03 / 100.0
    cost = 40.0

    trades = []
    in_pos = False
    side = ""
    ep = sl = tp = init_r = 0.0
    etime = None
    be_active = False
    traded_today = set()

    n = len(df)
    for i in range(5, n - 1):
        row = df.iloc[i]
        next_row = df.iloc[i + 1]
        c_time = row["datetime"].time()
        curr_d = row["date"]

        if in_pos:
            exit_flag = False
            exit_p = 0.0
            reason = ""

            # Trailing to Breakeven at +0.8R
            if not be_active:
                if side == "LONG" and row["high"] >= (ep + 0.8 * init_r):
                    sl = ep; be_active = True
                elif side == "SHORT" and row["low"] <= (ep - 0.8 * init_r):
                    sl = ep; be_active = True

            # Standard Exits: EOD 15:15, SL, Target
            if c_time >= dtime(15, 15) or next_row["datetime"].date() != curr_d:
                exit_flag, exit_p, reason = True, next_row["open"], "EOD"
            elif side == "LONG" and row["low"] <= sl:
                exit_flag, exit_p, reason = True, sl, ("Breakeven" if be_active and sl == ep else "Stop Loss")
            elif side == "SHORT" and row["high"] >= sl:
                exit_flag, exit_p, reason = True, sl, ("Breakeven" if be_active and sl == ep else "Stop Loss")
            elif side == "LONG" and row["high"] >= tp:
                exit_flag, exit_p, reason = True, tp, "Target"
            elif side == "SHORT" and row["low"] <= tp:
                exit_flag, exit_p, reason = True, tp, "Target"

            if exit_flag:
                act_exit = exit_p * (1 - slip_pct) if side == "LONG" else exit_p * (1 + slip_pct)
                pts = (act_exit - ep) if side == "LONG" else (ep - act_exit)

                # Option Spread P&L calculation
                if pts <= -init_r:
                    spread_net = -max_loss_spread - 70.0
                elif pts >= abs(tp - ep):
                    spread_net = max_gain_spread - 70.0
                else:
                    spread_net = (pts * 0.45 * lot_size) - 70.0

                gross_fut = pts * lot_size
                stt = (act_exit * lot_size * 0.0002) if side == "LONG" else (ep * lot_size * 0.0002)
                fut_net = gross_fut - cost - stt - 15.0

                trades.append(Trade(
                    symbol=sym,
                    entry_time=etime,
                    exit_time=row["datetime"],
                    side=side,
                    entry_price=round(ep, 1),
                    exit_price=round(act_exit, 1),
                    pts=round(pts, 1),
                    sl_points=round(init_r, 1),
                    spread_pnl=round(spread_net, 2),
                    futures_net=round(fut_net, 2),
                    reason=reason,
                    month=etime.strftime("%B %Y")
                ))
                in_pos = False
                continue

        # A+ Sniper Entry Window: 09:30 to 10:45 IST
        if not in_pos and dtime(9, 30) <= c_time <= dtime(10, 45) and curr_d not in traded_today:
            orb_h, orb_l = row["orb_high"], row["orb_low"]
            if pd.isna(orb_h) or pd.isna(orb_l): continue
            orb_r = orb_h - orb_l
            if orb_r <= 0 or orb_r > (4.5 * row["atr"]): continue

            c_range = row["high"] - row["low"]
            if c_range <= 0: continue

            body = abs(row["close"] - row["open"])
            body_r = body / c_range
            upper_w = (row["high"] - max(row["open"], row["close"])) / c_range
            lower_w = (min(row["open"], row["close"]) - row["low"]) / c_range

            # LONG (Bull Call Spread): Displacement above 15m High
            if (row["close"] > orb_h and row["close"] > row["vwap"] and row["close"] > row["ema50"] and
                body_r >= 0.50 and upper_w < 0.30):
                in_pos, side = True, "LONG (Bull Spread)"
                be_active = False
                traded_today.add(curr_d)
                ep = next_row["open"] * (1 + slip_pct)
                etime = next_row["datetime"]
                sl = orb_l + (0.5 * orb_r)  # 50% Equilibrium Stop Loss
                init_r = max(10.0, ep - sl)
                tp = ep + (2.0 * init_r)

            # SHORT (Bear Put Spread): Displacement below 15m Low
            elif (row["close"] < orb_l and row["close"] < row["vwap"] and row["close"] < row["ema50"] and
                  body_r >= 0.50 and lower_w < 0.30):
                in_pos, side = True, "SHORT (Bear Spread)"
                be_active = False
                traded_today.add(curr_d)
                ep = next_row["open"] * (1 - slip_pct)
                etime = next_row["datetime"]
                sl = orb_h - (0.5 * orb_r)  # 50% Equilibrium Stop Loss
                init_r = max(10.0, sl - ep)
                tp = ep - (2.0 * init_r)

    df_t = pd.DataFrame([t.__dict__ for t in trades])
    if df_t.empty:
        print(f"No trades for {sym}")
        return

    wins = df_t[df_t["spread_pnl"] > 0]
    losses = df_t[df_t["spread_pnl"] < 0]
    wr = len(wins) / len(df_t) * 100
    pf = wins["spread_pnl"].sum() / abs(losses["spread_pnl"].sum()) if len(losses) > 0 else 99.0
    net_val = df_t["spread_pnl"].sum()

    print("\n" + "=" * 100)
    print(f"INTRADAY OPTIONS SPREADS CRASH TEST: {sym} (LOT SIZE: {lot_size})")
    print("=" * 100)
    print(f"Period: August, September, October 2024 (3 Full Months / 63 Trading Sessions)")
    print(f"Total Trades: {len(df_t)} | Win Rate: {wr:.1f}% | Spread Profit Factor: {pf:.2f} | Net Profit: Rs {net_val:+,.2f}")
    print(f"Average Win: Rs {wins['spread_pnl'].mean():+,.1f} | Average Loss (Capped): Rs {losses['spread_pnl'].mean():+,.1f}")

    print("\n--- Month-by-Month Breakdown (Spread Net P&L) ---")
    for m in ["August 2024", "September 2024", "October 2024"]:
        sub = df_t[df_t["month"] == m]
        if sub.empty:
            print(f"{m:<16}: 0 trades")
            continue
        m_w = sub[sub["spread_pnl"] > 0]
        m_l = sub[sub["spread_pnl"] < 0]
        m_wr = len(m_w) / len(sub) * 100
        m_net = sub["spread_pnl"].sum()
        print(f"{m:<16}: Trades={len(sub):<2} | WinRate={m_wr:<5.1f}% | Net Profit=Rs {m_net:+,.2f}")

    print("\nTop 6 Best Winning Trades:")
    top_trades = df_t.sort_values("spread_pnl", ascending=False).head(6)
    print(top_trades[["entry_time", "side", "entry_price", "exit_price", "pts", "spread_pnl", "reason"]].to_string(index=False))


if __name__ == "__main__":
    backtest_intraday_options("BANKNIFTY")
    backtest_intraday_options("NIFTY")
