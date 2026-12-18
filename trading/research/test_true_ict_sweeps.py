"""Backtest True ICT Liquidity Sweep (Turtle Soup) on NIFTY & BANKNIFTY (2026).
Instead of buying breakouts (which get swept):
1. Wait for Sell-Side Liquidity (SSL) Sweep: Price pierces below 15m Low, sweeps retail stops.
2. Rejection Candle: Closes back ABOVE the 15m Low with a lower wick >= 35% of candle range.
3. Entry: Buy Bull Call Spread targeting Buy-Side Liquidity (the 15m High)!
4. SL: Candle low (tight stop).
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

DATA_DIR = PROJECT_ROOT / "data" / "2026_mar_nov_intraday"
LOT_SIZES = {"NIFTY": 65, "BANKNIFTY": 30}
SPREAD_WIDTHS = {"NIFTY": 100.0, "BANKNIFTY": 300.0}

def test_ict_liquidity_sweep(sym: str):
    fpath = DATA_DIR / f"{sym}_5m.csv"
    df = pd.read_csv(fpath)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df.sort_values("datetime", inplace=True)
    df.reset_index(drop=True, inplace=True)
    df["date"] = df["datetime"].dt.date
    if "volume" not in df.columns or df["volume"].sum() == 0:
        df["volume"] = 1000
    df["vwap"] = daily_vwap(df["datetime"], df["high"], df["low"], df["close"], df["volume"])
    df["atr"] = atr_wilder(df["high"], df["low"], df["close"], period=14)

    # 15m Opening Range (09:15 to 09:30)
    m930 = df[df["datetime"].dt.time < dtime(9, 30)]
    df["orb_h"] = df["date"].map(m930.groupby("date")["high"].max())
    df["orb_l"] = df["date"].map(m930.groupby("date")["low"].min())

    lot = LOT_SIZES[sym]
    width = SPREAD_WIDTHS[sym]
    max_loss = 0.35 * width * lot
    max_gain = 0.65 * width * lot

    trades = []
    in_pos = False
    side = ""
    ep = sl = tp = init_r = 0.0
    etime = None
    traded_today = set()

    for i in range(5, len(df) - 1):
        row = df.iloc[i]
        next_row = df.iloc[i + 1]
        c_time = row["datetime"].time()
        curr_d = row["date"]

        if in_pos:
            exit_flag = False
            exit_p = 0.0
            reason = ""

            if c_time >= dtime(15, 15) or next_row["datetime"].date() != curr_d:
                exit_flag, exit_p, reason = True, next_row["open"], "EOD"
            elif side == "LONG" and row["low"] <= sl:
                exit_flag, exit_p, reason = True, sl, "Stop Loss"
            elif side == "SHORT" and row["high"] >= sl:
                exit_flag, exit_p, reason = True, sl, "Stop Loss"
            elif side == "LONG" and row["high"] >= tp:
                exit_flag, exit_p, reason = True, tp, "Target (Opposing Liquidity)"
            elif side == "SHORT" and row["low"] <= tp:
                exit_flag, exit_p, reason = True, tp, "Target (Opposing Liquidity)"

            if exit_flag:
                pts = (exit_p - ep) if side == "LONG" else (ep - exit_p)
                if pts <= -init_r:
                    net_pnl = -max_loss - 70.0
                elif pts >= abs(tp - ep):
                    net_pnl = max_gain - 70.0
                else:
                    net_pnl = (pts * 0.45 * lot) - 70.0

                trades.append({
                    "symbol": sym,
                    "entry_time": etime,
                    "side": side,
                    "pts": round(pts, 1),
                    "net_pnl": round(net_pnl, 2),
                    "reason": reason,
                    "month": etime.strftime("%Y-%m (%b)")
                })
                in_pos = False
                continue

        # Liquidity Sweep Window: 09:30 to 11:30
        if not in_pos and dtime(9, 30) <= c_time <= dtime(11, 30) and curr_d not in traded_today:
            orb_h, orb_l = row["orb_h"], row["orb_l"]
            if pd.isna(orb_h) or pd.isna(orb_l): continue
            c_range = row["high"] - row["low"]
            if c_range <= 0: continue

            lower_wick = (min(row["open"], row["close"]) - row["low"]) / c_range
            upper_wick = (row["high"] - max(row["open"], row["close"])) / c_range

            # 1. SSL SWEEP (Sell-Side Liquidity Purge -> Buy Setup):
            # Price breached below 15m low, but CLOSED back above 15m low with large lower rejection wick!
            if (row["low"] < orb_l and row["close"] > orb_l and lower_wick >= 0.35 and row["close"] > row["open"]):
                in_pos, side = True, "LONG"
                traded_today.add(curr_d)
                ep = next_row["open"]
                etime = next_row["datetime"]
                sl = row["low"]  # tight stop below sweep
                init_r = max(10.0, ep - sl)
                tp = orb_h       # Target opposing Buy-Side Liquidity (15m high)

            # 2. BSL SWEEP (Buy-Side Liquidity Purge -> Short Setup):
            # Price breached above 15m high, but CLOSED back below 15m high with upper rejection wick!
            elif (row["high"] > orb_h and row["close"] < orb_h and upper_wick >= 0.35 and row["close"] < row["open"]):
                in_pos, side = True, "SHORT"
                traded_today.add(curr_d)
                ep = next_row["open"]
                etime = next_row["datetime"]
                sl = row["high"]
                init_r = max(10.0, sl - ep)
                tp = orb_l       # Target opposing Sell-Side Liquidity (15m low)

    df_t = pd.DataFrame(trades)
    return df_t

print("=" * 100)
print("TESTING TRUE ICT LIQUIDITY SWEEPS (TURTLE SOUP) vs RETAIL BREAKOUTS (MAR-NOV 2026)")
print("=" * 100)

for s in ["NIFTY", "BANKNIFTY"]:
    df_t = test_ict_liquidity_sweep(s)
    wins = df_t[df_t["net_pnl"] > 0]
    losses = df_t[df_t["net_pnl"] < 0]
    wr = len(wins) / len(df_t) * 100
    pf = wins["net_pnl"].sum() / abs(losses["net_pnl"].sum()) if len(losses) > 0 else 99
    net = df_t["net_pnl"].sum()
    print(f"\n--- {s} ICT LIQUIDITY SWEEP ---")
    print(f"Total Trades: {len(df_t)} | Win Rate: {wr:.1f}% | Profit Factor: {pf:.2f} | Net P&L: Rs {net:+,.2f}")
    print(f"Average Win: Rs {wins['net_pnl'].mean():+,.1f} | Average Loss: Rs {losses['net_pnl'].mean():+,.1f}")

    print("Monthly Breakdown:")
    for m in sorted(df_t["month"].unique()):
        sub = df_t[df_t["month"] == m]
        m_w = sub[sub["net_pnl"] > 0]
        m_wr = len(m_w) / len(sub) * 100 if len(sub) > 0 else 0
        m_net = sub["net_pnl"].sum()
        print(f"  {m:<16}: Trades={len(sub):<2} | WinRate={m_wr:<5.1f}% | Net=Rs {m_net:+12,.2f}")
