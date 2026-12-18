"""Evaluate Pullback to 20-EMA on Relative Strength Leaders (RS > 0 vs Nifty).
In Bear/Choppy markets, buying high breakouts gets shaken out.
Buying orderly pullbacks to rising 20-EMA in high-RS stocks catches the big swings!
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DAILY_DIR = PROJECT_ROOT / "data" / "2026_mar_nov_daily"

df_nifty = pd.read_csv(DAILY_DIR / "NIFTY.csv")
df_nifty["datetime"] = pd.to_datetime(df_nifty["datetime"])
df_nifty.sort_values("datetime", inplace=True)
df_nifty.reset_index(drop=True, inplace=True)
df_nifty.rename(columns={"close": "nifty_close"}, inplace=True)

files = [f for f in DAILY_DIR.glob("*.csv") if f.name not in ["NIFTY.csv", "BANKNIFTY.csv"]]
stock_dfs = {}

for f in files:
    sym = f.stem
    df = pd.read_csv(f)
    if len(df) < 30: continue
    df["datetime"] = pd.to_datetime(df["datetime"])
    df.sort_values("datetime", inplace=True)
    df.reset_index(drop=True, inplace=True)
    df = pd.merge_asof(df, df_nifty[["datetime", "nifty_close"]], on="datetime")

    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["rs_ratio"] = df["close"] / df["nifty_close"]
    df["rs_ma"] = df["rs_ratio"].rolling(30).mean()
    df["mansfield_rs"] = ((df["rs_ratio"] / df["rs_ma"]) - 1.0) * 100.0
    df["vol_avg20"] = df["volume"].rolling(20).mean().replace(0, 1)
    df["vol_ratio"] = df["volume"] / df["vol_avg20"]
    stock_dfs[sym] = df

all_dates = sorted(list(set([dt for df in stock_dfs.values() for dt in df["datetime"]])))

active_positions = {}
closed_trades = []
MAX_POS = 5
CAPITAL = 100000.0

for curr_dt in all_dates:
    # 1. Manage Active Positions
    for sym in list(active_positions.keys()):
        pos = active_positions[sym]
        df = stock_dfs[sym]
        row_sub = df[df["datetime"] == curr_dt]
        if row_sub.empty: continue
        row = row_sub.iloc[0]

        # Trail stop with 20 EMA once profit > 1.5R
        pts = row["close"] - pos["ep"]
        if pts >= (1.5 * pos["init_r"]):
            pos["sl"] = max(pos["sl"], row["ema20"])

        exit_flag = False
        exit_p = 0.0
        reason = ""

        # Hit SL or closed below 20 EMA after runner
        if row["low"] <= pos["sl"]:
            exit_flag = True
            exit_p = min(row["open"], pos["sl"])
            reason = "Stop Loss" if pos["sl"] < pos["ep"] else "Trailing SL"
        elif pts >= (2.0 * pos["init_r"]) and row["close"] < row["ema20"]:
            exit_flag = True
            exit_p = row["close"]
            reason = "20-EMA Trend Exit"

        if exit_flag:
            act_exit = exit_p * 0.9995
            pnl = (act_exit - pos["ep"]) * pos["qty"] - 120.0
            pnl_pct = ((act_exit / pos["ep"]) - 1.0) * 100.0
            closed_trades.append({
                "symbol": sym,
                "entry_date": pos["entry_dt"].strftime("%Y-%m-%d"),
                "exit_date": curr_dt.strftime("%Y-%m-%d"),
                "days": (curr_dt - pos["entry_dt"]).days,
                "ep": round(pos["ep"], 1),
                "exit_p": round(act_exit, 1),
                "pnl_pct": round(pnl_pct, 2),
                "net_rs": round(pnl, 2),
                "reason": reason,
                "month": pos["entry_dt"].strftime("%Y-%m (%b)")
            })
            del active_positions[sym]

    # 2. Entries: Buy Pullback to Rising 20-EMA in High-RS Leaders
    open_slots = MAX_POS - len(active_positions)
    if open_slots > 0:
        candidates = []
        for sym, df in stock_dfs.items():
            if sym in active_positions: continue
            sub = df[df["datetime"] == curr_dt]
            if sub.empty: continue
            idx = sub.index[0]
            if idx < 30 or idx >= len(df) - 1: continue

            row = df.iloc[idx]
            prev = df.iloc[idx - 1]
            next_row = df.iloc[idx + 1]

            # Strong Uptrend + Outperforming Nifty
            is_leader = (row["close"] > row["ema20"] > row["ema50"]) and (row["mansfield_rs"] > 2.0)
            # Pullback to 20-EMA: low tested near 20-EMA (within 1.5%) and closed green with rejection wick
            ema_dist = (row["low"] - row["ema20"]) / row["ema20"]
            pullback_bounce = (-0.015 <= ema_dist <= 0.018) and (row["close"] > row["open"])

            if is_leader and pullback_bounce:
                score = row["mansfield_rs"] * row["vol_ratio"]
                candidates.append((score, sym, row, next_row))

        candidates.sort(key=lambda x: x[0], reverse=True)
        for _, sym, row, next_row in candidates[:open_slots]:
            ep = next_row["open"] * 1.0005
            sl = min(row["low"], ep * 0.955)  # SL below candle low or max 4.5%
            init_r = max(ep * 0.015, ep - sl)
            qty = int(CAPITAL / ep) if ep > 0 else 1
            active_positions[sym] = {
                "ep": ep, "sl": sl, "init_r": init_r, "qty": qty, "entry_dt": curr_dt
            }

# Close open at end
last_dt = all_dates[-1]
for sym, pos in list(active_positions.items()):
    df = stock_dfs[sym]
    row_sub = df[df["datetime"] == last_dt]
    if not row_sub.empty:
        row = row_sub.iloc[0]
        act_exit = row["close"] * 0.9995
        pnl = (act_exit - pos["ep"]) * pos["qty"] - 120.0
        pnl_pct = ((act_exit / pos["ep"]) - 1.0) * 100.0
        closed_trades.append({
            "symbol": sym,
            "entry_date": pos["entry_dt"].strftime("%Y-%m-%d"),
            "exit_date": last_dt.strftime("%Y-%m-%d") + " (Open)",
            "days": (last_dt - pos["entry_dt"]).days,
            "ep": round(pos["ep"], 1),
            "exit_p": round(act_exit, 1),
            "pnl_pct": round(pnl_pct, 2),
            "net_rs": round(pnl, 2),
            "reason": "Still Active (Mark-to-Market)",
            "month": pos["entry_dt"].strftime("%Y-%m (%b)")
        })

df_res = pd.DataFrame(closed_trades)
print(f"Total Trades: {len(df_res)}")
if not df_res.empty:
    wins = df_res[df_res["net_rs"] > 0]
    losses = df_res[df_res["net_rs"] < 0]
    wr = len(wins) / len(df_res) * 100
    pf = wins["net_rs"].sum() / abs(losses["net_rs"].sum()) if len(losses) > 0 else 99.0
    print(f"Win Rate: {wr:.1f}% | Profit Factor: {pf:.2f} | Net P&L: Rs {df_res['net_rs'].sum():+,.2f}")
    print(f"Avg Win: {wins['pnl_pct'].mean():+.2f}% | Avg Loss: {losses['pnl_pct'].mean():+.2f}%")
    print("\nTop 8 Best Trades:")
    print(df_res.sort_values("pnl_pct", ascending=False).head(8)[["symbol", "entry_date", "exit_date", "days", "ep", "exit_p", "pnl_pct", "net_rs", "reason"]].to_string(index=False))
