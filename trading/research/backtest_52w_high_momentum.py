"""Backtest 52-Week High Sector Momentum Strategy (2026).
Core Concept:
1. Identify stocks breaking out to fresh 52-Week Highs.
2. Filter for Relative Strength (Mansfield RS > 0).
3. Institutional Volume surge >= 1.3x.
4. Trailing Stop: 20-EMA close (Ride the multi-month wave).
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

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
    if len(df) < 40: continue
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

    # 40-day Rolling High as proxy for 52-week high breakout level
    df["rolling_high40"] = df["high"].rolling(40).max().shift(1)
    stock_dfs[sym] = df

all_dates = sorted(list(set([dt for df in stock_dfs.values() for dt in df["datetime"]])))

active_positions = {}
closed_trades = []
MAX_POS = 4
CAPITAL = 125000.0  # Rs 1.25 Lakh per position (Total Rs 5 Lakhs deployed)

for curr_dt in all_dates:
    # 1. Manage Active Positions
    for sym in list(active_positions.keys()):
        pos = active_positions[sym]
        df = stock_dfs[sym]
        sub = df[df["datetime"] == curr_dt]
        if sub.empty: continue
        row = sub.iloc[0]

        # Stop loss: initial 5% SL. If price > entry + 5%, trail with 20 EMA!
        gain = row["close"] - pos["ep"]
        if gain >= (0.05 * pos["ep"]):
            pos["sl"] = max(pos["sl"], row["ema20"])

        exit_flag = False
        exit_p = 0.0
        reason = ""

        if row["low"] <= pos["sl"]:
            exit_flag = True
            exit_p = min(row["open"], pos["sl"])
            reason = "Stop Loss" if pos["sl"] < pos["ep"] else "20-EMA Trail Exit"
        elif gain >= (0.10 * pos["ep"]) and row["close"] < row["ema20"]:
            exit_flag = True
            exit_p = row["close"]
            reason = "20-EMA Trail Exit"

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

    # 2. Check for 52-Week High Breakouts
    open_slots = MAX_POS - len(active_positions)
    if open_slots > 0:
        candidates = []
        for sym, df in stock_dfs.items():
            if sym in active_positions: continue
            sub = df[df["datetime"] == curr_dt]
            if sub.empty: continue
            idx = sub.index[0]
            if idx < 40 or idx >= len(df) - 1: continue

            row = df.iloc[idx]
            next_row = df.iloc[idx + 1]

            # 52-WEEK HIGH MOMENTUM FORMULA:
            # 1. Close breaking above 40-day rolling high (New Highs!)
            is_new_high = row["close"] > row["rolling_high40"]
            # 2. Strong Stage 2: Close > 20 EMA > 50 EMA
            stage2 = row["close"] > row["ema20"] > row["ema50"]
            # 3. Leading Relative Strength: Mansfield RS > 2.0 (Massive outperformance vs NIFTY)
            rs_lead = row["mansfield_rs"] >= 2.0
            # 4. Volume Surge: Institutional accumulation
            vol_ok = row["vol_ratio"] >= 1.25

            if is_new_high and stage2 and rs_lead and vol_ok:
                score = row["mansfield_rs"] * row["vol_ratio"]
                candidates.append((score, sym, row, next_row))

        candidates.sort(key=lambda x: x[0], reverse=True)
        for _, sym, row, next_row in candidates[:open_slots]:
            ep = next_row["open"] * 1.0005
            sl = ep * 0.95  # 5% max risk
            qty = int(CAPITAL / ep) if ep > 0 else 1
            active_positions[sym] = {
                "ep": ep, "sl": sl, "qty": qty, "entry_dt": curr_dt
            }

last_dt = all_dates[-1]
for sym, pos in list(active_positions.items()):
    df = stock_dfs[sym]
    sub = df[df["datetime"] == last_dt]
    if not sub.empty:
        row = sub.iloc[0]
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
print("=" * 105)
print("52-WEEK HIGH SECTOR MOMENTUM BACKTEST RESULTS (MARCH - NOVEMBER 2026)")
print("=" * 105)
wins = df_res[df_res["net_rs"] > 0]
losses = df_res[df_res["net_rs"] < 0]
wr = len(wins) / len(df_res) * 100
pf = wins["net_rs"].sum() / abs(losses["net_rs"].sum()) if len(losses) > 0 else 99
net_pnl = df_res["net_rs"].sum()

print(f"Total Trades: {len(df_res)} | Win Rate: {wr:.1f}% | Profit Factor: {pf:.2f} | Net Profit: Rs {net_pnl:+,.2f}")
print(f"Average Win: {wins['pnl_pct'].mean():+.2f}% (+Rs {wins['net_rs'].mean():,.0f}) | Average Loss: {losses['pnl_pct'].mean():+.2f}% (-Rs {abs(losses['net_rs'].mean()):,.0f})")
print(f"Payoff Ratio (Avg Win / Avg Loss): {abs(wins['pnl_pct'].mean() / losses['pnl_pct'].mean()):.2f}x")

print("\nAll Individual Trades:")
print(df_res[["symbol", "entry_date", "exit_date", "days", "ep", "exit_p", "pnl_pct", "net_rs", "reason"]].to_string(index=False))
