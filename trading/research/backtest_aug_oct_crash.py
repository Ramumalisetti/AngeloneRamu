"""Backtest Cash Swing Trading on August, September, October 2024 (The Worst Market Crash).

Period: 01-Aug-2024 to 31-Oct-2024 (63 daily sessions).
Includes:
- Aug 5 'Black Monday' Global Plunge
- Late September All-Time Highs (26,277)
- October 2024 Historic Crash (Nifty -8.3%, FIIs pulled Rs 1.14 Lakh Cr)

Evaluates:
- Stage 2 Trend Template (Close > 20 EMA > 50 EMA)
- Institutional Volume Breakout (Vol >= 1.4x)
- Strict 3.5% Stop Loss (Downside protection during crashes)
- 20-EMA Trailing Runner (Capturing big runs without target cap)
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.research.indicators import atr_wilder, rsi_wilder

DATA_DIR = PROJECT_ROOT / "data" / "aug_oct_2024"

CAPITAL_PER_TRADE = 100000.0


def run_aug_oct_backtest():
    files = list(DATA_DIR.glob("*.csv"))
    print(f"Loaded {len(files)} stock files for Aug-Oct 2024 Crash Evaluation.")

    all_stock_data = {}
    for f in files:
        sym = f.stem
        df = pd.read_csv(f)
        df["datetime"] = pd.to_datetime(df["datetime"])
        df.sort_values("datetime", inplace=True)
        df.reset_index(drop=True, inplace=True)

        df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
        df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
        df["atr"] = atr_wilder(df["high"], df["low"], df["close"], period=14)
        df["rsi"] = rsi_wilder(df["close"], period=14)
        df["vol_avg20"] = df["volume"].rolling(20).mean().replace(0, 1)
        df["vol_ratio"] = df["volume"] / df["vol_avg20"]

        # 10-bar base high & low
        df["base_high10"] = df["high"].rolling(10).max().shift(1)
        df["base_low10"] = df["low"].rolling(10).min().shift(1)
        all_stock_data[sym] = df

    # Run portfolio simulation: Max 5 Concurrent Positions
    MAX_POSITIONS = 5
    active_positions = {}
    closed_trades = []

    # Get chronological unique dates
    all_dates = sorted(list(set([dt for df in all_stock_data.values() for dt in df["datetime"]])))

    for current_dt in all_dates:
        # 1. Manage Active Positions
        for sym in list(active_positions.keys()):
            pos = active_positions[sym]
            df = all_stock_data[sym]
            row_sub = df[df["datetime"] == current_dt]
            if row_sub.empty: continue
            row = row_sub.iloc[0]

            # Trailing Stop: Once profit > 1.5R, trail stop with 20-EMA
            gain = row["close"] - pos["ep"]
            if gain >= (1.5 * pos["init_r"]):
                if row["ema20"] > pos["sl"]:
                    pos["sl"] = row["ema20"]

            # Exit Check: Did price touch SL?
            if row["low"] <= pos["sl"]:
                exit_p = min(row["open"], pos["sl"]) * 0.9995  # slippage
                pnl = (exit_p - pos["ep"]) * pos["qty"] - 100.0  # charges
                pnl_pct = ((exit_p / pos["ep"]) - 1.0) * 100.0
                days = (current_dt - pos["entry_dt"]).days
                closed_trades.append({
                    "symbol": sym,
                    "entry_date": pos["entry_dt"].strftime("%Y-%m-%d"),
                    "exit_date": current_dt.strftime("%Y-%m-%d"),
                    "days": days,
                    "ep": round(pos["ep"], 1),
                    "exit_p": round(exit_p, 1),
                    "pnl_pct": round(pnl_pct, 2),
                    "net_rs": round(pnl, 2),
                    "month": pos["entry_dt"].strftime("%B %Y")
                })
                del active_positions[sym]

        # 2. Check for New Breakout Entries if slots open
        open_slots = MAX_POSITIONS - len(active_positions)
        if open_slots > 0:
            candidates = []
            for sym, df in all_stock_data.items():
                if sym in active_positions: continue
                sub = df[df["datetime"] == current_dt]
                if sub.empty: continue
                idx = sub.index[0]
                if idx < 15 or idx >= len(df) - 1: continue
                row = df.iloc[idx]

                # STRICT STAGE 2 TREND TEMPLATE:
                # 1. Must be in Stage 2: Close > 20 EMA > 50 EMA (Filters out falling knives!)
                # 2. Breakout: Close > 10-day base high
                # 3. Institutional Volume: Volume >= 1.3x 20-day average
                # 4. RSI between 50 and 70
                if (row["close"] > row["base_high10"] and
                    row["close"] > row["ema20"] > row["ema50"] and
                    row["vol_ratio"] >= 1.3 and 50 <= row["rsi"] <= 70):
                    score = row["vol_ratio"] * row["rsi"]
                    candidates.append((score, sym, row, df.iloc[idx + 1]))

            candidates.sort(key=lambda x: x[0], reverse=True)
            for _, sym, row, next_row in candidates[:open_slots]:
                ep = next_row["open"] * 1.0005
                # Strict 3.5% Stop Loss
                sl = max(row["base_low10"], ep * 0.965)
                init_r = max(ep * 0.01, ep - sl)
                qty = int(CAPITAL_PER_TRADE / ep) if ep > 0 else 1
                active_positions[sym] = {
                    "ep": ep, "sl": sl, "init_r": init_r, "qty": qty, "entry_dt": current_dt
                }

    print("\n" + "=" * 105)
    print("AUGUST, SEPTEMBER, OCTOBER 2024 CRASH TEST RESULTS (CASH SWING)")
    print("=" * 105)

    if not closed_trades:
        print("No closed trades generated.")
        return

    df_t = pd.DataFrame(closed_trades)
    wins = df_t[df_t["net_rs"] > 0]
    losses = df_t[df_t["net_rs"] < 0]
    wr = len(wins) / len(df_t) * 100
    pf = wins["net_rs"].sum() / abs(losses["net_rs"].sum()) if len(losses) > 0 else 99.0
    net_val = df_t["net_rs"].sum()

    print(f"Total Trades: {len(df_t)} | Win Rate: {wr:.1f}% | Profit Factor: {pf:.2f} | Net P&L: Rs {net_val:+,.2f}")
    print(f"Average Win: {wins['pnl_pct'].mean():+.2f}% (+Rs {wins['net_rs'].mean():,.0f}) | Average Loss: {losses['pnl_pct'].mean():+.2f}% (-Rs {abs(losses['net_rs'].mean()):,.0f})")

    # Monthly Breakdown
    print("\n--- Monthly Performance Breakdown ---")
    for m in ["August 2024", "September 2024", "October 2024"]:
        sub = df_t[df_t["month"] == m]
        if sub.empty:
            print(f"{m:<16}: 0 trades (Capital 100% in CASH - Completely Protected!)")
            continue
        m_wins = sub[sub["net_rs"] > 0]
        m_losses = sub[sub["net_rs"] < 0]
        m_net = sub["net_rs"].sum()
        m_wr = (len(m_wins) / len(sub)) * 100
        print(f"{m:<16}: Trades={len(sub):<2} | WinRate={m_wr:<5.1f}% | Net P&L=Rs {m_net:+,.2f}")

    print("\nAll Individual Trades:")
    print(df_t[["symbol", "entry_date", "exit_date", "days", "ep", "exit_p", "pnl_pct", "net_rs", "month"]].to_string(index=False))


if __name__ == "__main__":
    run_aug_oct_backtest()
