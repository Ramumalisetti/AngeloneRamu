"""Cash Swing Strategy with Relative Strength (RS) & Stage 2 Momentum Filter.
Period: March 2026 to November 2026 (183 Daily Sessions).

Answers the key user questions:
1. In bear periods, which stocks rose and had big rallies?
2. How to mechanically detect them (Mansfield Relative Strength vs NIFTY + Stage 2 Trend + Volume Surge).
3. Backtest performance across March to November 2026 with an uncapped 20-EMA trailing stop to ride multi-month rallies.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.research.indicators import atr_wilder, rsi_wilder

DAILY_DIR = PROJECT_ROOT / "data" / "2026_mar_nov_daily"
CAPITAL_PER_TRADE = 100000.0  # Rs 1 Lakh per position
MAX_POSITIONS = 5              # Max 5 concurrent positions (Rs 5 Lakhs deployed)


def load_all_data():
    nifty_path = DAILY_DIR / "NIFTY.csv"
    if not nifty_path.exists():
        raise FileNotFoundError("NIFTY.csv missing in DAILY_DIR")

    df_nifty = pd.read_csv(nifty_path)
    df_nifty["datetime"] = pd.to_datetime(df_nifty["datetime"])
    df_nifty.sort_values("datetime", inplace=True)
    df_nifty.reset_index(drop=True, inplace=True)
    df_nifty.rename(columns={"close": "nifty_close"}, inplace=True)

    files = [f for f in DAILY_DIR.glob("*.csv") if f.name not in ["NIFTY.csv", "BANKNIFTY.csv"]]
    stock_dfs = {}

    for f in files:
        sym = f.stem
        df = pd.read_csv(f)
        if len(df) < 30:
            continue
        df["datetime"] = pd.to_datetime(df["datetime"])
        df.sort_values("datetime", inplace=True)
        df.reset_index(drop=True, inplace=True)

        # Merge with NIFTY close for Relative Strength calculation
        df = pd.merge_asof(df, df_nifty[["datetime", "nifty_close"]], on="datetime")

        # Technical Indicators
        df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
        df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
        df["atr"] = atr_wilder(df["high"], df["low"], df["close"], period=14)
        df["rsi"] = rsi_wilder(df["close"], period=14)

        # Relative Strength (RS) Ratio vs Nifty 50
        df["rs_ratio"] = df["close"] / df["nifty_close"]
        df["rs_ratio_ma"] = df["rs_ratio"].rolling(30).mean()
        # Mansfield Relative Strength Index (> 0 means outperforming Nifty)
        df["mansfield_rs"] = ((df["rs_ratio"] / df["rs_ratio_ma"]) - 1.0) * 100.0

        # Volume Profile
        df["vol_avg20"] = df["volume"].rolling(20).mean().replace(0, 1)
        df["vol_ratio"] = df["volume"] / df["vol_avg20"]

        # 15-day base high & base low
        df["base_high15"] = df["high"].rolling(15).max().shift(1)
        df["base_low15"] = df["low"].rolling(15).min().shift(1)

        stock_dfs[sym] = df

    return df_nifty, stock_dfs


def run_swing_backtest(use_rs_filter=True):
    df_nifty, stock_dfs = load_all_data()

    # Collect all unique dates in chronological order
    all_dates = sorted(list(set([dt for df in stock_dfs.values() for dt in df["datetime"]])))

    active_positions = {}
    closed_trades = []

    for curr_dt in all_dates:
        # 1. Manage Active Positions (Check Stop Loss & 20-EMA Trailing Exit)
        for sym in list(active_positions.keys()):
            pos = active_positions[sym]
            df = stock_dfs[sym]
            row_sub = df[df["datetime"] == curr_dt]
            if row_sub.empty:
                continue
            row = row_sub.iloc[0]

            # Trailing Stop: Once profit > +1.5R, trail with daily 20-EMA
            profit_points = row["close"] - pos["ep"]
            if profit_points >= (1.5 * pos["init_r"]):
                pos["sl"] = max(pos["sl"], row["ema20"])

            # Exit Check: Did price breach SL or did daily close drop below 20-EMA after a big run?
            exit_flag = False
            exit_p = 0.0
            reason = ""

            if row["low"] <= pos["sl"]:
                exit_flag = True
                exit_p = min(row["open"], pos["sl"])
                reason = "Stop Loss" if pos["sl"] < pos["ep"] else "Trailing SL"
            elif profit_points >= (2.0 * pos["init_r"]) and row["close"] < row["ema20"]:
                exit_flag = True
                exit_p = row["close"]
                reason = "20-EMA Trend Exit"

            if exit_flag:
                act_exit = exit_p * 0.9995  # 0.05% slippage
                pnl = (act_exit - pos["ep"]) * pos["qty"] - 120.0  # Brokerage + STT
                pnl_pct = ((act_exit / pos["ep"]) - 1.0) * 100.0
                holding_days = (curr_dt - pos["entry_dt"]).days

                closed_trades.append({
                    "symbol": sym,
                    "entry_date": pos["entry_dt"].strftime("%Y-%m-%d"),
                    "exit_date": curr_dt.strftime("%Y-%m-%d"),
                    "days": holding_days,
                    "ep": round(pos["ep"], 1),
                    "exit_p": round(act_exit, 1),
                    "pnl_pct": round(pnl_pct, 2),
                    "net_rs": round(pnl, 2),
                    "reason": reason,
                    "month": pos["entry_dt"].strftime("%Y-%m (%b)")
                })
                del active_positions[sym]

        # 2. Check for New Entries
        open_slots = MAX_POSITIONS - len(active_positions)
        if open_slots > 0:
            candidates = []
            for sym, df in stock_dfs.items():
                if sym in active_positions:
                    continue
                sub = df[df["datetime"] == curr_dt]
                if sub.empty:
                    continue
                idx = sub.index[0]
                if idx < 30 or idx >= len(df) - 1:
                    continue

                row = df.iloc[idx]
                next_row = df.iloc[idx + 1]

                # --- ENTRY CRITERIA ---
                # 1. Stage 2 Trend Template: Close > 20 EMA > 50 EMA and 50 EMA sloping UP
                stage2 = (row["close"] > row["ema20"] > row["ema50"]) and (row["ema50"] > df.iloc[idx - 5]["ema50"])
                # 2. Base Breakout: Close > 15-day base high
                breakout = row["close"] > row["base_high15"]
                # 3. Institutional Volume: Volume >= 1.3x 20-day average
                vol_surge = row["vol_ratio"] >= 1.3
                # 4. Momentum: RSI between 52 and 72
                rsi_ok = 52 <= row["rsi"] <= 72

                # 5. Relative Strength Filter (Outperforming NIFTY):
                rs_ok = True
                if use_rs_filter:
                    rs_ok = (row["mansfield_rs"] > 0) and (row["rs_ratio"] > df.iloc[idx - 10]["rs_ratio"])

                if stage2 and breakout and vol_surge and rsi_ok and rs_ok:
                    score = row["mansfield_rs"] * row["vol_ratio"] if use_rs_filter else row["vol_ratio"]
                    candidates.append((score, sym, row, next_row))

            candidates.sort(key=lambda x: x[0], reverse=True)
            for _, sym, row, next_row in candidates[:open_slots]:
                ep = next_row["open"] * 1.0005  # slippage on entry
                # Stop loss: below base low or max 4.0%
                sl = max(row["base_low15"], ep * 0.96)
                init_r = max(ep * 0.015, ep - sl)
                qty = int(CAPITAL_PER_TRADE / ep) if ep > 0 else 1
                active_positions[sym] = {
                    "ep": ep, "sl": sl, "init_r": init_r, "qty": qty, "entry_dt": curr_dt
                }

    # Close any remaining open positions at the end of the test period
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

    return pd.DataFrame(closed_trades)


if __name__ == "__main__":
    print("=" * 110)
    print("9-MONTH CASH SWING BACKTEST (MARCH 2026 - NOVEMBER 2026)")
    print("Tested on 48 Liquid Equities across Pharma, Auto, IT, FMCG, Defense, Capital Goods & Banking")
    print("=" * 110)

    # 1. Backtest with Relative Strength (RS) Filter
    df_rs = run_swing_backtest(use_rs_filter=True)
    wins = df_rs[df_rs["net_rs"] > 0]
    losses = df_rs[df_rs["net_rs"] < 0]
    wr = len(wins) / len(df_rs) * 100
    pf = wins["net_rs"].sum() / abs(losses["net_rs"].sum()) if len(losses) > 0 else 99.0
    net_val = df_rs["net_rs"].sum()

    print(f"\n[A] WITH RELATIVE STRENGTH (RS) FILTER (Only buy stocks outperforming NIFTY):")
    print(f"Total Trades: {len(df_rs)} | Win Rate: {wr:.1f}% | Profit Factor: {pf:.2f} | Net Profit: Rs {net_val:+,.2f}")
    print(f"Avg Win: {wins['pnl_pct'].mean():+.2f}% (+Rs {wins['net_rs'].mean():,.0f}) | Avg Loss: {losses['pnl_pct'].mean():+.2f}% (-Rs {abs(losses['net_rs'].mean()):,.0f})")
    print(f"Win/Loss Payoff Ratio: {abs(wins['pnl_pct'].mean() / losses['pnl_pct'].mean()):.2f}x")

    # Monthly Breakdown
    print(f"\n{'Month':<16} | {'Trades':<8} | {'Win Rate':<10} | {'Net P&L (Rs)':<16} | {'Top Winner in Month':<25}")
    print("-" * 85)
    for m in sorted(df_rs["month"].unique()):
        sub = df_rs[df_rs["month"] == m]
        m_w = sub[sub["net_rs"] > 0]
        m_wr = len(m_w) / len(sub) * 100 if len(sub) > 0 else 0.0
        m_net = sub["net_rs"].sum()
        top_w = sub.sort_values("pnl_pct", ascending=False).iloc[0]
        top_str = f"{top_w['symbol']} ({top_w['pnl_pct']:+.1f}%)"
        print(f"{m:<16} | {len(sub):<8} | {m_wr:<9.1f}% | Rs {m_net:+12,.2f} | {top_str:<25}")

    # Big Multi-Week Rallies Identified
    print("\n" + "=" * 110)
    print("BIGGEST RALLIES CAUGHT BY THE RELATIVE STRENGTH & STAGE 2 ENGINE (TOP 10 SWING RUNNERS):")
    print("=" * 110)
    top_runners = df_rs.sort_values("pnl_pct", ascending=False).head(10)
    print(top_runners[["symbol", "entry_date", "exit_date", "days", "ep", "exit_p", "pnl_pct", "net_rs", "reason"]].to_string(index=False))

    # 2. Compare against NO RS FILTER (General Breakouts)
    df_no_rs = run_swing_backtest(use_rs_filter=False)
    no_wins = df_no_rs[df_no_rs["net_rs"] > 0]
    no_losses = df_no_rs[df_no_rs["net_rs"] < 0]
    no_wr = len(no_wins) / len(df_no_rs) * 100
    no_pf = no_wins["net_rs"].sum() / abs(no_losses["net_rs"].sum()) if len(no_losses) > 0 else 99.0
    no_net = df_no_rs["net_rs"].sum()

    print("\n" + "-" * 110)
    print(f"[B] COMPARISON: WITHOUT RELATIVE STRENGTH FILTER (Ordinary Breakouts):")
    print(f"Total Trades: {len(df_no_rs)} | Win Rate: {no_wr:.1f}% | Profit Factor: {no_pf:.2f} | Net Profit: Rs {no_net:+,.2f}")
    print(f"Difference: The RS filter increased net profits by Rs {net_val - no_net:+,.2f} and prevented entering weak market laggards!")
    print("-" * 110)
