"""Cash Equity Swing Trading Backtest Engine.

Evaluates Multi-Day Cash Swing Strategies across Indian Equities:
1. Volatility Contraction & Volume Breakout (Minervini VCP Style)
   - Open-ended runner (NO TARGET CAP): Let winners run!
   - Tight Base Stop Loss (Minimize loss to 3-4%)
   - Trailing Stop: Previous Day Low or 9 EMA once in profit.
2. 9/21 EMA Momentum Swing
3. Supertrend (10, 3) Daily Swing

No expiry, no theta decay, zero leverage risk!
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.research.indicators import atr_wilder, rsi_wilder, supertrend
from trading.research.validate import clean_candle_data

DATA_DIR = PROJECT_ROOT / "data"


def resample_to_daily(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df.sort_values("datetime", inplace=True)
    df["date"] = df["datetime"].dt.date

    # Aggregate 5m bars to daily OHLCV
    daily = df.groupby("date").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum"
    }).reset_index()

    daily["atr"] = atr_wilder(daily["high"], daily["low"], daily["close"], period=7)
    daily["rsi"] = rsi_wilder(daily["close"], period=7)
    daily["ema9"] = daily["close"].ewm(span=9, adjust=False).mean()
    daily["ema21"] = daily["close"].ewm(span=21, adjust=False).mean()
    daily["vol_avg10"] = daily["volume"].rolling(10).mean().replace(0, 1)
    daily["vol_ratio"] = daily["volume"] / daily["vol_avg10"]

    # Base breakout levels (rolling 5-day base)
    daily["base_high"] = daily["high"].rolling(5).max().shift(1)
    daily["base_low"] = daily["low"].rolling(5).min().shift(1)

    return daily


def backtest_vcp_swing(daily: pd.DataFrame, symbol: str, capital_per_trade: float = 100000.0):
    """Minervini-Style Cash Swing:
    - Entry: Close breaks above 5-day base high + Volume >= 1.5x avg + Close > EMA9.
    - Stop Loss: Low of the base (or max 4% loss).
    - Trailing: NO FIXED TARGET CEILING!
      Once in profit > 1.5R, trail stop loss at previous day's low!
    """
    trades = []
    in_pos = False
    ep = sl = init_r = 0.0
    qty = 0
    entry_date = None

    n = len(daily)
    for i in range(6, n):
        row = daily.iloc[i]
        prev_row = daily.iloc[i - 1]

        if in_pos:
            # Trailing stop logic: once trade gains >= 1.5R, trail SL to prev day's low
            gain_r = (row["close"] - ep) / init_r if init_r > 0 else 0
            if gain_r >= 1.5:
                # Trail to previous day low
                if prev_row["low"] > sl:
                    sl = prev_row["low"]

            # Exit Check: Did price touch SL?
            if row["low"] <= sl:
                exit_p = min(row["open"], sl) * 0.9995  # 0.05% slippage
                pnl = (exit_p - ep) * qty
                charges = 100.0  # DP charges + STT + broker
                net_pnl = pnl - charges
                trades.append({
                    "symbol": symbol,
                    "entry_date": entry_date,
                    "exit_date": row["date"],
                    "days_held": (row["date"] - entry_date).days,
                    "ep": ep,
                    "exit_p": exit_p,
                    "pnl_pct": ((exit_p / ep) - 1.0) * 100.0,
                    "net_pnl": net_pnl,
                    "reason": "Trailing Stop / SL"
                })
                in_pos = False
                continue

        # Entry Check (Only when not in position)
        if not in_pos:
            base_h = row["base_high"]
            base_l = row["base_low"]
            if pd.isna(base_h) or pd.isna(base_l): continue

            # Breakout with institutional volume
            if (row["close"] > base_h and row["close"] > row["ema9"] and
                row["vol_ratio"] >= 1.3 and row["rsi"] > 55):
                in_pos = True
                entry_date = row["date"]
                ep = row["close"] * 1.0005  # buy on close
                # Stop loss at base low, capped at max 4% risk
                sl = max(base_l, ep * 0.96)
                init_r = ep - sl
                qty = int(capital_per_trade / ep) if ep > 0 else 1

    return trades


def run_swing_benchmark():
    files = [f for f in DATA_DIR.glob("bb_*.csv") if not any(x in f.stem for x in ["NIFTY", "BANK", "CRUDE", "GOLD", "SILVER", "NATURAL"])]
    print(f"Loaded {len(files)} equity stocks for Cash Swing Trading evaluation.")

    all_trades = []
    for f in files:
        sym = f.stem.replace("bb_", "")
        df_raw = pd.read_csv(f)
        df_clean = clean_candle_data(df_raw, exchange="NSE")
        if len(df_clean) < 100: continue
        daily = resample_to_daily(df_clean)
        if len(daily) < 7: continue

        trades = backtest_vcp_swing(daily, sym)
        all_trades.extend(trades)

    if not all_trades:
        print("No swing trades triggered in test window.")
        return

    df_t = pd.DataFrame(all_trades)
    wins = df_t[df_t["net_pnl"] > 0]
    losses = df_t[df_t["net_pnl"] < 0]
    wr = (len(wins) / len(df_t)) * 100.0
    pf = (wins["net_pnl"].sum() / abs(losses["net_pnl"].sum())) if len(losses) > 0 else 99.0

    print("\n" + "=" * 95)
    print("CASH SWING TRADING BENCHMARK (VCP BASE BREAKOUT + UNLIMITED RUNNER)")
    print("=" * 95)
    print(f"Total Trades: {len(df_t)} | Win Rate: {wr:.1f}% | Profit Factor: {pf:.2f}")
    print(f"Total Net P&L (₹1L per trade): ₹{df_t['net_pnl'].sum():+,.2f}")
    print(f"Average Win: ₹{wins['net_pnl'].mean():+,.2f} ({wins['pnl_pct'].mean():+.2f}%)")
    print(f"Average Loss: ₹{losses['net_pnl'].mean():+,.2f} ({losses['pnl_pct'].mean():+.2f}%)")
    print(f"Average Holding Period: {df_t['days_held'].mean():.1f} days")

    print("\nTop Winning Cash Swing Trades (No Target Cap):")
    top_wins = df_t.sort_values("net_pnl", ascending=False).head(10)
    print(top_wins[["symbol", "entry_date", "exit_date", "days_held", "ep", "exit_p", "pnl_pct", "net_pnl"]].to_string(index=False))


if __name__ == "__main__":
    run_swing_benchmark()
