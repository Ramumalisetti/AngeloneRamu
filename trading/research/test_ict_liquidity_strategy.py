"""ICT & Liquidity Concepts Backtest Engine.

Implements and tests Smart Money Concepts (SMC) & ICT setups:
1. Liquidity Sweep & Trap (Judas Swing / Turtle Soup):
   - Price sweeps above 15m High (Buy-Side Liquidity) or below 15m Low (Sell-Side Liquidity).
   - Rejection candle (wick >= 30% of range or closes back inside range).
   - Entry on displacement in the reverse direction.
   - Tight SL at the sweep extreme (low risk!).
   - Target: Opposite liquidity pool (ORB Low / High) or 2.5R - 3.0R.

2. Fair Value Gap (FVG) / Imbalance Retest:
   - 3-bar imbalance after displacement.
   - Entry on retrace into FVG.

3. Hybrid ICT: Avoid taking breakout if it's an exhaustion sweep; take the trap instead.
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

DATA_DIR = PROJECT_ROOT / "data"


@dataclass
class Trade:
    strategy: str
    symbol: str
    entry_time: datetime
    exit_time: datetime
    side: str
    entry_price: float
    exit_price: float
    net_pnl_rs: float
    r_multiple: float
    exit_reason: str
    sl_points: float


def prepare_ict_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df.sort_values("datetime", inplace=True)
    df.reset_index(drop=True, inplace=True)

    df["date"] = df["datetime"].dt.date
    df["vwap"] = daily_vwap(df["datetime"], df["high"], df["low"], df["close"], df["volume"])
    df["atr"] = atr_wilder(df["high"], df["low"], df["close"], period=14)

    # 15m Opening Range (09:15, 09:20, 09:25)
    m930 = df[df["datetime"].dt.time < dtime(9, 30)]
    df["orb_high"] = df["date"].map(m930.groupby("date")["high"].max())
    df["orb_low"] = df["date"].map(m930.groupby("date")["low"].min())

    # Detect 3-bar Fair Value Gap (FVG)
    # Bullish FVG: Bar i-2 High < Bar i Low (gap between bar i-2 high and bar i low)
    df["fvg_bull_top"] = df["low"]
    df["fvg_bull_bot"] = df["high"].shift(2)
    df["is_bull_fvg"] = (df["fvg_bull_top"] > df["fvg_bull_bot"]) & (df["close"].shift(1) > df["open"].shift(1))

    # Bearish FVG: Bar i-2 Low > Bar i High (gap between bar i-2 low and bar i high)
    df["fvg_bear_top"] = df["low"].shift(2)
    df["fvg_bear_bot"] = df["high"]
    df["is_bear_fvg"] = (df["fvg_bear_top"] > df["fvg_bear_bot"]) & (df["close"].shift(1) < df["open"].shift(1))

    return df


def backtest_ict_liquidity_sweep(
    df: pd.DataFrame,
    symbol: str,
    lot_size: int = 25,
    min_wick_ratio: float = 0.30,
    target_r: float = 2.5,
    use_opposite_liquidity_target: bool = True
) -> list[Trade]:
    trades = []
    in_pos = False
    side = ""
    entry_price = sl_price = target_price = initial_risk = 0.0
    entry_time = None
    cost = 40.0
    slip_pct = 0.03 / 100.0 if "NIFTY" in symbol else 0.05 / 100.0
    traded_today = set()

    n = len(df)
    for i in range(5, n - 1):
        row = df.iloc[i]
        prev_row = df.iloc[i - 1]
        next_row = df.iloc[i + 1]
        c_time = row["datetime"].time()
        curr_d = row["date"]

        if in_pos:
            exit_flag = False
            exit_p = 0.0
            reason = ""

            if c_time >= dtime(15, 15) or next_row["datetime"].date() != curr_d:
                exit_flag, exit_p, reason = True, next_row["open"], "EOD"
            elif side == "LONG" and row["low"] <= sl_price:
                exit_flag, exit_p, reason = True, sl_price, "Stop Loss"
            elif side == "SHORT" and row["high"] >= sl_price:
                exit_flag, exit_p, reason = True, sl_price, "Stop Loss"
            elif side == "LONG" and row["high"] >= target_price:
                exit_flag, exit_p, reason = True, target_price, "Target"
            elif side == "SHORT" and row["low"] <= target_price:
                exit_flag, exit_p, reason = True, target_price, "Target"

            if exit_flag:
                act_exit = exit_p * (1 - slip_pct) if side == "LONG" else exit_p * (1 + slip_pct)
                pts = (act_exit - entry_price) if side == "LONG" else (entry_price - act_exit)
                gross_rs = pts * lot_size
                stt = (act_exit * lot_size * 0.0002) if side == "LONG" else (entry_price * lot_size * 0.0002)
                charges = cost + stt + 15.0
                net_rs = gross_rs - charges
                r_m = net_rs / (initial_risk * lot_size) if initial_risk > 0 else 0.0

                trades.append(Trade(
                    strategy="ICT Liquidity Sweep",
                    symbol=symbol,
                    entry_time=entry_time,
                    exit_time=row["datetime"],
                    side=side,
                    entry_price=entry_price,
                    exit_price=act_exit,
                    net_pnl_rs=round(net_rs, 2),
                    r_multiple=round(r_m, 2),
                    exit_reason=reason,
                    sl_points=round(initial_risk, 1)
                ))
                in_pos = False
                continue

        # Look for sweeps between 09:30 and 11:30
        if not in_pos and dtime(9, 30) <= c_time <= dtime(11, 30) and curr_d not in traded_today:
            orb_h = row["orb_high"]
            orb_l = row["orb_low"]
            if pd.isna(orb_h) or pd.isna(orb_l): continue

            c_range = row["high"] - row["low"]
            if c_range <= 0: continue

            # 1. BEARISH LIQUIDITY SWEEP / TRAP (Judas Swing High):
            # Price breaks above ORB_High to trap breakout buyers, but fails and closes back inside or leaves huge upper wick
            swept_high = row["high"] > orb_h
            closed_back_below = row["close"] < orb_h
            upper_wick = row["high"] - max(row["open"], row["close"])
            wick_ratio = upper_wick / c_range

            if swept_high and (closed_back_below or wick_ratio >= min_wick_ratio):
                # Trigger Short on break of sweep candle low
                if next_row["close"] < row["low"] or next_row["open"] < orb_h:
                    in_pos, side = True, "SHORT"
                    traded_today.add(curr_d)
                    entry_price = next_row["open"] * (1 - slip_pct)
                    entry_time = next_row["datetime"]
                    # Tight SL: Just above the sweep high + small buffer
                    sl_price = row["high"] + (0.1 * row["atr"])
                    initial_risk = max(5.0, sl_price - entry_price)

                    # Target: Either the opposite liquidity pool (ORB_Low) or 2.5R
                    if use_opposite_liquidity_target and entry_price > orb_l:
                        target_price = min(entry_price - (target_r * initial_risk), orb_l)
                    else:
                        target_price = entry_price - (target_r * initial_risk)
                    continue

            # 2. BULLISH LIQUIDITY SWEEP / TRAP (Judas Swing Low):
            # Price breaks below ORB_Low to trap breakdown sellers, but fails and closes back inside or leaves huge lower wick
            swept_low = row["low"] < orb_l
            closed_back_above = row["close"] > orb_l
            lower_wick = min(row["open"], row["close"]) - row["low"]
            lower_wick_ratio = lower_wick / c_range

            if swept_low and (closed_back_above or lower_wick_ratio >= min_wick_ratio):
                # Trigger Long on break of sweep candle high
                if next_row["close"] > row["high"] or next_row["open"] > orb_l:
                    in_pos, side = True, "LONG"
                    traded_today.add(curr_d)
                    entry_price = next_row["open"] * (1 + slip_pct)
                    entry_time = next_row["datetime"]
                    # Tight SL: Just below the sweep low - small buffer
                    sl_price = row["low"] - (0.1 * row["atr"])
                    initial_risk = max(5.0, entry_price - sl_price)

                    # Target: Either the opposite liquidity pool (ORB_High) or 2.5R
                    if use_opposite_liquidity_target and entry_price < orb_h:
                        target_price = max(entry_price + (target_r * initial_risk), orb_h)
                    else:
                        target_price = entry_price + (target_r * initial_risk)
                    continue

    return trades


def run_ict_benchmark():
    print("=" * 100)
    print("ICT LIQUIDITY SWEEP & TRAP (SMART MONEY CONCEPTS) BACKTEST")
    print("=" * 100)

    for sym, lot in [("NIFTY", 25), ("BANKNIFTY", 15)]:
        df_raw = pd.read_csv(DATA_DIR / f"bb_{sym}.csv")
        df_clean = clean_candle_data(df_raw, exchange="NSE")
        df_ind = prepare_ict_data(df_clean)

        trades = backtest_ict_liquidity_sweep(df_ind, sym, lot_size=lot, target_r=2.5)

        if not trades:
            print(f"No ICT trades for {sym}")
            continue

        df_t = pd.DataFrame([t.__dict__ for t in trades])
        wins = df_t[df_t["net_pnl_rs"] > 0]
        losses = df_t[df_t["net_pnl_rs"] < 0]
        pf = (wins["net_pnl_rs"].sum() / abs(losses["net_pnl_rs"].sum())) if len(losses) > 0 else 99.0
        wr = (len(wins) / len(df_t)) * 100.0
        avg_loss = abs(losses["net_pnl_rs"].mean()) if len(losses) > 0 else 0.0
        avg_win = wins["net_pnl_rs"].mean() if len(wins) > 0 else 0.0
        avg_sl_pts = df_t["sl_points"].mean()

        print(f"\n>>> {sym} ICT LIQUIDITY SWEEP PERFORMANCE:")
        print(f"Total Trades: {len(df_t)} | Win Rate: {wr:.1f}% | Profit Factor: {pf:.2f} | Net P&L: Rs {df_t['net_pnl_rs'].sum():+.2f}")
        print(f"Average Win: +Rs {avg_win:.1f} | Average Loss: -Rs {avg_loss:.1f} | Avg SL Points: {avg_sl_pts:.1f} pts")
        print("\nIndividual Trades Log:")
        print(df_t[["entry_time", "side", "entry_price", "exit_price", "sl_points", "net_pnl_rs", "r_multiple", "exit_reason"]].to_string())


if __name__ == "__main__":
    run_ict_benchmark()
