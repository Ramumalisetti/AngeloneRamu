"""Tester Validation: Loss-Reduction Processes (Preserving Maximum Gains).

Tests 4 distinct quantitative loss-reduction mechanisms on NIFTY & BANKNIFTY:
1. Baseline: 50% Equilibrium Stop Loss + 2.0R Target.
2. Process 1: Time-Based Momentum Stagnation Stop (Exit at small loss if no follow-through in 4 bars / 20 mins).
3. Process 2: VWAP Invalidation Exit (Immediate exit if bar closes across VWAP, avoiding full SL).
4. Process 3: Partial Profit Booking (Book 50% at 1.0R, Move SL to Breakeven, Trail 50% to 2.5R).
5. Process 4: Dynamic ATR Chandelier Trailing Stop (Trail stop at Peak - 1.5 ATR).

Evaluated across:
- Total Net P&L (Must NOT reduce gains)
- Average Loss Amount (Must reduce loss)
- Max Drawdown
- Profit Factor & Win Rate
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

LOT_SIZES = {"BANKNIFTY": 30, "NIFTY": 65}


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df.sort_values("datetime", inplace=True)
    df.reset_index(drop=True, inplace=True)

    df["date"] = df["datetime"].dt.date
    df["vwap"] = daily_vwap(df["datetime"], df["high"], df["low"], df["close"], df["volume"])
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["atr"] = atr_wilder(df["high"], df["low"], df["close"], period=14)

    # 15m Opening Range
    m930 = df[df["datetime"].dt.time < dtime(9, 30)]
    df["orb_high"] = df["date"].map(m930.groupby("date")["high"].max())
    df["orb_low"] = df["date"].map(m930.groupby("date")["low"].min())
    return df


def backtest_process(df: pd.DataFrame, symbol: str, process_name: str, lot_size: int):
    trades = []
    in_pos = False
    side = ""
    ep = sl = tp = init_r = peak_p = 0.0
    bars_in_trade = 0
    be_active = False
    half_booked = False
    half_pnl = 0.0
    cost = 40.0
    slip_pct = 0.03 / 100.0 if "NIFTY" in symbol else 0.05 / 100.0
    traded_today = set()

    n = len(df)
    for i in range(5, n - 1):
        row = df.iloc[i]
        next_row = df.iloc[i + 1]
        c_time = row["datetime"].time()
        curr_d = row["date"]

        if in_pos:
            bars_in_trade += 1
            exit_flag = False
            exit_p = 0.0
            reason = ""

            # Track peak for chandelier trailing
            if side == "LONG":
                peak_p = max(peak_p, row["high"])
            else:
                peak_p = min(peak_p, row["low"])

            # ---------------- PROCESS SPECIFIC LOGIC ----------------
            if process_name == "Time Stagnation Stop (4 bars)":
                # If after 4 bars (20m) trade hasn't reached +0.5R and closes below entry, scratch trade!
                if bars_in_trade >= 4:
                    if side == "LONG" and row["close"] < ep:
                        exit_flag, exit_p, reason = True, next_row["open"], "Stagnation Stop"
                    elif side == "SHORT" and row["close"] > ep:
                        exit_flag, exit_p, reason = True, next_row["open"], "Stagnation Stop"

            elif process_name == "VWAP Structural Invalidation":
                # Immediate exit if candle closes across VWAP (structure broken)
                if side == "LONG" and row["close"] < row["vwap"]:
                    exit_flag, exit_p, reason = True, next_row["open"], "VWAP Break"
                elif side == "SHORT" and row["close"] > row["vwap"]:
                    exit_flag, exit_p, reason = True, next_row["open"], "VWAP Break"

            elif process_name == "Partial 50% at 1R + Runner 2.5R":
                if not half_booked:
                    if (side == "LONG" and row["high"] >= (ep + init_r)) or (side == "SHORT" and row["low"] <= (ep - init_r)):
                        # Book 50% at +1R
                        half_booked = True
                        be_active = True
                        sl = ep  # Trail remaining 50% to Cost
                        half_pnl = 1.0 * init_r * (lot_size * 0.5)

            elif process_name == "Chandelier ATR Trailing Stop":
                # Trail stop at Peak - 1.5 ATR (Locks in gains as market runs)
                if side == "LONG":
                    new_sl = peak_p - (1.5 * row["atr"])
                    if new_sl > sl: sl = new_sl
                elif side == "SHORT":
                    new_sl = peak_p + (1.5 * row["atr"])
                    if new_sl < sl: sl = new_sl

            # Standard Exits: SL, Target, EOD
            if not exit_flag:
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

                if process_name == "Partial 50% at 1R + Runner 2.5R" and half_booked:
                    remaining_gross = pts * (lot_size * 0.5)
                    total_gross = half_pnl + remaining_gross
                else:
                    total_gross = pts * lot_size

                stt = (act_exit * lot_size * 0.0002) if side == "LONG" else (ep * lot_size * 0.0002)
                charges = cost + stt + 15.0
                net_rs = total_gross - charges

                trades.append({
                    "pts": pts,
                    "gross": total_gross,
                    "net": net_rs,
                    "reason": reason
                })
                in_pos = False
                continue

        # Standard A+ Entry Condition (09:30 - 11:30)
        if not in_pos and dtime(9, 30) <= c_time <= dtime(11, 30) and curr_d not in traded_today:
            orb_h, orb_l = row["orb_high"], row["orb_low"]
            if pd.isna(orb_h) or pd.isna(orb_l): continue
            orb_r = orb_h - orb_l
            if orb_r <= 0 or orb_r > (5.0 * row["atr"]): continue

            c_range = row["high"] - row["low"]
            if c_range <= 0: continue
            body = abs(row["close"] - row["open"])
            body_ratio = body / c_range
            upper_wick = row["high"] - max(row["open"], row["close"])
            lower_wick = min(row["open"], row["close"]) - row["low"]

            # LONG
            if (row["close"] > orb_h and row["close"] > row["vwap"] and row["close"] > row["ema50"] and
                body_ratio >= 0.50 and (upper_wick / c_range) < 0.35):
                in_pos, side = True, "LONG"
                bars_in_trade = 0
                be_active = False
                half_booked = False
                half_pnl = 0.0
                traded_today.add(curr_d)
                ep = next_row["open"] * (1 + slip_pct)
                peak_p = ep
                sl = orb_l + (0.5 * orb_r)
                init_r = max(10.0, ep - sl)
                tp = ep + ((2.5 if process_name == "Partial 50% at 1R + Runner 2.5R" else 2.0) * init_r)

            # SHORT
            elif (row["close"] < orb_l and row["close"] < row["vwap"] and row["close"] < row["ema50"] and
                  body_ratio >= 0.50 and (lower_wick / c_range) < 0.35):
                in_pos, side = True, "SHORT"
                bars_in_trade = 0
                be_active = False
                half_booked = False
                half_pnl = 0.0
                traded_today.add(curr_d)
                ep = next_row["open"] * (1 - slip_pct)
                peak_p = ep
                sl = orb_h - (0.5 * orb_r)
                init_r = max(10.0, sl - ep)
                tp = ep - ((2.5 if process_name == "Partial 50% at 1R + Runner 2.5R" else 2.0) * init_r)

    if not trades:
        return None

    df_t = pd.DataFrame(trades)
    wins = df_t[df_t["net"] > 0]
    losses = df_t[df_t["net"] < 0]
    pf = (wins["net"].sum() / abs(losses["net"].sum())) if len(losses) > 0 else 99.0
    wr = (len(wins) / len(df_t)) * 100.0

    cum = df_t["net"].cumsum()
    peak = cum.cummax()
    dd = (peak - cum).max()

    return {
        "Process": process_name,
        "Trades": len(df_t),
        "Win Rate": f"{wr:.1f}%",
        "Profit Factor": f"{pf:.2f}",
        "Net P&L (₹)": f"₹{df_t['net'].sum():+,.2f}",
        "Max Drawdown (₹)": f"₹{dd:,.2f}",
        "Avg Loss (₹)": f"₹{abs(losses['net'].mean()):,.1f}" if len(losses) > 0 else "₹0.0",
        "Avg Win (₹)": f"₹{wins['net'].mean():,.1f}" if len(wins) > 0 else "₹0.0",
    }


def main():
    processes = [
        "Baseline (50% Mid SL + 2.0R Target)",
        "Time Stagnation Stop (4 bars)",
        "VWAP Structural Invalidation",
        "Partial 50% at 1R + Runner 2.5R",
        "Chandelier ATR Trailing Stop",
    ]

    for sym in ["BANKNIFTY", "NIFTY"]:
        fpath = DATA_DIR / f"bb_{sym}.csv"
        lot = LOT_SIZES[sym]
        df_raw = pd.read_csv(fpath)
        df_clean = clean_candle_data(df_raw, exchange="NSE")
        df_ind = prepare_data(df_clean)

        print("\n" + "=" * 115)
        print(f"LOSS-REDUCTION PROCESS TESTER VALIDATION: {sym} (LOT SIZE: {lot})")
        print("=" * 115)

        results = []
        for p in processes:
            res = backtest_process(df_ind, sym, p, lot)
            if res:
                results.append(res)

        df_res = pd.DataFrame(results)
        print(df_res.to_string(index=False))


if __name__ == "__main__":
    main()
