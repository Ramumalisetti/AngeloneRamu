"""Comprehensive Multi-Strategy Backtest Runner for Indian Equities, Indices & MCX.

Evaluates 7 distinct systematic intraday trading strategies across the downloaded 
43 instruments (53,000+ real 5m candles) from Angel One SmartAPI:
1. Base Breakout (Standard 2R)
2. Base Breakout (High-Conviction 3.5x Vol + 1.5R Target)
3. Base Breakout (Tight SL 1.5 ATR + 3R Asymmetric)
4. VWAP + Supertrend(10,3) Pullback (RSI + Chop filter)
5. VWAP + Supertrend(7,3) Fast Trend
6. EMA 9/21 Ribbon + VWAP Momentum
7. Opening Range Breakout (15m ORB + VWAP)

Includes Walk-Forward 70/30 In-Sample vs Out-of-Sample analysis for every strategy!
"""

import sys
import time
from pathlib import Path
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from datetime import datetime, time as dtime
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.research.indicators import rsi_wilder, atr_wilder, supertrend, choppiness_index, daily_vwap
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


def compute_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df.sort_values("datetime", inplace=True)
    df.reset_index(drop=True, inplace=True)

    df["date"] = df["datetime"].dt.date
    df["vwap"] = daily_vwap(df["datetime"], df["high"], df["low"], df["close"], df["volume"])
    df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()
    df["ema21"] = df["close"].ewm(span=21, adjust=False).mean()
    df["atr"] = atr_wilder(df["high"], df["low"], df["close"], period=14)
    df["rsi"] = rsi_wilder(df["close"], period=14)
    df["chop"] = choppiness_index(df["high"], df["low"], df["close"], period=14)

    st10_val, st10_dir = supertrend(df["high"], df["low"], df["close"], period=10, multiplier=3.0)
    df["st10_val"] = st10_val
    df["st10_dir"] = st10_dir

    st7_val, st7_dir = supertrend(df["high"], df["low"], df["close"], period=7, multiplier=3.0)
    df["st7_val"] = st7_val
    df["st7_dir"] = st7_dir

    df["vol_avg20"] = df["volume"].rolling(20).mean().replace(0, 1)

    # Vectorized 20-bar base high/low
    df["base_high20"] = df["high"].rolling(20).max().shift(1)
    df["base_low20"] = df["low"].rolling(20).min().shift(1)

    # Vectorized previous day close
    daily_last = df.groupby("date")["close"].last()
    df["prev_day_close"] = df["date"].map(daily_last.shift(1))

    # Vectorized 15m ORB (first 3 bars of day: 09:15, 09:20, 09:25)
    m930 = df[df["datetime"].dt.time < dtime(9, 30)]
    df["orb_high"] = df["date"].map(m930.groupby("date")["high"].max())
    df["orb_low"] = df["date"].map(m930.groupby("date")["low"].min())
    return df


# ───────────────────────────────────────────────────────────────────────────
# Strategy 1, 2, 3: Base Breakout Engine
# ───────────────────────────────────────────────────────────────────────────
def backtest_base_breakout(df: pd.DataFrame, symbol: str, vol_mult=3.0, sl_atr_mult=2.5, target_r=2.0, name="Base Breakout"):
    trades = []
    in_pos = False
    side = ""
    entry_price = sl_price = target_price = initial_risk = active_b_high = active_b_low = 0.0
    entry_time = None
    cost = 40.0
    slip_pct = 0.05 / 100.0

    n = len(df)
    for i in range(36, n - 1):
        row = df.iloc[i]
        next_row = df.iloc[i + 1]
        c_time = row["datetime"].time()
        curr_d = row["date"]

        if in_pos:
            exit_flag = False
            exit_p = 0.0
            reason = ""

            # EOD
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
            elif side == "LONG" and row["close"] < active_b_high:
                exit_flag, exit_p, reason = True, row["close"], "Base Re-entry"
            elif side == "SHORT" and row["close"] > active_b_low:
                exit_flag, exit_p, reason = True, row["close"], "Base Re-entry"

            if exit_flag:
                act_exit = exit_p * (1 - slip_pct) if side == "LONG" else exit_p * (1 + slip_pct)
                pnl_pts = (act_exit - entry_price) if side == "LONG" else (entry_price - act_exit)
                qty = int(100000.0 / entry_price) if entry_price > 0 else 1
                net_rs = (pnl_pts * qty) - cost
                r_m = net_rs / (initial_risk * qty) if initial_risk > 0 and qty > 0 else 0.0

                trades.append(Trade(name, symbol, entry_time, row["datetime"], side, entry_price, act_exit, round(net_rs, 2), round(r_m, 2), reason))
                in_pos = False
                continue

        if not in_pos and c_time < dtime(15, 0):
            prev_c = row["prev_day_close"]
            if pd.isna(prev_c) or prev_c <= 0: continue
            day_chg = ((row["close"] / prev_c) - 1.0) * 100.0
            vwap_dist = ((row["close"] - row["vwap"]) / row["vwap"]) * 100.0

            b_high = row["base_high20"]
            b_low = row["base_low20"]
            if pd.isna(b_high) or pd.isna(b_low): continue
            b_range = b_high - b_low

            c_range = row["high"] - row["low"]
            body_r = abs(row["close"] - row["open"]) / c_range if c_range > 0 else 0.0
            vol_m = row["volume"] / row["vol_avg20"]

            tight = b_range <= (6.0 * row["atr"])
            if tight and vol_m >= vol_mult and body_r >= 0.60:
                if row["close"] > b_high and row["close"] > row["vwap"] and row["close"] > row["ema9"] and day_chg >= 1.0 and vwap_dist <= 2.5:
                    if next_row["close"] > b_high:
                        in_pos, side = True, "LONG"
                        entry_price = next_row["open"] * (1 + slip_pct)
                        entry_time = next_row["datetime"]
                        active_b_high, active_b_low = b_high, b_low
                        sl_price = max(b_low, entry_price - (sl_atr_mult * row["atr"]))
                        initial_risk = entry_price - sl_price
                        target_price = entry_price + (target_r * initial_risk)
                elif row["close"] < b_low and row["close"] < row["vwap"] and row["close"] < row["ema9"] and day_chg <= -1.0 and vwap_dist >= -2.5:
                    if next_row["close"] < b_low:
                        in_pos, side = True, "SHORT"
                        entry_price = next_row["open"] * (1 - slip_pct)
                        entry_time = next_row["datetime"]
                        active_b_high, active_b_low = b_high, b_low
                        sl_price = min(b_high, entry_price + (sl_atr_mult * row["atr"]))
                        initial_risk = sl_price - entry_price
                        target_price = entry_price - (target_r * initial_risk)

    return trades


# ───────────────────────────────────────────────────────────────────────────
# Strategy 4 & 5: VWAP + Supertrend Pullback
# ───────────────────────────────────────────────────────────────────────────
def backtest_supertrend_pullback(df: pd.DataFrame, symbol: str, st_col="st10_dir", st_val="st10_val", sl_atr=1.5, tgt_atr=3.0, name="ST Pullback"):
    trades = []
    in_pos = False
    side = ""
    entry_price = sl_price = target_price = initial_risk = 0.0
    entry_time = None
    cost = 40.0
    slip_pct = 0.05 / 100.0

    n = len(df)
    for i in range(25, n - 1):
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
            elif side == "LONG" and (row[st_col] == -1 or row["close"] < row["vwap"]):
                exit_flag, exit_p, reason = True, next_row["open"], "Signal Reversal"
            elif side == "SHORT" and (row[st_col] == 1 or row["close"] > row["vwap"]):
                exit_flag, exit_p, reason = True, next_row["open"], "Signal Reversal"

            if exit_flag:
                act_exit = exit_p * (1 - slip_pct) if side == "LONG" else exit_p * (1 + slip_pct)
                pnl_pts = (act_exit - entry_price) if side == "LONG" else (entry_price - act_exit)
                qty = int(100000.0 / entry_price) if entry_price > 0 else 1
                net_rs = (pnl_pts * qty) - cost
                r_m = net_rs / (initial_risk * qty) if initial_risk > 0 and qty > 0 else 0.0

                trades.append(Trade(name, symbol, entry_time, row["datetime"], side, entry_price, act_exit, round(net_rs, 2), round(r_m, 2), reason))
                in_pos = False
                continue

        if not in_pos and c_time < dtime(14, 45):
            # Supertrend flips
            st_flipped_up = (prev_row[st_col] == -1 and row[st_col] == 1)
            st_flipped_down = (prev_row[st_col] == 1 and row[st_col] == -1)

            # LONG: ST flips up, close > vwap, chop < 50, rsi > 55
            if st_flipped_up and row["close"] > row["vwap"] and row["chop"] < 50 and row["rsi"] > 55:
                in_pos, side = True, "LONG"
                entry_price = next_row["open"] * (1 + slip_pct)
                entry_time = next_row["datetime"]
                initial_risk = sl_atr * row["atr"]
                sl_price = entry_price - initial_risk
                target_price = entry_price + (tgt_atr * row["atr"])

            # SHORT: ST flips down, close < vwap, chop < 50, rsi < 45
            elif st_flipped_down and row["close"] < row["vwap"] and row["chop"] < 50 and row["rsi"] < 45:
                in_pos, side = True, "SHORT"
                entry_price = next_row["open"] * (1 - slip_pct)
                entry_time = next_row["datetime"]
                initial_risk = sl_atr * row["atr"]
                sl_price = entry_price + initial_risk
                target_price = entry_price - (tgt_atr * row["atr"])

    return trades


# ───────────────────────────────────────────────────────────────────────────
# Strategy 6: EMA 9/21 Ribbon + VWAP Momentum
# ───────────────────────────────────────────────────────────────────────────
def backtest_ema_ribbon(df: pd.DataFrame, symbol: str, name="EMA 9/21 + VWAP"):
    trades = []
    in_pos = False
    side = ""
    entry_price = sl_price = target_price = initial_risk = 0.0
    entry_time = None
    cost = 40.0
    slip_pct = 0.05 / 100.0

    n = len(df)
    for i in range(25, n - 1):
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
            elif side == "LONG" and row["ema9"] < row["ema21"]:
                exit_flag, exit_p, reason = True, next_row["open"], "EMA Bear Cross"
            elif side == "SHORT" and row["ema9"] > row["ema21"]:
                exit_flag, exit_p, reason = True, next_row["open"], "EMA Bull Cross"

            if exit_flag:
                act_exit = exit_p * (1 - slip_pct) if side == "LONG" else exit_p * (1 + slip_pct)
                pnl_pts = (act_exit - entry_price) if side == "LONG" else (entry_price - act_exit)
                qty = int(100000.0 / entry_price) if entry_price > 0 else 1
                net_rs = (pnl_pts * qty) - cost
                r_m = net_rs / (initial_risk * qty) if initial_risk > 0 and qty > 0 else 0.0

                trades.append(Trade(name, symbol, entry_time, row["datetime"], side, entry_price, act_exit, round(net_rs, 2), round(r_m, 2), reason))
                in_pos = False
                continue

        if not in_pos and c_time < dtime(14, 30):
            bull_cross = (prev_row["ema9"] <= prev_row["ema21"] and row["ema9"] > row["ema21"])
            bear_cross = (prev_row["ema9"] >= prev_row["ema21"] and row["ema9"] < row["ema21"])

            if bull_cross and row["close"] > row["vwap"] and row["rsi"] > 52:
                in_pos, side = True, "LONG"
                entry_price = next_row["open"] * (1 + slip_pct)
                entry_time = next_row["datetime"]
                initial_risk = 1.8 * row["atr"]
                sl_price = entry_price - initial_risk
                target_price = entry_price + (2.5 * initial_risk)
            elif bear_cross and row["close"] < row["vwap"] and row["rsi"] < 48:
                in_pos, side = True, "SHORT"
                entry_price = next_row["open"] * (1 - slip_pct)
                entry_time = next_row["datetime"]
                initial_risk = 1.8 * row["atr"]
                sl_price = entry_price + initial_risk
                target_price = entry_price - (2.5 * initial_risk)

    return trades


# ───────────────────────────────────────────────────────────────────────────
# Strategy 7: Opening Range Breakout (15m ORB + VWAP)
# ───────────────────────────────────────────────────────────────────────────
def backtest_orb(df: pd.DataFrame, symbol: str, name="15m ORB + VWAP"):
    trades = []
    in_pos = False
    side = ""
    entry_price = sl_price = target_price = initial_risk = 0.0
    entry_time = None
    cost = 40.0
    slip_pct = 0.05 / 100.0

    n = len(df)
    traded_dates = set()

    for i in range(15, n - 1):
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
                pnl_pts = (act_exit - entry_price) if side == "LONG" else (entry_price - act_exit)
                qty = int(100000.0 / entry_price) if entry_price > 0 else 1
                net_rs = (pnl_pts * qty) - cost
                r_m = net_rs / (initial_risk * qty) if initial_risk > 0 and qty > 0 else 0.0

                trades.append(Trade(name, symbol, entry_time, row["datetime"], side, entry_price, act_exit, round(net_rs, 2), round(r_m, 2), reason))
                in_pos = False
                continue

        # Check for ORB after 09:30 (first 15m)
        if not in_pos and curr_d not in traded_dates and dtime(9, 30) <= c_time <= dtime(11, 30):
            orb_high = row["orb_high"]
            orb_low = row["orb_low"]
            if pd.isna(orb_high) or pd.isna(orb_low): continue

            if row["close"] > orb_high and row["close"] > row["vwap"] and row["volume"] > 1.8 * row["vol_avg20"]:
                in_pos, side = True, "LONG"
                entry_price = next_row["open"] * (1 + slip_pct)
                entry_time = next_row["datetime"]
                initial_risk = entry_price - orb_low
                sl_price = orb_low
                target_price = entry_price + (2.0 * initial_risk)
                traded_dates.add(curr_d)
            elif row["close"] < orb_low and row["close"] < row["vwap"] and row["volume"] > 1.8 * row["vol_avg20"]:
                in_pos, side = True, "SHORT"
                entry_price = next_row["open"] * (1 - slip_pct)
                entry_time = next_row["datetime"]
                initial_risk = orb_high - entry_price
                sl_price = orb_high
                target_price = entry_price - (2.0 * initial_risk)
                traded_dates.add(curr_d)

    return trades


# ───────────────────────────────────────────────────────────────────────────
# Stats & Summary Helper
# ───────────────────────────────────────────────────────────────────────────
def calculate_metrics(trades: List[Trade]) -> Dict[str, Any]:
    total = len(trades)
    if total == 0:
        return {"Trades": 0, "Win%": 0.0, "PF": 0.0, "NetRs": 0.0, "AvgRs": 0.0, "MaxDD": 0.0}

    wins = [t for t in trades if t.net_pnl_rs > 0]
    losses = [t for t in trades if t.net_pnl_rs <= 0]
    win_rate = (len(wins) / total) * 100.0

    gross_profit = sum(t.net_pnl_rs for t in wins)
    gross_loss = abs(sum(t.net_pnl_rs for t in losses))
    net_pnl = sum(t.net_pnl_rs for t in trades)
    pf = (gross_profit / gross_loss) if gross_loss > 0 else 99.0

    cum = np.cumsum([t.net_pnl_rs for t in trades])
    peak = np.maximum.accumulate(cum)
    dd = peak - cum
    max_dd = float(np.max(dd)) if len(dd) > 0 else 0.0

    # 70/30 Walk-Forward Split
    sorted_trades = sorted(trades, key=lambda t: t.entry_time)
    split_idx = max(int(len(sorted_trades) * 0.70), 1)
    in_sample = sorted_trades[:split_idx]
    out_sample = sorted_trades[split_idx:]

    in_pnl = sum(t.net_pnl_rs for t in in_sample)
    out_pnl = sum(t.net_pnl_rs for t in out_sample)
    in_wins = len([t for t in in_sample if t.net_pnl_rs > 0])
    out_wins = len([t for t in out_sample if t.net_pnl_rs > 0])

    in_win_pct = (in_wins / len(in_sample) * 100) if in_sample else 0.0
    out_win_pct = (out_wins / len(out_sample) * 100) if out_sample else 0.0

    robust = (in_pnl > 0 and out_pnl > 0)

    return {
        "Trades": total,
        "Win%": round(win_rate, 1),
        "PF": round(pf, 2),
        "NetRs": round(net_pnl, 2),
        "AvgRs": round(net_pnl / total, 2),
        "MaxDD": round(max_dd, 2),
        "In_Trades": len(in_sample),
        "In_Win%": round(in_win_pct, 1),
        "In_NetRs": round(in_pnl, 2),
        "Out_Trades": len(out_sample),
        "Out_Win%": round(out_win_pct, 1),
        "Out_NetRs": round(out_pnl, 2),
        "Robust": "YES" if robust else "NO",
    }


def main():
    print("=" * 85)
    print("        COMPREHENSIVE MULTI-STRATEGY COMPARATIVE RESEARCH ENGINE         ")
    print("=" * 85)

    # 1. Load clean local CSVs
    csv_files = list(DATA_DIR.glob("bb_*.csv"))
    print(f"Loading and pre-computing technical indicators for {len(csv_files)} clean symbols...")

    datasets = {}
    for f in csv_files:
        sym = f.stem.replace("bb_", "")
        df = pd.read_csv(f)
        df["datetime"] = pd.to_datetime(df["datetime"])
        clean_df = clean_candle_data(df, exchange="MCX" if "CRUDE" in sym or "GOLD" in sym or "SILVER" in sym or "COPPER" in sym or "NATURAL" in sym else "NSE")
        if len(clean_df) >= 300:
            datasets[sym] = compute_all_indicators(clean_df)

    print(f"✓ Ready: {len(datasets)} datasets fully prepared with indicators.\n")

    # 2. Run all 7 strategies
    strategy_runners = [
        ("Base Breakout (Standard 2.0R)", lambda df, sym: backtest_base_breakout(df, sym, vol_mult=3.0, sl_atr_mult=2.5, target_r=2.0, name="Base Breakout 2R")),
        ("Base Breakout (HighVol 3.5x + 1.5R)", lambda df, sym: backtest_base_breakout(df, sym, vol_mult=3.5, sl_atr_mult=2.0, target_r=1.5, name="Base HighVol 1.5R")),
        ("Base Breakout (TightSL 1.5ATR + 3.0R)", lambda df, sym: backtest_base_breakout(df, sym, vol_mult=3.0, sl_atr_mult=1.5, target_r=3.0, name="Base TightSL 3R")),
        ("VWAP + Supertrend(10,3) Pullback", lambda df, sym: backtest_supertrend_pullback(df, sym, st_col="st10_dir", st_val="st10_val", sl_atr=1.5, tgt_atr=3.0, name="ST(10,3) Pullback")),
        ("VWAP + Supertrend(7,3) Fast Trend", lambda df, sym: backtest_supertrend_pullback(df, sym, st_col="st7_dir", st_val="st7_val", sl_atr=1.5, tgt_atr=3.0, name="ST(7,3) Fast")),
        ("EMA 9/21 Ribbon + VWAP Momentum", lambda df, sym: backtest_ema_ribbon(df, sym, name="EMA 9/21 Ribbon")),
        ("15m Opening Range Breakout (ORB)", lambda df, sym: backtest_orb(df, sym, name="15m ORB + VWAP")),
    ]

    leaderboard = []
    all_strat_trades: Dict[str, List[Trade]] = {}

    for strat_name, runner_fn in strategy_runners:
        print(f"Executing: {strat_name}...", end="", flush=True)
        strat_trades = []
        for sym, df in datasets.items():
            t_list = runner_fn(df, sym)
            strat_trades.extend(t_list)

        strat_trades.sort(key=lambda t: t.entry_time)
        all_strat_trades[strat_name] = strat_trades
        metrics = calculate_metrics(strat_trades)
        metrics["Strategy"] = strat_name
        leaderboard.append(metrics)
        print(f" Done ({metrics['Trades']} trades, Net ₹{metrics['NetRs']}, PF {metrics['PF']})")

    # 3. Print Leaderboard
    df_lead = pd.DataFrame(leaderboard)
    df_lead.sort_values("NetRs", ascending=False, inplace=True)

    print("\n" + "=" * 95)
    print("                       STRATEGY PERFORMANCE LEADERBOARD                         ")
    print("=" * 95)
    print(f"{'Strategy':<36} | {'Trades':<6} | {'Win%':<5} | {'PF':<5} | {'Net P&L (₹)':<12} | {'Max DD (₹)':<10} | {'Robust?':<7}")
    print("-" * 95)
    for _, r in df_lead.iterrows():
        print(f"{r['Strategy']:<36} | {r['Trades']:<6} | {str(r['Win%'])+'%':<5} | {r['PF']:<5.2f} | {r['NetRs']:>12.2f} | {r['MaxDD']:>10.2f} | {r['Robust']:<7}")
    print("=" * 95)

    print("\n" + "=" * 95)
    print("         WALK-FORWARD COMPARISON: IN-SAMPLE (70%) vs OUT-OF-SAMPLE (30%)         ")
    print("=" * 95)
    print(f"{'Strategy':<36} | {'In-Sample Net ₹':<16} | {'In Win%':<8} | {'Out-Sample Net ₹':<17} | {'Out Win%':<8}")
    print("-" * 95)
    for _, r in df_lead.iterrows():
        print(f"{r['Strategy']:<36} | {r['In_NetRs']:>16.2f} | {str(r['In_Win%'])+'%':<8} | {r['Out_NetRs']:>17.2f} | {str(r['Out_Win%'])+'%':<8}")
    print("=" * 95)


if __name__ == "__main__":
    main()
