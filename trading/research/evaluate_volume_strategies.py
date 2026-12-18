"""Volume and Flow Strategy Evaluation Engine.

Tests:
1. Elder Force Index (EFI) Pullback Strategy (EFI 13 + EFI 2 + VWAP)
2. On-Balance Volume (OBV) Breakout Strategy (OBV + OBV EMA20 + VWAP)
3. Volume Spike + VWAP Continuation Strategy
4. 15m Opening Range Breakout (ORB + VWAP)
5. Base Breakout (2.0R)

Runs across NIFTY, BANKNIFTY, MCX Commodities, and Equities with:
- 70/30 In-Sample vs Out-of-Sample split
- Real slippage & transaction costs (₹40 round trip)
- Win %, Profit Factor, Net P&L, Max Drawdown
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

from trading.research.indicators import (
    rsi_wilder,
    atr_wilder,
    daily_vwap,
    on_balance_volume,
    elder_force_index,
)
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
    is_out_of_sample: bool


def prepare_indicators(df: pd.DataFrame) -> pd.DataFrame:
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

    # Volume & Flow Indicators
    df["vol_avg20"] = df["volume"].rolling(20).mean().replace(0, 1)
    df["vol_ratio"] = df["volume"] / df["vol_avg20"]

    # Elder Force Index
    df["efi13"] = elder_force_index(df["close"], df["volume"], period=13)
    df["efi2"] = elder_force_index(df["close"], df["volume"], period=2)

    # On-Balance Volume
    df["obv"] = on_balance_volume(df["close"], df["volume"])
    df["obv_ema20"] = df["obv"].ewm(span=20, adjust=False).mean()
    df["obv_high20"] = df["obv"].rolling(20).max().shift(1)
    df["obv_low20"] = df["obv"].rolling(20).min().shift(1)

    # Base high/low
    df["base_high20"] = df["high"].rolling(20).max().shift(1)
    df["base_low20"] = df["low"].rolling(20).min().shift(1)

    # Prev day close
    daily_last = df.groupby("date")["close"].last()
    df["prev_day_close"] = df["date"].map(daily_last.shift(1))

    # 15m ORB
    m930 = df[df["datetime"].dt.time < dtime(9, 30)]
    df["orb_high"] = df["date"].map(m930.groupby("date")["high"].max())
    df["orb_low"] = df["date"].map(m930.groupby("date")["low"].min())

    return df


def get_position_sizing(symbol: str, price: float) -> Tuple[int, float]:
    """Return appropriate quantity and slippage points/pct."""
    sym = symbol.upper()
    if "NIFTY" in sym and "BANK" not in sym and "MID" not in sym and "FIN" not in sym:
        # NIFTY lot size 25 (or 75)
        return 25, 0.03 / 100.0
    elif "BANKNIFTY" in sym:
        return 15, 0.03 / 100.0
    elif "FINNIFTY" in sym:
        return 25, 0.03 / 100.0
    elif "CRUDEOIL" in sym:
        # 1 lot = 100 bbl, CRUDEOILM = 10 bbl
        return 10 if "M" in sym else 50, 0.04 / 100.0
    elif "GOLD" in sym:
        return 1, 0.02 / 100.0
    elif "SILVER" in sym:
        return 5, 0.03 / 100.0
    elif "NATURALGAS" in sym:
        return 250, 0.05 / 100.0
    else:
        # Equity: ₹1,00,000 position size
        qty = max(1, int(100000.0 / price)) if price > 0 else 1
        return qty, 0.05 / 100.0


# ───────────────────────────────────────────────────────────────────────────
# 1. Elder Force Index (EFI) Pullback Strategy
# ───────────────────────────────────────────────────────────────────────────
def backtest_efi_pullback(df: pd.DataFrame, symbol: str, split_date) -> list[Trade]:
    trades = []
    in_pos = False
    side = ""
    entry_price = sl_price = target_price = initial_risk = 0.0
    entry_time = None
    cost = 40.0
    is_mcx = any(x in symbol for x in ["CRUDE", "GOLD", "SILVER", "NATURAL"])
    eod_time = dtime(23, 15) if is_mcx else dtime(15, 15)
    last_entry = dtime(22, 30) if is_mcx else dtime(14, 45)

    n = len(df)
    for i in range(25, n - 1):
        row = df.iloc[i]
        prev_row = df.iloc[i - 1]
        next_row = df.iloc[i + 1]
        c_time = row["datetime"].time()
        curr_d = row["date"]
        qty, slip_pct = get_position_sizing(symbol, row["close"])

        if in_pos:
            exit_flag = False
            exit_p = 0.0
            reason = ""

            if c_time >= eod_time or next_row["datetime"].date() != curr_d:
                exit_flag, exit_p, reason = True, next_row["open"], "EOD"
            elif side == "LONG" and row["low"] <= sl_price:
                exit_flag, exit_p, reason = True, sl_price, "Stop Loss"
            elif side == "SHORT" and row["high"] >= sl_price:
                exit_flag, exit_p, reason = True, sl_price, "Stop Loss"
            elif side == "LONG" and row["high"] >= target_price:
                exit_flag, exit_p, reason = True, target_price, "Target"
            elif side == "SHORT" and row["low"] <= target_price:
                exit_flag, exit_p, reason = True, target_price, "Target"
            # Early exit: trend force reversal
            elif side == "LONG" and row["efi13"] < 0 and row["close"] < row["ema21"]:
                exit_flag, exit_p, reason = True, next_row["open"], "EFI Reversal"
            elif side == "SHORT" and row["efi13"] > 0 and row["close"] > row["ema21"]:
                exit_flag, exit_p, reason = True, next_row["open"], "EFI Reversal"

            if exit_flag:
                act_exit = exit_p * (1 - slip_pct) if side == "LONG" else exit_p * (1 + slip_pct)
                pnl_pts = (act_exit - entry_price) if side == "LONG" else (entry_price - act_exit)
                net_rs = (pnl_pts * qty) - cost
                r_m = net_rs / (initial_risk * qty) if initial_risk > 0 and qty > 0 else 0.0
                oos = entry_time.date() >= split_date if entry_time else False

                trades.append(Trade("EFI Pullback", symbol, entry_time, row["datetime"], side, entry_price, act_exit, round(net_rs, 2), round(r_m, 2), reason, oos))
                in_pos = False
                continue

        if not in_pos and c_time < last_entry:
            # LONG Setup:
            # 1. Macro Force: EFI_13 > 0 and Close > VWAP and Close > EMA21
            # 2. Pullback trigger: EFI_2 dips below 0 and turns back positive (crosses above 0)
            if (row["efi13"] > 0 and row["close"] > row["vwap"] and row["close"] > row["ema21"] and
                prev_row["efi2"] < 0 and row["efi2"] > 0 and row["rsi"] > 50):
                in_pos, side = True, "LONG"
                entry_price = next_row["open"] * (1 + slip_pct)
                entry_time = next_row["datetime"]
                initial_risk = 1.5 * row["atr"]
                sl_price = entry_price - initial_risk
                target_price = entry_price + (2.0 * initial_risk)

            # SHORT Setup:
            # 1. Macro Force: EFI_13 < 0 and Close < VWAP and Close < EMA21
            # 2. Pullback trigger: EFI_2 rallies above 0 and turns back negative
            elif (row["efi13"] < 0 and row["close"] < row["vwap"] and row["close"] < row["ema21"] and
                  prev_row["efi2"] > 0 and row["efi2"] < 0 and row["rsi"] < 50):
                in_pos, side = True, "SHORT"
                entry_price = next_row["open"] * (1 - slip_pct)
                entry_time = next_row["datetime"]
                initial_risk = 1.5 * row["atr"]
                sl_price = entry_price + initial_risk
                target_price = entry_price - (2.0 * initial_risk)

    return trades


# ───────────────────────────────────────────────────────────────────────────
# 2. On-Balance Volume (OBV) Breakout Strategy
# ───────────────────────────────────────────────────────────────────────────
def backtest_obv_breakout(df: pd.DataFrame, symbol: str, split_date) -> list[Trade]:
    trades = []
    in_pos = False
    side = ""
    entry_price = sl_price = target_price = initial_risk = 0.0
    entry_time = None
    cost = 40.0
    is_mcx = any(x in symbol for x in ["CRUDE", "GOLD", "SILVER", "NATURAL"])
    eod_time = dtime(23, 15) if is_mcx else dtime(15, 15)
    last_entry = dtime(22, 30) if is_mcx else dtime(14, 45)

    n = len(df)
    for i in range(25, n - 1):
        row = df.iloc[i]
        next_row = df.iloc[i + 1]
        c_time = row["datetime"].time()
        curr_d = row["date"]
        qty, slip_pct = get_position_sizing(symbol, row["close"])

        if in_pos:
            exit_flag = False
            exit_p = 0.0
            reason = ""

            if c_time >= eod_time or next_row["datetime"].date() != curr_d:
                exit_flag, exit_p, reason = True, next_row["open"], "EOD"
            elif side == "LONG" and row["low"] <= sl_price:
                exit_flag, exit_p, reason = True, sl_price, "Stop Loss"
            elif side == "SHORT" and row["high"] >= sl_price:
                exit_flag, exit_p, reason = True, sl_price, "Stop Loss"
            elif side == "LONG" and row["high"] >= target_price:
                exit_flag, exit_p, reason = True, target_price, "Target"
            elif side == "SHORT" and row["low"] <= target_price:
                exit_flag, exit_p, reason = True, target_price, "Target"
            elif side == "LONG" and row["obv"] < row["obv_ema20"]:
                exit_flag, exit_p, reason = True, next_row["open"], "OBV Cross"
            elif side == "SHORT" and row["obv"] > row["obv_ema20"]:
                exit_flag, exit_p, reason = True, next_row["open"], "OBV Cross"

            if exit_flag:
                act_exit = exit_p * (1 - slip_pct) if side == "LONG" else exit_p * (1 + slip_pct)
                pnl_pts = (act_exit - entry_price) if side == "LONG" else (entry_price - act_exit)
                net_rs = (pnl_pts * qty) - cost
                r_m = net_rs / (initial_risk * qty) if initial_risk > 0 and qty > 0 else 0.0
                oos = entry_time.date() >= split_date if entry_time else False

                trades.append(Trade("OBV Breakout", symbol, entry_time, row["datetime"], side, entry_price, act_exit, round(net_rs, 2), round(r_m, 2), reason, oos))
                in_pos = False
                continue

        if not in_pos and c_time < last_entry:
            # LONG Setup: OBV breaks 20-bar OBV high + OBV > OBV_EMA20 + Close > VWAP + Close > EMA9
            if (row["obv"] > row["obv_high20"] and row["obv"] > row["obv_ema20"] and
                row["close"] > row["vwap"] and row["close"] > row["ema9"]):
                in_pos, side = True, "LONG"
                entry_price = next_row["open"] * (1 + slip_pct)
                entry_time = next_row["datetime"]
                initial_risk = 1.5 * row["atr"]
                sl_price = entry_price - initial_risk
                target_price = entry_price + (2.0 * initial_risk)

            # SHORT Setup: OBV breaks 20-bar OBV low + OBV < OBV_EMA20 + Close < VWAP + Close < EMA9
            elif (row["obv"] < row["obv_low20"] and row["obv"] < row["obv_ema20"] and
                  row["close"] < row["vwap"] and row["close"] < row["ema9"]):
                in_pos, side = True, "SHORT"
                entry_price = next_row["open"] * (1 - slip_pct)
                entry_time = next_row["datetime"]
                initial_risk = 1.5 * row["atr"]
                sl_price = entry_price + initial_risk
                target_price = entry_price - (2.0 * initial_risk)

    return trades


# ───────────────────────────────────────────────────────────────────────────
# 3. Volume Spike + VWAP Continuation
# ───────────────────────────────────────────────────────────────────────────
def backtest_volume_continuation(df: pd.DataFrame, symbol: str, split_date) -> list[Trade]:
    trades = []
    in_pos = False
    side = ""
    entry_price = sl_price = target_price = initial_risk = 0.0
    entry_time = None
    cost = 40.0
    is_mcx = any(x in symbol for x in ["CRUDE", "GOLD", "SILVER", "NATURAL"])
    eod_time = dtime(23, 15) if is_mcx else dtime(15, 15)
    last_entry = dtime(22, 30) if is_mcx else dtime(14, 45)

    n = len(df)
    for i in range(25, n - 1):
        row = df.iloc[i]
        next_row = df.iloc[i + 1]
        c_time = row["datetime"].time()
        curr_d = row["date"]
        qty, slip_pct = get_position_sizing(symbol, row["close"])

        if in_pos:
            exit_flag = False
            exit_p = 0.0
            reason = ""

            if c_time >= eod_time or next_row["datetime"].date() != curr_d:
                exit_flag, exit_p, reason = True, next_row["open"], "EOD"
            elif side == "LONG" and row["low"] <= sl_price:
                exit_flag, exit_p, reason = True, sl_price, "Stop Loss"
            elif side == "SHORT" and row["high"] >= sl_price:
                exit_flag, exit_p, reason = True, sl_price, "Stop Loss"
            elif side == "LONG" and row["high"] >= target_price:
                exit_flag, exit_p, reason = True, target_price, "Target"
            elif side == "SHORT" and row["low"] <= target_price:
                exit_flag, exit_p, reason = True, target_price, "Target"
            elif side == "LONG" and row["close"] < row["vwap"]:
                exit_flag, exit_p, reason = True, next_row["open"], "VWAP Cross"
            elif side == "SHORT" and row["close"] > row["vwap"]:
                exit_flag, exit_p, reason = True, next_row["open"], "VWAP Cross"

            if exit_flag:
                act_exit = exit_p * (1 - slip_pct) if side == "LONG" else exit_p * (1 + slip_pct)
                pnl_pts = (act_exit - entry_price) if side == "LONG" else (entry_price - act_exit)
                net_rs = (pnl_pts * qty) - cost
                r_m = net_rs / (initial_risk * qty) if initial_risk > 0 and qty > 0 else 0.0
                oos = entry_time.date() >= split_date if entry_time else False

                trades.append(Trade("Volume Spike + VWAP", symbol, entry_time, row["datetime"], side, entry_price, act_exit, round(net_rs, 2), round(r_m, 2), reason, oos))
                in_pos = False
                continue

        if not in_pos and c_time < last_entry:
            c_range = row["high"] - row["low"]
            body_r = abs(row["close"] - row["open"]) / c_range if c_range > 0 else 0.0

            # Strong volume spike (>2.5x), solid candle body (>0.60)
            if row["vol_ratio"] >= 2.5 and body_r >= 0.60:
                if row["close"] > row["open"] and row["close"] > row["vwap"] and row["close"] > row["ema9"]:
                    if next_row["close"] > row["close"]:  # Confirmation follow-through
                        in_pos, side = True, "LONG"
                        entry_price = next_row["open"] * (1 + slip_pct)
                        entry_time = next_row["datetime"]
                        initial_risk = max(row["atr"], entry_price - row["low"])
                        sl_price = entry_price - initial_risk
                        target_price = entry_price + (2.0 * initial_risk)
                elif row["close"] < row["open"] and row["close"] < row["vwap"] and row["close"] < row["ema9"]:
                    if next_row["close"] < row["close"]:
                        in_pos, side = True, "SHORT"
                        entry_price = next_row["open"] * (1 - slip_pct)
                        entry_time = next_row["datetime"]
                        initial_risk = max(row["atr"], row["high"] - entry_price)
                        sl_price = entry_price + initial_risk
                        target_price = entry_price - (2.0 * initial_risk)

    return trades


# ───────────────────────────────────────────────────────────────────────────
# 4. 15m ORB + VWAP Strategy
# ───────────────────────────────────────────────────────────────────────────
def backtest_orb_vwap(df: pd.DataFrame, symbol: str, split_date) -> list[Trade]:
    trades = []
    in_pos = False
    side = ""
    entry_price = sl_price = target_price = initial_risk = 0.0
    entry_time = None
    cost = 40.0
    traded_today = set()

    n = len(df)
    for i in range(5, n - 1):
        row = df.iloc[i]
        next_row = df.iloc[i + 1]
        c_time = row["datetime"].time()
        curr_d = row["date"]
        qty, slip_pct = get_position_sizing(symbol, row["close"])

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
                net_rs = (pnl_pts * qty) - cost
                r_m = net_rs / (initial_risk * qty) if initial_risk > 0 and qty > 0 else 0.0
                oos = entry_time.date() >= split_date if entry_time else False

                trades.append(Trade("15m ORB + VWAP", symbol, entry_time, row["datetime"], side, entry_price, act_exit, round(net_rs, 2), round(r_m, 2), reason, oos))
                in_pos = False
                continue

        if not in_pos and dtime(9, 30) <= c_time <= dtime(11, 30) and curr_d not in traded_today:
            orb_h = row["orb_high"]
            orb_l = row["orb_low"]
            if pd.isna(orb_h) or pd.isna(orb_l): continue
            orb_r = orb_h - orb_l
            if orb_r <= 0 or orb_r > (5.0 * row["atr"]): continue

            if row["close"] > orb_h and row["close"] > row["vwap"]:
                in_pos, side = True, "LONG"
                traded_today.add(curr_d)
                entry_price = next_row["open"] * (1 + slip_pct)
                entry_time = next_row["datetime"]
                sl_price = orb_l
                initial_risk = entry_price - sl_price
                target_price = entry_price + (2.0 * initial_risk)
            elif row["close"] < orb_l and row["close"] < row["vwap"]:
                in_pos, side = True, "SHORT"
                traded_today.add(curr_d)
                entry_price = next_row["open"] * (1 - slip_pct)
                entry_time = next_row["datetime"]
                sl_price = orb_h
                initial_risk = sl_price - entry_price
                target_price = entry_price - (2.0 * initial_risk)

    return trades


# ───────────────────────────────────────────────────────────────────────────
# 5. Base Breakout 2.0R
# ───────────────────────────────────────────────────────────────────────────
def backtest_base_breakout(df: pd.DataFrame, symbol: str, split_date) -> list[Trade]:
    trades = []
    in_pos = False
    side = ""
    entry_price = sl_price = target_price = initial_risk = active_b_high = active_b_low = 0.0
    entry_time = None
    cost = 40.0
    is_mcx = any(x in symbol for x in ["CRUDE", "GOLD", "SILVER", "NATURAL"])
    eod_time = dtime(23, 15) if is_mcx else dtime(15, 15)
    last_entry = dtime(22, 30) if is_mcx else dtime(15, 0)

    n = len(df)
    for i in range(36, n - 1):
        row = df.iloc[i]
        next_row = df.iloc[i + 1]
        c_time = row["datetime"].time()
        curr_d = row["date"]
        qty, slip_pct = get_position_sizing(symbol, row["close"])

        if in_pos:
            exit_flag = False
            exit_p = 0.0
            reason = ""

            if c_time >= eod_time or next_row["datetime"].date() != curr_d:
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
                net_rs = (pnl_pts * qty) - cost
                r_m = net_rs / (initial_risk * qty) if initial_risk > 0 and qty > 0 else 0.0
                oos = entry_time.date() >= split_date if entry_time else False

                trades.append(Trade("Base Breakout 2R", symbol, entry_time, row["datetime"], side, entry_price, act_exit, round(net_rs, 2), round(r_m, 2), reason, oos))
                in_pos = False
                continue

        if not in_pos and c_time < last_entry:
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
            if tight and vol_m >= 3.0 and body_r >= 0.60:
                if row["close"] > b_high and row["close"] > row["vwap"] and row["close"] > row["ema9"] and day_chg >= 1.0 and vwap_dist <= 2.5:
                    if next_row["close"] > b_high:
                        in_pos, side = True, "LONG"
                        entry_price = next_row["open"] * (1 + slip_pct)
                        entry_time = next_row["datetime"]
                        active_b_high, active_b_low = b_high, b_low
                        sl_price = max(b_low, entry_price - (2.5 * row["atr"]))
                        initial_risk = entry_price - sl_price
                        target_price = entry_price + (2.0 * initial_risk)
                elif row["close"] < b_low and row["close"] < row["vwap"] and row["close"] < row["ema9"] and day_chg <= -1.0 and vwap_dist >= -2.5:
                    if next_row["close"] < b_low:
                        in_pos, side = True, "SHORT"
                        entry_price = next_row["open"] * (1 - slip_pct)
                        entry_time = next_row["datetime"]
                        active_b_high, active_b_low = b_high, b_low
                        sl_price = min(b_high, entry_price + (2.5 * row["atr"]))
                        initial_risk = sl_price - entry_price
                        target_price = entry_price - (2.0 * initial_risk)

    return trades


def calc_metrics(trades: list[Trade]) -> dict:
    if not trades:
        return {"trades": 0, "win_rate": 0.0, "profit_factor": 0.0, "net_pnl": 0.0, "max_dd": 0.0}
    df_t = pd.DataFrame([{"net": t.net_pnl_rs, "r": t.r_multiple} for t in trades])
    wins = df_t[df_t["net"] > 0]["net"]
    losses = df_t[df_t["net"] < 0]["net"]
    gross_profit = wins.sum() if len(wins) > 0 else 0.0
    gross_loss = abs(losses.sum()) if len(losses) > 0 else 0.0
    pf = (gross_profit / gross_loss) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)
    win_rate = (len(wins) / len(df_t)) * 100.0
    net_pnl = df_t["net"].sum()

    cum = df_t["net"].cumsum()
    peak = cum.cummax()
    dd = peak - cum
    max_dd = dd.max() if len(dd) > 0 else 0.0

    return {
        "trades": len(trades),
        "win_rate": round(win_rate, 1),
        "profit_factor": round(pf, 2),
        "net_pnl": round(net_pnl, 2),
        "max_dd": round(max_dd, 2),
    }


def main():
    csv_files = list(DATA_DIR.glob("bb_*.csv"))
    if not csv_files:
        print("No bb_*.csv files found in data directory.")
        return

    print(f"Loaded {len(csv_files)} cached instruments for strategy evaluation.")

    all_trades: dict[str, list[Trade]] = {
        "Elder Force Index (EFI)": [],
        "On-Balance Volume (OBV)": [],
        "Volume Spike + VWAP": [],
        "15m ORB + VWAP": [],
        "Base Breakout 2.0R": [],
    }

    nifty_trades: dict[str, list[Trade]] = {k: [] for k in all_trades}
    banknifty_trades: dict[str, list[Trade]] = {k: [] for k in all_trades}
    mcx_trades: dict[str, list[Trade]] = {k: [] for k in all_trades}

    for f in csv_files:
        sym = f.stem.replace("bb_", "")
        df_raw = pd.read_csv(f)
        exch = "MCX" if any(x in sym for x in ["CRUDE", "GOLD", "SILVER", "NATURAL", "COPPER", "ZINC", "ALUM"]) else "NSE"
        df_clean = clean_candle_data(df_raw, exchange=exch)
        if len(df_clean) < 50:
            continue

        df_ind = prepare_indicators(df_clean)

        # 70/30 split date
        all_dates = sorted(df_ind["date"].unique())
        split_idx = int(len(all_dates) * 0.70)
        split_date = all_dates[split_idx] if split_idx < len(all_dates) else all_dates[-1]

        t_efi = backtest_efi_pullback(df_ind, sym, split_date)
        t_obv = backtest_obv_breakout(df_ind, sym, split_date)
        t_vol = backtest_volume_continuation(df_ind, sym, split_date)
        t_orb = backtest_orb_vwap(df_ind, sym, split_date)
        t_bb = backtest_base_breakout(df_ind, sym, split_date)

        all_trades["Elder Force Index (EFI)"].extend(t_efi)
        all_trades["On-Balance Volume (OBV)"].extend(t_obv)
        all_trades["Volume Spike + VWAP"].extend(t_vol)
        all_trades["15m ORB + VWAP"].extend(t_orb)
        all_trades["Base Breakout 2.0R"].extend(t_bb)

        if sym == "NIFTY":
            nifty_trades["Elder Force Index (EFI)"].extend(t_efi)
            nifty_trades["On-Balance Volume (OBV)"].extend(t_obv)
            nifty_trades["Volume Spike + VWAP"].extend(t_vol)
            nifty_trades["15m ORB + VWAP"].extend(t_orb)
            nifty_trades["Base Breakout 2.0R"].extend(t_bb)

        if sym == "BANKNIFTY":
            banknifty_trades["Elder Force Index (EFI)"].extend(t_efi)
            banknifty_trades["On-Balance Volume (OBV)"].extend(t_obv)
            banknifty_trades["Volume Spike + VWAP"].extend(t_vol)
            banknifty_trades["15m ORB + VWAP"].extend(t_orb)
            banknifty_trades["Base Breakout 2.0R"].extend(t_bb)

        if any(x in sym for x in ["CRUDE", "GOLD", "SILVER", "NATURAL"]):
            mcx_trades["Elder Force Index (EFI)"].extend(t_efi)
            mcx_trades["On-Balance Volume (OBV)"].extend(t_obv)
            mcx_trades["Volume Spike + VWAP"].extend(t_vol)
            mcx_trades["15m ORB + VWAP"].extend(t_orb)
            mcx_trades["Base Breakout 2.0R"].extend(t_bb)

    # 1. Output Overall Comparison
    print("\n" + "=" * 95)
    print("ALL INSTRUMENTS OVERALL BENCHMARK (REAL DATA, REAL SLIPPAGE & TRANSACTION COSTS)")
    print("=" * 95)
    print(f"{'Strategy':<25} | {'Trades':<6} | {'Win %':<6} | {'PF':<5} | {'Net P&L (₹)':<12} | {'Max DD (₹)':<10} | {'OOS PF':<6} | {'OOS Net ₹':<10}")
    print("-" * 95)
    for strat, trs in all_trades.items():
        m = calc_metrics(trs)
        oos_trs = [t for t in trs if t.is_out_of_sample]
        m_oos = calc_metrics(oos_trs)
        print(f"{strat:<25} | {m['trades']:<6} | {m['win_rate']:<5}% | {m['profit_factor']:<5} | {m['net_pnl']:<12} | {m['max_dd']:<10} | {m_oos['profit_factor']:<6} | {m_oos['net_pnl']:<10}")

    # 2. Output NIFTY Specific Performance
    print("\n" + "=" * 95)
    print("NIFTY FUTURES / INTRADAY RESULTS (LOT SIZE 25, REAL 1-BAR SLIPPAGE)")
    print("=" * 95)
    print(f"{'Strategy':<25} | {'Trades':<6} | {'Win %':<6} | {'PF':<5} | {'Net P&L (₹)':<12} | {'Max DD (₹)':<10} | {'OOS Net ₹':<10}")
    print("-" * 95)
    for strat, trs in nifty_trades.items():
        m = calc_metrics(trs)
        oos_trs = [t for t in trs if t.is_out_of_sample]
        m_oos = calc_metrics(oos_trs)
        print(f"{strat:<25} | {m['trades']:<6} | {m['win_rate']:<5}% | {m['profit_factor']:<5} | {m['net_pnl']:<12} | {m['max_dd']:<10} | {m_oos['net_pnl']:<10}")

    # 3. Output BANKNIFTY Specific Performance
    print("\n" + "=" * 95)
    print("BANKNIFTY FUTURES / INTRADAY RESULTS (LOT SIZE 15, REAL 1-BAR SLIPPAGE)")
    print("=" * 95)
    print(f"{'Strategy':<25} | {'Trades':<6} | {'Win %':<6} | {'PF':<5} | {'Net P&L (₹)':<12} | {'Max DD (₹)':<10} | {'OOS Net ₹':<10}")
    print("-" * 95)
    for strat, trs in banknifty_trades.items():
        m = calc_metrics(trs)
        oos_trs = [t for t in trs if t.is_out_of_sample]
        m_oos = calc_metrics(oos_trs)
        print(f"{strat:<25} | {m['trades']:<6} | {m['win_rate']:<5}% | {m['profit_factor']:<5} | {m['net_pnl']:<12} | {m['max_dd']:<10} | {m_oos['net_pnl']:<10}")

    # 4. Output MCX Commodities Performance
    print("\n" + "=" * 95)
    print("MCX COMMODITIES (CRUDEOIL, GOLD, SILVER, NATURAL GAS)")
    print("=" * 95)
    print(f"{'Strategy':<25} | {'Trades':<6} | {'Win %':<6} | {'PF':<5} | {'Net P&L (₹)':<12} | {'Max DD (₹)':<10} | {'OOS Net ₹':<10}")
    print("-" * 95)
    for strat, trs in mcx_trades.items():
        m = calc_metrics(trs)
        oos_trs = [t for t in trs if t.is_out_of_sample]
        m_oos = calc_metrics(oos_trs)
        print(f"{strat:<25} | {m['trades']:<6} | {m['win_rate']:<5}% | {m['profit_factor']:<5} | {m['net_pnl']:<12} | {m['max_dd']:<10} | {m_oos['net_pnl']:<10}")


if __name__ == "__main__":
    main()
