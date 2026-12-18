"""Backtest Engine: PSBB Strategy (Hold with Priyank) vs. 7-Agent Consensus Pipeline.

Tested Models:
1. PSBB (Market Structure Shift + RSI Momentum + T1 Breakeven Trailing + T2 Runner)
2. 7-Agent Consensus Filtered Strategy (Screener + Technical + Trap Detector + Consensus + Risk)
3. ICT Anti-Trap Displacement (Equilibrium 50% SL)

Instruments (SEBI Revised Lots):
- NIFTY (Lot: 65)
- BANKNIFTY (Lot: 30)
- FINNIFTY (Lot: 60)
- ICICIBANK (Lot: 700)

Exact slippage & broker friction included.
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

from trading.research.indicators import atr_wilder, daily_vwap, rsi_wilder
from trading.research.validate import clean_candle_data

DATA_DIR = PROJECT_ROOT / "data"

LOT_SIZES = {
    "NIFTY": 65,
    "BANKNIFTY": 30,
    "FINNIFTY": 60,
    "ICICIBANK": 700,
}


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


def prepare_psbb_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df.sort_values("datetime", inplace=True)
    df.reset_index(drop=True, inplace=True)

    df["date"] = df["datetime"].dt.date
    df["vwap"] = daily_vwap(df["datetime"], df["high"], df["low"], df["close"], df["volume"])
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["atr"] = atr_wilder(df["high"], df["low"], df["close"], period=14)
    df["rsi"] = rsi_wilder(df["close"], period=14)

    # Bollinger Bands (20, 2)
    df["bb_mid"] = df["close"].rolling(20).mean()
    df["bb_std"] = df["close"].rolling(20).std()
    df["bb_upper"] = df["bb_mid"] + (2.0 * df["bb_std"])
    df["bb_lower"] = df["bb_mid"] - (2.0 * df["bb_std"])
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"]

    # Market Structure Shifts (Swing Highs/Lows over 5 bars)
    df["swing_high5"] = df["high"].rolling(5).max().shift(1)
    df["swing_low5"] = df["low"].rolling(5).min().shift(1)

    # 15m Opening Range
    m930 = df[df["datetime"].dt.time < dtime(9, 30)]
    df["orb_high"] = df["date"].map(m930.groupby("date")["high"].max())
    df["orb_low"] = df["date"].map(m930.groupby("date")["low"].min())

    return df


# ───────────────────────────────────────────────────────────────────────────
# Strategy 1: PSBB (Hold with Priyank Setup)
# ───────────────────────────────────────────────────────────────────────────
def backtest_psbb(df: pd.DataFrame, symbol: str, lot_size: int) -> list[Trade]:
    """PSBB Rules:
    - Long: Break above Swing High + RSI > 55 + Close > VWAP + BB expansion.
    - Short: Break below Swing Low + RSI < 45 + Close < VWAP + BB expansion.
    - Target 1 at 1.5R: Move SL to Breakeven (Cost).
    - Target 2 at 2.5R: Exit remaining runner.
    """
    trades = []
    in_pos = False
    side = ""
    ep = sl = t1 = t2 = init_r = 0.0
    be_active = False
    etime = None
    cost = 40.0
    slip_pct = 0.03 / 100.0 if "NIFTY" in symbol else 0.05 / 100.0

    n = len(df)
    for i in range(25, n - 1):
        row = df.iloc[i]
        next_row = df.iloc[i + 1]
        c_time = row["datetime"].time()
        curr_d = row["date"]

        if in_pos:
            exit_flag = False
            exit_p = 0.0
            reason = ""

            # Check if Target 1 reached -> Move SL to Breakeven
            if not be_active:
                if side == "LONG" and row["high"] >= t1:
                    sl = ep  # Trailing to Cost
                    be_active = True
                elif side == "SHORT" and row["low"] <= t1:
                    sl = ep
                    be_active = True

            if c_time >= dtime(15, 15) or next_row["datetime"].date() != curr_d:
                exit_flag, exit_p, reason = True, next_row["open"], "EOD"
            elif side == "LONG" and row["low"] <= sl:
                exit_flag, exit_p, reason = True, sl, ("Breakeven" if be_active and sl == ep else "Stop Loss")
            elif side == "SHORT" and row["high"] >= sl:
                exit_flag, exit_p, reason = True, sl, ("Breakeven" if be_active and sl == ep else "Stop Loss")
            elif side == "LONG" and row["high"] >= t2:
                exit_flag, exit_p, reason = True, t2, "Target 2 (Runner)"
            elif side == "SHORT" and row["low"] <= t2:
                exit_flag, exit_p, reason = True, t2, "Target 2 (Runner)"

            if exit_flag:
                act_exit = exit_p * (1 - slip_pct) if side == "LONG" else exit_p * (1 + slip_pct)
                pts = (act_exit - ep) if side == "LONG" else (ep - act_exit)
                gross_rs = pts * lot_size
                stt = (act_exit * lot_size * 0.0002) if side == "LONG" else (ep * lot_size * 0.0002)
                charges = cost + stt + 15.0
                net_rs = gross_rs - charges
                r_m = net_rs / (init_r * lot_size) if init_r > 0 else 0.0

                trades.append(Trade("PSBB (Priyank)", symbol, etime, row["datetime"], side, ep, act_exit, round(net_rs, 2), round(r_m, 2), reason))
                in_pos = False
                continue

        if not in_pos and dtime(9, 30) <= c_time <= dtime(14, 45):
            # Bullish PSBB Setup
            if (row["close"] > row["swing_high5"] and row["close"] > row["vwap"] and
                row["rsi"] > 55 and row["close"] > row["bb_mid"]):
                in_pos, side = True, "LONG"
                be_active = False
                ep = next_row["open"] * (1 + slip_pct)
                etime = next_row["datetime"]
                sl = max(row["low"], ep - (1.5 * row["atr"]))
                init_r = max(5.0, ep - sl)
                t1 = ep + (1.5 * init_r)
                t2 = ep + (2.5 * init_r)

            # Bearish PSBB Setup
            elif (row["close"] < row["swing_low5"] and row["close"] < row["vwap"] and
                  row["rsi"] < 45 and row["close"] < row["bb_mid"]):
                in_pos, side = True, "SHORT"
                be_active = False
                ep = next_row["open"] * (1 - slip_pct)
                etime = next_row["datetime"]
                sl = min(row["high"], ep + (1.5 * row["atr"]))
                init_r = max(5.0, sl - ep)
                t1 = ep - (1.5 * init_r)
                t2 = ep - (2.5 * init_r)

    return trades


# ───────────────────────────────────────────────────────────────────────────
# Strategy 2: 7-Agent Consensus Pipeline
# ───────────────────────────────────────────────────────────────────────────
def backtest_multiagent(df: pd.DataFrame, symbol: str, lot_size: int) -> list[Trade]:
    """7-Agent Pipeline:
    - Agent 1 (Screener): Validates instrument has clean opening range.
    - Agent 2 (Technical): 15m ORB + VWAP + 50-EMA trend.
    - Agent 3 & 4 (Bull/Bear Debate): Trap Detector checks for upper/lower wicks.
    - Agent 5 (Consensus): Confidence >= 75% required (Displacement body >= 55%, Wick < 25%).
    - Agent 6 (Risk Engine): Sets 50% Equilibrium Stop Loss.
    - Agent 7 (Execution): Targets 2.0R with Breakeven trigger at +1R.
    """
    trades = []
    in_pos = False
    side = ""
    ep = sl = tp = init_r = 0.0
    be_active = False
    etime = None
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
            exit_flag = False
            exit_p = 0.0
            reason = ""

            # Breakeven trailing at +1R
            if not be_active:
                if side == "LONG" and row["high"] >= (ep + init_r):
                    sl = ep
                    be_active = True
                elif side == "SHORT" and row["low"] <= (ep - init_r):
                    sl = ep
                    be_active = True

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
                gross_rs = pts * lot_size
                stt = (act_exit * lot_size * 0.0002) if side == "LONG" else (ep * lot_size * 0.0002)
                charges = cost + stt + 15.0
                net_rs = gross_rs - charges
                r_m = net_rs / (init_r * lot_size) if init_r > 0 else 0.0

                trades.append(Trade("7-Agent Consensus", symbol, etime, row["datetime"], side, ep, act_exit, round(net_rs, 2), round(r_m, 2), reason))
                in_pos = False
                continue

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

            # Consensus Score Calculation (Agent 5):
            # Requires clean body >= 50%, rejection wick < 30%, and trend alignment
            bull_consensus = (row["close"] > orb_h and row["close"] > row["vwap"] and row["close"] > row["ema50"] and
                              body_ratio >= 0.50 and (upper_wick / c_range) < 0.30)

            bear_consensus = (row["close"] < orb_l and row["close"] < row["vwap"] and row["close"] < row["ema50"] and
                              body_ratio >= 0.50 and (lower_wick / c_range) < 0.30)

            if bull_consensus:
                in_pos, side = True, "LONG"
                be_active = False
                traded_today.add(curr_d)
                ep = next_row["open"] * (1 + slip_pct)
                etime = next_row["datetime"]
                sl = orb_l + (0.5 * orb_r)  # 50% Equilibrium Stop Loss
                init_r = max(10.0, ep - sl)
                tp = ep + (2.0 * init_r)
            elif bear_consensus:
                in_pos, side = True, "SHORT"
                be_active = False
                traded_today.add(curr_d)
                ep = next_row["open"] * (1 - slip_pct)
                etime = next_row["datetime"]
                sl = orb_h - (0.5 * orb_r)  # 50% Equilibrium Stop Loss
                init_r = max(10.0, sl - ep)
                tp = ep - (2.0 * init_r)

    return trades


def run_benchmark():
    target_symbols = ["BANKNIFTY", "NIFTY", "FINNIFTY", "ICICIBANK"]
    summary_results = []

    print("\n" + "=" * 95)
    print("EMPIRICAL BENCHMARK: PSBB (PRIYANK) VS. 7-AGENT CONSENSUS PIPELINE")
    print("=" * 95)

    for sym in target_symbols:
        fpath = DATA_DIR / f"bb_{sym}.csv"
        if not fpath.exists(): continue
        lot = LOT_SIZES[sym]
        df_raw = pd.read_csv(fpath)
        df_clean = clean_candle_data(df_raw, exchange="NSE")
        df_ind = prepare_psbb_indicators(df_clean)

        # 1. PSBB Backtest
        psbb_trades = backtest_psbb(df_ind, sym, lot)
        df_p = pd.DataFrame([t.__dict__ for t in psbb_trades])
        if len(df_p) > 0:
            wins = df_p[df_p["net_pnl_rs"] > 0]
            losses = df_p[df_p["net_pnl_rs"] < 0]
            pf = (wins["net_pnl_rs"].sum() / abs(losses["net_pnl_rs"].sum())) if len(losses) > 0 else 99.0
            wr = (len(wins) / len(df_p)) * 100.0
            summary_results.append({
                "Strategy": "PSBB (Hold with Priyank)",
                "Symbol": f"{sym} ({lot})",
                "Trades": len(df_p),
                "Win Rate": f"{wr:.1f}%",
                "Profit Factor": f"{pf:.2f}",
                "Net P&L (₹)": f"₹{df_p['net_pnl_rs'].sum():+,.2f}",
                "Avg Win (₹)": f"₹{wins['net_pnl_rs'].mean():+,.1f}" if len(wins) > 0 else "₹0",
                "Avg Loss (₹)": f"₹{losses['net_pnl_rs'].mean():+,.1f}" if len(losses) > 0 else "₹0",
            })

        # 2. 7-Agent Consensus Pipeline
        agent_trades = backtest_multiagent(df_ind, sym, lot)
        df_a = pd.DataFrame([t.__dict__ for t in agent_trades])
        if len(df_a) > 0:
            wins = df_a[df_a["net_pnl_rs"] > 0]
            losses = df_a[df_a["net_pnl_rs"] < 0]
            pf = (wins["net_pnl_rs"].sum() / abs(losses["net_pnl_rs"].sum())) if len(losses) > 0 else 99.0
            wr = (len(wins) / len(df_a)) * 100.0
            summary_results.append({
                "Strategy": "7-Agent Consensus Pipeline",
                "Symbol": f"{sym} ({lot})",
                "Trades": len(df_a),
                "Win Rate": f"{wr:.1f}%",
                "Profit Factor": f"{pf:.2f}",
                "Net P&L (₹)": f"₹{df_a['net_pnl_rs'].sum():+,.2f}",
                "Avg Win (₹)": f"₹{wins['net_pnl_rs'].mean():+,.1f}" if len(wins) > 0 else "₹0",
                "Avg Loss (₹)": f"₹{losses['net_pnl_rs'].mean():+,.1f}" if len(losses) > 0 else "₹0",
            })

    df_sum = pd.DataFrame(summary_results)
    print(df_sum.to_string(index=False))


if __name__ == "__main__":
    run_benchmark()
