"""Win Rate Optimization Experiment for 15m ORB + VWAP and Volume Spike Strategies.

Tests systematically:
1. Baseline (Target 2.0R, all times)
2. Target 1.2R / 1.5R with tighter R target (mathematical win-rate boost)
3. Lunch Hour Filter (Skip 11:15 - 13:45 IST consolidation zone)
4. Breakeven Stop (Move SL to Entry at +1.0R)
5. Macro Trend Alignment (Only Long if Prev Day Close > 2-Day Close or 50 EMA)
6. Volume Quality Confirmation (Breakout bar volume > 1.5x avg)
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
    is_out_of_sample: bool


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df.sort_values("datetime", inplace=True)
    df.reset_index(drop=True, inplace=True)

    df["date"] = df["datetime"].dt.date
    df["vwap"] = daily_vwap(df["datetime"], df["high"], df["low"], df["close"], df["volume"])
    df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()
    df["ema21"] = df["close"].ewm(span=21, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["atr"] = atr_wilder(df["high"], df["low"], df["close"], period=14)
    df["vol_avg20"] = df["volume"].rolling(20).mean().replace(0, 1)
    df["vol_ratio"] = df["volume"] / df["vol_avg20"]

    # Prev day close
    daily_last = df.groupby("date")["close"].last()
    df["prev_day_close"] = df["date"].map(daily_last.shift(1))

    # 15m ORB (09:15, 09:20, 09:25)
    m930 = df[df["datetime"].dt.time < dtime(9, 30)]
    df["orb_high"] = df["date"].map(m930.groupby("date")["high"].max())
    df["orb_low"] = df["date"].map(m930.groupby("date")["low"].min())
    return df


def get_position_sizing(symbol: str, price: float):
    sym = symbol.upper()
    if "NIFTY" in sym and "BANK" not in sym and "MID" not in sym and "FIN" not in sym:
        return 25, 0.03 / 100.0
    elif "BANKNIFTY" in sym:
        return 15, 0.03 / 100.0
    elif "CRUDEOIL" in sym:
        return 10 if "M" in sym else 50, 0.04 / 100.0
    elif "GOLD" in sym:
        return 1, 0.02 / 100.0
    elif "SILVER" in sym:
        return 5, 0.03 / 100.0
    else:
        qty = max(1, int(100000.0 / price)) if price > 0 else 1
        return qty, 0.05 / 100.0


def backtest_orb_optimized(
    df: pd.DataFrame,
    symbol: str,
    target_r: float = 2.0,
    use_lunch_filter: bool = False,
    use_breakeven: bool = False,
    use_vol_filter: bool = False,
    use_trend_filter: bool = False,
    split_date=None,
) -> list[Trade]:
    trades = []
    in_pos = False
    side = ""
    entry_price = sl_price = target_price = initial_risk = 0.0
    be_active = False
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

            # Breakeven adjustment
            if use_breakeven and not be_active:
                if side == "LONG" and row["high"] >= (entry_price + initial_risk):
                    sl_price = entry_price  # Move SL to cost
                    be_active = True
                elif side == "SHORT" and row["low"] <= (entry_price - initial_risk):
                    sl_price = entry_price
                    be_active = True

            if c_time >= dtime(15, 15) or next_row["datetime"].date() != curr_d:
                exit_flag, exit_p, reason = True, next_row["open"], "EOD"
            elif side == "LONG" and row["low"] <= sl_price:
                exit_flag, exit_p, reason = True, sl_price, ("Breakeven" if be_active and sl_price == entry_price else "Stop Loss")
            elif side == "SHORT" and row["high"] >= sl_price:
                exit_flag, exit_p, reason = True, sl_price, ("Breakeven" if be_active and sl_price == entry_price else "Stop Loss")
            elif side == "LONG" and row["high"] >= target_price:
                exit_flag, exit_p, reason = True, target_price, "Target"
            elif side == "SHORT" and row["low"] <= target_price:
                exit_flag, exit_p, reason = True, target_price, "Target"

            if exit_flag:
                act_exit = exit_p * (1 - slip_pct) if side == "LONG" else exit_p * (1 + slip_pct)
                pnl_pts = (act_exit - entry_price) if side == "LONG" else (entry_price - act_exit)
                net_rs = (pnl_pts * qty) - cost
                r_m = net_rs / (initial_risk * qty) if initial_risk > 0 and qty > 0 else 0.0
                oos = entry_time.date() >= split_date if (entry_time and split_date) else False

                trades.append(Trade("ORB", symbol, entry_time, row["datetime"], side, entry_price, act_exit, round(net_rs, 2), round(r_m, 2), reason, oos))
                in_pos = False
                continue

        # Entry logic
        if not in_pos and curr_d not in traded_today:
            # Time filter: 09:30 - 11:30 (or skip lunch 11:15 - 13:45)
            if use_lunch_filter:
                valid_time = (dtime(9, 30) <= c_time <= dtime(11, 15)) or (dtime(13, 45) <= c_time <= dtime(14, 45))
            else:
                valid_time = (dtime(9, 30) <= c_time <= dtime(11, 30))

            if not valid_time:
                continue

            orb_h = row["orb_high"]
            orb_l = row["orb_low"]
            if pd.isna(orb_h) or pd.isna(orb_l): continue
            orb_r = orb_h - orb_l
            if orb_r <= 0 or orb_r > (5.0 * row["atr"]): continue

            # Volume filter
            if use_vol_filter and row["vol_ratio"] < 1.2:
                continue

            # Trend filter
            if use_trend_filter:
                if row["close"] > orb_h and row["close"] < row["ema50"]:
                    continue  # Counter-trend long
                if row["close"] < orb_l and row["close"] > row["ema50"]:
                    continue  # Counter-trend short

            if row["close"] > orb_h and row["close"] > row["vwap"]:
                in_pos, side = True, "LONG"
                be_active = False
                traded_today.add(curr_d)
                entry_price = next_row["open"] * (1 + slip_pct)
                entry_time = next_row["datetime"]
                sl_price = orb_l
                initial_risk = entry_price - sl_price
                target_price = entry_price + (target_r * initial_risk)
            elif row["close"] < orb_l and row["close"] < row["vwap"]:
                in_pos, side = True, "SHORT"
                be_active = False
                traded_today.add(curr_d)
                entry_price = next_row["open"] * (1 - slip_pct)
                entry_time = next_row["datetime"]
                sl_price = orb_h
                initial_risk = sl_price - entry_price
                target_price = entry_price - (target_r * initial_risk)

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


def run_experiment():
    # Test on NIFTY & BANKNIFTY specifically
    configs = [
        ("Baseline (2.0R Target)", {"target_r": 2.0}),
        ("Target 1.5R", {"target_r": 1.5}),
        ("Target 1.2R (High Win-Rate)", {"target_r": 1.2}),
        ("Target 1.5R + Breakeven SL at 1R", {"target_r": 1.5, "use_breakeven": True}),
        ("Target 1.5R + Breakeven + Vol Confirmation", {"target_r": 1.5, "use_breakeven": True, "use_vol_filter": True}),
        ("Target 1.5R + Breakeven + 50 EMA Trend Filter", {"target_r": 1.5, "use_breakeven": True, "use_trend_filter": True}),
        ("Full Optimization: 1.5R + BE + Vol + Lunch Filter", {"target_r": 1.5, "use_breakeven": True, "use_vol_filter": True, "use_lunch_filter": True}),
    ]

    for target_sym in ["NIFTY", "BANKNIFTY"]:
        fpath = DATA_DIR / f"bb_{target_sym}.csv"
        if not fpath.exists(): continue
        df_raw = pd.read_csv(fpath)
        df_clean = clean_candle_data(df_raw, exchange="NSE")
        df_ind = prepare_data(df_clean)

        all_dates = sorted(df_ind["date"].unique())
        split_idx = int(len(all_dates) * 0.70)
        split_date = all_dates[split_idx] if split_idx < len(all_dates) else all_dates[-1]

        print("\n" + "=" * 90)
        print(f"WIN RATE OPTIMIZATION EXPERIMENT: {target_sym} (15m ORB + VWAP)")
        print("=" * 90)
        print(f"{'Configuration':<46} | {'Trades':<6} | {'Win %':<7} | {'PF':<5} | {'Net P&L (₹)':<12} | {'Max DD':<8}")
        print("-" * 90)

        for name, cfg in configs:
            trades = backtest_orb_optimized(df_ind, target_sym, split_date=split_date, **cfg)
            m = calc_metrics(trades)
            print(f"{name:<46} | {m['trades']:<6} | {m['win_rate']:<6}% | {m['profit_factor']:<5} | {m['net_pnl']:<12} | {m['max_dd']:<8}")


if __name__ == "__main__":
    run_experiment()
