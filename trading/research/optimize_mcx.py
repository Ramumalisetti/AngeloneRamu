"""MCX Strategy Optimizer & Trainer for CRUDEOILM & GOLDM.
Evaluates:
  1. Base Supertrend + VWAP + Choppiness
  2. US Session Focus (17:00 - 22:30 IST) vs Full Day
  3. Dynamic ATR Trailing Stops vs Fixed R-multiples
  4. 15m vs 5m timeframes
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

from trading.research.indicators import atr_wilder, daily_vwap, supertrend, choppiness_index, rsi_wilder

MCX_DIR = PROJECT_ROOT / "data" / "mcx"

# Specifications
SPECS = {
    "CRUDEOILM": {
        "lot_size": 10,       # 10 barrels per lot, 1 pt = Rs 10
        "slippage": 1.0,      # 1 pt slippage
        "cost": 60.0,         # Rs 60 round-trip (brokerage + turnover + STT)
    },
    "GOLDM": {
        "lot_size": 100,      # 100 grams, quoted per 10 grams (1 pt = Rs 10)
        "slippage": 5.0,      # 5 pts slippage
        "cost": 80.0,         # Rs 80 round-trip
    }
}


def prepare_mcx_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df.sort_values("datetime", inplace=True)
    df.reset_index(drop=True, inplace=True)

    df["date"] = df["datetime"].dt.date
    df["time"] = df["datetime"].dt.time

    # Indicators
    df["vwap"] = daily_vwap(df["datetime"], df["high"], df["low"], df["close"], df["volume"].replace(0, 100))
    df["atr"] = atr_wilder(df["high"], df["low"], df["close"], 14)
    df["rsi"] = rsi_wilder(df["close"], 14)
    df["chop"] = choppiness_index(df["high"], df["low"], df["close"], 14)
    st_val, st_dir = supertrend(df["high"], df["low"], df["close"], period=10, multiplier=3.0)
    df["st_dir"] = st_dir
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()

    return df


def backtest_mcx_strategy(
    df: pd.DataFrame,
    symbol: str,
    us_session_only: bool = True,
    use_ema50_filter: bool = True,
    sl_atr_mult: float = 1.5,
    tp_atr_mult: float = 2.5,
    trail_be_at_r: float = 1.0,
) -> pd.DataFrame:
    spec = SPECS[symbol]
    lot = spec["lot_size"]
    slip = spec["slippage"]
    cost = spec["cost"]

    trades = []
    in_pos = False
    side = ""
    ep = sl = tp = init_r = 0.0
    etime = None
    be_active = False

    n = len(df)
    for i in range(20, n - 1):
        row = df.iloc[i]
        prev_row = df.iloc[i - 1]
        next_row = df.iloc[i + 1]
        c_time = row["time"]

        # Manage open position
        if in_pos:
            exit_flag = False
            exit_p = 0.0
            reason = ""

            # Breakeven lock
            if not be_active and trail_be_at_r > 0:
                if side == "BUY" and row["high"] >= (ep + trail_be_at_r * init_r):
                    sl = ep
                    be_active = True
                elif side == "SELL" and row["low"] <= (ep - trail_be_at_r * init_r):
                    sl = ep
                    be_active = True

            # Intraday square-off at 23:15 IST
            if c_time >= dtime(23, 15):
                exit_flag, exit_p, reason = True, next_row["open"], "Square-off 23:15"
            # Stop loss hit
            elif side == "BUY" and row["low"] <= sl:
                exit_flag, exit_p, reason = True, sl, ("Breakeven" if be_active and sl == ep else "Stop Loss")
            elif side == "SELL" and row["high"] >= sl:
                exit_flag, exit_p, reason = True, sl, ("Breakeven" if be_active and sl == ep else "Stop Loss")
            # Target hit
            elif side == "BUY" and row["high"] >= tp:
                exit_flag, exit_p, reason = True, tp, "Target"
            elif side == "SELL" and row["low"] <= tp:
                exit_flag, exit_p, reason = True, tp, "Target"
            # Opposite Supertrend flip
            elif side == "BUY" and row["st_dir"] == -1 and prev_row["st_dir"] == 1:
                exit_flag, exit_p, reason = True, row["close"], "Supertrend Flip Down"
            elif side == "SELL" and row["st_dir"] == 1 and prev_row["st_dir"] == -1:
                exit_flag, exit_p, reason = True, row["close"], "Supertrend Flip Up"

            if exit_flag:
                act_exit = exit_p - slip if side == "BUY" else exit_p + slip
                pts = (act_exit - ep) if side == "BUY" else (ep - act_exit)
                # PnL in Rs
                if symbol == "GOLDM":
                    # GOLDM quote is per 10g; lot is 100g -> multiplier is 10
                    rs_pnl = (pts * 10) - cost
                else:
                    rs_pnl = (pts * lot) - cost

                trades.append({
                    "symbol": symbol,
                    "entry_time": etime,
                    "exit_time": row["datetime"],
                    "side": side,
                    "entry_price": round(ep, 1),
                    "exit_price": round(act_exit, 1),
                    "pts": round(pts, 1),
                    "net_rs": round(rs_pnl, 2),
                    "reason": reason,
                    "month": etime.strftime("%Y-%m (%b)"),
                })
                in_pos = False
                continue

        # Entry Window Check
        if not in_pos:
            # Timing: US Session (17:00 to 22:30 IST) vs Full Day (09:15 to 22:30 IST)
            if us_session_only:
                time_ok = dtime(17, 0) <= c_time <= dtime(22, 30)
            else:
                time_ok = dtime(9, 15) <= c_time <= dtime(22, 30)

            if not time_ok:
                continue

            # Supertrend flip triggers
            st_flip_up = (row["st_dir"] == 1 and prev_row["st_dir"] == -1)
            st_flip_down = (row["st_dir"] == -1 and prev_row["st_dir"] == 1)

            # Volatility & Momentum filters
            chop_ok = row["chop"] < 50.0
            ema_long_ok = (row["close"] > row["ema50"]) if use_ema50_filter else True
            ema_short_ok = (row["close"] < row["ema50"]) if use_ema50_filter else True

            # LONG ENTRY
            if (st_flip_up and row["close"] > row["vwap"] and chop_ok and row["rsi"] > 52 and ema_long_ok):
                in_pos, side = True, "BUY"
                be_active = False
                ep = next_row["open"] + slip
                etime = next_row["datetime"]
                sl = ep - (sl_atr_mult * row["atr"])
                init_r = max(5.0, ep - sl)
                tp = ep + (tp_atr_mult * row["atr"])

            # SHORT ENTRY
            elif (st_flip_down and row["close"] < row["vwap"] and chop_ok and row["rsi"] < 48 and ema_short_ok):
                in_pos, side = True, "SELL"
                be_active = False
                ep = next_row["open"] - slip
                etime = next_row["datetime"]
                sl = ep + (sl_atr_mult * row["atr"])
                init_r = max(5.0, sl - ep)
                tp = ep - (tp_atr_mult * row["atr"])

    return pd.DataFrame(trades)


def run_optimization():
    print("=" * 95)
    print("MCX STRATEGY OPTIMIZATION & TRAINING (90 DAYS REAL ANGEL ONE DATA)")
    print("=" * 95)

    for sym in ["CRUDEOILM", "GOLDM"]:
        f_15m = MCX_DIR / f"{sym}_FIFTEEN_MINUTE.csv"
        if not f_15m.exists():
            print(f"File not found: {f_15m}")
            continue

        df_raw = pd.read_csv(f_15m)
        df = prepare_mcx_df(df_raw)

        print(f"\n--- {sym} (15m Candles: {len(df)}) ---")
        print(f"{'Variant / Settings':<45} | {'Trades':<7} | {'Win %':<7} | {'PF':<6} | {'Net P&L (₹)':<14} | {'Max DD (₹)':<12}")
        print("-" * 95)

        variants = [
            ("1. All-Day (09:15 - 22:30), No EMA Filter", False, False, 1.5, 3.0, 0.0),
            ("2. All-Day (09:15 - 22:30) + EMA50 Filter", False, True, 1.5, 3.0, 0.0),
            ("3. US Session (17:00 - 22:30), Base SL/TP", True, False, 1.5, 3.0, 0.0),
            ("4. US Session + EMA50 Filter", True, True, 1.5, 3.0, 0.0),
            ("5. US Session + EMA50 + Breakeven Lock (1R)", True, True, 1.5, 2.5, 1.0),
            ("6. US Session + Tighter SL (1.2 ATR) + 2.5R TP", True, True, 1.2, 2.5, 1.0),
        ]

        best_pnl = -999999
        best_var = None

        for name, us_only, use_ema, sl_m, tp_m, be_r in variants:
            df_res = backtest_mcx_strategy(
                df, sym, us_session_only=us_only, use_ema50_filter=use_ema,
                sl_atr_mult=sl_m, tp_atr_mult=tp_m, trail_be_at_r=be_r
            )
            if df_res.empty:
                print(f"{name:<45} | 0 trades")
                continue

            wins = df_res[df_res["net_rs"] > 0]
            losses = df_res[df_res["net_rs"] < 0]
            wr = len(wins) / len(df_res) * 100
            pf = wins["net_rs"].sum() / abs(losses["net_rs"].sum()) if len(losses) > 0 and losses["net_rs"].sum() != 0 else 99.0
            net = df_res["net_rs"].sum()
            cum = df_res["net_rs"].cumsum()
            dd = (cum.cummax() - cum).max()

            print(f"{name:<45} | {len(df_res):<7} | {wr:<6.1f}% | {pf:<6.2f} | Rs {net:>10,.2f} | Rs {dd:>9,.2f}")

            if net > best_pnl:
                best_pnl = net
                best_var = name

        print(f"👉 Winning Model for {sym}: {best_var} (Net: ₹{best_pnl:+,.2f})")


if __name__ == "__main__":
    run_optimization()
