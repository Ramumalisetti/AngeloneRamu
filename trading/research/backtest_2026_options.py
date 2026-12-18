"""Full 9-Month Backtest: Intraday Options Spreads Strategy (March 2026 to November 2026).

Period: 01-March-2026 to 29-November-2026 (~13,500 real 5m candles each for NIFTY & BANKNIFTY).
Tested On:
- NIFTY (Token 99926000, Lot Size: 65, Spread Width: 100 pts)
- BANKNIFTY (Token 99926009, Lot Size: 30, Spread Width: 300 pts)

Strategy Rules:
- ICT Anti-Trap Displacement 15m ORB (09:15-09:30 candle high/low benchmark)
- Bull Call Spread on bullish displacement above ORB + VWAP + 50-EMA
- Bear Put Spread on bearish displacement below ORB + VWAP + 50-EMA
- SL: 50% Equilibrium of the Opening Range
- Trailing: Breakeven lock at +0.8R
- Target: 2.0R
- Strict EOD Square-off at 15:15 IST
- All trades penalized with 0.03% slippage, exchange STT, and Rs 40 round-trip brokerage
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

DATA_DIR = PROJECT_ROOT / "data" / "2026_mar_nov_intraday"

LOT_SIZES = {"NIFTY": 65, "BANKNIFTY": 30}
SPREAD_WIDTHS = {"NIFTY": 100.0, "BANKNIFTY": 300.0}


@dataclass
class Trade:
    symbol: str
    entry_time: datetime
    exit_time: datetime
    side: str
    entry_price: float
    exit_price: float
    pts: float
    sl_points: float
    spread_pnl: float
    futures_net: float
    reason: str
    month: str


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df.sort_values("datetime", inplace=True)
    df.reset_index(drop=True, inplace=True)

    df["date"] = df["datetime"].dt.date
    if "volume" not in df.columns or df["volume"].sum() == 0:
        df["volume"] = 1000

    df["vwap"] = daily_vwap(df["datetime"], df["high"], df["low"], df["close"], df["volume"])
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["atr"] = atr_wilder(df["high"], df["low"], df["close"], period=14)

    # 15m Opening Range (09:15 to 09:30)
    m930 = df[df["datetime"].dt.time < dtime(9, 30)]
    df["orb_high"] = df["date"].map(m930.groupby("date")["high"].max())
    df["orb_low"] = df["date"].map(m930.groupby("date")["low"].min())
    return df


def backtest_intraday_options(sym: str) -> pd.DataFrame:
    fpath = DATA_DIR / f"{sym}_5m.csv"
    if not fpath.exists():
        print(f"File not found: {fpath}")
        return pd.DataFrame()

    df_raw = pd.read_csv(fpath)
    df_clean = clean_candle_data(df_raw, exchange="NSE")
    df = prepare_data(df_clean)

    lot_size = LOT_SIZES[sym]
    spread_width = SPREAD_WIDTHS[sym]
    net_debit_pts = 0.35 * spread_width
    max_loss_spread = net_debit_pts * lot_size
    max_gain_spread = (spread_width - net_debit_pts) * lot_size

    slip_pct = 0.03 / 100.0
    cost = 40.0

    trades = []
    in_pos = False
    side = ""
    ep = sl = tp = init_r = 0.0
    etime = None
    be_active = False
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

            # Trailing to Breakeven at +0.8R
            if not be_active:
                if side.startswith("LONG") and row["high"] >= (ep + 0.8 * init_r):
                    sl = ep
                    be_active = True
                elif side.startswith("SHORT") and row["low"] <= (ep - 0.8 * init_r):
                    sl = ep
                    be_active = True

            # Exits: EOD 15:15, Stop Loss, Target
            if c_time >= dtime(15, 15) or next_row["datetime"].date() != curr_d:
                exit_flag, exit_p, reason = True, next_row["open"], "EOD"
            elif side.startswith("LONG") and row["low"] <= sl:
                exit_flag, exit_p, reason = True, sl, ("Breakeven" if be_active and sl == ep else "Stop Loss")
            elif side.startswith("SHORT") and row["high"] >= sl:
                exit_flag, exit_p, reason = True, sl, ("Breakeven" if be_active and sl == ep else "Stop Loss")
            elif side.startswith("LONG") and row["high"] >= tp:
                exit_flag, exit_p, reason = True, tp, "Target"
            elif side.startswith("SHORT") and row["low"] <= tp:
                exit_flag, exit_p, reason = True, tp, "Target"

            if exit_flag:
                act_exit = exit_p * (1 - slip_pct) if side.startswith("LONG") else exit_p * (1 + slip_pct)
                pts = (act_exit - ep) if side.startswith("LONG") else (ep - act_exit)

                # Option Spread P&L calculation
                if pts <= -init_r:
                    spread_net = -max_loss_spread - 70.0
                elif pts >= abs(tp - ep):
                    spread_net = max_gain_spread - 70.0
                else:
                    spread_net = (pts * 0.45 * lot_size) - 70.0

                gross_fut = pts * lot_size
                stt = (act_exit * lot_size * 0.0002) if side.startswith("LONG") else (ep * lot_size * 0.0002)
                fut_net = gross_fut - cost - stt - 15.0

                trades.append(Trade(
                    symbol=sym,
                    entry_time=etime,
                    exit_time=row["datetime"],
                    side=side,
                    entry_price=round(ep, 1),
                    exit_price=round(act_exit, 1),
                    pts=round(pts, 1),
                    sl_points=round(init_r, 1),
                    spread_pnl=round(spread_net, 2),
                    futures_net=round(fut_net, 2),
                    reason=reason,
                    month=etime.strftime("%Y-%m (%b)")
                ))
                in_pos = False
                continue

        # Sniper Entry Window: 09:30 to 10:45 IST
        if not in_pos and dtime(9, 30) <= c_time <= dtime(10, 45) and curr_d not in traded_today:
            orb_h, orb_l = row["orb_high"], row["orb_low"]
            if pd.isna(orb_h) or pd.isna(orb_l):
                continue
            orb_r = orb_h - orb_l
            if orb_r <= 0 or orb_r > (4.5 * row["atr"]):
                continue

            c_range = row["high"] - row["low"]
            if c_range <= 0:
                continue

            body = abs(row["close"] - row["open"])
            body_r = body / c_range
            upper_w = (row["high"] - max(row["open"], row["close"])) / c_range
            lower_w = (min(row["open"], row["close"]) - row["low"]) / c_range

            # LONG (Bull Call Spread): Displacement above 15m High
            if (row["close"] > orb_h and row["close"] > row["vwap"] and row["close"] > row["ema50"] and
                body_r >= 0.50 and upper_w < 0.30):
                in_pos, side = True, "LONG (Bull Spread)"
                be_active = False
                traded_today.add(curr_d)
                ep = next_row["open"] * (1 + slip_pct)
                etime = next_row["datetime"]
                sl = orb_l + (0.5 * orb_r)
                init_r = max(10.0, ep - sl)
                tp = ep + (2.0 * init_r)

            # SHORT (Bear Put Spread): Displacement below 15m Low
            elif (row["close"] < orb_l and row["close"] < row["vwap"] and row["close"] < row["ema50"] and
                  body_r >= 0.50 and lower_w < 0.30):
                in_pos, side = True, "SHORT (Bear Spread)"
                be_active = False
                traded_today.add(curr_d)
                ep = next_row["open"] * (1 - slip_pct)
                etime = next_row["datetime"]
                sl = orb_h - (0.5 * orb_r)
                init_r = max(10.0, sl - ep)
                tp = ep - (2.0 * init_r)

    df_t = pd.DataFrame([t.__dict__ for t in trades])
    return df_t


def run_full_evaluation():
    df_nifty = backtest_intraday_options("NIFTY")
    df_bnifty = backtest_intraday_options("BANKNIFTY")

    print("\n" + "=" * 110)
    print("9-MONTH INTRADAY OPTIONS SPREADS PERFORMANCE REPORT (MARCH 2026 - NOVEMBER 2026)")
    print("=" * 110)

    for sym, df_t in [("NIFTY", df_nifty), ("BANKNIFTY", df_bnifty)]:
        if df_t.empty:
            continue
        lot_size = LOT_SIZES[sym]
        wins = df_t[df_t["spread_pnl"] > 0]
        losses = df_t[df_t["spread_pnl"] < 0]
        wr = len(wins) / len(df_t) * 100
        pf = wins["spread_pnl"].sum() / abs(losses["spread_pnl"].sum()) if len(losses) > 0 else 99.0
        net_val = df_t["spread_pnl"].sum()

        cum = df_t["spread_pnl"].cumsum()
        max_dd = (cum.cummax() - cum).max()

        print(f"\n--- {sym} (Lot Size: {lot_size}) ---")
        print(f"Total Trades: {len(df_t)} | Win Rate: {wr:.1f}% | Profit Factor: {pf:.2f} | Net P&L: Rs {net_val:+,.2f} | Max Drawdown: Rs {max_dd:,.2f}")
        print(f"Average Win: Rs {wins['spread_pnl'].mean():+,.1f} | Average Loss: Rs {losses['spread_pnl'].mean():+,.1f}")

        # Monthly breakdown
        months = sorted(df_t["month"].unique())
        print(f"{'Month':<16} | {'Trades':<8} | {'Win Rate':<10} | {'Spread Net P&L':<18} | {'Cum P&L':<15}")
        print("-" * 75)
        cum_m = 0.0
        for m in months:
            sub = df_t[df_t["month"] == m]
            m_w = sub[sub["spread_pnl"] > 0]
            m_wr = len(m_w) / len(sub) * 100 if len(sub) > 0 else 0.0
            m_net = sub["spread_pnl"].sum()
            cum_m += m_net
            print(f"{m:<16} | {len(sub):<8} | {m_wr:<9.1f}% | Rs {m_net:+14,.2f} | Rs {cum_m:+12,.2f}")

    # Combined Portfolio
    df_combined = pd.concat([df_nifty, df_bnifty]).sort_values("entry_time")
    c_wins = df_combined[df_combined["spread_pnl"] > 0]
    c_losses = df_combined[df_combined["spread_pnl"] < 0]
    c_wr = len(c_wins) / len(df_combined) * 100
    c_pf = c_wins["spread_pnl"].sum() / abs(c_losses["spread_pnl"].sum()) if len(c_losses) > 0 else 99.0
    c_net = df_combined["spread_pnl"].sum()

    cum_comb = df_combined["spread_pnl"].cumsum()
    comb_dd = (cum_comb.cummax() - cum_comb).max()

    print("\n" + "=" * 110)
    print("COMBINED PORTFOLIO SUMMARY (NIFTY + BANKNIFTY OPTIONS SPREADS):")
    print(f"Total Trades: {len(df_combined)} | Overall Win Rate: {c_wr:.1f}% | Overall Profit Factor: {c_pf:.2f}")
    print(f"Total 9-Month Net Profit: Rs {c_net:+,.2f} | Max Drawdown: Rs {comb_dd:,.2f}")
    print("=" * 110)

    # Combined Monthly
    print(f"{'Month':<16} | {'Total Trades':<14} | {'Win Rate':<10} | {'Combined Net P&L':<18} | {'Running Total':<15}")
    print("-" * 80)
    running_tot = 0.0
    for m in sorted(df_combined["month"].unique()):
        sub = df_combined[df_combined["month"] == m]
        m_w = sub[sub["spread_pnl"] > 0]
        m_wr = len(m_w) / len(sub) * 100 if len(sub) > 0 else 0.0
        m_net = sub["spread_pnl"].sum()
        running_tot += m_net
        print(f"{m:<16} | {len(sub):<14} | {m_wr:<9.1f}% | Rs {m_net:+14,.2f} | Rs {running_tot:+12,.2f}")


if __name__ == "__main__":
    run_full_evaluation()
