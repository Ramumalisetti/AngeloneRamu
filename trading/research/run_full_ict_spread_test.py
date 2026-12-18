"""Complete Empirical Test: ICT Anti-Trap Displacement Strategy.

Evaluates:
1. NIFTY, BANKNIFTY, FINNIFTY, MIDCPNIFTY
2. Top Equities (RELIANCE, HDFCBANK, ICICIBANK, SBIN, TCS, INFY, etc.)
3. MCX Commodities (CRUDEOIL, GOLD, SILVER)

Execution Models Compared:
- Model A: Naked Futures (1 Lot, Full Delta, Exact Taxes & Slippage)
- Model B: Option Spread (Bull Call / Bear Put Spread: Capped Risk, Margin ~Rs 28,000)

Features Tested:
- ICT Anti-Trap Wick Filter: Body >= 50%, Breakout Wick < 35%
- Macro Trend Filter: VWAP & 50-EMA alignment
- 50% Opening Range Mid-Point Stop Loss (ICT Equilibrium SL)
- Target: 2.0R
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
class TradeRecord:
    symbol: str
    entry_time: datetime
    exit_time: datetime
    side: str
    entry_price: float
    exit_price: float
    sl_price: float
    tp_price: float
    sl_points: float
    pts: float
    gross_rs: float
    charges: float
    net_rs: float
    spread_net_rs: float  # Option Spread Net P&L
    reason: str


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


def get_symbol_meta(symbol: str, price: float):
    sym = symbol.upper()
    if "NIFTY" in sym and "BANK" not in sym and "MID" not in sym and "FIN" not in sym:
        return 25, 0.03 / 100.0, 200.0, 130000.0  # (lot_size, slip_pct, spread_width, futures_margin)
    elif "BANKNIFTY" in sym:
        return 15, 0.03 / 100.0, 400.0, 125000.0
    elif "FINNIFTY" in sym:
        return 25, 0.03 / 100.0, 100.0, 110000.0
    elif "MIDCPNIFTY" in sym:
        return 50, 0.03 / 100.0, 100.0, 100000.0
    elif "CRUDEOIL" in sym:
        return 10 if "M" in sym else 50, 0.04 / 100.0, 50.0, 150000.0
    elif "GOLD" in sym:
        return 1, 0.02 / 100.0, 200.0, 180000.0
    elif "SILVER" in sym:
        return 5, 0.03 / 100.0, 500.0, 200000.0
    else:
        qty = max(1, int(100000.0 / price)) if price > 0 else 1
        return qty, 0.05 / 100.0, 0.0, 100000.0


def simulate_spread_pnl(pts: float, sl_pts: float, tp_pts: float, lot_size: int, spread_width: float) -> float:
    """Simulate Bull/Bear vertical spread payoff:
    - Delta ~0.50 (ATM long) - 0.25 (OTM short) = net delta ~0.25-0.35 initially, expanding to 1.0 at expiry or deep ITM.
    - Max Loss strictly capped at ~35% of spread width (Net Debit paid).
    - Max Profit strictly capped at ~65% of spread width.
    - Charges: Brokerage Rs 40 (2 legs) + STT ~Rs 30 = Rs 70.
    """
    if spread_width <= 0:
        return (pts * lot_size) - 55.0  # Equity cash fallback

    net_debit_pts = 0.35 * spread_width
    max_loss_rs = net_debit_pts * lot_size
    max_gain_rs = (spread_width - net_debit_pts) * lot_size

    if pts <= -sl_pts:
        # Full SL hit: capped at net debit paid
        return -max_loss_rs - 70.0
    elif pts >= tp_pts:
        # Full Target reached: capture spread expansion
        return max_gain_rs - 70.0
    else:
        # Intraday partial move: option delta ~0.45
        est_opt_pts = pts * 0.45
        return (est_opt_pts * lot_size) - 70.0


def backtest_symbol(df: pd.DataFrame, symbol: str) -> list[TradeRecord]:
    trades = []
    in_pos = False
    side = ""
    ep = sl = tp = init_r = 0.0
    etime = None
    cost = 40.0
    traded_today = set()

    lot_size, slip_pct, spread_width, _ = get_symbol_meta(symbol, df["close"].iloc[-1])
    is_mcx = any(x in symbol for x in ["CRUDE", "GOLD", "SILVER", "NATURAL"])
    eod_time = dtime(23, 15) if is_mcx else dtime(15, 15)
    last_entry = dtime(22, 30) if is_mcx else dtime(11, 30)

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

            if c_time >= eod_time or next_row["datetime"].date() != curr_d:
                exit_flag, exit_p, reason = True, next_row["open"], "EOD"
            elif side == "LONG" and row["low"] <= sl:
                exit_flag, exit_p, reason = True, sl, "Stop Loss"
            elif side == "SHORT" and row["high"] >= sl:
                exit_flag, exit_p, reason = True, sl, "Stop Loss"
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

                spread_net = simulate_spread_pnl(pts, init_r, abs(tp - ep), lot_size, spread_width)

                trades.append(TradeRecord(
                    symbol=symbol,
                    entry_time=etime,
                    exit_time=row["datetime"],
                    side=side,
                    entry_price=ep,
                    exit_price=act_exit,
                    sl_price=sl,
                    tp_price=tp,
                    sl_points=round(init_r, 1),
                    pts=round(pts, 1),
                    gross_rs=round(gross_rs, 2),
                    charges=round(charges, 2),
                    net_rs=round(net_rs, 2),
                    spread_net_rs=round(spread_net, 2),
                    reason=reason
                ))
                in_pos = False
                continue

        if not in_pos and dtime(9, 30) <= c_time <= last_entry and curr_d not in traded_today:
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

            # LONG: Displacement above 15m High + Body >= 50% + Upper Wick < 35% + Trend (VWAP & 50-EMA)
            if (row["close"] > orb_h and row["close"] > row["vwap"] and row["close"] > row["ema50"] and
                body_ratio >= 0.50 and (upper_wick / c_range) < 0.35):
                in_pos, side = True, "LONG"
                traded_today.add(curr_d)
                ep = next_row["open"] * (1 + slip_pct)
                etime = next_row["datetime"]
                sl = orb_l + (0.5 * orb_r)  # 50% Equilibrium Stop Loss
                init_r = max(10.0, ep - sl)
                tp = ep + (2.0 * init_r)

            # SHORT: Displacement below 15m Low + Body >= 50% + Lower Wick < 35% + Trend (VWAP & 50-EMA)
            elif (row["close"] < orb_l and row["close"] < row["vwap"] and row["close"] < row["ema50"] and
                  body_ratio >= 0.50 and (lower_wick / c_range) < 0.35):
                in_pos, side = True, "SHORT"
                traded_today.add(curr_d)
                ep = next_row["open"] * (1 - slip_pct)
                etime = next_row["datetime"]
                sl = orb_h - (0.5 * orb_r)  # 50% Equilibrium Stop Loss
                init_r = max(10.0, sl - ep)
                tp = ep - (2.0 * init_r)

    return trades


def main():
    target_symbols = [
        "NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY",
        "RELIANCE", "HDFCBANK", "ICICIBANK", "SBIN", "TCS", "INFY", "TATAMOTORS",
        "CRUDEOIL", "GOLDM", "SILVERM"
    ]

    all_results = []
    symbol_trade_logs = {}

    for sym in target_symbols:
        fpath = DATA_DIR / f"bb_{sym}.csv"
        if not fpath.exists(): continue
        exch = "MCX" if any(x in sym for x in ["CRUDE", "GOLD", "SILVER"]) else "NSE"
        df_raw = pd.read_csv(fpath)
        df_clean = clean_candle_data(df_raw, exchange=exch)
        if len(df_clean) < 100: continue
        df_ind = prepare_data(df_clean)

        trades = backtest_symbol(df_ind, sym)
        if not trades: continue

        symbol_trade_logs[sym] = trades

        df_t = pd.DataFrame([t.__dict__ for t in trades])
        wins = df_t[df_t["net_rs"] > 0]
        losses = df_t[df_t["net_rs"] < 0]
        pf = (wins["net_rs"].sum() / abs(losses["net_rs"].sum())) if len(losses) > 0 else 99.0
        wr = (len(wins) / len(df_t)) * 100.0

        spread_wins = df_t[df_t["spread_net_rs"] > 0]
        spread_losses = df_t[df_t["spread_net_rs"] < 0]
        spread_pf = (spread_wins["spread_net_rs"].sum() / abs(spread_losses["spread_net_rs"].sum())) if len(spread_losses) > 0 else 99.0

        all_results.append({
            "Symbol": sym,
            "Trades": len(df_t),
            "Win Rate": f"{wr:.1f}%",
            "Futures PF": f"{pf:.2f}",
            "Futures Net ₹": f"₹{df_t['net_rs'].sum():+,.2f}",
            "Spread Net ₹": f"₹{df_t['spread_net_rs'].sum():+,.2f}",
            "Spread PF": f"{spread_pf:.2f}",
            "Avg SL Pts": f"{df_t['sl_points'].mean():.1f}"
        })

    print("\n" + "=" * 105)
    print("ICT ANTI-TRAP DISPLACEMENT ORB: PERFORMANCE ACROSS INDICES, STOCKS & COMMODITIES")
    print("=" * 105)
    df_res = pd.DataFrame(all_results)
    print(df_res.to_string(index=False))

    # Print Detailed Trade Log for NIFTY & BANKNIFTY
    for target in ["NIFTY", "BANKNIFTY"]:
        if target in symbol_trade_logs:
            trs = symbol_trade_logs[target]
            print("\n" + "=" * 105)
            print(f"DETAILED PER-TRADE LOG FOR {target} (ICT ANTI-TRAP ORB + 50% MID-POINT SL)")
            print("=" * 105)
            df_log = pd.DataFrame([t.__dict__ for t in trs])
            cols = ["entry_time", "side", "entry_price", "exit_price", "sl_points", "pts", "net_rs", "spread_net_rs", "reason"]
            print(df_log[cols].to_string(index=False))


if __name__ == "__main__":
    main()
