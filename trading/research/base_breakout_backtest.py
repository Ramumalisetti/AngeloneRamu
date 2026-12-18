"""Backtester for the Base Breakout Strategy defined in base_breakout_live.py.

Can be run:
1. On real historical candle CSVs (e.g. data/*.csv)
2. Against Angel One SmartAPI live historical downloads if credentials are provided
3. Or integrated into the research studio GUI

Strategy Logic (5m bars):
- Base: previous BASE_BARS (20 bars = 100 min), range <= BASE_RANGE_ATR * ATR14
- LONG: Close > Base High, Close > VWAP, Close > EMA9, Bullish Body >= 60%,
        Vol >= VOL_MULT * 20-bar avg, Day change >= MIN_CHG%, VWAP dist <= EXT_MAX%
- SHORT: Mirror
- SL: Base opposite end, capped at SL_ATR * ATR14
- Targets: T1 = 1R, T2 = 2R (or trailing / intrabar exit)
- Exit: SL hit, Target hit, or End-of-day square-off (15:15 IST)
"""

import argparse
import logging
import math
import sys
from dataclasses import dataclass
from datetime import datetime, time as dtime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.research.validate import validate_candles

logger = logging.getLogger("trading.research.base_breakout_backtest")
logger.setLevel(logging.INFO)
_ch = logging.StreamHandler()
_ch.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s]: %(message)s"))
if not logger.handlers:
    logger.addHandler(_ch)


@dataclass
class StrategyConfig:
    base_bars: int = 20
    base_range_atr: float = 6.0
    vol_mult: float = 3.0
    body_min: float = 0.60
    min_chg_pct: float = 1.0
    ext_max_pct: float = 2.5
    sl_atr_mult: float = 2.5
    target_r_multiple: float = 2.0  # 2R target
    square_off_time: dtime = dtime(15, 15)
    slippage_pct: float = 0.05  # 0.05% slippage
    cost_per_trade_rs: float = 40.0  # Rs 40 round trip for cash equity / per trade
    filter_close_inside_base: bool = True  # Skip signal if next bar closes back inside base
    early_exit_on_reentry: bool = True  # Exit immediately if candle closes back inside base


@dataclass
class TradeRecord:
    symbol: str
    entry_time: datetime
    exit_time: datetime
    side: str
    entry_price: float
    exit_price: float
    sl_price: float
    target_price: float
    pnl_pct: float
    gross_pnl_rs: float
    net_pnl_rs: float
    exit_reason: str
    gross_r: float
    net_r: float
    slippage_pts: float
    cost_rs: float
    r_multiple: float  # alias to net_r


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute VWAP, EMA9, ATR14, and RSI14 for 5m intraday bars."""
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df.sort_values("datetime", inplace=True)
    df.reset_index(drop=True, inplace=True)

    df["date"] = df["datetime"].dt.date
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"].replace(0, 1)

    # Intraday daily VWAP reset
    df["vwap"] = (tp * vol).groupby(df["date"]).cumsum() / vol.groupby(df["date"]).cumsum()
    df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()

    # True Range & ATR14
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr"] = tr.rolling(14).mean()

    # 20-bar rolling average volume
    df["vol_avg20"] = df["volume"].rolling(20).mean()

    # RSI(14)
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, 1e-6)
    df["rsi"] = 100.0 - (100.0 / (1.0 + rs))

    return df


def backtest_single_symbol(
    df: pd.DataFrame, symbol: str = "STOCK", cfg: Optional[StrategyConfig] = None
) -> Tuple[List[TradeRecord], Dict[str, Any]]:
    """Execute base breakout backtest on a single symbol's 5m bar DataFrame."""
    if cfg is None:
        cfg = StrategyConfig()

    df = compute_indicators(df)
    trades: List[TradeRecord] = []
    in_pos = False
    side = ""
    entry_price = 0.0
    entry_time: Optional[datetime] = None
    sl_price = 0.0
    target_price = 0.0
    initial_risk = 0.0
    active_base_high = 0.0
    active_base_low = 0.0

    n = len(df)
    min_bars_needed = max(cfg.base_bars, 20) + 16

    for i in range(min_bars_needed, n - 1):
        row = df.iloc[i]
        next_row = df.iloc[i + 1]
        candle_dt = row["datetime"]
        candle_time = candle_dt.time()
        curr_date = row["date"]

        # 1. Manage Active Trade
        if in_pos:
            exit_flag = False
            exit_price = 0.0
            exit_reason = ""

            # Check 1: EOD Square-off at 15:15 IST
            if candle_time >= cfg.square_off_time or next_row["datetime"].date() != curr_date:
                exit_flag = True
                exit_price = next_row["open"]
                exit_reason = "EOD Square-off"
            # Check 2: Intrabar Stop Loss
            elif side == "LONG" and row["low"] <= sl_price:
                exit_flag = True
                exit_price = sl_price
                exit_reason = "Stop Loss"
            elif side == "SHORT" and row["high"] >= sl_price:
                exit_flag = True
                exit_price = sl_price
                exit_reason = "Stop Loss"
            # Check 3: Intrabar Target
            elif side == "LONG" and row["high"] >= target_price:
                exit_flag = True
                exit_price = target_price
                exit_reason = "Target"
            elif side == "SHORT" and row["low"] <= target_price:
                exit_flag = True
                exit_price = target_price
                exit_reason = "Target"
            # Check 4: Early Exit if candle closes back inside base
            elif cfg.early_exit_on_reentry:
                if side == "LONG" and row["close"] < active_base_high:
                    exit_flag = True
                    exit_price = row["close"]
                    exit_reason = "Base Re-entry"
                elif side == "SHORT" and row["close"] > active_base_low:
                    exit_flag = True
                    exit_price = row["close"]
                    exit_reason = "Base Re-entry"

            if exit_flag:
                # Apply slippage
                slip_exit = exit_price * (cfg.slippage_pct / 100.0)
                actual_exit = exit_price - slip_exit if side == "LONG" else exit_price + slip_exit

                # Price PnL before slippage and costs
                raw_entry = entry_price - (entry_price * (cfg.slippage_pct / 100.0)) if side == "LONG" else entry_price + (entry_price * (cfg.slippage_pct / 100.0))
                gross_pnl_pts = (exit_price - raw_entry) if side == "LONG" else (raw_entry - exit_price)

                # Net PnL after slippage and costs
                net_pnl_pts = (actual_exit - entry_price) if side == "LONG" else (entry_price - actual_exit)
                pnl_pct = (net_pnl_pts / entry_price) * 100.0

                # Assume fixed capital allocation of Rs 1,00,000 per trade for equity
                trade_capital = 100000.0
                qty = int(trade_capital / entry_price) if entry_price > 0 else 1
                gross_rs = gross_pnl_pts * qty
                net_rs = (net_pnl_pts * qty) - cfg.cost_per_trade_rs

                # Gross R vs Net R
                gross_r = gross_pnl_pts / initial_risk if initial_risk > 0 else 0.0
                net_r = net_rs / (initial_risk * qty) if (initial_risk > 0 and qty > 0) else 0.0
                total_slip_pts = abs(actual_exit - exit_price) + abs(entry_price - raw_entry)

                trades.append(
                    TradeRecord(
                        symbol=symbol,
                        entry_time=entry_time,  # type: ignore
                        exit_time=candle_dt,
                        side=side,
                        entry_price=round(entry_price, 2),
                        exit_price=round(actual_exit, 2),
                        sl_price=round(sl_price, 2),
                        target_price=round(target_price, 2),
                        pnl_pct=round(pnl_pct, 2),
                        gross_pnl_rs=round(gross_rs, 2),
                        net_pnl_rs=round(net_rs, 2),
                        exit_reason=exit_reason,
                        gross_r=round(gross_r, 2),
                        net_r=round(net_r, 2),
                        slippage_pts=round(total_slip_pts, 2),
                        cost_rs=round(cfg.cost_per_trade_rs, 2),
                        r_multiple=round(net_r, 2),
                    )
                )
                in_pos = False
                continue

        # 2. Check for New Breakout Signal
        if not in_pos and (candle_time < cfg.square_off_time):
            # Previous day close for day change %
            prev_days = df[df["date"] < curr_date]
            if prev_days.empty:
                continue
            prev_close = prev_days["close"].iloc[-1]

            base_slice = df.iloc[i - cfg.base_bars : i]
            base_high = base_slice["high"].max()
            base_low = base_slice["low"].min()
            base_range = base_high - base_low

            avg_vol = df["vol_avg20"].iloc[i]
            if pd.isna(avg_vol) or avg_vol <= 0:
                continue

            vol_mult = row["volume"] / avg_vol
            candle_range = row["high"] - row["low"]
            body_ratio = abs(row["close"] - row["open"]) / candle_range if candle_range > 0 else 0.0
            day_chg = ((row["close"] / prev_close) - 1.0) * 100.0
            vwap_dist = ((row["close"] - row["vwap"]) / row["vwap"]) * 100.0

            is_tight_base = base_range <= (cfg.base_range_atr * row["atr"])
            volume_confirmed = vol_mult >= cfg.vol_mult
            body_confirmed = body_ratio >= cfg.body_min

            common_conditions = is_tight_base and volume_confirmed and body_confirmed

            # Long breakout
            if (
                common_conditions
                and (row["close"] > base_high)
                and (row["close"] > row["vwap"])
                and (row["close"] > row["ema9"])
                and (row["close"] > row["open"])
                and (day_chg >= cfg.min_chg_pct)
                and (vwap_dist <= cfg.ext_max_pct)
            ):
                # Entry filter: Skip if next bar closes back inside the base
                if cfg.filter_close_inside_base and next_row["close"] <= base_high:
                    continue

                in_pos = True
                side = "LONG"
                slip = next_row["open"] * (cfg.slippage_pct / 100.0)
                entry_price = next_row["open"] + slip
                entry_time = next_row["datetime"]
                active_base_high = base_high
                active_base_low = base_low
                raw_sl = max(base_low, entry_price - (cfg.sl_atr_mult * row["atr"]))
                sl_price = raw_sl
                initial_risk = entry_price - sl_price
                target_price = entry_price + (cfg.target_r_multiple * initial_risk)

            # Short breakout (mirror)
            elif (
                common_conditions
                and (row["close"] < base_low)
                and (row["close"] < row["vwap"])
                and (row["close"] < row["ema9"])
                and (row["close"] < row["open"])
                and (day_chg <= -cfg.min_chg_pct)
                and (vwap_dist >= -cfg.ext_max_pct)
            ):
                # Entry filter: Skip if next bar closes back inside the base
                if cfg.filter_close_inside_base and next_row["close"] >= base_low:
                    continue

                in_pos = True
                side = "SHORT"
                slip = next_row["open"] * (cfg.slippage_pct / 100.0)
                entry_price = next_row["open"] - slip
                entry_time = next_row["datetime"]
                active_base_high = base_high
                active_base_low = base_low
                raw_sl = min(base_high, entry_price + (cfg.sl_atr_mult * row["atr"]))
                sl_price = raw_sl
                initial_risk = sl_price - entry_price
                target_price = entry_price - (cfg.target_r_multiple * initial_risk)

    summary = generate_summary(trades)
    return trades, summary


def generate_summary(trades: List[TradeRecord]) -> Dict[str, Any]:
    """Calculate summary statistics for base breakout trades."""
    total = len(trades)
    if total == 0:
        return {
            "Total Trades": 0,
            "Wins": 0,
            "Losses": 0,
            "Win Rate (%)": 0.0,
            "Net P&L (Rs)": 0.0,
            "Avg Trade (Rs)": 0.0,
            "Profit Factor": 0.0,
            "Max Drawdown (Rs)": 0.0,
        }

    wins = [t for t in trades if t.net_pnl_rs > 0]
    losses = [t for t in trades if t.net_pnl_rs <= 0]
    win_cnt = len(wins)
    loss_cnt = len(losses)
    win_rate = (win_cnt / total) * 100.0

    gross_profit = sum(t.net_pnl_rs for t in wins)
    gross_loss = abs(sum(t.net_pnl_rs for t in losses))
    net_pnl = sum(t.net_pnl_rs for t in trades)
    pf = (gross_profit / gross_loss) if gross_loss > 0 else float("inf")

    cum = np.cumsum([t.net_pnl_rs for t in trades])
    peak = np.maximum.accumulate(cum)
    dd = peak - cum
    max_dd = float(np.max(dd)) if len(dd) > 0 else 0.0

    return {
        "Total Trades": total,
        "Wins": win_cnt,
        "Losses": loss_cnt,
        "Win Rate (%)": round(win_rate, 2),
        "Net P&L (Rs)": round(net_pnl, 2),
        "Avg Trade (Rs)": round(net_pnl / total, 2),
        "Profit Factor": round(pf, 2) if not math.isinf(pf) else "N/A",
        "Max Drawdown (Rs)": round(max_dd, 2),
    }


def run_walk_forward_backtest(
    trades: List[TradeRecord], train_ratio: float = 0.70
) -> Dict[str, Any]:
    """Split executed trades into 70% In-Sample (Train) and 30% Out-of-Sample (Test)."""
    if not trades:
        return {
            "in_sample": generate_summary([]),
            "out_of_sample": generate_summary([]),
            "robust": False,
        }

    sorted_trades = sorted(trades, key=lambda t: t.entry_time)
    split_idx = max(int(len(sorted_trades) * train_ratio), 1)

    in_sample_trades = sorted_trades[:split_idx]
    out_of_sample_trades = sorted_trades[split_idx:]

    s_in = generate_summary(in_sample_trades)
    s_out = generate_summary(out_of_sample_trades)

    in_profitable = (s_in.get("Net P&L (Rs)", 0) > 0)
    out_profitable = (s_out.get("Net P&L (Rs)", 0) > 0)

    return {
        "in_sample": s_in,
        "out_of_sample": s_out,
        "robust": (in_profitable and out_profitable),
        "in_trades_count": len(in_sample_trades),
        "out_trades_count": len(out_of_sample_trades),
    }


def main():
    parser = argparse.ArgumentParser(description="Backtest Base Breakout Strategy")
    parser.add_argument("--csv", type=str, help="Path to candle CSV file (5m bars)")
    args = parser.parse_args()

    if not args.csv:
        logger.error("Please supply a candle CSV via --csv <path_to_5m_bars.csv>")
        print("\nUsage example:")
        print("  python trading/research/base_breakout_backtest.py --csv data/sample_5m.csv\n")
        return

    csv_path = Path(args.csv)
    if not csv_path.is_file():
        logger.error(f"File not found: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    trades, summary = backtest_single_symbol(df, symbol=csv_path.stem)

    print("\n" + "=" * 65)
    print(f"       BASE BREAKOUT BACKTEST REPORT: {csv_path.stem}       ")
    print("=" * 65)
    for k, v in summary.items():
        print(f"  {k:<25}: {v}")
    print("=" * 65)

    if trades:
        print("\nFirst 10 Trades:")
        for t in trades[:10]:
            print(f"  {t.entry_time} {t.side:<5} Entry: {t.entry_price} Exit: {t.exit_price} PnL: Rs {t.net_pnl_rs:>8.2f} ({t.exit_reason})")


if __name__ == "__main__":
    main()
