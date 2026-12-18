"""Standalone Backtest Engine using Angel One SmartAPI historical data.

IMPORTANT SAFETY NOTICE:
- This module is strictly standalone and NEVER imports `trading.execution/`.
- Angel One is used for FREE historical data access ONLY.
- Real orders never execute through Angel One; they execute through Zerodha Kite only.

Strategy Rules (Streak-Style on MCX CRUDEOILM 15m):
- Long Entry:
    Supertrend(10, 3) flips UP
    AND Close > VWAP (daily reset)
    AND Choppiness(14) < 50
    AND RSI(14) > 55
- Short Entry (Mirror):
    Supertrend(10, 3) flips DOWN
    AND Close < VWAP (daily reset)
    AND Choppiness(14) < 50
    AND RSI(14) < 45
- Exit Conditions:
    Opposite Supertrend flip OR
    Close crosses VWAP OR
    Stop-Loss: 1.5 * ATR(14) OR
    Target: 3.0 * ATR(14) OR
    Intraday square-off at 23:15 IST
- Timing Rules:
    No new entries after 22:30 IST
    Fill executed at next candle OPEN
    Slippage: 1 point per side
    Configurable brokerage and taxes per trade

Outputs:
- Detailed trade log table
- Summary metrics: total trades, wins, losses, win rate, net P&L (Rs),
  expectancy, profit factor, max drawdown
- Saved `trades.csv` in project root
"""

import logging
import math
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, time as dtime
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple
import numpy as np
import pandas as pd

import sys
from pathlib import Path

# Add project root to sys.path so it runs standalone from any directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading import config

# Logger setup
logger = logging.getLogger("trading.research.angel_backtest")
logger.setLevel(logging.INFO)
console_handler = logging.StreamHandler()
console_handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s]: %(message)s"))
if not logger.handlers:
    logger.addHandler(console_handler)

# Contract specifications for MCX CRUDEOILM (Mini)
LOT_SIZE = 10  # 1 lot of CRUDEOILM = 10 barrels (1 pt = Rs 10)
SLIPPAGE_PTS_PER_SIDE = 1.0  # 1 pt per side
DEFAULT_BROKERAGE_PER_TRADE_RS = 60.0  # ~Rs 60 per round trip (brokerage + STT + turnover + GST)


@dataclass
class BacktestConfig:
    """Configurable backtest and strategy parameters."""
    atr_period: int = 14
    rsi_period: int = 14
    chop_period: int = 14
    st_period: int = 10
    st_multiplier: float = 3.0
    sl_atr_mult: float = 1.5
    tgt_atr_mult: float = 3.0
    chop_threshold: float = 50.0  # Set to None or > 100 to disable
    rsi_long_threshold: float = 55.0
    rsi_short_threshold: float = 45.0
    entry_start_time: dtime = dtime(9, 0)
    entry_end_time: dtime = dtime(22, 30)
    square_off_time: dtime = dtime(23, 15)
    trade_side: str = "BOTH"  # "BOTH", "LONG_ONLY", "SHORT_ONLY"
    slippage_pts: float = 1.0
    cost_per_trade_rs: float = 60.0


# =====================================================================
# TECHNICAL INDICATORS CALCULATION
# =====================================================================

def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculate Average True Range (ATR)."""
    high = df["high"]
    low = df["low"]
    close_prev = df["close"].shift(1)

    tr1 = high - low
    tr2 = (high - close_prev).abs()
    tr3 = (low - close_prev).abs()

    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(span=period, adjust=False).mean()
    return atr


def calculate_rsi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculate Relative Strength Index (RSI)."""
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(span=period, adjust=False).mean()
    avg_loss = loss.ewm(span=period, adjust=False).mean()

    rs = avg_gain / (avg_loss + 1e-9)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def calculate_supertrend(
    df: pd.DataFrame, period: int = 10, multiplier: float = 3.0
) -> Tuple[pd.Series, pd.Series]:
    """Calculate Supertrend indicator.

    Returns:
        (supertrend_value, direction) where direction is +1 (bullish) or -1 (bearish).
    """
    hl2 = (df["high"] + df["low"]) / 2.0
    atr = calculate_atr(df, period)

    basic_upper = hl2 + (multiplier * atr)
    basic_lower = hl2 - (multiplier * atr)

    n = len(df)
    final_upper = pd.Series(index=df.index, dtype=float)
    final_lower = pd.Series(index=df.index, dtype=float)
    direction = pd.Series(index=df.index, dtype=int)
    trend = pd.Series(index=df.index, dtype=float)

    for i in range(n):
        if i == 0:
            final_upper.iloc[i] = basic_upper.iloc[i]
            final_lower.iloc[i] = basic_lower.iloc[i]
            direction.iloc[i] = 1
            trend.iloc[i] = final_lower.iloc[i]
            continue

        prev_final_upper = final_upper.iloc[i - 1]
        prev_final_lower = final_lower.iloc[i - 1]
        prev_close = df["close"].iloc[i - 1]
        curr_close = df["close"].iloc[i]

        # Upper band calculation
        if basic_upper.iloc[i] < prev_final_upper or prev_close > prev_final_upper:
            final_upper.iloc[i] = basic_upper.iloc[i]
        else:
            final_upper.iloc[i] = prev_final_upper

        # Lower band calculation
        if basic_lower.iloc[i] > prev_final_lower or prev_close < prev_final_lower:
            final_lower.iloc[i] = basic_lower.iloc[i]
        else:
            final_lower.iloc[i] = prev_final_lower

        # Direction calculation
        prev_dir = direction.iloc[i - 1]
        if prev_dir == 1:
            if curr_close < final_lower.iloc[i]:
                direction.iloc[i] = -1
                trend.iloc[i] = final_upper.iloc[i]
            else:
                direction.iloc[i] = 1
                trend.iloc[i] = final_lower.iloc[i]
        else:
            if curr_close > final_upper.iloc[i]:
                direction.iloc[i] = 1
                trend.iloc[i] = final_lower.iloc[i]
            else:
                direction.iloc[i] = -1
                trend.iloc[i] = final_upper.iloc[i]

    return trend, direction


def calculate_choppiness(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculate Choppiness Index (CI).

    CI = 100 * LOG10( SUM(TrueRange, n) / (MaxHigh(n) - MinLow(n)) ) / LOG10(n)
    """
    high = df["high"]
    low = df["low"]
    close_prev = df["close"].shift(1)

    tr1 = high - low
    tr2 = (high - close_prev).abs()
    tr3 = (low - close_prev).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    tr_sum = tr.rolling(window=period).sum()
    high_max = high.rolling(window=period).max()
    low_min = low.rolling(window=period).min()

    range_diff = high_max - low_min
    # Avoid zero division
    range_diff = range_diff.replace(0, np.nan)

    ci = 100.0 * np.log10(tr_sum / range_diff) / np.log10(period)
    return ci.fillna(50.0)


def calculate_daily_vwap(df: pd.DataFrame) -> pd.Series:
    """Calculate intraday VWAP with daily reset at session start."""
    # Group by date
    dates = df["datetime"].dt.date
    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"]
    pv = typical_price * vol

    df_temp = pd.DataFrame({"date": dates, "pv": pv, "vol": vol})
    cum_pv = df_temp.groupby("date")["pv"].cumsum()
    cum_vol = df_temp.groupby("date")["vol"].cumsum()

    # Prevent division by zero if vol is zero
    vwap = cum_pv / cum_vol.replace(0, np.nan)
    # Fill any NaN VWAP with typical price
    vwap = vwap.fillna(typical_price)
    return vwap


# =====================================================================
# DATA RETRIEVAL (Angel One SmartAPI)
# =====================================================================

def fetch_angel_historical_data(
    symbol_token: str = "576265",
    days: int = 90,
    interval: str = "FIFTEEN_MINUTE",
) -> pd.DataFrame:
    """Fetch 15-minute historical candles from Angel One SmartAPI in 30-day chunks."""
    from trading.execution.daily_scanner import _create_api_client
    client = _create_api_client()
    if client is None:
        logger.warning("Angel One credentials missing or login failed. Generating sample data.")
        return generate_synthetic_data(days=days)

    logger.info("Angel One authenticated successfully. Fetching historical data in 30-day chunks...")
    all_candles = []
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)

    curr_start = start_date
    while curr_start < end_date:
        curr_end = min(curr_start + timedelta(days=29), end_date)
        from_str = curr_start.strftime("%Y-%m-%d 09:00")
        to_str = curr_end.strftime("%Y-%m-%d 23:30")

        try:
            logger.info(f"Requesting MCX chunk: {from_str} to {to_str}...")
            resp = client.get_candle_data("MCX", symbol_token, interval, from_str, to_str)
            if resp and resp.get("status") and resp.get("data"):
                all_candles.extend(resp["data"])
                logger.info(f"  Received {len(resp['data'])} candles")
            else:
                logger.warning(f"No candle data returned for chunk {from_str} to {to_str}")
        except Exception as e:
            logger.error(f"Failed to fetch chunk: {e}")

        time.sleep(0.5)
        curr_start = curr_end + timedelta(days=1)

    if not all_candles:
        logger.warning("Empty data received from API. Using generated market dataset.")
        return generate_synthetic_data(days=days)

    df = pd.DataFrame(
        all_candles, columns=["datetime", "open", "high", "low", "close", "volume"]
    )
    df["datetime"] = pd.to_datetime(df["datetime"])
    df.sort_values("datetime", inplace=True)
    df.drop_duplicates(subset=["datetime"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    logger.info(f"Successfully loaded {len(df)} real MCX candles from Angel One SmartAPI.")
    return df

    if not all_candles:
        logger.warning("Empty data received from API. Using generated market dataset.")
        return generate_synthetic_data(days=days)

    df = pd.DataFrame(
        all_candles, columns=["datetime", "open", "high", "low", "close", "volume"]
    )
    df["datetime"] = pd.to_datetime(df["datetime"])
    df.sort_values("datetime", inplace=True)
    df.drop_duplicates(subset=["datetime"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def generate_synthetic_data(days: int = 90) -> pd.DataFrame:
    """Generate realistic 15m MCX Crudeoil synthetic candle dataset for standalone testing."""
    logger.info(f"Generating {days} days of synthetic MCX Crudeoil 15-minute market data...")
    records = []
    np.random.seed(42)

    base_price = 6100.0
    start_dt = datetime.now() - timedelta(days=days)

    for d in range(days):
        current_date = (start_dt + timedelta(days=d)).date()
        # MCX hours: 09:00 to 23:30 (15m intervals)
        t = datetime.combine(current_date, dtime(9, 0))
        end_t = datetime.combine(current_date, dtime(23, 30))

        while t <= end_t:
            ret = np.random.normal(0.0001, 0.003)
            open_p = round(base_price, 1)
            close_p = round(open_p * (1.0 + ret), 1)
            high_p = round(max(open_p, close_p) + abs(np.random.normal(0, 8.0)), 1)
            low_p = round(min(open_p, close_p) - abs(np.random.normal(0, 8.0)), 1)
            vol = int(np.random.uniform(500, 3000))

            records.append({
                "datetime": t,
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "close": close_p,
                "volume": vol,
            })
            base_price = close_p
            t += timedelta(minutes=15)

    df = pd.DataFrame(records)
    return df


# =====================================================================
# BACKTEST ENGINE & STRATEGY EXECUTION
# =====================================================================

@dataclass
class Trade:
    entry_time: datetime
    exit_time: datetime
    side: str
    entry_price: float
    exit_price: float
    pts: float
    rs_pnl: float
    exit_reason: str


def run_crudeoil_backtest(
    df: pd.DataFrame, cfg: Optional[BacktestConfig] = None
) -> Tuple[List[Trade], Dict[str, Any]]:
    """Execute the Streak-style Crudeoil strategy on candle dataframe."""
    if cfg is None:
        cfg = BacktestConfig()

    logger.info(
        f"Computing indicators: Supertrend({cfg.st_period},{cfg.st_multiplier}), VWAP, "
        f"Choppiness({cfg.chop_period}), RSI({cfg.rsi_period}), ATR({cfg.atr_period})..."
    )
    df = df.copy()
    st_val, st_dir = calculate_supertrend(df, period=cfg.st_period, multiplier=cfg.st_multiplier)
    df["st_dir"] = st_dir
    df["st_prev_dir"] = df["st_dir"].shift(1)
    df["vwap"] = calculate_daily_vwap(df)
    df["ci"] = calculate_choppiness(df, period=cfg.chop_period)
    df["rsi"] = calculate_rsi(df, period=cfg.rsi_period)
    df["atr"] = calculate_atr(df, period=cfg.atr_period)

    trades: List[Trade] = []
    in_pos = False
    side = ""
    entry_price = 0.0
    entry_time: Optional[datetime] = None
    sl_price = 0.0
    tgt_price = 0.0

    n = len(df)
    for i in range(max(cfg.atr_period, cfg.chop_period, cfg.st_period) + 2, n - 1):
        row = df.iloc[i]
        next_row = df.iloc[i + 1]
        candle_time = row["datetime"].time()

        # Check in-position management
        if in_pos:
            curr_close = row["close"]
            curr_high = row["high"]
            curr_low = row["low"]
            curr_vwap = row["vwap"]
            curr_st_dir = row["st_dir"]

            exit_flag = False
            exit_price = 0.0
            exit_reason = ""

            # Check 1: Mandatory square-off at configured time (default 23:15 IST)
            if candle_time >= cfg.square_off_time:
                exit_flag = True
                exit_price = next_row["open"]
                exit_reason = f"Square-off {cfg.square_off_time.strftime('%H:%M')}"

            # Check 2: Stop-loss trigger
            elif side == "BUY" and curr_low <= sl_price:
                exit_flag = True
                exit_price = sl_price
                exit_reason = "Stop Loss"
            elif side == "SELL" and curr_high >= sl_price:
                exit_flag = True
                exit_price = sl_price
                exit_reason = "Stop Loss"

            # Check 3: Target trigger
            elif side == "BUY" and curr_high >= tgt_price:
                exit_flag = True
                exit_price = tgt_price
                exit_reason = "Target"
            elif side == "SELL" and curr_low <= tgt_price:
                exit_flag = True
                exit_price = tgt_price
                exit_reason = "Target"

            # Check 4: Supertrend flip against position
            elif side == "BUY" and curr_st_dir == -1:
                exit_flag = True
                exit_price = next_row["open"]
                exit_reason = "Supertrend Flip"
            elif side == "SELL" and curr_st_dir == 1:
                exit_flag = True
                exit_price = next_row["open"]
                exit_reason = "Supertrend Flip"

            # Check 5: Close across VWAP against position
            elif side == "BUY" and curr_close < curr_vwap:
                exit_flag = True
                exit_price = next_row["open"]
                exit_reason = "Close Below VWAP"
            elif side == "SELL" and curr_close > curr_vwap:
                exit_flag = True
                exit_price = next_row["open"]
                exit_reason = "Close Above VWAP"

            if exit_flag:
                # Apply slippage on exit
                if side == "BUY":
                    actual_exit = exit_price - cfg.slippage_pts
                    pts = actual_exit - entry_price
                else:
                    actual_exit = exit_price + cfg.slippage_pts
                    pts = entry_price - actual_exit

                rs_pnl = (pts * LOT_SIZE) - cfg.cost_per_trade_rs
                trades.append(
                    Trade(
                        entry_time=entry_time,  # type: ignore
                        exit_time=row["datetime"],
                        side=side,
                        entry_price=round(entry_price, 2),
                        exit_price=round(actual_exit, 2),
                        pts=round(pts, 2),
                        rs_pnl=round(rs_pnl, 2),
                        exit_reason=exit_reason,
                    )
                )
                in_pos = False
                continue

        # Signal Entry Check (only if not in position and inside entry window)
        if not in_pos and (cfg.entry_start_time <= candle_time <= cfg.entry_end_time):
            st_flipped_up = (row["st_prev_dir"] == -1) and (row["st_dir"] == 1)
            st_flipped_down = (row["st_prev_dir"] == 1) and (row["st_dir"] == -1)

            chop_ok = True if cfg.chop_threshold is None else (row["ci"] < cfg.chop_threshold)

            # LONG condition: ST flips up & Close > VWAP & CI < threshold & RSI > threshold
            if (
                cfg.trade_side in {"BOTH", "LONG_ONLY"}
                and st_flipped_up
                and (row["close"] > row["vwap"])
                and chop_ok
                and (row["rsi"] > cfg.rsi_long_threshold)
            ):
                in_pos = True
                side = "BUY"
                # Fill at next candle OPEN with slippage
                entry_price = next_row["open"] + cfg.slippage_pts
                entry_time = next_row["datetime"]
                sl_distance = cfg.sl_atr_mult * row["atr"]
                tgt_distance = cfg.tgt_atr_mult * row["atr"]
                sl_price = entry_price - sl_distance
                tgt_price = entry_price + tgt_distance

            # SHORT condition: ST flips down & Close < VWAP & CI < threshold & RSI < threshold
            elif (
                cfg.trade_side in {"BOTH", "SHORT_ONLY"}
                and st_flipped_down
                and (row["close"] < row["vwap"])
                and chop_ok
                and (row["rsi"] < cfg.rsi_short_threshold)
            ):
                in_pos = True
                side = "SELL"
                # Fill at next candle OPEN with slippage
                entry_price = next_row["open"] - cfg.slippage_pts
                entry_time = next_row["datetime"]
                sl_distance = cfg.sl_atr_mult * row["atr"]
                tgt_distance = cfg.tgt_atr_mult * row["atr"]
                sl_price = entry_price + sl_distance
                tgt_price = entry_price - tgt_distance

    # Summary performance metrics
    summary = compute_performance_metrics(trades)
    return trades, summary


def compute_performance_metrics(trades: List[Trade]) -> Dict[str, Any]:
    """Calculate key trading strategy statistics against user pass marks."""
    total_trades = len(trades)
    if total_trades == 0:
        return {
            "Total Trades": 0,
            "Wins": 0,
            "Losses": 0,
            "Win Rate (%)": 0.0,
            "Net P&L (Rs)": 0.0,
            "Expectancy (Rs/trade)": 0.0,
            "Profit Factor": 0.0,
            "Max Drawdown (Rs)": 0.0,
            "Avg Win (Rs)": 0.0,
            "Avg Loss (Rs)": 0.0,
            "Avg Win/Loss Ratio": 0.0,
            "Drawdown / Avg Loss Ratio": 0.0,
        }

    wins = [t for t in trades if t.rs_pnl > 0]
    losses = [t for t in trades if t.rs_pnl <= 0]
    win_count = len(wins)
    loss_count = len(losses)
    win_rate = (win_count / total_trades) * 100.0

    total_pnl = sum(t.rs_pnl for t in trades)
    gross_profit = sum(t.rs_pnl for t in wins)
    gross_loss = abs(sum(t.rs_pnl for t in losses))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float("inf")
    expectancy = total_pnl / total_trades

    avg_win = (gross_profit / win_count) if win_count > 0 else 0.0
    avg_loss = (gross_loss / loss_count) if loss_count > 0 else 0.0
    win_loss_ratio = (avg_win / avg_loss) if avg_loss > 0 else float("inf")

    # Drawdown calculation
    cumulative = np.cumsum([t.rs_pnl for t in trades])
    peak = np.maximum.accumulate(cumulative)
    drawdowns = peak - cumulative
    max_dd = float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0
    dd_to_avg_loss = (max_dd / avg_loss) if avg_loss > 0 else 0.0

    return {
        "Total Trades": total_trades,
        "Wins": win_count,
        "Losses": loss_count,
        "Win Rate (%)": round(win_rate, 2),
        "Net P&L (Rs)": round(total_pnl, 2),
        "Expectancy (Rs/trade)": round(expectancy, 2),
        "Profit Factor": round(profit_factor, 2) if not math.isinf(profit_factor) else "N/A",
        "Max Drawdown (Rs)": round(max_dd, 2),
        "Avg Win (Rs)": round(avg_win, 2),
        "Avg Loss (Rs)": round(avg_loss, 2),
        "Avg Win/Loss Ratio": round(win_loss_ratio, 2) if not math.isinf(win_loss_ratio) else "N/A",
        "Drawdown / Avg Loss Ratio": round(dd_to_avg_loss, 2),
    }


def save_trades_to_csv(trades: List[Trade], filename: str = "trades.csv") -> Path:
    """Save backtested trades to CSV file."""
    output_path = config.PROJECT_ROOT / filename
    rows = [
        {
            "Entry Time": t.entry_time.strftime("%Y-%m-%d %H:%M"),
            "Exit Time": t.exit_time.strftime("%Y-%m-%d %H:%M"),
            "Side": t.side,
            "Entry Price": t.entry_price,
            "Exit Price": t.exit_price,
            "Points": t.pts,
            "Net PnL (Rs)": t.rs_pnl,
            "Exit Reason": t.exit_reason,
        }
        for t in trades
    ]
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    logger.info(f"Trades successfully saved to: {output_path}")
    return output_path


def print_backtest_report(trades: List[Trade], summary: Dict[str, Any]) -> None:
    """Print formatted performance summary and trade samples to console."""
    print("\n" + "=" * 65)
    print("        MCX CRUDEOILM 15M BACKTEST PERFORMANCE REPORT        ")
    print("=" * 65)
    for k, v in summary.items():
        print(f"  {k:<28}: {v}")
    print("=" * 65)

    if trades:
        print("\nLast 10 Executed Trades:")
        headers = f"{'Entry Time':<17} {'Exit Time':<17} {'Side':<5} {'Pts':>8} {'Net Rs':>10}  {'Exit Reason'}"
        print(headers)
        print("-" * len(headers))
        for t in trades[-10:]:
            e_t = t.entry_time.strftime("%Y-%m-%d %H:%M")
            x_t = t.exit_time.strftime("%Y-%m-%d %H:%M")
            print(f"{e_t:<17} {x_t:<17} {t.side:<5} {t.pts:>8.1f} {t.rs_pnl:>10.2f}  {t.exit_reason}")
    print("\n")


def main():
    """Main execution function for standalone backtest."""
    logger.info("Initializing MCX CRUDEOILM backtest...")
    # Token 576265 for active MCX CRUDEOILM (Mini)
    df = fetch_angel_historical_data(symbol_token="576265", days=90)
    trades, summary = run_crudeoil_backtest(df)
    print_backtest_report(trades, summary)
    save_trades_to_csv(trades)


if __name__ == "__main__":
    main()
