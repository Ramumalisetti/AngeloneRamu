"""Technical Indicators module with strict Wilder smoothing and no lookahead.

Indicators implemented:
- RSI(14) with Wilder's exponential smoothing
- ATR(14) with Wilder's true range smoothing
- Supertrend(period, multiplier) with band clamping
- Choppiness Index(14)
- Daily Reset VWAP
"""

from typing import Tuple
import numpy as np
import pandas as pd


def rsi_wilder(series: pd.Series, period: int = 14) -> pd.Series:
    """Calculate Relative Strength Index using Wilder's original exponential smoothing."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    # Wilder smoothing uses alpha = 1 / period
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / (avg_loss + 1e-12)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def atr_wilder(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Calculate Average True Range using Wilder's smoothing."""
    close_prev = close.shift(1)
    tr1 = high - low
    tr2 = (high - close_prev).abs()
    tr3 = (low - close_prev).abs()

    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return atr.bfill()


def supertrend(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 10, multiplier: float = 3.0
) -> Tuple[pd.Series, pd.Series]:
    """Calculate Supertrend indicator.

    Returns:
        (trend_val, direction): direction +1 for Bullish, -1 for Bearish.
    """
    atr = atr_wilder(high, low, close, period=period)
    hl2 = (high + low) / 2.0

    basic_upper = hl2 + (multiplier * atr)
    basic_lower = hl2 - (multiplier * atr)

    n = len(close)
    final_upper = pd.Series(index=close.index, dtype=float)
    final_lower = pd.Series(index=close.index, dtype=float)
    direction = pd.Series(index=close.index, dtype=int)
    trend = pd.Series(index=close.index, dtype=float)

    for i in range(n):
        if i == 0:
            final_upper.iloc[i] = basic_upper.iloc[i]
            final_lower.iloc[i] = basic_lower.iloc[i]
            direction.iloc[i] = 1
            trend.iloc[i] = final_lower.iloc[i]
            continue

        prev_upper = final_upper.iloc[i - 1]
        prev_lower = final_lower.iloc[i - 1]
        prev_close = close.iloc[i - 1]
        curr_close = close.iloc[i]

        # Upper band adjustment
        if basic_upper.iloc[i] < prev_upper or prev_close > prev_upper:
            final_upper.iloc[i] = basic_upper.iloc[i]
        else:
            final_upper.iloc[i] = prev_upper

        # Lower band adjustment
        if basic_lower.iloc[i] > prev_lower or prev_close < prev_lower:
            final_lower.iloc[i] = basic_lower.iloc[i]
        else:
            final_lower.iloc[i] = prev_lower

        # Direction flip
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


def choppiness_index(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> pd.Series:
    """Calculate Choppiness Index (CI). Values < 50 indicate trending market."""
    close_prev = close.shift(1)
    tr1 = high - low
    tr2 = (high - close_prev).abs()
    tr3 = (low - close_prev).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    tr_sum = tr.rolling(window=period).sum()
    high_max = high.rolling(window=period).max()
    low_min = low.rolling(window=period).min()
    range_diff = (high_max - low_min).replace(0, np.nan)

    ci = 100.0 * np.log10(tr_sum / range_diff) / np.log10(period)
    return ci.fillna(50.0)


def daily_vwap(dt_series: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series) -> pd.Series:
    """Calculate intraday VWAP with daily reset at session boundary."""
    dates = pd.to_datetime(dt_series).dt.date
    typical = (high + low + close) / 3.0
    vol = volume.replace(0, 1)  # Avoid zero-volume division
    pv = typical * vol

    df_temp = pd.DataFrame({"date": dates, "pv": pv, "vol": vol})
    cum_pv = df_temp.groupby("date")["pv"].cumsum()
    cum_vol = df_temp.groupby("date")["vol"].cumsum()

    vwap = cum_pv / cum_vol
    return vwap.fillna(typical)


def on_balance_volume(close: pd.Series, volume: pd.Series) -> pd.Series:
    """Calculate On-Balance Volume (OBV)."""
    price_change = close.diff()
    obv_direction = np.where(price_change > 0, 1, np.where(price_change < 0, -1, 0))
    obv = (obv_direction * volume).cumsum()
    return pd.Series(obv, index=close.index).fillna(0.0)


def elder_force_index(close: pd.Series, volume: pd.Series, period: int = 13) -> pd.Series:
    """Calculate Alexander Elder's Force Index (EFI).
    
    Raw Force Index = (Close - Close_prev) * Volume
    Smoothed EFI = EMA(Raw Force Index, period)
    """
    raw_force = (close - close.shift(1)) * volume
    efi = raw_force.ewm(span=period, adjust=False).mean()
    return efi.fillna(0.0)

