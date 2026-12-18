"""NIFTY Swing Trading Strategies — rule-based, backtested on 2010-2026 daily data.

Three strategies with different "edges", so they complement each other:

  S1  Trend Pullback (RSI-2)      Buy short, sharp dips inside a confirmed uptrend.
                                  Edge: NIFTY mean-reverts after 2-3 day sell-offs in bull phases.
  S2  Donchian Breakout Trend     Ride multi-week trends after a 55-day breakout, chandelier trail.
                                  Edge: trend persistence (the big moves make the money).
  S3  Squeeze Breakout + VIX      Trade the expansion that follows a Bollinger-band squeeze,
                                  only when India VIX confirms (falling fear for longs, rising for shorts).
                                  Edge: volatility clusters; quiet periods end in directional moves.

Execution model (EOD swing trader):
  - Signals computed on the daily CLOSE; orders filled at the NEXT day's OPEN.
  - Stops/exits evaluated on the close, executed next open (gaps are taken as they come).
  - Implementation = NIFTY ETF / futures with idle cash in a liquid fund, 1x notional:
    0.05% round-trip cost (brokerage, STT, exchange, slippage). Carry nets out (see CARRY_ANNUAL).
  - Trades are force-closed before holes in the data feed (2013, 2014, 2017).

Parameters are textbook values chosen BEFORE testing; nothing is optimised on this data.
In-sample 2010-2019, out-of-sample 2020-2026. A parameter-robustness grid is included.

Usage:
  python trading/research/nifty_swing_strategies.py
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.research.indicators import atr_wilder, rsi_wilder, supertrend

DATA_DIR = PROJECT_ROOT / "data" / "index_daily"
OUT_DIR = PROJECT_ROOT / "data" / "backtests" / "nifty_swing"

COST_ROUND_TRIP = 0.0005      # 0.05% of notional per round trip
# Futures carry (~5.5%/yr premium decay) is offset by interest earned on the idle cash that a
# futures trader keeps (only margin is posted). Net of the two, futures ~= the index, the same
# as holding a NIFTY ETF. So the fair model is index-equivalent with carry 0. Set >0 to test
# a futures account that leaves idle cash uninvested.
CARRY_ANNUAL = 0.0
LOT_SIZE = 65                 # current NIFTY lot, for Rs-per-lot illustration
IS_END = pd.Timestamp("2019-12-31")


# ─────────────────────────────── data ───────────────────────────────

def load_data() -> pd.DataFrame:
    n = pd.read_csv(DATA_DIR / "NIFTY_1D.csv", parse_dates=["datetime"])
    v = pd.read_csv(DATA_DIR / "INDIAVIX_1D.csv", parse_dates=["datetime"])
    for d in (n, v):
        d["date"] = d["datetime"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
    df = n[["date", "open", "high", "low", "close"]].merge(
        v[["date", "close"]].rename(columns={"close": "vix"}), on="date", how="left")
    df["vix"] = df["vix"].ffill()
    df = df.sort_values("date").reset_index(drop=True)
    # A feed hole = more than 5 calendar days between bars; the bar BEFORE it is the last of a block
    df["before_break"] = (df["date"].shift(-1) - df["date"]).dt.days > 5
    return df


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    c = df["close"]
    df["sma5"] = c.rolling(5).mean()
    df["sma20"] = c.rolling(20).mean()
    df["sma50"] = c.rolling(50).mean()
    df["sma200"] = c.rolling(200).mean()
    df["rsi2"] = rsi_wilder(c, 2)
    df["atr"] = atr_wilder(df["high"], df["low"], c, 14)
    std20 = c.rolling(20).std()
    df["bb_up"] = df["sma20"] + 2 * std20
    df["bb_dn"] = df["sma20"] - 2 * std20
    df["bbw"] = (df["bb_up"] - df["bb_dn"]) / df["sma20"]
    df["vix_sma50"] = df["vix"].rolling(50).mean()
    for span in (10, 20, 30, 50, 100, 200):
        df[f"ema{span}"] = c.ewm(span=span, adjust=False).mean()
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    df["ibs"] = ((c - df["low"]) / rng).fillna(0.5)
    # Turn-of-month counters
    ym = df["date"].dt.to_period("M")
    df["trading_day_of_month"] = df.groupby(ym).cumcount() + 1
    df["days_to_month_end"] = df.groupby(ym).cumcount(ascending=False) + 1
    # Weekly Supertrend, known only after the week's last session closes
    wk = df.set_index("date")[["open", "high", "low", "close"]].resample("W-FRI").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    for p_, m_ in ((7, 2.0), (7, 3.0), (10, 2.0), (10, 3.0), (14, 2.0), (14, 3.0)):
        _, wdir = supertrend(wk["high"], wk["low"], wk["close"], p_, m_)
        wdir = pd.Series(np.asarray(wdir), index=wk.index)
        # Each session uses the PREVIOUS completed week's direction (no look-ahead)
        week_end = df["date"].dt.to_period("W-FRI").dt.end_time.dt.normalize()
        prev_week = wdir.shift(1).reindex(week_end.values, method="ffill").values
        df[f"wst_{p_}_{m_}"] = prev_week
    return df


# ─────────────────────────────── strategies ───────────────────────────────
# A strategy is a function (df, i, pos) -> action, called on each bar's CLOSE.
#   pos is None when flat, else dict(side, entry_i, entry_px, peak, trough, ...)
#   returns +1/-1 to enter long/short, "exit" to close, or None.

def make_s1_rsi2_pullback(rsi_entry: float = 10, max_hold: int = 10, stop_atr: float = 3.0):
    def rule(df, i, pos):
        r = df.iloc[i]
        if pos is None:
            uptrend = r["close"] > r["sma200"] and r["sma50"] > r["sma200"]
            return 1 if uptrend and r["rsi2"] < rsi_entry else None
        held = i - pos["entry_i"]
        if r["close"] > r["sma5"] or held >= max_hold or r["close"] < pos["entry_px"] - stop_atr * pos["entry_atr"]:
            return "exit"
        return None
    return rule


def make_s2_donchian(entry_n: int = 55, trail_atr: float = 3.0, allow_short: bool = True):
    def rule(df, i, pos):
        r = df.iloc[i]
        if pos is None:
            if i < entry_n:
                return None
            hi = df["high"].iloc[i - entry_n:i].max()
            lo = df["low"].iloc[i - entry_n:i].min()
            if r["close"] > hi and r["close"] > r["sma200"]:
                return 1
            if allow_short and r["close"] < lo and r["close"] < r["sma200"]:
                return -1
            return None
        # Chandelier trail on closes
        if pos["side"] == 1 and r["close"] < pos["peak"] - trail_atr * r["atr"]:
            return "exit"
        if pos["side"] == -1 and r["close"] > pos["trough"] + trail_atr * r["atr"]:
            return "exit"
        return None
    return rule


def make_s3_squeeze_vix(pct: float = 0.20, lookback: int = 126, recent: int = 5,
                        stop_atr: float = 2.5, max_hold: int = 30):
    def rule(df, i, pos):
        r = df.iloc[i]
        if pos is None:
            if i < lookback + recent:
                return None
            bbw = df["bbw"]
            thresh = bbw.iloc[i - lookback:i].quantile(pct)
            squeezed = (bbw.iloc[i - recent:i] <= thresh).any()
            if not squeezed or pd.isna(r["vix_sma50"]):
                return None
            if r["close"] > r["bb_up"] and r["vix"] < r["vix_sma50"]:
                return 1
            if r["close"] < r["bb_dn"] and r["vix"] > r["vix_sma50"]:
                return -1
            return None
        held = i - pos["entry_i"]
        s = pos["side"]
        if s * (r["close"] - r["sma20"]) < 0:                      # back through the mid-band
            return "exit"
        if s * (r["close"] - pos["entry_px"]) < -stop_atr * pos["entry_atr"] or held >= max_hold:
            return "exit"
        return None
    return rule


def make_s4_dma200(band: float = 0.01):
    """Time-series trend filter: hold NIFTY while above its 200-DMA (with a band to cut whipsaw)."""
    def rule(df, i, pos):
        r = df.iloc[i]
        if pos is None:
            return 1 if r["close"] > r["sma200"] * (1 + band) else None
        return "exit" if r["close"] < r["sma200"] * (1 - band) else None
    return rule


def make_s5_ema_cross(fast: int = 20, slow: int = 50):
    """Swing trend: long while EMA-fast > EMA-slow (entry on the cross, exit on the cross back)."""
    f, sl = f"ema{fast}", f"ema{slow}"
    def rule(df, i, pos):
        if pos is None:
            return 1 if df[f].iat[i] > df[sl].iat[i] and df[f].iat[i - 1] <= df[sl].iat[i - 1] else None
        return "exit" if df[f].iat[i] < df[sl].iat[i] else None
    return rule


def make_s6_ibs(ibs_max: float = 0.2, max_hold: int = 5):
    """Internal Bar Strength mean reversion: weak close (bottom 20% of the day's range) in an uptrend."""
    def rule(df, i, pos):
        r = df.iloc[i]
        if pos is None:
            return 1 if r["close"] > r["sma200"] and r["ibs"] < ibs_max else None
        if r["close"] > df["high"].iat[i - 1] or i - pos["entry_i"] >= max_hold:
            return "exit"
        return None
    return rule


def make_s7_weekly_supertrend(period: int = 10, mult: float = 3.0):
    """Weekly Supertrend swing: long while the completed weekly Supertrend is bullish."""
    col = f"wst_{period}_{mult}"
    def rule(df, i, pos):
        d = df[col].iat[i]
        if pos is None:
            return 1 if d == 1 else None
        return "exit" if d == -1 else None
    return rule


def make_s8_turn_of_month(before: int = 3, after: int = 3):
    """Turn-of-month: long over the last `before` and first `after` trading days of each month."""
    def rule(df, i, pos):
        # decide on close i for the NEXT session (i+1)
        if i + 1 >= len(df):
            return None
        nxt_from_end = df["days_to_month_end"].iat[i + 1]    # 1 = last trading day
        nxt_into = df["trading_day_of_month"].iat[i + 1]     # 1 = first trading day
        in_window = nxt_from_end <= before or nxt_into <= after
        if pos is None:
            return 1 if in_window else None
        return None if in_window else "exit"
    return rule


STRATEGIES: Dict[str, Callable] = {
    "S1 Trend Pullback (RSI-2)": make_s1_rsi2_pullback(),
    "S2 Donchian Breakout (long)": make_s2_donchian(allow_short=False),
    "S3 Squeeze Breakout + VIX (long)": make_s3_squeeze_vix(),
    "S4 200-DMA Trend Filter": make_s4_dma200(),
    "S5 EMA 20/50 Swing": make_s5_ema_cross(),
    "S6 IBS Mean Reversion": make_s6_ibs(),
    "S7 Weekly Supertrend": make_s7_weekly_supertrend(),
    "S8 Turn-of-Month": make_s8_turn_of_month(),
}

# Variants around the textbook values, for the robustness test
GRIDS: Dict[str, List[Callable]] = {
    "S1 Trend Pullback (RSI-2)": [make_s1_rsi2_pullback(e, h, s) for e in (5, 10, 15) for h in (5, 10) for s in (2.0, 3.0)],
    "S2 Donchian Breakout (long)": [make_s2_donchian(n, t, False) for n in (40, 55, 70) for t in (2.5, 3.0, 4.0)],
    "S3 Squeeze Breakout + VIX (long)": [make_s3_squeeze_vix(p, lb, 5, sa) for p in (0.15, 0.20, 0.30) for lb in (100, 150) for sa in (2.0, 3.0)],
    "S4 200-DMA Trend Filter": [make_s4_dma200(b) for b in (0.0, 0.005, 0.01, 0.02, 0.03)],
    "S5 EMA 20/50 Swing": [make_s5_ema_cross(f, s) for f, s in ((10, 30), (10, 50), (20, 50), (20, 100), (30, 100), (50, 200))],
    "S6 IBS Mean Reversion": [make_s6_ibs(m, h) for m in (0.1, 0.2, 0.3) for h in (3, 5, 8)],
    "S7 Weekly Supertrend": [make_s7_weekly_supertrend(p, m) for p in (7, 10, 14) for m in (2.0, 3.0)],
    "S8 Turn-of-Month": [make_s8_turn_of_month(b, a) for b in (2, 3, 4) for a in (2, 3, 4)],
}


# ─────────────────────────────── engine ───────────────────────────────

@dataclass
class Trade:
    strategy: str
    side: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_px: float
    exit_px: float
    days: int
    ret_pct: float          # net of costs and carry, % of notional
    pts: float              # gross index points
    rs_per_lot: float       # net Rs for 1 lot at today's lot size
    exit_reason: str


def backtest(df: pd.DataFrame, rule: Callable, name: str, warmup: int = 200):
    """Returns (trades, daily_returns Series indexed by date)."""
    o, c = df["open"].values, df["close"].values
    n = len(df)
    daily = np.zeros(n)
    carry_d = CARRY_ANNUAL / 252
    trades: List[Trade] = []
    pos: Optional[dict] = None
    pending: Optional[object] = None   # action decided on close i-1, executed at open i

    def close_trade(i: int, px: float, reason: str):
        nonlocal pos
        s = pos["side"]
        gross = s * (px / pos["entry_px"] - 1)
        days = i - pos["entry_i"]
        net = gross - COST_ROUND_TRIP - s * carry_d * days
        trades.append(Trade(name, "LONG" if s == 1 else "SHORT", df["date"].iat[pos["entry_i"]], df["date"].iat[i],
                            round(pos["entry_px"], 2), round(px, 2), days, round(net * 100, 3),
                            round(s * (px - pos["entry_px"]), 2), round(net * pos["entry_px"] * LOT_SIZE, 0), reason))
        pos = None

    for i in range(warmup, n):
        # 1) execute yesterday's decision at today's open
        if pending is not None:
            if pending == "exit" and pos is not None:
                s = pos["side"]
                daily[i] += s * (o[i] / c[i - 1] - 1) - COST_ROUND_TRIP / 2
                close_trade(i, o[i], pos.pop("reason", "Signal"))
                pending = None
            elif pending in (1, -1) and pos is None:
                s = pending
                pos = dict(side=s, entry_i=i, entry_px=o[i], entry_atr=df["atr"].iat[i - 1],
                           peak=c[i], trough=c[i])
                daily[i] += s * (c[i] / o[i] - 1) - COST_ROUND_TRIP / 2 - s * carry_d
                pending = None
                # fall through to evaluate exit rules on today's close
            else:
                pending = None
        elif pos is not None and i > pos["entry_i"]:
            daily[i] += pos["side"] * (c[i] / c[i - 1] - 1) - pos["side"] * carry_d

        if pos is not None and i > pos["entry_i"]:
            pos["peak"] = max(pos["peak"], c[i])
            pos["trough"] = min(pos["trough"], c[i])

        # 2) data-feed hole ahead: flatten at this close
        if pos is not None and df["before_break"].iat[i]:
            daily[i] -= COST_ROUND_TRIP / 2
            close_trade(i, c[i], "Data gap flat")
            continue
        if df["before_break"].iat[i]:
            continue

        # 3) decide on today's close
        act = rule(df, i, pos)
        if act == "exit" and pos is not None:
            pending = "exit"
        elif act in (1, -1) and pos is None and i + 1 < n:
            pending = act

    if pos is not None:
        close_trade(n - 1, c[n - 1], "Open at end")
    return trades, pd.Series(daily, index=df["date"])


# ─────────────────────────────── metrics ───────────────────────────────

def perf(trades: List[Trade], daily: pd.Series) -> dict:
    tr = pd.DataFrame([asdict(t) for t in trades])
    eq = (1 + daily).cumprod()
    years = (daily.index[-1] - daily.index[0]).days / 365.25
    cagr = eq.iloc[-1] ** (1 / years) - 1 if years > 0 else 0
    dd = (eq / eq.cummax() - 1).min()
    sharpe = daily.mean() / daily.std() * np.sqrt(252) if daily.std() > 0 else 0
    if tr.empty:
        return dict(Trades=0)
    r = tr["ret_pct"]
    pf = r[r > 0].sum() / -r[r <= 0].sum() if (r <= 0).any() else float("inf")
    return {
        "Trades": len(tr), "Win%": round((r > 0).mean() * 100, 1), "Avg trade %": round(r.mean(), 2),
        "PF": round(pf, 2), "Avg days": round(tr["days"].mean(), 1),
        "In market %": round((daily != 0).mean() * 100, 1),
        "CAGR %": round(cagr * 100, 1), "Max DD %": round(dd * 100, 1), "Sharpe": round(sharpe, 2),
        "Rs/lot total": int(tr["rs_per_lot"].sum()),
    }


def split_perf(trades: List[Trade], daily: pd.Series, start=None, end=None) -> dict:
    d = daily.loc[start:end]
    t = [x for x in trades if (start is None or x.entry_date >= pd.Timestamp(start)) and (end is None or x.entry_date <= pd.Timestamp(end))]
    return perf(t, d)


def buy_and_hold(df: pd.DataFrame, start_i: int = 200) -> pd.Series:
    r = df["close"].pct_change().fillna(0)
    r.iloc[:start_i] = 0
    return pd.Series(r.values, index=df["date"])


# ─────────────────────────────── selection workflow ───────────────────────────────
# Rules fixed BEFORE looking at 2020-2026. A strategy is selected only if, on 2010-2019:
SELECT = dict(min_pf=1.15, min_sharpe=0.30, min_trades=30, min_robust=0.60)


def evaluate_all(df: pd.DataFrame):
    rows, dailies, all_tr = [], {}, []
    for name, rule in STRATEGIES.items():
        tr, d = backtest(df, rule, name)
        all_tr += tr
        dailies[name] = d
        is_p = split_perf(tr, d, None, IS_END)
        oos_p = split_perf(tr, d, IS_END + pd.Timedelta(days=1), None)
        # robustness on the in-sample period only
        prof = []
        for v in GRIDS[name]:
            tv, dv = backtest(df, v, name)
            pv = split_perf(tv, dv, None, IS_END)
            prof.append(pv.get("PF", 0) > 1.0)
        robust = float(np.mean(prof))
        selected = (is_p.get("PF", 0) >= SELECT["min_pf"] and is_p.get("Sharpe", 0) >= SELECT["min_sharpe"]
                    and is_p.get("Trades", 0) >= SELECT["min_trades"] and robust >= SELECT["min_robust"])
        rows.append({"Strategy": name,
                     "IS Trades": is_p.get("Trades", 0), "IS Win%": is_p.get("Win%"), "IS PF": is_p.get("PF"),
                     "IS CAGR%": is_p.get("CAGR %"), "IS MaxDD%": is_p.get("Max DD %"), "IS Sharpe": is_p.get("Sharpe"),
                     "IS Robust%": round(robust * 100), "SELECTED": "YES" if selected else "-",
                     "OOS Trades": oos_p.get("Trades", 0), "OOS Win%": oos_p.get("Win%"), "OOS PF": oos_p.get("PF"),
                     "OOS CAGR%": oos_p.get("CAGR %"), "OOS MaxDD%": oos_p.get("Max DD %"), "OOS Sharpe": oos_p.get("Sharpe"),
                     "In mkt%": oos_p.get("In market %"), "Avg days": oos_p.get("Avg days")})
    return pd.DataFrame(rows), dailies, all_tr


def series_stats(d: pd.Series) -> dict:
    eq = (1 + d).cumprod()
    yrs = (d.index[-1] - d.index[0]).days / 365.25
    return {"CAGR %": round((eq.iloc[-1] ** (1 / yrs) - 1) * 100, 1), "Max DD %": round((eq / eq.cummax() - 1).min() * 100, 1),
            "Sharpe": round(d.mean() / d.std() * np.sqrt(252), 2) if d.std() > 0 else 0.0,
            "In market %": round((d != 0).mean() * 100, 1)}


def main():
    df = add_indicators(load_data())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)

    table, dailies, all_tr = evaluate_all(df)
    start = df["date"].iat[200]
    bh = buy_and_hold(df)
    sel = table.loc[table["SELECTED"] == "YES", "Strategy"].tolist()

    print("\n" + "=" * 150)
    print("  NIFTY SWING STRATEGY LAB — select on 2010-2019 ONLY, then judge on unseen 2020-2026")
    print(f"  Selection rules (fixed in advance): IS PF >= {SELECT['min_pf']}, IS Sharpe >= {SELECT['min_sharpe']}, "
          f">= {SELECT['min_trades']} IS trades, >= {int(SELECT['min_robust']*100)}% of parameter variants profitable in IS")
    print("=" * 150)
    print(table.to_string(index=False))

    rows = []
    for label, s, e in (("IS 2010-19", start, IS_END), ("OOS 2020-26", IS_END + pd.Timedelta(days=1), None)):
        rows.append({"Series": "Buy & Hold NIFTY", "Period": label, **series_stats(bh.loc[s:e])})
        if sel:
            port = sum(dailies[n] for n in sel) / len(sel)
            rows.append({"Series": f"Portfolio of selected ({len(sel)}, equal weight)", "Period": label, **series_stats(port.loc[s:e])})
    print("\n  Benchmark vs portfolio of the selected strategies:")
    print(pd.DataFrame(rows).to_string(index=False))

    if sel:
        yr = pd.DataFrame({n: dailies[n] for n in sel})
        yr["Portfolio"] = yr.mean(axis=1)
        yr["Buy&Hold"] = bh
        yr = yr.loc[yr.index >= start]
        print("\n  Calendar-year returns % (selected strategies, 1x notional):")
        print((((1 + yr).groupby(yr.index.year).prod() - 1) * 100).round(1).to_string())
        print("\n  Correlation of daily returns (selected):")
        print(pd.DataFrame({n: dailies[n] for n in sel}).corr().round(2).to_string())

    trades = pd.DataFrame([asdict(t) for t in all_tr])
    trades.to_csv(OUT_DIR / "trades.csv", index=False)
    table.to_csv(OUT_DIR / "strategy_lab.csv", index=False)
    pd.DataFrame(dailies).assign(buy_hold=bh).to_csv(OUT_DIR / "daily_returns.csv")
    print(f"\n  Files: {OUT_DIR}")


if __name__ == "__main__":
    main()
