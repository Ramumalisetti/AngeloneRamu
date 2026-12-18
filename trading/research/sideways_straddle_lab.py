"""Can we tell at 09:30 that NIFTY will be SIDEWAYS today, and does an intraday short straddle then pay?

Data: NIFTY 15-minute candles (Angel One) + India VIX daily close. Option prices are MODELLED
(Black-Scholes, IV = previous day's VIX close, same IV at exit) — real intraday option prices are not
available, so treat P&L as a model.

Trade: sell the ATM (nearest 50) call + put at 09:30, buy back at 15:15 (or at a stop when the straddle's
value at a 15-minute close reaches 1.3x the credit). Time to expiry on a TRADING clock (each session = 1/252 year) to the next weekly
expiry (Thursday until Aug 2025, Tuesday after). Costs ~3.5 index points per straddle round trip (spread + charges).
P&L shown in Rs per lot of 65.

'Sideways' = NIFTY's 15:15 price within +-0.4% of the 09:30 price.

Filters known at 09:30 (each compared with ALL days):
  NR7          yesterday's range was the smallest of the last 7 days
  INSIDE       yesterday was an inside day
  LOW_VIX      VIX (prev close) below its 20-day average
  SMALL_GAP    |open - prev close| <= 0.25%
  SMALL_OR     first 15-minute range <= 0.25%
  EXPIRY       today is a weekly expiry day
  NR7+SMALL_OR, SMALL_GAP+SMALL_OR (combos)
Split 2016-20 / 2021-26.

Usage:
  python trading/research/sideways_straddle_lab.py
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
R, LOT, COST_PTS, STOP = 0.065, 65, 3.5, 1.3
SPLIT = pd.Timestamp("2020-12-31")


def ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def straddle(s, k, t, vol):
    t = max(t, 1 / (365 * 24 * 12))
    d1 = (math.log(s / k) + (R + vol * vol / 2) * t) / (vol * math.sqrt(t))
    d2 = d1 - vol * math.sqrt(t)
    call = s * ncdf(d1) - k * math.exp(-R * t) * ncdf(d2)
    put = k * math.exp(-R * t) * ncdf(-d2) - s * ncdf(-d1)
    return call + put


def next_expiry(d: pd.Timestamp) -> pd.Timestamp:
    wd = 3 if d < pd.Timestamp("2025-09-01") else 1
    return d + pd.Timedelta(days=(wd - d.weekday()) % 7)


def load():
    b = pd.read_csv(PROJECT_ROOT / "data" / "index_intraday" / "NIFTY_15m.csv")
    b["datetime"] = pd.to_datetime(b["datetime"])
    if b["datetime"].dt.tz is not None:
        b["datetime"] = b["datetime"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    b["date"] = b["datetime"].dt.normalize()
    b["tm"] = b["datetime"].dt.strftime("%H:%M")
    v = pd.read_csv(PROJECT_ROOT / "data" / "index_daily" / "INDIAVIX_1D.csv")
    v["date"] = pd.to_datetime(v["datetime"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
    return b, v.set_index("date")["close"]


def main():
    pd.set_option("display.width", 220)
    bars, vix = load()
    days = []
    for d, g in bars.groupby("date"):
        g = g.set_index("tm")
        if "09:15" not in g.index or "15:00" not in g.index:
            continue
        days.append({"date": d, "open": g.at["09:15", "open"], "high": g["high"].max(), "low": g["low"].min(),
                     "or_hi": g.at["09:15", "high"], "or_lo": g.at["09:15", "low"],
                     "s0": g.at["09:15", "close"], "s1": g.at["15:00", "close"],
                     "path": g.loc["09:30":"15:00", "close"].values})
    D = pd.DataFrame(days).sort_values("date").reset_index(drop=True)
    D["prev_close"] = D["s1"].shift(1)          # 15:15 proxy for prev close (true close not in 15m set)
    rng = D["high"] - D["low"]
    D["NR7"] = (rng.shift(1) <= rng.rolling(7).min().shift(1))
    D["INSIDE"] = (D["high"].shift(1) <= D["high"].shift(2)) & (D["low"].shift(1) >= D["low"].shift(2))
    vx = vix.reindex(D["date"]).ffill()
    D["vix_prev"] = vx.shift(1).values
    D["LOW_VIX"] = D["vix_prev"] < pd.Series(D["vix_prev"]).rolling(20).mean()
    D["SMALL_GAP"] = (D["open"] / D["prev_close"] - 1).abs() <= 0.0025
    D["SMALL_OR"] = (D["or_hi"] / D["or_lo"] - 1) <= 0.0025
    D["EXPIRY"] = D["date"].apply(lambda d: next_expiry(d) == d)
    D["NR7+SMALL_OR"] = D["NR7"] & D["SMALL_OR"]
    D["SMALL_GAP+SMALL_OR"] = D["SMALL_GAP"] & D["SMALL_OR"]
    D["ALL"] = True
    D = D.dropna(subset=["vix_prev", "prev_close"]).reset_index(drop=True)

    pnl, pnl_stop, side = [], [], []
    for _, r in D.iterrows():
        s0, vol = r["s0"], r["vix_prev"] / 100
        k = round(s0 / 50) * 50
        exp_d = next_expiry(r["date"])
        full = np.busday_count(r["date"].date() + pd.Timedelta(days=1), exp_d.date() + pd.Timedelta(days=1))
        t0 = (full + 6.0 / 6.25) / 252          # trading-time clock: a session = 1/252 year
        t1 = (full + 0.25 / 6.25) / 252
        c0 = straddle(s0, k, t0, vol)
        c1 = straddle(r["s1"], k, t1, vol)
        pnl.append((c0 - c1 - COST_PTS) * LOT)
        exit_v = c1
        path = r["path"]
        for j, px in enumerate(path):
            tj = t0 - (j + 1) * 0.25 / 6.25 / 252
            v = straddle(px, k, max(tj, t1), vol)
            if v >= STOP * c0:
                exit_v = v
                break
        pnl_stop.append((c0 - exit_v - COST_PTS) * LOT)
        side.append(abs(r["s1"] / s0 - 1) <= 0.004)
    D["pnl"], D["pnl_stop"], D["sideways"] = pnl, pnl_stop, side

    rows = []
    for per, m in (("2016-20", D["date"] <= SPLIT), ("2021-26", D["date"] > SPLIT)):
        base = D[m]
        for f in ["ALL", "NR7", "INSIDE", "LOW_VIX", "SMALL_GAP", "SMALL_OR", "EXPIRY", "NR7+SMALL_OR", "SMALL_GAP+SMALL_OR"]:
            x = base[base[f]]
            if len(x) < 15:
                continue
            rows.append({"Period": per, "Filter": f, "Days": len(x),
                         "Sideways %": round(x["sideways"].mean() * 100),
                         "Avg Rs/lot": round(x["pnl"].mean()), "Win %": round((x["pnl"] > 0).mean() * 100),
                         "Worst Rs": round(x["pnl"].min()),
                         "With 1.3x stop avg": round(x["pnl_stop"].mean()),
                         "Stop worst": round(x["pnl_stop"].min()),
                         "Yearly Rs (stop)": round(x["pnl_stop"].sum() / max((x["date"].iat[-1] - x["date"].iat[0]).days / 365.25, 0.1))})
    out = pd.DataFrame(rows)
    out.to_csv(PROJECT_ROOT / "data" / "backtests" / "sideways_straddle.csv", index=False)
    print(f"NIFTY intraday short straddle 09:30 -> 15:15 (MODELLED, Rs per lot {LOT}); {D['date'].min():%Y-%m-%d} to {D['date'].max():%Y-%m-%d}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
