"""Covered call ('buy stock/ETF, sell call every month') on NIFTY, 2010-2026 — MODELLED option prices.

Hold NIFTY (NIFTYBEES proxy, price index) all the time. Every ~21 sessions sell a 1-month call at
ATM, +2%, +3%, +5% out of the money (strike rounded to 50), held to expiry and settled in cash.
Premium: Black-Scholes with India VIX as volatility; OTM calls trade BELOW VIX (call skew), so IV is cut
by 1.5 vol points per 1% OTM (floored at 60% of VIX). Selling costs 1 point of spread + Rs 60 charges per
lot (65 qty), i.e. ~1.9 index points per trade. No real option prices exist here before Dec 2026, so treat
the results as a model. Stock covered calls need a full lot of shares (e.g. 500 RELIANCE ~ Rs 7L).

Reported per period: CAGR %, worst fall %, Sharpe, months the call was exercised (capped), and the
average monthly premium as % of NIFTY.

Usage:
  python trading/research/covered_call_lab.py
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HOLD, R = 21, 0.065
COST_PTS = 1.0 + 60 / 65


def load(name):
    n = pd.read_csv(PROJECT_ROOT / "data" / "index_daily" / f"{name}_1D.csv")
    n["date"] = pd.to_datetime(n["datetime"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
    return n.set_index("date")["close"]


def ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs_call(s, k, t, vol):
    d1 = (math.log(s / k) + (R + vol * vol / 2) * t) / (vol * math.sqrt(t))
    return s * ncdf(d1) - k * math.exp(-R * t) * ncdf(d1 - vol * math.sqrt(t))


def run(c: pd.Series, vix: pd.Series, otm: float | None) -> pd.Series:
    """Daily equity (starts at 1.0) of 1 unit NIFTY + short calls, rolled every HOLD sessions."""
    px, vx = c.values, vix.reindex(c.index).ffill().values
    eq = np.ones(len(c))
    val, i, exercised, prem = 1.0, 0, 0, []
    while i + HOLD < len(c):
        s0, s1 = px[i], px[i + HOLD]
        stock_ret = s1 / s0 - 1
        opt = 0.0
        if otm is not None:
            k = round(s0 * (1 + otm) / 50) * 50
            iv = max(vx[i] / 100 - 0.015 * otm * 100, 0.6 * vx[i] / 100)
            p = bs_call(s0, k, HOLD / 252, iv) - COST_PTS
            pay = max(s1 - k, 0)
            opt = (p - pay) / s0
            exercised += pay > 0
            prem.append(p / s0 * 100)
        for j in range(1, HOLD + 1):                  # mark daily (option P&L booked at expiry)
            eq[i + j] = val * (px[i + j] / s0) if j < HOLD else val * (1 + stock_ret + opt)
        val = eq[i + HOLD]
        i += HOLD
    s = pd.Series(eq[:i + 1], index=c.index[:i + 1])
    s.attrs.update(exercised=exercised, months=i // HOLD, prem=np.mean(prem) if prem else 0.0)
    return s


def metrics(e: pd.Series) -> dict:
    yrs = (e.index[-1] - e.index[0]).days / 365.25
    r = e.pct_change().dropna()
    return {"CAGR %": round(((e.iat[-1] / e.iat[0]) ** (1 / yrs) - 1) * 100, 1),
            "Worst fall %": round(((e / e.cummax()) - 1).min() * 100, 1),
            "Sharpe": round(r.mean() / r.std() * np.sqrt(252), 2)}


def main():
    pd.set_option("display.width", 200)
    c, vix = load("NIFTY"), load("INDIAVIX")
    for lab, s, e in (("2010-2026", "2010-01-01", "2026-12-31"), ("2010-2019", "2010-01-01", "2019-12-31"),
                      ("2020-2026", "2020-01-01", "2026-12-31"), ("2024-2026", "2024-01-01", "2026-12-31")):
        cc = c[(c.index >= s) & (c.index <= e)]
        rows = []
        for name, otm in (("BUY & HOLD", None), ("Sell ATM call", 0.0), ("Sell +2% call", 0.02),
                          ("Sell +3% call", 0.03), ("Sell +5% call", 0.05)):
            eq = run(cc, vix, otm)
            rows.append({"Strategy": name, **metrics(eq),
                         "Avg premium %/month": round(eq.attrs["prem"], 2),
                         "Capped months %": round(eq.attrs["exercised"] / max(eq.attrs["months"], 1) * 100) if otm is not None else ""})
        print(f"\nNIFTY {lab}")
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
