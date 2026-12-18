"""Option playbook lab — which spread to use in which market condition (NIFTY weekly, 2010-2026).

Premiums are MODELLED (same caveats as option_selling_lab.py): India VIX as implied volatility,
Black-Scholes, no skew, hold to expiry, 2% of premium per leg as costs. Treat results as RELATIVE
comparisons between playbooks, not as exact rupee forecasts.

Every 5 sessions a position is opened at the close and held 5 sessions (weekly-style). 1-sigma
expected move em = spot x VIX x sqrt(5/252). Structures:
  CONDOR       short ±1σ, long ±2σ
  PUT_CREDIT   short spot-1σ put, long spot-2σ put       (bullish / neutral)
  CALL_CREDIT  short spot+1σ call, long spot+2σ call     (bearish / neutral)
  BULL_DEBIT   long ATM call, short spot+1σ call
  BEAR_DEBIT   long ATM put,  short spot-1σ put
Playbooks:
  P1 Always condor
  P2 Trend credit:   close > 20-EMA -> PUT_CREDIT else CALL_CREDIT
  P3 Trend debit:    close > 20-EMA -> BULL_DEBIT else BEAR_DEBIT
  P4 Aroon credit:   Aroon-Up > Aroon-Down -> PUT_CREDIT else CALL_CREDIT
  P5 Trend credit, but skip weeks with VIX >= 1.15x its 50-day avg or a >= 1.5% NIFTY day
  P6 Against trend (sanity): close > 20-EMA -> CALL_CREDIT else PUT_CREDIT
Split 2010-2019 vs 2020-2026. P&L in Rs per NIFTY lot (65).

Usage:
  python trading/research/option_playbook_lab.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import trading.research.nifty_swing_strategies as ns
import trading.research.nifty_ai_lab as lab
from trading.research.option_selling_lab import bs

LOT, H, COST = 65, 5, 0.02
OUT = PROJECT_ROOT / "data" / "backtests" / "option_playbook"


def structure(kind, s0, sT, vol, t):
    em = s0 * vol * math.sqrt(t)
    legs = {
        "CONDOR": [(s0 + em, True, -1), (s0 - em, False, -1), (s0 + 2 * em, True, 1), (s0 - 2 * em, False, 1)],
        "PUT_CREDIT": [(s0 - em, False, -1), (s0 - 2 * em, False, 1)],
        "CALL_CREDIT": [(s0 + em, True, -1), (s0 + 2 * em, True, 1)],
        "BULL_DEBIT": [(s0, True, 1), (s0 + em, True, -1)],
        "BEAR_DEBIT": [(s0, False, 1), (s0 - em, False, -1)],
    }[kind]
    pnl = absprem = 0.0
    for k, call, q in legs:
        p = bs(s0, k, t, vol, call)
        pay = max(0.0, (sT - k) if call else (k - sT))
        pnl += q * (pay - p)          # long (q=+1): payoff - premium; short (q=-1): premium - payoff
        absprem += p
    return (pnl - COST * absprem) * LOT


def main():
    df = lab.add_trend_indicators(ns.add_indicators(ns.load_data())).reset_index(drop=True)
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ret1"] = df["close"].pct_change()
    df["vix_ratio"] = df["vix"] / df["vix_sma50"]
    t = H / 252
    rows = []
    i = 200
    while i + H < len(df):
        if df["before_break"].iloc[i:i + H].any() or pd.isna(df["vix"].iat[i]) or df["vix"].iat[i] <= 0:
            i += H; continue
        r = df.iloc[i]
        s0, sT, vol = r["close"], df["close"].iat[i + H], r["vix"] / 100
        up = r["close"] > r["ema20"]
        aroon_up = r["aroon_up"] > r["aroon_dn"]
        hot = (r["vix_ratio"] >= 1.15) or (abs(r["ret1"]) >= 0.015)
        res = {k: structure(k, s0, sT, vol, t) for k in ("CONDOR", "PUT_CREDIT", "CALL_CREDIT", "BULL_DEBIT", "BEAR_DEBIT")}
        rows.append({"date": r["date"],
                     "P1 Always condor": res["CONDOR"],
                     "P2 Trend credit (20-EMA)": res["PUT_CREDIT"] if up else res["CALL_CREDIT"],
                     "P3 Trend debit (20-EMA)": res["BULL_DEBIT"] if up else res["BEAR_DEBIT"],
                     "P4 Aroon credit": res["PUT_CREDIT"] if aroon_up else res["CALL_CREDIT"],
                     "P5 Trend credit, skip hot weeks": np.nan if hot else (res["PUT_CREDIT"] if up else res["CALL_CREDIT"]),
                     "P6 Against trend (sanity)": res["CALL_CREDIT"] if up else res["PUT_CREDIT"],
                     "up": up})
        i += H
    R = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    R.to_csv(OUT / "weekly_pnl.csv", index=False)
    cols = [c for c in R.columns if c.startswith("P")]
    out = []
    for lab_, s, e in (("2010-19", "2010-01-01", "2019-12-31"), ("2020-26", "2020-01-01", "2026-12-31")):
        x = R[(R["date"] >= s) & (R["date"] <= e)]
        yrs = (x["date"].max() - x["date"].min()).days / 365.25
        for c in cols:
            p = x[c].dropna()
            eq = p.cumsum()
            dd = (eq.cummax().clip(lower=0) - eq).max()
            out.append({"Period": lab_, "Playbook": c, "Weeks": len(p), "Win%": round((p > 0).mean() * 100, 1),
                        "Avg Rs/week": int(p.mean()), "Rs/yr per lot": int(p.sum() / yrs), "Worst week Rs": int(p.min()),
                        "Max DD Rs": int(dd)})
    pd.set_option("display.width", 220)
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    main()
