"""Option-selling lab: does selling NIFTY options pay — especially when IV is high or after a big move?

No historical option prices exist in this repo, so premiums are MODELLED:
  - India VIX (30-day implied vol of NIFTY options) is used as the implied volatility.
  - Premiums are Black-Scholes prices (r = 6.5%, no dividend) at the entry close.
  - Positions are held to expiry; payoff is computed from the actual NIFTY close at expiry.
  - Costs: 2% of premium collected per leg round trip (bid-ask + brokerage + STT) — options are
    expensive to trade, so this is deliberately not small.
Limitations (they matter): VIX is a 30-day IV — weekly options often carry a different IV; there is no
volatility skew (OTM puts really cost more than this model says); no intraday stop or margin calls are
modelled; hold-to-expiry ignores the mark-to-market pain in between.

Structures (sold at the close, notional = 1 x NIFTY):
  STRADDLE   short ATM call + ATM put
  STRANGLE   short calls/puts 1 expected-move (1 sigma) away
  CONDOR     STRANGLE + long wings 2 sigma away (defined risk)

Horizons: 5 sessions (weekly-style) and 20 sessions (monthly-style); entries do not overlap.

Conditions:
  ALL            every entry
  HIGH IV        VIX >= 1.15 x its 50-day average
  LOW IV         VIX <= 0.90 x its 50-day average
  AFTER BIG MOVE |NIFTY 1-day move| >= 1.5% (for an index this is a large, "3-5% stock"-like shock)
  BIG MOVE + HIGH IV
Split: 2010-2019 vs 2020-2026.

Usage:
  python trading/research/option_selling_lab.py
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

R = 0.065
COST_FRAC = 0.02          # of premium, per leg
LOT = 65
OUT_DIR = PROJECT_ROOT / "data" / "backtests" / "option_selling"


def _n(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs(s, k, t, vol, call):
    if t <= 0 or vol <= 0:
        return max(0.0, (s - k) if call else (k - s))
    d1 = (math.log(s / k) + (R + vol * vol / 2) * t) / (vol * math.sqrt(t))
    d2 = d1 - vol * math.sqrt(t)
    if call:
        return s * _n(d1) - k * math.exp(-R * t) * _n(d2)
    return k * math.exp(-R * t) * _n(-d2) - s * _n(-d1)


def structure_pnl(kind, s0, sT, vol, t):
    """P&L per 1 unit of NIFTY for a short structure held to expiry, net of costs."""
    em = s0 * vol * math.sqrt(t)                       # 1-sigma expected move
    legs = []                                          # (strike, is_call, qty) ; qty<0 = sold
    if kind == "STRADDLE":
        legs = [(s0, True, -1), (s0, False, -1)]
    elif kind == "STRANGLE":
        legs = [(s0 + em, True, -1), (s0 - em, False, -1)]
    elif kind == "CONDOR":
        legs = [(s0 + em, True, -1), (s0 - em, False, -1), (s0 + 2 * em, True, 1), (s0 - 2 * em, False, 1)]
    pnl = credit = prem_abs = 0.0
    for k, call, q in legs:
        p = bs(s0, k, t, vol, call)
        payoff = max(0.0, (sT - k) if call else (k - sT))
        # sold leg (q = -1): +premium - payoff ; bought leg (q = +1): -premium + payoff
        pnl += -q * (p - payoff)
        credit += -q * p
        prem_abs += p
    return pnl - COST_FRAC * prem_abs, credit


def run():
    df = ns.add_indicators(ns.load_data()).reset_index(drop=True)
    df["ret1"] = df["close"].pct_change()
    df["vix_ratio"] = df["vix"] / df["vix_sma50"]
    rows = []
    for horizon in (5, 20):
        t_years = horizon / 252
        i = 200
        while i + horizon < len(df):
            # do not straddle a data hole
            if df["before_break"].iloc[i:i + horizon].any():
                i += horizon
                continue
            r = df.iloc[i]
            s0, sT, vol = r["close"], df["close"].iat[i + horizon], r["vix"] / 100
            for kind in ("STRADDLE", "STRANGLE", "CONDOR"):
                pnl, credit = structure_pnl(kind, s0, sT, vol, t_years)
                rows.append({"date": r["date"], "horizon": f"{horizon} sessions", "structure": kind,
                             "pnl_pct": pnl / s0 * 100, "credit_pct": credit / s0 * 100,
                             "rs_per_lot": pnl * LOT, "vix": r["vix"], "vix_ratio": r["vix_ratio"],
                             "big_move": abs(r["ret1"]) >= 0.015,
                             "realized_move_pct": abs(sT / s0 - 1) * 100,
                             "implied_move_pct": vol * math.sqrt(t_years) * 100})
            i += horizon
    return pd.DataFrame(rows)


def summarize(x: pd.DataFrame) -> dict:
    if x.empty:
        return {"Trades": 0}
    p = x["pnl_pct"]
    eq = x["rs_per_lot"].cumsum()
    dd = (eq.cummax().clip(lower=0) - eq).max()
    yrs = max((x["date"].max() - x["date"].min()).days / 365.25, 0.5)
    return {"Trades": len(x), "Win%": round((p > 0).mean() * 100, 1), "Avg % of NIFTY": round(p.mean(), 3),
            "Worst %": round(p.min(), 2), "Rs/yr per lot": int(x["rs_per_lot"].sum() / yrs),
            "Worst trade Rs": int(x["rs_per_lot"].min()), "Max DD Rs": int(dd),
            "Implied vs realized move": f"{x['implied_move_pct'].mean():.2f}% vs {x['realized_move_pct'].mean():.2f}%"}


def main():
    t = run()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT_DIR / "trades.csv", index=False)
    conds = {
        "ALL": lambda x: x,
        "HIGH IV (VIX >= 1.15x avg)": lambda x: x[x["vix_ratio"] >= 1.15],
        "LOW IV (VIX <= 0.90x avg)": lambda x: x[x["vix_ratio"] <= 0.90],
        "AFTER BIG MOVE (|1d| >= 1.5%)": lambda x: x[x["big_move"]],
        "BIG MOVE + HIGH IV": lambda x: x[x["big_move"] & (x["vix_ratio"] >= 1.15)],
    }
    out = []
    for hz in ("5 sessions", "20 sessions"):
        for st in ("STRADDLE", "STRANGLE", "CONDOR"):
            for cname, f in conds.items():
                for per, s, e in (("2010-19", "2010-01-01", "2019-12-31"), ("2020-26", "2020-01-01", "2026-12-31")):
                    x = f(t[(t["horizon"] == hz) & (t["structure"] == st)])
                    x = x[(x["date"] >= s) & (x["date"] <= e)]
                    out.append({"Horizon": hz, "Structure": st, "Condition": cname, "Period": per, **summarize(x)})
    res = pd.DataFrame(out)
    res.to_csv(OUT_DIR / "summary.csv", index=False)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 30)
    print(res.to_string(index=False))

    # The tail: worst 5 straddle trades (20 sessions)
    w = t[(t["structure"] == "STRADDLE") & (t["horizon"] == "20 sessions")].nsmallest(5, "pnl_pct")
    print("\nWorst monthly short straddles (per lot):")
    print(w[["date", "vix", "implied_move_pct", "realized_move_pct", "pnl_pct", "rs_per_lot"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
