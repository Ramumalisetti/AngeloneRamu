"""Regular-income NIFTY strategies NOT tested before (17 Dec 2026): COVERED CALL and CASH-SECURED PUT-WRITE,
on REAL NSE monthly option prices (data/nse_optidx_monthly, 2012-2026).

Each month: enter at the CLOSE of the first trading day after the previous monthly expiry, in the next monthly expiry;
hold to expiry; settle at intrinsic value from the NIFTY close (as monthly_income_options_lab.py).
  COVCALL d : own NIFTY (NIFTYBEES / futures) + sell 1 CE at spot*(1+d)   d = 0 (ATM), 2%, 4%
  PUTWRITE d: keep the full strike value in a liquid fund (6.5%/yr) + sell 1 PE at spot*(1-d)   d = 0, 2%, 4%
Benchmarks over the SAME month windows: BUY&HOLD NIFTY, and LIQUID fund only (6.5%/yr).
Costs: 1 pt slippage per option side, Rs 20 per order, STT 0.1% of sold premium, STT 0.125% of intrinsic when the
short option settles in the money; NIFTY holding 0.02%/month (ETF expense / futures roll). No leverage: capital =
spot (covered call) or strike (put-write) per unit, so returns are % of the money actually tied up.
Split: 2012-2019 in-sample, 2020-2026 out-of-sample. Money shown per Rs 10 lakh.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from trading.research.monthly_income_options_lab import load  # noqa: E402

OUT = ROOT / "data" / "backtests" / "covered_call_putwrite"
SPLIT = "2020-01-01"
LOT = 65
LIQUID = 0.065
SLIP = 1.0


def months(o, spot):
    o = o[o["date"].isin(spot.index)]
    days = sorted(o["date"].unique())
    by_day = {k: g for k, g in o.groupby("date")}
    exps = sorted(o["expiry"].unique())
    for e_prev, e_next in zip(exps[:-1], exps[1:]):
        after = [x for x in days if x > e_prev]
        if not after or after[0] >= e_next or e_next not in spot.index:
            continue
        d0 = after[0]
        g = by_day[d0]
        yield d0, e_next, float(spot[d0]), float(spot[e_next]), g[(g["expiry"] == e_next) & (g["contracts"] > 0) & (g["close"] > 0)]


def pick(g, typ, target, S):
    c = g[g["type"] == typ]
    if c.empty:
        return None
    r = c.iloc[(c["strike"] - target).abs().argsort().iloc[0]]
    return None if abs(r["strike"] - target) > 0.01 * S else (float(r["strike"]), float(r["close"]))


def run(o, spot):
    rows = []
    for d0, e, S, Se, g in months(o, spot):
        days = (pd.Timestamp(e) - pd.Timestamp(d0)).days
        liq = LIQUID * days / 365
        bh = Se / S - 1 - 0.0002
        row = dict(entry=d0, expiry=e, spot=S, spot_exp=Se, days=days, BUYHOLD=bh, LIQUID=liq)
        for d in (0.0, 0.02, 0.04):
            p = pick(g, "CE", S * (1 + d), S)
            if p:
                K, prem = p
                itm = max(Se - K, 0)
                cost = SLIP * (1 + (itm > 0)) + (20 * (1 + (itm > 0))) / LOT + 0.001 * prem + 0.00125 * itm
                row[f"COVCALL {int(d * 100)}%"] = (Se - S + prem - itm - cost) / S - 0.0002
                row[f"cc_prem {int(d * 100)}%"] = prem / S
            p = pick(g, "PE", S * (1 - d), S)
            if p:
                K, prem = p
                itm = max(K - Se, 0)
                cost = SLIP * (1 + (itm > 0)) + (20 * (1 + (itm > 0))) / LOT + 0.001 * prem + 0.00125 * itm
                row[f"PUTWRITE {int(d * 100)}%"] = (prem - itm - cost) / K + liq
                row[f"pw_prem {int(d * 100)}%"] = prem / K
        rows.append(row)
    return pd.DataFrame(rows)


def stats(r: pd.Series, days: pd.Series) -> dict:
    r = r.dropna()
    yrs = days.loc[r.index].sum() / 365.25
    eq = (1 + r).cumprod()
    dd = (eq / eq.cummax() - 1).min()
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(12)
    return dict(n=len(r), cagr=round(100 * cagr, 1), vol=round(100 * vol, 1), sharpe=round((cagr - LIQUID) / vol, 2) if vol else np.nan,
                maxdd=round(100 * dd, 1), worst_m=round(100 * r.min(), 1), pos_m=round(100 * (r > 0).mean()),
                avg_m_rs=round(1e6 * r.mean()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    o, spot = load()
    t = run(o, spot)
    t.to_csv(OUT / "months.csv", index=False)
    strat = ["BUYHOLD", "LIQUID"] + [c for c in t.columns if c.startswith(("COVCALL", "PUTWRITE"))]
    rows = []
    for s in strat:
        for lab, part in (("2012-19", t[t.entry < SPLIT]), ("2020-26", t[t.entry >= SPLIT])):
            rows.append(dict(strategy=s, period=lab, **stats(part[s], part["days"])))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"months {len(t)}: {t.entry.iloc[0]} .. {t.expiry.iloc[-1]}")
    print(R.pivot_table(index="strategy", columns="period", values=["cagr", "vol", "sharpe", "maxdd", "worst_m", "pos_m", "avg_m_rs"],
                        aggfunc="first").reindex(strat).to_string())
    prem = [c for c in t.columns if c.startswith(("cc_prem", "pw_prem"))]
    print("\navg premium collected per month (% of capital):", (t[prem].mean() * 100).round(2).to_dict())
    # yearly table for the best-known variants
    t["yr"] = t.entry.str[:4]
    y = t.groupby("yr")[["BUYHOLD", "COVCALL 2%", "PUTWRITE 2%", "PUTWRITE 0%"]].apply(lambda x: (1 + x).prod() - 1)
    print("\nyearly returns %:\n", (100 * y).round(1).to_string())


if __name__ == "__main__":
    main()
