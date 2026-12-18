"""Portfolio B rule on a wider universe: NSE stocks with market cap >= Rs 3,000 cr OUTSIDE the Nifty 500.

Rule (unchanged): FIRST close above the prior 252-day high after 120 sessions without one + accumulation
cluster (2 accumulation days in 10) in the last 10 sessions. Entry next open (as tested before; the 15:15
entry adds ~0.6-0.7% on Nifty 500), stop 3-day low - 0.5 ATR, exit close < 50-DMA, max 120 sessions,
costs 0.30% (small caps really cost more — see the slippage line).

Universes: N500 (data/stock_daily_n500) | EXTRA (data/stock_daily_3000cr, today's mcap >= 3,000 cr, not in
Nifty 500). Market caps are today's => the EXTRA set is picked with hindsight (stocks that grew into
>= 3,000 cr are included, ones that collapsed are not) — EXTRA results are biased UP, more than N500.
Baseline: 20 random-entry seeds per universe (1% of days above the 50-DMA, same exit).
Tradability at the signal: median 20-day turnover (Rs cr) and share of signal days closing at the day's
high with a >= 4.9% gain (likely upper circuit: hard to buy at 15:15 or at the close).

Usage:
  python trading/research/universe_3000cr_lab.py
"""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import trading.research.accumulation_cluster_lab as cl
import trading.research.efi_obv_vp_strategy as st
import trading.research.institutional_footprint_lab as fp
from trading.research.f52_results_filter_lab import f52

DIRS = {"N500": PROJECT_ROOT / "data" / "stock_daily_n500", "EXTRA 3000cr+": PROJECT_ROOT / "data" / "stock_daily_3000cr"}
PERIODS = (("2015-20", "2015-01-01", "2020-12-31"), ("2021-26", "2021-01-01", "2026-12-31"))


def load_dir(p: Path) -> dict:
    out = {}
    for f in sorted(p.glob("*.csv")):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                d = st.load_stock(f)
        except Exception:
            continue
        if len(d) < 300:
            continue
        out[f.stem] = fp.prepare(d)
    return out


def stats(r: pd.Series, days: pd.Series) -> dict:
    if len(r) == 0:
        return {"Trades": 0}
    pf = r[r > 0].sum() / -r[r <= 0].sum() if (r <= 0).any() else np.inf
    return {"Trades": len(r), "Win%": round((r > 0).mean() * 100, 1), "Avg%": round(r.mean(), 2),
            "Capped avg%": round(r.clip(-50, 50).mean(), 2), "Median%": round(r.median(), 2), "PF": round(pf, 2),
            ">=+50%": int((r >= 50).sum()), "%/day": round(r.clip(-50, 50).sum() / days.sum(), 3)}


def main():
    pd.set_option("display.width", 240)
    rows, trade_sets = [], {}
    for uni, p in DIRS.items():
        stocks = load_dir(p)
        T, tradab = [], []
        for sym, d in stocks.items():
            sig = f52(d, np.zeros(len(d), bool))
            T += cl.run(sym, d, sig, "DMA50", uni)
            turn = (d["close"] * d["volume"]).rolling(20).median() / 1e7
            for i in np.where(sig)[0]:
                chg = d["close"].iat[i] / d["close"].iat[i - 1] - 1
                tradab.append({"date": d["date"].iat[i], "turnover_cr": turn.iat[i],
                               "circuit_like": bool(chg >= 0.049 and d["close"].iat[i] >= d["high"].iat[i] * 0.999)})
        T = pd.DataFrame(T)
        trade_sets[uni] = T
        TR = pd.DataFrame(tradab)
        R = []
        for seed in range(20):
            g = np.random.default_rng(seed)
            for sym, d in stocks.items():
                ent = (d["close"] > d["sma50"]).values & (g.random(len(d)) < 0.01)
                R += [dict(t, seed=seed) for t in cl.run(sym, d, ent, "DMA50", "R")]
        R = pd.DataFrame(R)
        for lab, s, e in PERIODS:
            t = T[(T["entry_date"] >= s) & (T["entry_date"] <= e)]
            r = R[(R["entry_date"] >= s) & (R["entry_date"] <= e)]
            caps = r.groupby("seed")["ret_pct"].apply(lambda x: x.clip(-50, 50).mean())
            tr = TR[(TR["date"] >= s) & (TR["date"] <= e)] if len(TR) else TR
            row = {"Universe": uni, "Stocks": len(stocks), "Period": lab, **stats(t["ret_pct"], t["days"])}
            row["Random capped (avg / best)"] = f"{caps.mean():.2f} / {caps.max():.2f}"
            row["Beats all random"] = "YES" if row.get("Capped avg%", -99) > caps.max() else "no"
            if len(tr):
                row["Median turnover Rs cr"] = round(tr["turnover_cr"].median(), 1)
                row["Circuit-like %"] = round(tr["circuit_like"].mean() * 100, 1)
            rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))

    both = pd.concat(trade_sets.values())
    print("\nCOMBINED (N500 + EXTRA) — what Portfolio B would see with the wider universe:")
    for lab, s, e in PERIODS:
        t = both[(both["entry_date"] >= s) & (both["entry_date"] <= e)]
        print(f"  {lab}: {stats(t['ret_pct'], t['days'])}")
    ex = trade_sets["EXTRA 3000cr+"]
    if len(ex):
        ex = ex.assign(yr=pd.to_datetime(ex["entry_date"]).dt.year)
        print("\nEXTRA by year (trades, capped avg %):")
        print(ex.groupby("yr")["ret_pct"].agg(n="count", capped=lambda x: x.clip(-50, 50).mean()).round(2).T.to_string())
        print("\nIf small caps cost 0.5% more per round trip (wider spread/slippage), EXTRA capped avg drops by ~0.5 pts.")


if __name__ == "__main__":
    main()
