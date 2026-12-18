"""Does Portfolio B's rule improve if results-day accumulation days are left out of the cluster?

Portfolio B entry (live, model_portfolio.py): FIRST close above the prior 252-day high after 120 sessions
without one, AND a CLUSTER2/10 accumulation signal in the last 10 sessions. Exit close < 50-DMA, stop
3-day low - 0.5 ATR, max 120 sessions, costs 0.30%.

The PEAD test (pead_lab.py) found accumulation days ON proxy results days averaged far less than those NOT
on results days. Variants (the cluster is recounted from the filtered accumulation days):
  BASE          live rule
  NO_RESULTS    accumulation days on proxy results days (pead_lab events.csv) do not count
  NO_SEASON     accumulation days anywhere inside a results-season window do not count (stricter)
  RESULTS_ONLY  only signals that the filter REMOVES (BASE minus NO_RESULTS) — what are we throwing away?
Random baseline: 20 seeds, 1% of days above the 50-DMA, same exit (as multibagger_study Part 5).
Run pead_lab.py first (it writes events.csv).

Usage:
  python trading/research/f52_results_filter_lab.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import trading.research.accumulation_cluster_lab as cl
from trading.research.multibagger_study import load_all, first_52w_cross
from trading.research.pead_lab import season_id, OUT_DIR as PEAD_DIR

PERIODS = (("2015-20", "2015-01-01", "2020-12-31"), ("2021-26", "2021-01-01", "2026-12-31"))


def f52(d: pd.DataFrame, exclude: np.ndarray) -> np.ndarray:
    acc_raw = ((d["volume"] >= 2 * d["vol50"]) & (d["close"] / d["close"].shift(1) - 1 >= 0.01)
               & (d["clv"] >= 0.75) & ~pd.Series(exclude, index=d.index))
    c10 = acc_raw.astype(int).rolling(10).sum()
    clu = (c10 >= 2) & (c10.shift(1) < 2) & acc_raw & (d["close"] > d["sma50"])
    return first_52w_cross(d, 120) & clu.astype(int).rolling(10, min_periods=1).max().astype(bool).values


def summary(t: pd.DataFrame, base_avgs: list, base_caps: list) -> dict:
    if t.empty:
        return {"Trades": 0}
    r = t["ret_pct"]
    pf = r[r > 0].sum() / -r[r <= 0].sum() if (r <= 0).any() else np.inf
    cap = r.clip(-50, 50).mean()
    return {"Trades": len(t), "Win%": round((r > 0).mean() * 100, 1), "Avg%": round(r.mean(), 2),
            "Capped avg%": round(cap, 2), "Median%": round(r.median(), 2), "PF": round(pf, 2),
            ">=+50%": int((r >= 50).sum()), "Avg days": round(t["days"].mean(), 1),
            "Beats all random (capped)": "YES" if cap > max(base_caps) else "no"}


def main():
    ev = pd.read_csv(PEAD_DIR / "events.csv", parse_dates=["date"])
    res = set(zip(ev["symbol"], ev["date"]))
    stocks = load_all()
    tr = []
    for sym, d in stocks.items():
        is_res = np.array([(sym, x) in res for x in d["date"]])
        in_season = (season_id(d["date"]) >= 0).values
        base = f52(d, np.zeros(len(d), bool))
        nores = f52(d, is_res)
        sigs = {"BASE": base, "NO_RESULTS": nores, "NO_SEASON": f52(d, in_season), "RESULTS_ONLY": base & ~nores}
        for lab, s in sigs.items():
            tr += cl.run(sym, d, s, "DMA50", lab)
    T = pd.DataFrame(tr)
    T.to_csv(PEAD_DIR / "f52_filter_trades.csv", index=False)

    rb = []
    for seed in range(20):
        g = np.random.default_rng(seed)
        rows = []
        for sym, d in stocks.items():
            ent = (d["close"] > d["sma50"]).values & (g.random(len(d)) < 0.01)
            rows += cl.run(sym, d, ent, "DMA50", f"R{seed}")
        rb.append(pd.DataFrame(rows))

    out = []
    for lab, s, e in PERIODS:
        bs = [b[(b["entry_date"] >= s) & (b["entry_date"] <= e)]["ret_pct"] for b in rb]
        b_avg, b_cap = [x.mean() for x in bs], [x.clip(-50, 50).mean() for x in bs]
        for v in ("BASE", "NO_RESULTS", "NO_SEASON", "RESULTS_ONLY"):
            t = T[(T["entry"] == v) & (T["entry_date"] >= s) & (T["entry_date"] <= e)]
            out.append({"Period": lab, "Variant": v, **summary(t, b_avg, b_cap)})
        out.append({"Period": lab, "Variant": "RANDOM (20 seeds)", "Avg%": round(np.mean(b_avg), 2),
                    "Capped avg%": round(np.mean(b_cap), 2),
                    "Median%": f"best seed capped {max(b_cap):.2f}"})
    pd.set_option("display.width", 250)
    print(pd.DataFrame(out).to_string(index=False))

    print("\nBy year, capped avg % (trades):")
    T["yr"] = pd.to_datetime(T["entry_date"]).dt.year
    T["cap"] = T["ret_pct"].clip(-50, 50)
    g = T.groupby(["entry", "yr"])["cap"].agg(["mean", "count"])
    tab = g.apply(lambda r: f"{r['mean']:+.1f} ({int(r['count'])})", axis=1).unstack("yr")
    print(tab.to_string())


if __name__ == "__main__":
    main()
