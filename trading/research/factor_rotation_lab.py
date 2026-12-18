"""Factor rotation on Nifty 500 stocks — the 'momentum' that the indicator sweep kept pointing at.

Monthly, at the last close of each month, rank stocks and hold the top N equally weighted for the next
month (bought at the next open, approximated by the next month's first open -> first open).
  MOM 12-1     return from 12 months ago to 1 month ago (classic momentum, skips the last month)
  MOM 6-1      6 months to 1 month ago
  MOM 12-1 / vol   momentum divided by 1-year daily volatility (NSE 'Momentum 30' style)
  LOW VOL      lowest 1-year daily volatility
  MOM + 200DMA     MOM 12-1, but hold cash when NIFTY is below its 200-DMA
Benchmarks: equal weight of ALL stocks (same survivorship), NIFTY index.
Costs 0.30% round trip on the traded fraction. Stocks need 260 days of history and a price > Rs 20.
Selection 2015-20, judge 2021-26. Random baseline: 200 random top-N portfolios each month.

Survivorship: the universe is TODAY's Nifty 500. Momentum buys yesterday's risers, so it gains more
from this bias than the equal-weight benchmark does; real results would be lower.

Usage: python trading/research/factor_rotation_lab.py [--top 30]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
COST = 0.003


def load_panel(universe="stock_daily_n500"):
    op, cl, tv = {}, {}, {}
    for p in sorted((PROJECT_ROOT / "data" / universe).glob("*.csv")):
        d = pd.read_csv(p)
        d["date"] = pd.to_datetime(d["datetime"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
        d = d.drop_duplicates("date").set_index("date").sort_index()
        if ((d["open"] / d["close"].shift() - 1).abs() > 0.30).any():
            continue                                   # unadjusted corporate action
        op[p.stem], cl[p.stem] = d["open"], d["close"]
        tv[p.stem] = (d["close"] * d["volume"]).rolling(60, min_periods=40).median() / 1e7   # Rs crore per day
    return pd.DataFrame(op), pd.DataFrame(cl), pd.DataFrame(tv)


def nifty():
    d = pd.read_csv(PROJECT_ROOT / "data" / "index_daily" / "NIFTY_1D.csv")
    d["date"] = pd.to_datetime(d["datetime"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
    return d.drop_duplicates("date").set_index("date")["close"]


def stats(r: pd.Series):
    r = r.dropna()
    eq = (1 + r).cumprod()
    yrs = len(r) / 12
    return {"CAGR %": round((eq.iat[-1] ** (1 / yrs) - 1) * 100, 1),
            "Sharpe": round(r.mean() / r.std() * np.sqrt(12), 2),
            "Worst fall %": round((eq / eq.cummax() - 1).min() * 100, 1),
            "Worst month %": round(r.min() * 100, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--universe", default="stock_daily_n500")
    ap.add_argument("--min-tv", type=float, default=0, help="min 60-day median traded value AT THE TIME, Rs crore/day")
    a = ap.parse_args()
    O, C, TV = load_panel(a.universe)
    O, C = O[O.index >= "2013-01-01"], C[C.index >= "2013-01-01"]
    n = nifty()
    vol = C.pct_change(fill_method=None).rolling(250, min_periods=200).std()
    month_end = C.groupby(C.index.to_period("M")).tail(1).index
    first_open = O.groupby(O.index.to_period("M")).head(1)
    fo = first_open.copy(); fo.index = fo.index.to_period("M")
    nma = n.rolling(200).mean()
    rng = np.random.default_rng(3)

    rows, held = {}, {}
    names = ["MOM 12-1", "MOM 6-1", "MOM 12-1 / vol", "LOW VOL", "MOM 12-1 + NIFTY 200DMA", "EQUAL WEIGHT ALL", "RANDOM (mean of 200)"]
    rets = {k: [] for k in names}
    rand95 = []
    dates = []
    for k, me in enumerate(month_end[:-2]):
        p0, p1 = me.to_period("M") + 1, me.to_period("M") + 2
        if p0 not in fo.index or p1 not in fo.index or me < pd.Timestamp("2014-12-31"):
            continue
        c = C.loc[:me]
        if len(c) < 260:
            continue
        last = c.iloc[-1]
        ok = c.notna().sum() >= 260
        ok &= last > 20
        if a.min_tv:
            ok &= TV.loc[:me].iloc[-1].reindex(ok.index) >= a.min_tv
        m121 = c.iloc[-22] / c.iloc[-253] - 1
        m61 = c.iloc[-22] / c.iloc[-127] - 1
        v = vol.loc[me]
        nxt = (fo.loc[p1] / fo.loc[p0] - 1)          # first open of next month -> first open of the month after
        valid = ok & nxt.notna() & m121.notna() & v.notna()
        univ = valid[valid].index
        if len(univ) < 3 * a.top:
            continue
        picks = {"MOM 12-1": m121[univ].nlargest(a.top).index,
                 "MOM 6-1": m61[univ].nlargest(a.top).index,
                 "MOM 12-1 / vol": (m121[univ] / v[univ]).nlargest(a.top).index,
                 "LOW VOL": v[univ].nsmallest(a.top).index}
        risk_on = n.loc[:me].iat[-1] > nma.loc[:me].iat[-1]
        picks["MOM 12-1 + NIFTY 200DMA"] = picks["MOM 12-1"] if risk_on else pd.Index([])
        for name, pk in picks.items():
            prev = held.get(name, pd.Index([]))
            turn = (len(pk.difference(prev)) + len(prev.difference(pk))) / (2 * a.top)
            r = nxt[pk].mean() if len(pk) else 0.0
            rets[name].append(r - turn * COST)
            held[name] = pk
        rets["EQUAL WEIGHT ALL"].append(nxt[univ].mean())
        rr = [nxt[rng.choice(univ, a.top, replace=False)].mean() - COST * 0.5 for _ in range(200)]
        rets["RANDOM (mean of 200)"].append(np.mean(rr))
        rand95.append(rr)
        dates.append(p0.to_timestamp())
    R = pd.DataFrame(rets, index=dates)
    RND = np.array(rand95)
    nifty_m = n.resample("ME").last().pct_change(fill_method=None)
    nifty_m.index = nifty_m.index.to_period("M").to_timestamp()
    R["NIFTY index"] = nifty_m.reindex(R.index)
    out = []
    for per, m in (("2015-20", R.index <= "2020-12-31"), ("2021-26", R.index > "2020-12-31")):
        # random portfolios: the 95th percentile of their full-period CAGR
        rp = RND[m]
        cagr = [((1 + rp[:, j]).prod() ** (12 / len(rp)) - 1) * 100 for j in range(rp.shape[1])]
        for name in R.columns:
            out.append({"Period": per, "Strategy": name, **stats(R.loc[m, name]),
                        "Random 95th pct CAGR %": round(np.percentile(cagr, 95), 1)})
    T = pd.DataFrame(out)
    pd.set_option("display.width", 200)
    print(f"Universe {a.universe}, min traded value {a.min_tv} cr/day at the time")
    print(f"Top {a.top} stocks, monthly rebalance, cost {COST * 100:.1f}% round trip on turnover")
    print(T.to_string(index=False))
    yr = R.groupby(R.index.year).apply(lambda x: ((1 + x).prod() - 1) * 100).round(1)
    print("\nCalendar-year returns %")
    print(yr[["MOM 12-1", "MOM 12-1 / vol", "LOW VOL", "MOM 12-1 + NIFTY 200DMA", "EQUAL WEIGHT ALL", "NIFTY index"]].to_string())
    out_dir = PROJECT_ROOT / "data" / "backtests" / "indicator_sweep"
    out_dir.mkdir(parents=True, exist_ok=True)
    R.to_csv(out_dir / f"factor_rotation_top{a.top}.csv")


if __name__ == "__main__":
    main()
