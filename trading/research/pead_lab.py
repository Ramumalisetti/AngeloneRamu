"""Post-earnings announcement drift (PEAD) test on today's Nifty 500, 2015-2026.

No historical results-date archive is available here (Yahoo earnings dates need lxml and are thin for
Indian stocks), so results days are PROXIED:
  Indian companies report within ~45 days of quarter end (60 for Q4). In each results season
    Jan 10 - Feb 20, Apr 10 - May 31, Jul 10 - Aug 20, Oct 10 - Nov 20
  each stock's highest-volume day (volume >= 2x its 50-day average) is taken as its results-reaction day.
  Some of these will be non-results news; the proxy dilutes, it does not invent, an effect.

Surprise = earnings-announcement return (EAR) = stock return - NIFTY return on the reaction day.

Part 1  Drift: abnormal return (stock - NIFTY) from the NEXT open over +20 / +40 / +60 sessions, by EAR
        bucket, vs the unconditional abnormal drift of all stock-days (current Nifty 500 = survivorship
        bias lifts everything alike). Split 2015-20 / 2021-26.
Part 2  Strategy: buy the next open after a GOOD surprise (EAR >= +4%, close in top half of the day's
        range); stop 3-day low - 0.5 ATR; exit on close below 50-DMA, max 120 sessions (Portfolio B's exit).
        Compared with 20 random-entry seeds using the same exit, and with plain accumulation days that
        are NOT results days (is "it was results" extra information?).
Costs 0.30% round trip.

Usage:
  python trading/research/pead_lab.py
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
from trading.research.multibagger_study import load_all, nifty_close

OUT_DIR = PROJECT_ROOT / "data" / "backtests" / "pead"
IS_END = pd.Timestamp("2020-12-31")
SEASONS = [((1, 10), (2, 20)), ((4, 10), (5, 31)), ((7, 10), (8, 20)), ((10, 10), (11, 20))]
HORIZONS = (20, 40, 60)
BUCKETS = [(-np.inf, -8, "<= -8%"), (-8, -4, "-8..-4%"), (-4, -1, "-4..-1%"), (-1, 1, "-1..+1%"),
           (1, 4, "+1..+4%"), (4, 8, "+4..+8%"), (8, np.inf, ">= +8%")]
pd.set_option("display.width", 240)


def season_id(dates: pd.Series) -> pd.Series:
    md = dates.dt.month * 100 + dates.dt.day
    sid = pd.Series(-1, index=dates.index)
    for k, ((m1, d1), (m2, d2)) in enumerate(SEASONS):
        sid[(md >= m1 * 100 + d1) & (md <= m2 * 100 + d2)] = k
    return sid


def events(sym: str, d: pd.DataFrame, nret: pd.Series) -> pd.DataFrame:
    d = d.copy()
    d["vol_x"] = d["volume"] / d["vol50"]
    d["ret"] = d["close"].pct_change() * 100
    d["nret"] = d["date"].map(nret).values
    d["ear"] = d["ret"] - d["nret"]
    d["sid"] = season_id(d["date"])
    d["yr"] = d["date"].dt.year
    c = d["close"].values
    o = d["open"].values
    nc = d["date"].map(NIFTY).values
    no = d["date"].map(NIFTY_OPEN).values
    n = len(d)
    for h in HORIZONS:
        fwd = np.full(n, np.nan)
        for i in range(n - h - 1):
            if np.isfinite(no[i + 1]) and np.isfinite(nc[i + h]):
                fwd[i] = ((c[i + h] / o[i + 1]) - (nc[i + h] / no[i + 1])) * 100
        d[f"abn{h}"] = fwd
    d["idx"] = np.arange(n)
    cand = d[(d["sid"] >= 0) & (d["vol_x"] >= 2) & d["vol50"].notna() & d["ear"].notna() & (d["idx"] >= 60)]
    ev = cand.loc[cand.groupby(["yr", "sid"])["vol_x"].idxmax()] if not cand.empty else cand
    ev = ev.assign(symbol=sym)
    base = d[(d["idx"] >= 60)][["date"] + [f"abn{h}" for h in HORIZONS]].assign(symbol=sym)
    return ev, base


def bucket(x: float) -> str:
    for lo, hi, lab in BUCKETS:
        if lo <= x < hi:
            return lab
    return "?"


def period(dt) -> str:
    return "2015-20" if dt <= IS_END else "2021-26"


def drift_table(ev: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for per in ("2015-20", "2021-26"):
        e = ev[ev["period"] == per]
        b = base[base["period"] == per]
        rows.append({"period": per, "bucket": "ALL DAYS (baseline)", "n": len(b),
                     **{f"abn+{h}": round(b[f"abn{h}"].mean(), 2) for h in HORIZONS}, "win+60%": round((b["abn60"] > 0).mean() * 100, 1)})
        for _, _, lab in BUCKETS:
            g = e[e["bucket"] == lab]
            rows.append({"period": per, "bucket": lab, "n": len(g),
                         **{f"abn+{h}": round(g[f"abn{h}"].mean(), 2) for h in HORIZONS},
                         "win+60%": round((g["abn60"] > 0).mean() * 100, 1) if len(g) else np.nan})
    return pd.DataFrame(rows)


def strategy(stocks: dict, ev: pd.DataFrame, seeds: int = 20) -> pd.DataFrame:
    good_keys = set(zip(ev.loc[ev["good"], "symbol"], ev.loc[ev["good"], "date"]))
    res_keys = set(zip(ev["symbol"], ev["date"]))
    trades, rand = [], []
    rng = np.random.default_rng(7)
    for sym, d in stocks.items():
        dates = d["date"]
        good = np.array([(sym, x) in good_keys for x in dates])
        is_res = np.array([(sym, x) in res_keys for x in dates])
        acc = cl.entries(d)["SINGLE"]
        acc_not_res = acc & ~is_res
        trades += cl.run(sym, d, good, "DMA50", "PEAD good")
        trades += cl.run(sym, d, good & (d["close"] > d["sma50"]).values, "DMA50", "PEAD good + above 50DMA")
        trades += cl.run(sym, d, acc_not_res, "DMA50", "Acc day, NOT results")
        trades += cl.run(sym, d, acc & is_res, "DMA50", "Acc day, results")
        # random entries: same count per stock and period as PEAD good
        for per_mask in ((dates <= IS_END).values, (dates > IS_END).values):
            k = int((good & per_mask).sum())
            pool = np.where(per_mask & (np.arange(len(d)) >= 60) & (np.arange(len(d)) < len(d) - 2))[0]
            if k == 0 or len(pool) == 0:
                continue
            for s in range(seeds):
                pick = np.zeros(len(d), bool)
                pick[rng.choice(pool, size=min(k, len(pool)), replace=False)] = True
                for t in cl.run(sym, d, pick, "DMA50", f"RANDOM s{s}"):
                    rand.append(t)
    t = pd.DataFrame(trades + rand)
    t["period"] = t["entry_date"].map(period)
    return t


def main():
    global NIFTY, NIFTY_OPEN
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stocks = load_all()
    n = pd.read_csv(PROJECT_ROOT / "data" / "index_daily" / "NIFTY_1D.csv")
    n["date"] = pd.to_datetime(n["datetime"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
    n = n.set_index("date")
    NIFTY, NIFTY_OPEN = n["close"], n["open"]
    nret = NIFTY.pct_change() * 100
    evs, bases = [], []
    for sym, d in stocks.items():
        e, b = events(sym, d, nret)
        evs.append(e)
        bases.append(b)
    ev = pd.concat(evs, ignore_index=True)
    base = pd.concat(bases, ignore_index=True)
    ev["period"] = ev["date"].map(period)
    base["period"] = base["date"].map(period)
    ev["bucket"] = ev["ear"].map(bucket)
    ev["good"] = (ev["ear"] >= 4) & (ev["clv"] >= 0.5)
    ev.drop(columns=[c for c in ev.columns if c in ("idx",)]).to_csv(OUT_DIR / "events.csv", index=False)

    print(f"Stocks {len(stocks)} | proxy results days {len(ev)} "
          f"({len(ev) / max(len(stocks), 1) / 12:.1f} per stock-year of ~4 possible)")
    print("\nPART 1 — abnormal drift (stock minus NIFTY, %) from the next open, by reaction-day surprise")
    print(drift_table(ev, base).to_string(index=False))

    print("\nPART 2 — strategy, 50-DMA exit (max 120 sessions), stop 3-day low - 0.5 ATR, costs 0.30%")
    t = strategy(stocks, ev)
    t.to_csv(OUT_DIR / "trades.csv", index=False)
    rows = []
    for per in ("2015-20", "2021-26"):
        tp = t[t["period"] == per]
        for lab in ("PEAD good", "PEAD good + above 50DMA", "Acc day, results", "Acc day, NOT results"):
            rows.append({"period": per, "rule": lab, **cl.stats(tp[tp["entry"] == lab])})
        r = tp[tp["entry"].str.startswith("RANDOM")]
        per_seed = r.groupby("entry")["ret_pct"].mean()
        rows.append({"period": per, "rule": "RANDOM (20 seeds) avg", **cl.stats(r),
                     "best seed Avg%": round(per_seed.max(), 2)})
    print(pd.DataFrame(rows).to_string(index=False))

    # capped view (single huge winners distort averages)
    print("\nAvg % per trade with each trade capped at +/-50%:")
    t["cap"] = t["ret_pct"].clip(-50, 50)
    cap = t.assign(rule=np.where(t["entry"].str.startswith("RANDOM"), "RANDOM", t["entry"])) \
           .groupby(["period", "rule"])["cap"].mean().round(2).unstack(0)
    print(cap.to_string())

    by_year = t[t["entry"] == "PEAD good"].assign(yr=lambda x: pd.to_datetime(x["entry_date"]).dt.year) \
        .groupby("yr")["ret_pct"].agg(["count", "mean"]).round(2)
    print("\nPEAD good by year (trades, avg %):")
    print(by_year.T.to_string())


if __name__ == "__main__":
    main()
