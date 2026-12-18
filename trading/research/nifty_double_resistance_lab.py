"""NIFTY intraday: break of a level that rejected price 2+ times (double-top / double-bottom break).

User idea (Dec 2026): on the 5m chart the ATM option hits a price, gets rejected, comes back to the
same price again; if it then crosses that price it sometimes runs 30+ option points.

No historical NIFTY option candles exist on Angel One, so the pattern is tested on NIFTY spot
(1m data -> 5m bars). ATM delta ~0.5, so 30 option points ~ 60 spot points. Results are shown
in option points = spot points x 0.5 - cost (2.3 option pts ~ Rs150/lot round trip).

Pattern (long; short is the mirror):
  - swing high on 5m = high above the 2 bars on each side (known 2 bars later)
  - two swing highs >= 3 bars apart, within TOL of each other, with a pullback >= PULL between,
    and no bar between them above the level -> level L = higher of the two
  - entry: first 1m close above L after the 2nd touch is confirmed (10:00-14:30), fill = next 1m open
  - exits: target +T spot / stop -S spot / 15:15 close, plus fixed 15/30/60-min holds
Baseline: same exits from a random 1m bar at the same time of day on a random other day (20 draws).
IS = Dec 2024-Nov 2025, OOS = Dec 2025-Dec 2026.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DELTA, COST = 0.5, 2.3
import os
TOL, PULL = float(os.getenv("TOL", 15)), float(os.getenv("PULL", 30))
SPLIT = pd.Timestamp("2025-12-01")
rng = np.random.default_rng(7)


def load():
    d = pd.read_csv(ROOT / "data/index_1m/NIFTY_1m.csv")
    d["dt"] = pd.to_datetime(d.datetime.str[:19])
    d = d[(d.dt.dt.time >= pd.Timestamp("09:15").time()) & (d.dt.dt.time <= pd.Timestamp("15:29").time())]
    d["day"] = d.dt.dt.normalize()
    return d[["dt", "day", "open", "high", "low", "close"]].reset_index(drop=True)


def levels(b5, sg):
    """Return list of (armed_time, level) for one day of 5m bars. sg=1 resistance, -1 support."""
    h = (b5.high if sg == 1 else -b5.low).values
    lo = (b5.low if sg == 1 else -b5.high).values
    t = b5.index
    swings, out = [], []
    for j in range(2, len(h) - 2):
        if h[j] > max(h[j - 2], h[j - 1], h[j + 1], h[j + 2]):
            for k, hk in swings:
                if j - k < 3 or abs(h[j] - hk) > TOL:
                    continue
                L = max(h[j], hk)
                if h[k + 1:j].max(initial=-1e18) > L or L - lo[k:j + 1].min() < PULL:
                    continue
                if h[j + 1:j + 3].max() > L:
                    continue
                out.append((t[j + 2] + pd.Timedelta(minutes=5), sg * L))
                break
            swings.append((j, h[j]))
    return out


def run_exit(m, i, sg, T, S, hold):
    """m: one day's 1m frame (numpy arrays). Entry at open of bar i. Returns spot points."""
    o, hi, lo, c = m
    e = o[i]
    end = len(o) - 1 if hold is None else min(len(o) - 1, i + hold - 1)
    for j in range(i, end + 1):
        if T is not None:
            up, dn = (hi[j] - e, lo[j] - e) if sg == 1 else (e - lo[j], e - hi[j])
            if dn <= -S:
                return -S
            if up >= T:
                return T
    return sg * (c[end] - e)


def main():
    d = load()
    days = {k: g.reset_index(drop=True) for k, g in d.groupby("day")}
    keys = sorted(days)
    sides = {"long(CE)": 1, "short(PE)": -1}
    exits = {"T60/S30": (60, 30, None), "T60/S20": (60, 20, None), "T40/S20": (40, 20, None),
             "hold15": (None, None, 15), "hold30": (None, None, 30), "hold60": (None, None, 60)}
    sig = []  # (day, entry_idx, sg, minute_of_day, mfe)
    for day in keys:
        g = days[day]
        tod = g.dt.dt.hour * 60 + g.dt.dt.minute
        b5 = g.set_index("dt").resample("5min", label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        busy_until = -1
        for sg in (1, -1):
            busy_until = -1
            for armed, L in levels(b5, sg):
                ok = (g.dt >= armed) & (tod >= 600) & (tod <= 870) & ((g.close - L) * sg > 0)
                idx = np.flatnonzero(ok.values)
                if not len(idx) or idx[0] + 1 >= len(g) or idx[0] + 1 <= busy_until:
                    continue
                i = idx[0] + 1
                busy_until = i + 30
                fwd = g.iloc[i:]
                mfe = (fwd.high.max() - g.open[i]) if sg == 1 else (g.open[i] - fwd.low.min())
                sig.append((day, i, sg, int(tod[i]), mfe))
    print(f"signals: {len(sig)}  ({sum(s[2]==1 for s in sig)} long, {sum(s[2]==-1 for s in sig)} short), "
          f"days {keys[0].date()}..{keys[-1].date()}")
    arr = {k: (g.open.values, g.high.values, g.low.values, g.close.values) for k, g in days.items()}
    tods = {k: (g.dt.dt.hour * 60 + g.dt.dt.minute).values for k, g in days.items()}
    rows = []
    for sname, sg in sides.items():
        ss = [s for s in sig if s[2] == sg]
        mfe60 = np.mean([s[4] >= 60 for s in ss])
        # baseline MFE: random day same minute
        bm = []
        for s in ss:
            for _ in range(5):
                k = keys[rng.integers(len(keys))]
                j = np.searchsorted(tods[k], s[3])
                if j < len(tods[k]):
                    o, hi, lo, c = arr[k]
                    bm.append(((hi[j:].max() - o[j]) if sg == 1 else (o[j] - lo[j:].min())) >= 60)
        print(f"{sname}: n={len(ss)}  reached +60 spot (~30 opt) before close: {mfe60:.0%}  random: {np.mean(bm):.0%}")
        for ename, (T, S, hold) in exits.items():
            for per, f in (("IS", lambda x: x < SPLIT), ("OOS", lambda x: x >= SPLIT)):
                sub = [s for s in ss if f(s[0])]
                if not sub:
                    continue
                r = np.array([run_exit(arr[s[0]], s[1], sg, T, S, hold) for s in sub]) * DELTA - COST
                base = []
                for _ in range(20):
                    bb = []
                    for s in sub:
                        k = keys[rng.integers(len(keys))]
                        j = np.searchsorted(tods[k], s[3])
                        if j >= len(tods[k]) - 1:
                            continue
                        bb.append(run_exit(arr[k], j, sg, T, S, hold) * DELTA - COST)
                    base.append(np.mean(bb))
                edge = r.mean() - np.mean(base)
                t = edge / (r.std(ddof=1) / np.sqrt(len(r))) if len(r) > 2 else 0
                wins, loss = r[r > 0].sum(), -r[r < 0].sum()
                rows.append(dict(side=sname, exit=ename, per=per, n=len(r), avg_opt_pts=round(r.mean(), 2),
                                 win=round((r > 0).mean() * 100), pf=round(wins / loss, 2) if loss else np.nan,
                                 base=round(np.mean(base), 2), edge=round(edge, 2), t=round(t, 2)))
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))
    out.to_csv(ROOT / "data/backtests/nifty_double_resistance.csv", index=False)


if __name__ == "__main__":
    main()
