"""User's F&O analyst framework on MCX CRUDEOIL and GOLD (11 Dec 2026), intraday, using LIVE option OI.

Data: Angel One 5m candles + OI for the current option expiry's strike ladder and its futures
(download_crude_options.py --name CRUDEOIL / GOLD): data/crude_options, data/gold_options. ~2 months only.
At every 15m futures close (09:30-22:00): walls from the OI known at that moment
  R = strike >= price with highest CE OI, S = strike <= price with highest PE OI, R2 / S2 = next walls beyond.
Trigger A (fade): long if c > S and (R - c) / (c - (S - buf)) >= 2; short mirror.  Trigger B (breakout): long on a
close above R if (R2 - c) / (c - (R - buf)) >= 2; short mirror.  Stop on a 15m close beyond; target on touch; exit
23:15 at the latest. First trade of each day only. buf = 0.15% of price. Cost 0.04% round trip (futures).
Chart filter: A needs ADX < 25; B needs ADX > 20 with DI aligned.
Baseline: same side and same % stop / target distances from the same clock time on a random day.

    python -m trading.research.oi_wall_framework_mcx_lab
"""
from pathlib import Path

import numpy as np
import pandas as pd

from trading.research.oi_wall_framework_lab import adx15

ROOT = Path(__file__).resolve().parents[2]
COST, BUFP = 0.0004, 0.0015
rng = np.random.default_rng(41)
import os
NEAR = float(os.getenv("NEAR", 0)) / 100


def ts(s):
    return pd.to_datetime(s, utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)


def run_trade(f, i, sg, stop, tgt, is15):
    o, h, lo, c, tod = f.open.values, f.high.values, f.low.values, f.close.values, f.tod.values
    e = o[i]
    day = f.day.values[i]
    j = i
    n = len(o)
    while j < n and f.day.values[j] == day and tod[j] <= 1395:
        if (h[j] >= tgt) if sg > 0 else (lo[j] <= tgt):
            return sg * (tgt / e - 1) - COST
        if is15[j] and ((c[j] < stop) if sg > 0 else (c[j] > stop)):
            return sg * (c[j] / e - 1) - COST
        j += 1
    return sg * (c[j - 1] / e - 1) - COST


def lab(name, folder):
    f = pd.read_csv(ROOT / folder / "fut_5m.csv"); f["dt"] = ts(f.datetime)
    o = pd.read_csv(ROOT / folder / "opt_5m.csv"); o["dt"] = ts(o.datetime)
    f = f.sort_values("dt").drop_duplicates("dt").reset_index(drop=True)
    f["day"] = f.dt.dt.normalize(); f["tod"] = f.dt.dt.hour * 60 + f.dt.dt.minute
    piv = o.pivot_table(index="dt", columns=["type", "strike"], values="oi", aggfunc="last").sort_index().ffill()
    b15 = f.set_index("dt").resample("15min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    b15["adx"], b15["pdi"], b15["mdi"] = adx15(b15)
    b15["end"] = b15.index + pd.Timedelta(minutes=15)
    # 5m bar whose close == 15m close: bar starting 5 min before the 15m end
    is15 = f.dt.isin(b15.end - pd.Timedelta(minutes=5)).values
    days = sorted(f.day.unique())
    first_by_day = {d: int(np.flatnonzero(f.day.values == d)[0]) for d in days}
    rows = []
    for d in days:
        bars = b15[(b15.index >= d) & (b15.index < d + pd.Timedelta(days=1))]
        for t, bar in bars.iterrows():
            tm = bar.end.hour * 60 + bar.end.minute
            if tm < 570 or tm > 1320:
                continue
            k = piv.index.searchsorted(bar.end, side="right") - 1  # OI known at the close
            if k < 0:
                continue
            snap = piv.iloc[k]
            c = bar.close
            if "CE" not in snap.index.get_level_values(0) or "PE" not in snap.index.get_level_values(0):
                continue
            ce, pe = snap["CE"].dropna(), snap["PE"].dropna()
            if NEAR:
                ce = ce[(ce.index >= c * (1 - NEAR)) & (ce.index <= c * (1 + NEAR))]
                pe = pe[(pe.index >= c * (1 - NEAR)) & (pe.index <= c * (1 + NEAR))]
            up, dn = ce[ce.index >= c], pe[pe.index <= c]
            if up.empty or dn.empty or up.max() <= 0 or dn.max() <= 0:
                continue
            R, S = up.idxmax(), dn.idxmax()
            a, b = ce[ce.index > R], pe[pe.index < S]
            R2 = a.idxmax() if len(a) and a.max() > 0 else R + (R - S) / 2
            S2 = b.idxmax() if len(b) and b.max() > 0 else S - (R - S) / 2
            buf = c * BUFP
            cand = []
            if S < c < R:
                if (R - c) / max(c - (S - buf), 1e-9) >= 2:
                    cand.append(("A", 1, S - buf, R, bar.adx < 25))
                elif (c - S) / max((R + buf) - c, 1e-9) >= 2:
                    cand.append(("A", -1, R + buf, S, bar.adx < 25))
            if c > R and (R2 - c) / max(c - (R - buf), 1e-9) >= 2:
                cand.append(("B", 1, R - buf, R2, bar.adx > 20 and bar.pdi > bar.mdi))
            if c < S and (c - S2) / max((S + buf) - c, 1e-9) >= 2:
                cand.append(("B", -1, S + buf, S2, bar.adx > 20 and bar.mdi > bar.pdi))
            if not cand:
                continue
            trig, sg, stop, tgt, ok = cand[0]
            i = int(f.dt.searchsorted(bar.end))
            if i >= len(f) or f.day.values[i] != np.datetime64(d):
                continue
            r = run_trade(f, i, sg, stop, tgt, is15)
            e = f.open.values[i]
            base = []
            for _ in range(20):
                dd = days[rng.integers(len(days))]
                ii = first_by_day[dd] + int(np.searchsorted(f.tod.values[first_by_day[dd]:], f.tod.values[i]))
                if ii >= len(f) or f.day.values[ii] != dd:
                    continue
                ee = f.open.values[ii]
                base.append(run_trade(f, ii, sg, ee * stop / e, ee * tgt / e, is15))
            rows.append(dict(sym=name, trig=trig, side=sg, day=d, chart_ok=ok, r=r, base=np.mean(base),
                             risk=abs(e - stop) / e, reward=abs(tgt - e) / e))
            break  # first trade of the day
    return pd.DataFrame(rows), days


def main():
    out = []
    for name, folder in (("CRUDEOIL", "data/crude_options"), ("GOLD", "data/gold_options")):
        if not (ROOT / folder / "opt_5m.csv").exists():
            print(name, "no data"); continue
        t, days = lab(name, folder)
        print(f"{name}: {len(days)} sessions {pd.Timestamp(days[0]).date()}..{pd.Timestamp(days[-1]).date()}, {len(t)} trades")
        out.append(t)
    t = pd.concat(out)
    t.to_csv(ROOT / "data/backtests/oi_wall_framework_mcx.csv", index=False)

    def agg(x):
        e = x.r - x.base
        return pd.Series(dict(n=len(x), avg_pct=round(100 * x.r.mean(), 3), win=round(100 * (x.r > 0).mean()),
                              base_pct=round(100 * x.base.mean(), 3), edge=round(100 * e.mean(), 3),
                              t=round(e.mean() / (e.std(ddof=1) / np.sqrt(len(e))), 2) if len(e) > 2 else 0,
                              risk_pct=round(100 * x.risk.mean(), 2), reward_pct=round(100 * x.reward.mean(), 2)))
    pd.set_option("display.width", 200)
    print("\n=== all ===");          print(t.groupby(["sym", "trig"]).apply(agg, include_groups=False).to_string())
    print("\n=== chart filter ==="); print(t[t.chart_ok].groupby(["sym", "trig"]).apply(agg, include_groups=False).to_string())
    print("\n=== total ===");        print(t.groupby("sym").apply(agg, include_groups=False).to_string())


if __name__ == "__main__":
    main()
