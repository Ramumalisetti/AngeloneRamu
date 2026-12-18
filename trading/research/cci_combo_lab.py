"""CCI(20) +/-100 momentum cross COMBINED with ORB / VWAP / EMA trend (user request 17 Dec 2026: "CCI + ORB better?").

Base signal (alert as-is, momentum reading): CCI crosses above +100 -> LONG, below -100 -> SHORT. Entry next open,
time exit after H bars or the session's last bar (same engine/costs as cci_cross_mcx_lab.py).
Filters (fixed before running):
  NONE   : CCI alone
  ORB    : opening range = first 30 min; long only if close > OR high, short only if close < OR low (after the OR)
  VWAP   : long only above session VWAP (TWAP if no volume), short only below
  EMA50  : long only above EMA50 of the same timeframe, short only below
  ORB+VWAP, ORB+EMA50
Also ORB_ALONE: first close above OR high (long) / below OR low (short) each day — ORB without CCI.
Data: MCX 5m/15m Sep 2025-Dec 2026 (CRUDEOILM, GOLDM, NATGASMINI, SILVERM) + NIFTY 15m 2016-2026 (longer sample).
Split: first 70% of days = IS, rest = OOS. Pass = both halves Rs>0, PF>=1.15, n_is>=30, beats all 20 random seeds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from trading.execution.stochrsi_alerts import cci
from trading.research.stochrsi_angle_adx_mcx_lab import ROOT, SEEDS, SPEC, load, pf, trades_for

OUT = ROOT / "data" / "backtests" / "cci_combo"
HOLD = {"5m": (6, 12), "15m": (4, 8)}
OR_MIN = 30


def load_nifty():
    d = pd.read_csv(ROOT / "data/index_intraday/NIFTY_15m.csv")
    d["ts"] = pd.to_datetime(d["datetime"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    d = d[(d.ts.dt.time >= pd.Timestamp("09:15").time()) & (d.ts.dt.time < pd.Timestamp("15:30").time())]
    d = d.sort_values("ts").reset_index(drop=True)
    d["day"] = d.ts.dt.date
    return d


def features(d, tf):
    mins = 5 if tf == "5m" else 15
    k = OR_MIN // mins
    g = d.groupby("day")
    pos = g.cumcount().values
    first_h = g["high"].transform(lambda s: s.iloc[:k].max()).values
    first_l = g["low"].transform(lambda s: s.iloc[:k].min()).values
    after = pos >= k
    tp = (d.high + d.low + d.close) / 3
    v = d["volume"].where(d["volume"] > 0, 1.0) if "volume" in d else pd.Series(1.0, index=d.index)
    vwap = ((tp * v).groupby(d.day).cumsum() / v.groupby(d.day).cumsum()).values
    ema = d.close.ewm(span=50, adjust=False).mean().values
    c = d.close.values
    return dict(orl=after & (c > first_h), ors=after & (c < first_l), vl=c > vwap, vs=c < vwap, el=c > ema, es=c < ema,
                after=after, first_h=first_h, first_l=first_l)


def orb_alone(d, f, side):
    hit = f["orl"] if side == 1 else f["ors"]
    out = np.zeros(len(d), bool)
    seen = set()
    for i in np.flatnonzero(hit):
        if d.day.iat[i] not in seen:
            out[i] = True; seen.add(d.day.iat[i])
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    jobs = [(n, s, cost, rs, tf) for n, (s, cost, rs) in SPEC.items() for tf in ("5m", "15m")] + [("NIFTY", None, 13.0, 65, "15m")]
    rows = []
    for name, stem, cost, rs, tf in jobs:
        d = load_nifty() if name == "NIFTY" else load(stem, tf)
        if d is None or len(d) < 500:
            continue
        f = features(d, tf)
        cc = cci(d).values
        prev = np.r_[np.nan, cc[:-1]]
        days = np.array(sorted(set(d.day)))
        cut = days[int(len(days) * 0.7)]
        is_mask = (d.day < cut).values
        not_last = np.r_[d.day.values[1:] == d.day.values[:-1], False]
        base = {1: (prev <= 100) & (cc > 100), -1: (prev >= -100) & (cc < -100)}
        filt = {"NONE": {1: True, -1: True},
                "ORB": {1: f["orl"], -1: f["ors"]}, "VWAP": {1: f["vl"], -1: f["vs"]}, "EMA50": {1: f["el"], -1: f["es"]},
                "ORB+VWAP": {1: f["orl"] & f["vl"], -1: f["ors"] & f["vs"]},
                "ORB+EMA50": {1: f["orl"] & f["el"], -1: f["ors"] & f["es"]}}
        sigs = {(fn, s): base[s] & fv[s] & not_last for fn, fv in filt.items() for s in (1, -1)}
        for s in (1, -1):
            sigs[("ORB_ALONE", s)] = orb_alone(d, f, s) & not_last
        for (fn, side), m in sigs.items():
            idx = np.flatnonzero(m)
            for H in HOLD[tf]:
                t = trades_for(d, idx, H, side, cost)
                if t.empty:
                    continue
                t["is"] = is_mask[t.sig.values]
                r = dict(sym=name, tf=tf, filt=fn, side="LONG" if side == 1 else "SHORT", hold=H,
                         n_is=int(t["is"].sum()), n_oos=int((~t["is"]).sum()))
                for part, sub in (("is", t[t["is"]]), ("oos", t[~t["is"]])):
                    if len(sub) < 5:
                        r.update({f"{part}_rs": np.nan, f"{part}_pf": np.nan, f"{part}_beat": 0}); continue
                    pool = np.flatnonzero(not_last & (is_mask if part == "is" else ~is_mask) & f["after"])
                    rand = [trades_for(d, np.sort(rng.choice(pool, size=min(len(sub), len(pool)), replace=False)), H, side,
                                       cost).net_pts.mean() for _ in range(SEEDS)]
                    avg = sub.net_pts.mean()
                    r.update({f"{part}_rs": round(avg * rs), f"{part}_pf": round(pf(sub.net_pts), 2),
                              f"{part}_beat": int(sum(avg > x for x in rand))})
                rows.append(r)
        print(name, tf, "done", flush=True)
    R = pd.DataFrame(rows)
    R["ok"] = ((R.is_rs > 0) & (R.oos_rs > 0) & (R.is_pf >= 1.15) & (R.oos_pf >= 1.15) & (R.n_is >= 30)
               & (R.is_beat == SEEDS) & (R.oos_beat == SEEDS))
    R["both_pos"] = (R.is_rs > 0) & (R.oos_rs > 0)
    R.to_csv(OUT / "grid.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n=== share of cells positive in BOTH halves, by filter ===")
    print((R.groupby("filt").both_pos.mean() * 100).round(0).to_string())
    print("\n=== average Rs/lot/trade by filter (IS | OOS) ===")
    print(R.groupby("filt")[["is_rs", "oos_rs"]].mean().round(0).to_string())
    print(f"\n=== passing cells: {int(R.ok.sum())} of {len(R)}")
    print(R[R.ok].to_string(index=False) if R.ok.any() else "none")
    print("\n=== best both-positive cells ===")
    print(R[R.both_pos].sort_values("oos_rs", ascending=False).head(15).to_string(index=False))


if __name__ == "__main__":
    main()
