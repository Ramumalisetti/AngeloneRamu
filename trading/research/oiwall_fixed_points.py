"""User variant: the OI-Wall engine's entries, but book a FIXED 10 / 15 / 20 point target.

Entries come from data/backtests/oiwall_engine_<inst>.csv (oiwall_engine_backtest.py, next-bar-open fills).
Two stop versions:  wall  = the engine's stop (15m close beyond the wall)
                    1:1   = a fixed stop of the same points as the target (touch)
Time exit at square-off. Same-bar target+stop counts as the stop (conservative).
Costs: futures = config charges_pct of price. NIFTY also as ATM option: 0.5 x pts - 2.3 option pts.
Baseline: same side / clock time on 20 random other days with the same target and stop.

    python -m trading.research.oiwall_fixed_points
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from trading.oiwall.paper_trader import prepare_bars, tod
from trading.research.oiwall_engine_backtest import CFG, ROOT, icfg, mcx, nifty, tst

rng = np.random.default_rng(5)


def fixed(b, j, side, stop, tgt, end_tod, mode):
    sg = 1 if side == "LONG" else -1
    o, h, lo, c, is15, dt = (b["open"].values, b["high"].values, b["low"].values, b["close"].values,
                             b["is15"].values, b["dt"])
    e = o[j]
    tp = e + sg * tgt
    sl = e - sg * tgt if mode == "1:1" else stop
    day = dt.iat[j].normalize()
    k = j
    for k in range(j, len(b)):
        if dt.iat[k].normalize() != day or tod(dt.iat[k]) + 5 > end_tod:
            k -= 1
            break
        if mode == "1:1":
            hit_sl = (lo[k] <= sl) if sg > 0 else (h[k] >= sl)
            if hit_sl:
                return -tgt
        else:
            if is15[k] and ((c[k] < sl) if sg > 0 else (c[k] > sl)):
                return sg * (c[k] - e)
        if (h[k] >= tp) if sg > 0 else (lo[k] <= tp):
            return tgt
    return sg * (c[max(k, j)] - e)


def run(name, b5, pv):
    ic = icfg(name)
    b = prepare_bars(b5)
    t = pd.read_csv(ROOT / f"data/backtests/oiwall_engine_{name.lower()}.csv", parse_dates=["day"])
    tods = (b["dt"].dt.hour * 60 + b["dt"].dt.minute).values
    days_arr = b["dt"].dt.normalize().values
    rows = []
    for tgt in (10, 15, 20):
        for mode in ("wall", "1:1"):
            got, rnd = [], []
            for r in t.itertuples():
                sgn = 1 if r.side == "LONG" else -1
                stop = r.entry - sgn * r.risk
                got.append(fixed(b, int(r.j), r.side, stop, tgt, int(r.end_tod), mode))
                cand = np.flatnonzero((tods == tods[r.j]) & (days_arr != np.datetime64(r.day)))
                pick = rng.choice(cand, size=min(20, len(cand)), replace=False)
                rnd.append(np.mean([fixed(b, int(k), r.side, b["open"].iat[k] - sgn * r.risk, tgt, int(r.end_tod), mode)
                                    for k in pick]))
            g = np.array(got); rr = np.array(rnd)
            cost = (t["entry"] * ic["charges_pct"] / 100).values
            days = sorted(t["day"].unique()); mid = days[len(days) // 2]
            h1 = (t["day"] < mid).values
            fut = g - cost
            row = {"inst": name, "target": tgt, "stop": mode, "n": len(g), "hit%": round(100 * (g >= tgt).mean()),
                   "gross_pts": round(g.mean(), 1), "random_gross": round(rr.mean(), 1),
                   "t_vs_rand": round(tst(g - rr), 2),
                   "fut_net_pts": round(fut.mean(), 1), "fut_rs_lot": round(fut.mean() * pv),
                   "fut_half1": round(fut[h1].mean() * pv), "fut_half2": round(fut[~h1].mean() * pv)}
            if name == "NIFTY":
                opt = 0.5 * g - 2.3
                row.update({"opt_rs_lot": round(opt.mean() * 65), "opt_half1": round(opt[h1].mean() * 65),
                            "opt_half2": round(opt[~h1].mean() * 65)})
            rows.append(row)
    return rows


def main():
    rows = []
    b, _, _ = nifty(); rows += run("NIFTY", b, 65)
    b, _, _ = mcx("data/crude_options"); rows += run("CRUDEOIL", b, CFG["instruments"]["CRUDEOIL"]["point_value"])
    d = pd.DataFrame(rows)
    d.to_csv(ROOT / "data/backtests/oiwall_fixed_points.csv", index=False)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
