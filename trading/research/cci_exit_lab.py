"""Gold (and crude/gas) CCI -100 short with the USER'S exit (16 Dec 2026):
entry SHORT at next open after CCI(20) crosses below -100; exit when CCI closes back ABOVE -100 (decided on the close,
filled at the NEXT candle's open), or at the session's last candle. Optional time cap (max bars).
Compared with the fixed-hold exits of cci_cross_mcx_lab.py. Same costs, IS/OOS split, 20-seed random baseline
(random entries with the SAME holding-time distribution)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from trading.execution.stochrsi_alerts import cci
from trading.research.stochrsi_angle_adx_mcx_lab import SPEC, load, pf, trades_for

def cci_exit_trades(d, c, idx, cost, cap):
    o, cl, day = d.open.values, d.close.values, d.day.values
    n = len(d); last = np.r_[day[1:] != day[:-1], True]
    rows = []
    for i in idx:
        e = i + 1
        if e >= n or day[e] != day[i] or last[i]:
            continue
        j = e; px = None
        while True:
            if c[j] > -100 and j + 1 < n and day[j + 1] == day[j]:   # back above -100 on close -> out at next open
                px, x = o[j + 1], j + 1; break
            if last[j] or j + 1 >= n:                                # session end -> out at that close
                px, x = cl[j], j; break
            if cap and j - e + 1 >= cap:
                px, x = cl[j], j; break
            j += 1
        g = -(px - o[e]); rows.append((i, e, x, o[e], px, g, g - cost - 0.0001 * px, x - e + 1))
    return pd.DataFrame(rows, columns=["sig", "ent", "ext", "px_in", "px_out", "gross_pts", "net_pts", "bars"])

rng = np.random.default_rng(5)
out = []
for name, (stem, cost, rs) in SPEC.items():
    for tf in ("15m", "1h", "5m"):
        if name == "CRUDEOILM" and tf == "5m":
            continue                                   # crude 5m data invalid (illiquid far contract)
        d = load(stem, tf); c = cci(d).values; prev = np.r_[np.nan, c[:-1]]
        nl = np.r_[d.day.values[1:] == d.day.values[:-1], False]
        idx = np.flatnonzero((prev >= -100) & (c < -100) & nl)
        days = np.array(sorted(set(d.day))); cut = days[int(len(days) * .7)]; ism = (d.day < cut).values
        for cap in (0, 4, 8):
            t = cci_exit_trades(d, c, idx, cost, cap); t["is"] = ism[t.sig.values]
            r = dict(sym=name, tf=tf, exit=f"CCI>-100{'' if not cap else f' or {cap} bars'}", n=len(t), avg_bars=round(t.bars.mean(), 1))
            for part, s in (("IS", t[t["is"]]), ("OOS", t[~t["is"]])):
                pool = np.flatnonzero(nl & (ism if part == "IS" else ~ism))
                rand = []
                for _ in range(20):
                    ri = np.sort(rng.choice(pool, len(s), replace=False)); hb = rng.choice(s.bars.values, len(s))
                    rr = [trades_for(d, np.array([a]), int(h), -1, cost).net_pts for a, h in zip(ri, hb)]
                    rand.append(pd.concat(rr).mean())
                r.update({f"{part}_rs": round(s.net_pts.mean() * rs), f"{part}_pf": round(pf(s.net_pts), 2),
                          f"{part}_win": round(100 * (s.net_pts > 0).mean()), f"{part}_beat": int(sum(s.net_pts.mean() > x for x in rand)),
                          f"{part}_worst": round(s.net_pts.min() * rs)})
            out.append(r)
            if name == "GOLDM" and tf == "15m" and cap == 0:
                t.assign(ts_in=d.ts.values[t.ent], ts_out=d.ts.values[t.ext], rs=t.net_pts * rs).to_csv(ROOT / "data/backtests/cci_cross/gold15_cciexit_trades.csv", index=False)
R = pd.DataFrame(out); pd.set_option("display.width", 250)
print(R.to_string(index=False))
g = pd.read_csv(ROOT / "data/backtests/cci_cross/grid.csv")
g = g[(g.rule == "DN_MOM") & (g.level == 100) & (g.adx == 0)]
print("\nfixed-hold exits for comparison (same entry):"); print(g[["sym", "tf", "hold", "n_is", "is_rs", "oos_rs", "is_pf", "oos_pf"]].to_string(index=False))
