"""FAST CCI THRUST on MCX (user idea, 16 Dec 2026):
  UP   : CCI(20) crosses ABOVE +L and within the previous N candles CCI was <= -P   (fast swing from oversold)
  DOWN : CCI(20) crosses BELOW -L and within the previous N candles CCI was >= +P
User's setting: L = 90, P = 80, N = 3. Neighbours for robustness (fixed before running): L 80/90/100, P 60/80/100, N 2/3/5.
Both readings: MOM (buy UP / sell DOWN) and FADE (sell UP / buy DOWN).
Engine, costs, IS/OOS (70/30) and 20-seed random baseline = stochrsi_angle_adx_mcx_lab.py. CRUDEOILM 5m excluded (bad data).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from trading.execution.stochrsi_alerts import cci  # noqa: E402
from trading.research.stochrsi_angle_adx_mcx_lab import HOLDS, SEEDS, SPEC, TF, load, pf, trades_for  # noqa: E402

OUT = ROOT / "data" / "backtests" / "cci_thrust"


def thrust(c: np.ndarray, L: float, P: float, N: int):
    prev = np.r_[np.nan, c[:-1]]
    s = pd.Series(c)
    lo = s.shift(1).rolling(N, min_periods=1).min().values      # previous N candles (not the signal candle)
    hi = s.shift(1).rolling(N, min_periods=1).max().values
    up = (prev <= L) & (c > L) & (lo <= -P)
    dn = (prev >= -L) & (c < -L) & (hi >= P)
    return up, dn


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    only = [a for a in sys.argv[1:] if not a.startswith("--")]
    cost_x = float(next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--costx=")), 1))
    for name, (stem, cost, rs) in SPEC.items():
        if only and name not in only:
            continue
        cost *= cost_x
        for tf in TF:
            if name == "CRUDEOILM" and tf == "5m":
                continue
            d = load(stem, tf)
            c = cci(d).values
            days = np.array(sorted(set(d.day)))
            cut = days[int(len(days) * 0.7)]
            ism = (d.day < cut).values
            nl = np.r_[d.day.values[1:] == d.day.values[:-1], False]
            rng = np.random.default_rng(3)
            for L in (80, 90, 100):
                for P in (60, 80, 100):
                    for N in (2, 3, 5):
                        up, dn = thrust(c, L, P, N)
                        for rule, parts in (("MOM", ((up, 1), (dn, -1))), ("FADE", ((up, -1), (dn, 1)))):
                            for H in HOLDS[tf]:
                                ts = []
                                for m, side in parts:
                                    t = trades_for(d, np.flatnonzero(m & nl), H, side, cost)
                                    if len(t):
                                        ts.append(t.assign(side=side))
                                if not ts:
                                    continue
                                t = pd.concat(ts, ignore_index=True)
                                t["is"] = ism[t.sig.values]
                                r = dict(sym=name, tf=tf, L=L, P=P, N=N, rule=rule, hold=H, n_is=int(t["is"].sum()),
                                         n_oos=int((~t["is"]).sum()))
                                for part, sub in (("is", t[t["is"]]), ("oos", t[~t["is"]])):
                                    if sub.empty:
                                        r.update({f"{part}_rs": np.nan, f"{part}_pf": np.nan, f"{part}_beat": np.nan})
                                        continue
                                    pool = np.flatnonzero(nl & (ism if part == "is" else ~ism))
                                    rand = []
                                    for _ in range(SEEDS):
                                        ri = np.sort(rng.choice(pool, size=len(sub), replace=False))
                                        sides = rng.choice(sub.side.values, size=len(sub))
                                        rr = [trades_for(d, ri[sides == sd], H, sd, cost).net_pts for sd in (1, -1) if (sides == sd).any()]
                                        rand.append(pd.concat(rr).mean())
                                    avg = sub.net_pts.mean()
                                    r.update({f"{part}_rs": round(avg * rs), f"{part}_pf": round(pf(sub.net_pts), 2),
                                              f"{part}_win": round(100 * (sub.net_pts > 0).mean()),
                                              f"{part}_beat": int(sum(avg > x for x in rand))})
                                rows.append(r)
            print(f"{name} {tf} done", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / (f"grid_{'_'.join(only)}_x{cost_x:g}.csv" if only else "grid.csv"), index=False)
    R["ok"] = ((R.is_rs > 0) & (R.oos_rs > 0) & (R.is_pf >= 1.15) & (R.oos_pf >= 1.15) & (R.n_is >= 30)
               & (R.is_beat == SEEDS) & (R.oos_beat == SEEDS))
    pd.set_option("display.width", 250)
    u = R[(R.L == 90) & (R.P == 80) & (R.N == 3)]
    print("\n=== user's exact rule (L90, P80, N3), Rs per lot per trade ===")
    print(u[["sym", "tf", "rule", "hold", "n_is", "n_oos", "is_rs", "oos_rs", "is_pf", "oos_pf", "is_beat", "oos_beat"]].to_string(index=False))
    print(f"\n=== cells passing ALL rules: {int(R.ok.sum())} of {len(R)}")
    if R.ok.any():
        print(R[R.ok][["sym", "tf", "rule", "L", "P", "N", "hold", "n_is", "n_oos", "is_rs", "oos_rs", "is_pf", "oos_pf"]].to_string(index=False))
    g = R.assign(both=(R.is_rs > 0) & (R.oos_rs > 0)).groupby(["sym", "tf", "rule"]).both.mean().unstack() * 100
    print("\n% of grid cells net > 0 in BOTH halves:\n", g.round(0).to_string())


if __name__ == "__main__":
    main()
