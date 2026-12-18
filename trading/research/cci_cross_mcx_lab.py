"""CCI(20) +100 / -100 cross on MCX intraday 5m / 15m / 1h (user request, 16 Dec 2026).

The live alert (trading/execution/stochrsi_alerts.py) fires when CCI(20) crosses ABOVE +100 or BELOW -100.
Both readings of each cross are tested, plus the classic "return" crosses:
  UP_MOM    : CCI crosses above +L        -> LONG  (momentum)
  UP_FADE   : CCI crosses above +L        -> SHORT (fade the overbought)
  DN_MOM    : CCI crosses below -L        -> SHORT (momentum)
  DN_FADE   : CCI crosses below -L        -> LONG  (fade the oversold)
  RET_LONG  : CCI crosses back above -L   -> LONG  (classic CCI buy)
  RET_SHORT : CCI crosses back below +L   -> SHORT (classic CCI sell)
Grid (fixed before running): L = 80 / 100 / 120 (100 is the alert; 80/120 = robustness), ADX filter 0 / 20 / 25 with the
DI in the trade's direction, hold = 5m 3/6/12, 15m 2/4/8, 1h 1/2/4 bars. Engine, costs, IS/OOS split, 20-seed random
baseline and pass rules are the same as stochrsi_angle_adx_mcx_lab.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from trading.execution.stochrsi_alerts import cci  # noqa: E402  (same formula as the live alert)
from trading.research.stochrsi_angle_adx_mcx_lab import HOLDS, SEEDS, SPEC, TF, adx, load, pf, trades_for  # noqa: E402

OUT = ROOT / "data" / "backtests" / "cci_cross"
LEVELS = (80, 100, 120)
ADXS = (0, 20, 25)
RULES = {  # name: (side, function(c_prev, c_now, L) -> bool array)
    "UP_MOM": (1, lambda p, c, L: (p <= L) & (c > L)),
    "UP_FADE": (-1, lambda p, c, L: (p <= L) & (c > L)),
    "DN_MOM": (-1, lambda p, c, L: (p >= -L) & (c < -L)),
    "DN_FADE": (1, lambda p, c, L: (p >= -L) & (c < -L)),
    "RET_LONG": (1, lambda p, c, L: (p <= -L) & (c > -L)),
    "RET_SHORT": (-1, lambda p, c, L: (p >= L) & (c < L)),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res, logs = [], []
    for name, (stem, cost, rs) in SPEC.items():
        for tf in TF:
            d = load(stem, tf)
            if d is None or len(d) < 500:
                continue
            cc = cci(d).values
            ax, pdi, mdi = (v.values for v in adx(d))
            prev = np.r_[np.nan, cc[:-1]]
            days = np.array(sorted(set(d.day)))
            cut = days[int(len(days) * 0.7)]
            is_mask = (d.day < cut).values
            not_last = np.r_[d.day.values[1:] == d.day.values[:-1], False]
            rng = np.random.default_rng(11)
            for L in LEVELS:
                for rule, (side, fn) in RULES.items():
                    sig = fn(prev, cc, L) & not_last
                    di_ok = (pdi > mdi) if side == 1 else (mdi > pdi)
                    for X in ADXS:
                        m = sig & ((ax >= X) & di_ok if X else True)
                        idx = np.flatnonzero(m)
                        for H in HOLDS[tf]:
                            t = trades_for(d, idx, H, side, cost)
                            if t.empty:
                                continue
                            t["is"] = is_mask[t.sig.values]
                            r = dict(sym=name, tf=tf, rule=rule, level=L, adx=X, hold=H,
                                     n_is=int(t["is"].sum()), n_oos=int((~t["is"]).sum()))
                            for part, sub in (("is", t[t["is"]]), ("oos", t[~t["is"]])):
                                if sub.empty:
                                    r.update({f"{part}_rs": np.nan, f"{part}_pf": np.nan, f"{part}_beat": np.nan,
                                              f"{part}_rand_rs": np.nan})
                                    continue
                                pool = np.flatnonzero(not_last & (is_mask if part == "is" else ~is_mask))
                                rand = [trades_for(d, np.sort(rng.choice(pool, size=min(len(sub), len(pool)), replace=False)),
                                                   H, side, cost).net_pts.mean() for _ in range(SEEDS)]
                                avg = sub.net_pts.mean()
                                r.update({f"{part}_rs": round(avg * rs), f"{part}_pf": round(pf(sub.net_pts), 2),
                                          f"{part}_win": round(100 * (sub.net_pts > 0).mean()),
                                          f"{part}_beat": int(sum(avg > x for x in rand)),
                                          f"{part}_rand_rs": round(float(np.mean(rand)) * rs)})
                            res.append(r)
                            if L == 100 and X == 0 and H == HOLDS[tf][1]:
                                logs.append(t.assign(sym=name, tf=tf, rule=rule, ts_in=d.ts.values[t.ent],
                                                     ts_out=d.ts.values[t.ext], rs_net=t.net_pts * rs))
            print(f"{name} {tf} done", flush=True)
    R = pd.DataFrame(res)
    R.to_csv(OUT / "grid.csv", index=False)
    pd.concat(logs).to_csv(OUT / "trades_base.csv", index=False)
    R["ok"] = ((R.is_rs > 0) & (R.oos_rs > 0) & (R.is_pf >= 1.15) & (R.oos_pf >= 1.15) & (R.n_is >= 30)
               & (R.is_beat == SEEDS) & (R.oos_beat == SEEDS))
    pd.set_option("display.width", 250)
    cols = ["sym", "tf", "rule", "level", "adx", "hold", "n_is", "n_oos", "is_rs", "oos_rs", "is_pf", "oos_pf",
            "is_beat", "oos_beat", "is_rand_rs", "oos_rand_rs"]
    b = R[(R.level == 100) & (R.adx == 0)]
    b = b[b.hold == b.tf.map(lambda x: HOLDS[x][1])]
    print("\n=== the alert as-is: CCI 100, no ADX, middle hold (Rs per lot per trade) ===")
    print(b.pivot_table(index=["sym", "tf"], columns="rule", values="is_rs", aggfunc="first").to_string())
    print(b.pivot_table(index=["sym", "tf"], columns="rule", values="oos_rs", aggfunc="first").to_string())
    print(b.pivot_table(index=["sym", "tf"], columns="rule", values="n_is", aggfunc="first").to_string())
    print(f"\n=== cells passing ALL rules: {int(R.ok.sum())} of {len(R)}")
    if R.ok.any():
        print(R[R.ok][cols].to_string(index=False))
    print("\n=== share of grid cells (level x ADX x hold) net > 0 in BOTH halves ===")
    g = R.assign(both=(R.is_rs > 0) & (R.oos_rs > 0)).pivot_table(index=["sym", "tf"], columns="rule", values="both", aggfunc="mean")
    print((g * 100).round(0).to_string())


if __name__ == "__main__":
    main()
