"""User rule 18 Dec 2026: CCI(20) cross + DI direction + ADX rising.
  LONG : CCI crosses above +100 AND +DI > -DI AND ADX rising (ADX > ADX of previous bar)
  SHORT: CCI crosses below -100 AND -DI > +DI AND ADX rising
Variants: rising over 1 bar | over 3 bars; with/without ADX >= 20; also CCI+DI without ADX rule and CCI alone (reference).
Same engine/costs/split/random baseline as cci_combo_lab.py. MCX 5m/15m/1h + NIFTY 15m 2016-26.
"""
import numpy as np
import pandas as pd

from trading.execution.stochrsi_alerts import cci
from trading.research.cci_combo_lab import load_nifty
from trading.research.stochrsi_angle_adx_mcx_lab import ROOT, SEEDS, SPEC, adx, load, pf, trades_for

OUT = ROOT / "data" / "backtests" / "cci_di_adx"
HOLD = {"5m": (6, 12), "15m": (4, 8), "1h": (2, 4)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(9)
    jobs = [(n, s, cost, rs, tf) for n, (s, cost, rs) in SPEC.items() for tf in ("5m", "15m", "1h")] + [("NIFTY", None, 13.0, 65, "15m")]
    rows = []
    for name, stem, cost, rs, tf in jobs:
        d = load_nifty() if name == "NIFTY" else load(stem, tf)
        if d is None or len(d) < 500:
            continue
        cc = cci(d).values; prev = np.r_[np.nan, cc[:-1]]
        ax, pdi, mdi = (v.values for v in adx(d))
        up1 = ax > np.r_[np.nan, ax[:-1]]
        up3 = ax > np.r_[[np.nan] * 3, ax[:-3]]
        days = np.array(sorted(set(d.day))); cut = days[int(len(days) * 0.7)]
        is_mask = (d.day < cut).values
        not_last = np.r_[d.day.values[1:] == d.day.values[:-1], False]
        base = {1: (prev <= 100) & (cc > 100), -1: (prev >= -100) & (cc < -100)}
        di = {1: pdi > mdi, -1: mdi > pdi}
        var = {"CCI_ONLY": lambda s: True, "CCI+DI": lambda s: di[s],
               "CCI+DI+ADXup1": lambda s: di[s] & up1, "CCI+DI+ADXup3": lambda s: di[s] & up3,
               "CCI+DI+ADXup1+ADX>=20": lambda s: di[s] & up1 & (ax >= 20)}
        for vn, fn in var.items():
            for side in (1, -1):
                idx = np.flatnonzero(base[side] & fn(side) & not_last)
                for H in HOLD[tf]:
                    t = trades_for(d, idx, H, side, cost)
                    if t.empty:
                        continue
                    t["is"] = is_mask[t.sig.values]
                    r = dict(sym=name, tf=tf, rule=vn, side="LONG" if side == 1 else "SHORT", hold=H,
                             n_is=int(t["is"].sum()), n_oos=int((~t["is"]).sum()))
                    for part, sub in (("is", t[t["is"]]), ("oos", t[~t["is"]])):
                        if len(sub) < 5:
                            r.update({f"{part}_rs": np.nan, f"{part}_pf": np.nan, f"{part}_beat": 0}); continue
                        pool = np.flatnonzero(not_last & (is_mask if part == "is" else ~is_mask))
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
    print("\n=== avg OOS Rs/lot/trade (sym x tf vs rule) ===")
    print(R.pivot_table(index=["sym", "tf"], columns="rule", values="oos_rs", aggfunc="mean").round(0).to_string())
    print("\n=== avg IS Rs/lot/trade ===")
    print(R.pivot_table(index=["sym", "tf"], columns="rule", values="is_rs", aggfunc="mean").round(0).to_string())
    print("\n=== trades IS+OOS (alert rule, middle) ===")
    print(R.assign(n=R.n_is + R.n_oos).pivot_table(index=["sym", "tf"], columns="rule", values="n", aggfunc="mean").round(0).to_string())
    print(f"\n=== passing cells: {int(R.ok.sum())} of {len(R)}")
    print(R[R.ok].to_string(index=False) if R.ok.any() else "none")
    print("\n=== share both-halves positive by rule ===")
    print((R.groupby("rule").both_pos.mean() * 100).round(0).to_string())


if __name__ == "__main__":
    main()
