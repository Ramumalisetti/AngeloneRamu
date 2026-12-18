"""User idea 18 Dec 2026: CCI cross on a small timeframe CONFIRMED by CCI on a higher timeframe.
  5m  CCI(20) cross +100 (long) / -100 (short)  AND  1h CCI(20) [last COMPLETED 1h bar] > +100 / < -100
  15m CCI cross                                  AND  2h CCI [last completed 2h bar]  > +100 / < -100
Variants: higher TF CCI beyond +/-100 | merely > 0 / < 0 | higher TF CCI itself crossed within the last higher bar.
Higher-TF bars are built from 15m (MCX) and only bars that CLOSED before the signal bar's close are used (no look-ahead).
Same engine / costs / random baseline / pass rules as cci_combo_lab.py. MCX Sep25-Dec26 + NIFTY 15m 2016-26 (15m/2h only).
"""
import numpy as np
import pandas as pd

from trading.execution.stochrsi_alerts import cci
from trading.research.cci_combo_lab import load_nifty
from trading.research.stochrsi_angle_adx_mcx_lab import ROOT, SEEDS, SPEC, load, pf, trades_for

OUT = ROOT / "data" / "backtests" / "cci_mtf"
PAIRS = {"5m": ("1h", 60, (6, 12)), "15m": ("2h", 120, (4, 8))}


def higher(d15, minutes):
    """Higher-TF CCI series indexed by the bar's CLOSE time."""
    h = (d15.set_index("ts").groupby(pd.Grouper(freq=f"{minutes}min", origin="start_day"))
           .agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last")).dropna())
    c = cci(h.reset_index())
    c.index = h.index + pd.Timedelta(minutes=minutes)          # available from bar close
    prev = c.shift(1)
    return pd.DataFrame({"hc": c.values, "hprev": prev.values}, index=c.index)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    rows = []
    jobs = [(n, s, cost, rs, tf) for n, (s, cost, rs) in SPEC.items() for tf in PAIRS] + [("NIFTY", None, 13.0, 65, "15m")]
    for name, stem, cost, rs, tf in jobs:
        d = load_nifty() if name == "NIFTY" else load(stem, tf)
        d15 = load_nifty() if name == "NIFTY" else load(stem, "15m")
        if d is None or d15 is None or len(d) < 500:
            continue
        htf, hmin, holds = PAIRS[tf]
        H = higher(d15, hmin)
        mins = 5 if tf == "5m" else 15
        close_t = d.ts + pd.Timedelta(minutes=mins)
        m = pd.merge_asof(pd.DataFrame({"t": close_t}).reset_index(), H.reset_index().rename(columns={"index": "t", "ts": "t"}),
                          on="t", direction="backward").set_index("index").sort_index()
        hc, hp = m.hc.values, m.hprev.values
        cc = cci(d).values; prev = np.r_[np.nan, cc[:-1]]
        days = np.array(sorted(set(d.day))); cut = days[int(len(days) * 0.7)]
        is_mask = (d.day < cut).values
        not_last = np.r_[d.day.values[1:] == d.day.values[:-1], False]
        base = {1: (prev <= 100) & (cc > 100), -1: (prev >= -100) & (cc < -100)}
        conf = {"NONE": {1: True, -1: True},
                f"{htf}>100": {1: hc > 100, -1: hc < -100},
                f"{htf}>0": {1: hc > 0, -1: hc < 0},
                f"{htf} just crossed": {1: (hc > 100) & (hp <= 100), -1: (hc < -100) & (hp >= -100)}}
        for cn, cv in conf.items():
            for side in (1, -1):
                idx = np.flatnonzero(base[side] & cv[side] & not_last)
                for Hh in holds:
                    t = trades_for(d, idx, Hh, side, cost)
                    if t.empty:
                        continue
                    t["is"] = is_mask[t.sig.values]
                    r = dict(sym=name, tf=tf, confirm=cn, side="LONG" if side == 1 else "SHORT", hold=Hh,
                             n_is=int(t["is"].sum()), n_oos=int((~t["is"]).sum()))
                    for part, sub in (("is", t[t["is"]]), ("oos", t[~t["is"]])):
                        if len(sub) < 5:
                            r.update({f"{part}_rs": np.nan, f"{part}_pf": np.nan, f"{part}_win": np.nan, f"{part}_beat": 0}); continue
                        pool = np.flatnonzero(not_last & (is_mask if part == "is" else ~is_mask))
                        rand = [trades_for(d, np.sort(rng.choice(pool, size=min(len(sub), len(pool)), replace=False)), Hh, side,
                                           cost).net_pts.mean() for _ in range(SEEDS)]
                        avg = sub.net_pts.mean()
                        r.update({f"{part}_rs": round(avg * rs), f"{part}_pf": round(pf(sub.net_pts), 2),
                                  f"{part}_win": round(100 * (sub.net_pts > 0).mean()), f"{part}_beat": int(sum(avg > x for x in rand))})
                    rows.append(r)
        print(name, tf, "done", flush=True)
    R = pd.DataFrame(rows)
    R["ok"] = ((R.is_rs > 0) & (R.oos_rs > 0) & (R.is_pf >= 1.15) & (R.oos_pf >= 1.15) & (R.n_is >= 30)
               & (R.is_beat == SEEDS) & (R.oos_beat == SEEDS))
    R["both_pos"] = (R.is_rs > 0) & (R.oos_rs > 0)
    R["conf"] = R.confirm.str.replace(r"^(1h|2h)", "HTF", regex=True)
    R.to_csv(OUT / "grid.csv", index=False)
    pd.set_option("display.width", 250)
    for col in ("is_win", "oos_win", "oos_rs"):
        print(f"\n=== {col} (mean over side x hold) ===")
        print(R.pivot_table(index=["sym", "tf"], columns="conf", values=col, aggfunc="mean").round(0).to_string())
    print("\n=== trades total ===")
    print(R.assign(n=R.n_is + R.n_oos).pivot_table(index=["sym", "tf"], columns="conf", values="n", aggfunc="mean").round(0).to_string())
    print("\nshare both-halves positive:", (R.groupby("conf").both_pos.mean() * 100).round(0).to_dict())
    print(f"passing: {int(R.ok.sum())} of {len(R)}"); print(R[R.ok].to_string(index=False) if R.ok.any() else "")


if __name__ == "__main__":
    main()
