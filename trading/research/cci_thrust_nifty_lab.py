"""FAST CCI THRUST on NIFTY / BANKNIFTY intraday (user, 16 Dec 2026): same rule as cci_thrust_mcx_lab.py,
with the MORNING (first, 09:15) candle IGNORED as a signal candle (user request). Also run with it for comparison.
Data: data/index_intraday/<NAME>_15m.csv (index spot 15m, 2016-2026); 1h = 15m grouped by clock hour.
Cost (data-and-caveats.md, intraday futures): NIFTY 2 pts slip + Rs 60/65 lot + STT 0.02%; BANKNIFTY 6 pts + 60/30 + 0.02%.
Trades are intraday (exit at the day's last candle at the latest). Split: first 70% of sessions IS, rest OOS. 20-seed random baseline.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from trading.execution.stochrsi_alerts import cci  # noqa: E402
from trading.research.cci_thrust_mcx_lab import thrust  # noqa: E402
from trading.research.stochrsi_angle_adx_mcx_lab import pf, trades_for  # noqa: E402

SPEC = {"NIFTY": (2.0 + 60 / 65, 65), "BANKNIFTY": (6.0 + 60 / 30, 30)}   # fixed pts round trip, Rs per point (1 lot)
HOLDS = {"15m": (2, 4, 8), "1h": (1, 2, 4)}
SEEDS = 20
OUT = ROOT / "data" / "backtests" / "cci_thrust"


def load(name: str, tf: str) -> pd.DataFrame:
    d = pd.read_csv(ROOT / "data" / "index_intraday" / f"{name}_15m.csv")
    d["ts"] = pd.to_datetime(d["datetime"].astype(str).str[:19])
    d = d.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    if tf == "1h":
        d = (d.set_index("ts").groupby(pd.Grouper(freq="1h"))
             .agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
             .dropna().reset_index())
    d["day"] = d.ts.dt.date
    return d


def run_trades(d, idx_up, idx_dn, H, fixed):
    ts = []
    for idx, sd in ((idx_up, 1), (idx_dn, -1)):
        t = trades_for(d, idx, H, sd, fixed)           # engine subtracts fixed + 0.01% of exit
        if len(t):
            t["net_pts"] -= 0.0001 * t.px_out            # STT 0.02% in total
            ts.append(t.assign(side=sd))
    return pd.concat(ts, ignore_index=True) if ts else pd.DataFrame()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, (fixed, rs) in SPEC.items():
        for tf in HOLDS:
            d = load(name, tf)
            c = cci(d).values
            days = np.array(sorted(set(d.day)))
            cut = days[int(len(days) * 0.7)]
            ism = (d.day < cut).values
            nl = np.r_[d.day.values[1:] == d.day.values[:-1], False]
            first = np.r_[True, d.day.values[1:] != d.day.values[:-1]]
            rng = np.random.default_rng(5)
            for skip in (True, False):
                ok_bar = nl & (~first if skip else True)
                for L in (80, 90, 100):
                    for P in (60, 80, 100):
                        for N in (2, 3, 5):
                            up, dn = thrust(c, L, P, N)
                            for rule in ("MOM", "FADE"):
                                a, b = (up, dn) if rule == "MOM" else (dn, up)   # FADE: sell the up-thrust, buy the down-thrust
                                for H in HOLDS[tf]:
                                    t = run_trades(d, np.flatnonzero(a & ok_bar), np.flatnonzero(b & ok_bar), H, fixed)
                                    if t.empty:
                                        continue
                                    t["is"] = ism[t.sig.values]
                                    r = dict(sym=name, tf=tf, skip_first=skip, L=L, P=P, N=N, rule=rule, hold=H,
                                             n_is=int(t["is"].sum()), n_oos=int((~t["is"]).sum()))
                                    for part, sub in (("is", t[t["is"]]), ("oos", t[~t["is"]])):
                                        if len(sub) < 5:
                                            r.update({f"{part}_rs": np.nan, f"{part}_pf": np.nan, f"{part}_beat": 0})
                                            continue
                                        pool = np.flatnonzero(ok_bar & (ism if part == "is" else ~ism))
                                        rand = []
                                        for _ in range(SEEDS):
                                            ri = np.sort(rng.choice(pool, size=len(sub), replace=False))
                                            sides = rng.choice(sub.side.values, size=len(sub))
                                            rt = run_trades(d, ri[sides == 1], ri[sides == -1], H, fixed)
                                            rand.append(rt.net_pts.mean())
                                        avg = sub.net_pts.mean()
                                        r.update({f"{part}_rs": round(avg * rs), f"{part}_pf": round(pf(sub.net_pts), 2),
                                                  f"{part}_beat": int(sum(avg > x for x in rand))})
                                    rows.append(r)
            print(f"{name} {tf} done", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "grid_nifty.csv", index=False)
    R["ok"] = ((R.is_rs > 0) & (R.oos_rs > 0) & (R.is_pf >= 1.15) & (R.oos_pf >= 1.15) & (R.n_is >= 30)
               & (R.is_beat == SEEDS) & (R.oos_beat == SEEDS))
    pd.set_option("display.width", 250)
    u = R[(R.L == 90) & (R.P == 80) & (R.N == 3) & R.skip_first]
    print("\n=== user's rule (L90 P80 N3), morning candle ignored, Rs per lot per trade ===")
    print(u[["sym", "tf", "rule", "hold", "n_is", "n_oos", "is_rs", "oos_rs", "is_pf", "oos_pf", "is_beat", "oos_beat"]].to_string(index=False))
    print(f"\n=== cells passing ALL rules: {int(R.ok.sum())} of {len(R)}")
    if R.ok.any():
        print(R[R.ok][["sym", "tf", "skip_first", "rule", "L", "P", "N", "hold", "n_is", "n_oos", "is_rs", "oos_rs", "is_pf", "oos_pf"]].to_string(index=False))
    g = R.assign(both=(R.is_rs > 0) & (R.oos_rs > 0)).groupby(["sym", "tf", "skip_first", "rule"]).both.mean().unstack() * 100
    print("\n% of grid cells net > 0 in BOTH halves:\n", g.round(0).to_string())


if __name__ == "__main__":
    main()
