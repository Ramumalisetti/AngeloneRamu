"""User idea (17 Dec 2026): "Nifty does not rise continuously, it falls and recovers -> trade that".
Daily NIFTY 2010-2026, futures-like, cost 0.05% round trip, next-open fills, IS 2010-19 / OOS 2020-26.
  BUY-DIP  : Nifty closes >= X% below its highest close of the last N days -> buy next open;
             exit when the close gets back to that high (recovered), or after H days, or stop -S% from entry (on close).
  SELL-RIP : mirror (closes >= X% above the N-day lowest close -> short).
Random baseline: same number of trades, same exit rules, random entry days (20 seeds).
Money: Rs per NIFTY lot (65) per trade at the period's average index level.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
COST, LOT, SEEDS = 0.0005, 65, 20


def load():
    d = pd.read_csv(ROOT / "data" / "index_daily" / "NIFTY_1D.csv")
    d["dt"] = pd.to_datetime(d.datetime.astype(str).str[:10])
    return d[["dt", "open", "high", "low", "close"]].reset_index(drop=True)


def trades(d, sig, ref, side, H, S):
    o, c = d.open.values, d.close.values
    out, busy = [], -1
    for i in np.flatnonzero(sig):
        e = i + 1
        if e >= len(d) or e <= busy:
            continue
        x = None
        for j in range(e, min(e + H, len(d))):
            r = side * (c[j] / o[e] - 1)
            if (side > 0 and c[j] >= ref[i]) or (side < 0 and c[j] <= ref[i]) or r <= -S / 100:
                x = j
                break
        x = x if x is not None else min(e + H - 1, len(d) - 1)
        out.append((i, e, x, side * (c[x] / o[e] - 1) - COST))
        busy = x
    return pd.DataFrame(out, columns=["sig", "ent", "ext", "ret"])


def main():
    d = load()
    c = d.close
    ism = (d.dt < "2020-01-01").values
    rng = np.random.default_rng(11)
    rows = []
    for N in (5, 10, 20):
        hi, lo = c.rolling(N).max(), c.rolling(N).min()
        for X in (1.5, 2.5, 4.0):
            for H in (5, 10, 20):
                for S in (2.0, 4.0, 100.0):
                    for side, sig, ref in ((1, (c <= hi * (1 - X / 100)).values, hi.values),
                                           (-1, (c >= lo * (1 + X / 100)).values, lo.values)):
                        t = trades(d, sig, ref, side, H, S)
                        if t.empty:
                            continue
                        t["is"] = ism[t.sig]
                        r = dict(rule="BUY-DIP" if side > 0 else "SELL-RIP", N=N, X=X, H=H, S=S)
                        for part, m in (("is", t["is"]), ("oos", ~t["is"])):
                            sub = t[m]
                            if len(sub) < 10:
                                r[f"{part}_n"] = len(sub)
                                continue
                            pool = np.flatnonzero(ism if part == "is" else ~ism)[:-H - 1]
                            rand = []
                            for _ in range(SEEDS):
                                ri = np.zeros(len(d), bool)
                                ri[rng.choice(pool, size=len(sub), replace=False)] = True
                                rand.append(trades(d, ri, ref, side, H, S).ret.mean())
                            lvl = d.close[(ism if part == "is" else ~ism)].mean()
                            r.update({f"{part}_n": len(sub), f"{part}_avg%": round(100 * sub.ret.mean(), 2),
                                      f"{part}_win": round(100 * (sub.ret > 0).mean()),
                                      f"{part}_rs": round(sub.ret.mean() * lvl * LOT),
                                      f"{part}_beat": int(sum(sub.ret.mean() > x for x in rand))})
                        rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "data" / "backtests" / "nifty_fall_recover.csv", index=False)
    pd.set_option("display.width", 220)
    ok = R[(R["is_avg%"] > 0) & (R["oos_avg%"] > 0) & (R.is_beat >= 19) & (R.oos_beat >= 19) & (R.is_n >= 30)]
    print(f"cells passing (both periods positive, beat >= 19/20 random seeds, >= 30 IS trades): {len(ok)} of {len(R)}")
    print(ok.sort_values("oos_rs", ascending=False).head(15).to_string(index=False))
    print("\n% of cells positive in BOTH periods:")
    print((R.assign(b=(R["is_avg%"] > 0) & (R["oos_avg%"] > 0)).groupby("rule").b.mean() * 100).round(0).to_string())
    print("\nexample BUY-DIP N10 X2.5 H10, all stops:")
    print(R[(R.rule == "BUY-DIP") & (R.N == 10) & (R.X == 2.5) & (R.H == 10)].to_string(index=False))


if __name__ == "__main__":
    main()
