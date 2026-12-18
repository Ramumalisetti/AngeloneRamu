"""Fibonacci pivot levels — intraday test on NIFTY / BANKNIFTY 15-minute bars (2016-2026).

Levels from the previous day's H/L/C:  P=(H+L+C)/3, range R=H-L
    R1=P+0.382R  R2=P+0.618R  R3=P+R      S1=P-0.382R  S2=P-0.618R  S3=P-R

Rules tested (one trade per side per day, entry at the NEXT bar's open, exit by 15:15 close):
  BREAKOUT : 15m close above R1 -> long, target R2, stop P   | close below S1 -> short, target S2, stop P
  BOUNCE   : bar low <= S1 and close back above S1 -> long, target P, stop S2 | mirror at R1 -> short
  OPEN_BIAS: day opens above P -> long at 09:30 open; below P -> short; exit 15:15
Same-bar stop and target: assume the stop (conservative).
Costs: 0.015% per side (index futures incl. slippage).
Baseline: random entry bar the same day (09:30-14:00), the direction the rule took, the same stop/target
distances in points; 200 repetitions -> percentile of the real rule.
Split: in-sample 2016-2020, out-of-sample 2021-2026.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
COST = 0.00015
REPS = 200


def load(name):
    d = pd.read_csv(ROOT / "data" / "index_intraday" / f"{name}_15m.csv")
    d["dt"] = pd.to_datetime(d["datetime"].str[:19])
    d["day"] = d["dt"].dt.date
    d["t"] = d["dt"].dt.strftime("%H:%M")
    return d[(d["t"] >= "09:15") & (d["t"] <= "15:15")].reset_index(drop=True)


def levels(d):
    g = d.groupby("day").agg(H=("high", "max"), L=("low", "min"), C=("close", "last"))
    P = (g.H + g.L + g.C) / 3
    R = g.H - g.L
    lv = pd.DataFrame({"P": P, "R1": P + .382 * R, "R2": P + .618 * R, "R3": P + R,
                       "S1": P - .382 * R, "S2": P - .618 * R, "S3": P - R}).shift(1)   # yesterday's -> today
    return lv.dropna()


def walk(o, h, l, c, i, side, stop, tgt):
    """From entry at open of bar i, walk to stop/target/last bar. Returns exit price."""
    for j in range(i, len(o)):
        if side > 0:
            if l[j] <= stop: return min(stop, o[j]) if j > i else stop
            if tgt is not None and h[j] >= tgt: return max(tgt, o[j]) if j > i else tgt
        else:
            if h[j] >= stop: return max(stop, o[j]) if j > i else stop
            if tgt is not None and l[j] <= tgt: return min(tgt, o[j]) if j > i else tgt
    return c[-1]


def day_trades(b, lv, rule):
    o, h, l, c = (b[k].to_numpy() for k in ("open", "high", "low", "close"))
    t = b["t"].to_numpy()
    out = []
    if rule == "OPEN_BIAS":
        i = int(np.argmax(t >= "09:30"))
        side = 1 if o[0] > lv.P else -1
        px = walk(o, h, l, c, i, side, -1e9 if side > 0 else 1e9, None)
        return [(side, i, o[i], px, None, None)]
    done = {1: False, -1: False}
    for k in range(len(o) - 1):
        if t[k + 1] > "14:30":
            break
        for side in (1, -1):
            if done[side]:
                continue
            if rule == "BREAKOUT":
                hit = c[k] > lv.R1 if side > 0 else c[k] < lv.S1
                stop, tgt = lv.P, (lv.R2 if side > 0 else lv.S2)
            else:  # BOUNCE
                hit = (l[k] <= lv.S1 < c[k]) if side > 0 else (h[k] >= lv.R1 > c[k])
                stop, tgt = (lv.S2 if side > 0 else lv.R2), lv.P
            if not hit:
                continue
            e = o[k + 1]
            if (side > 0 and (e <= stop or e >= tgt)) or (side < 0 and (e >= stop or e <= tgt)):
                done[side] = True
                continue
            px = walk(o, h, l, c, k + 1, side, stop, tgt)
            out.append((side, k + 1, e, px, abs(e - stop), abs(tgt - e)))
            done[side] = True
    return out


def ret(side, e, x):
    return side * (x - e) / e - 2 * COST


def run(name):
    d = load(name)
    lv = levels(d)
    days = {k: g.reset_index(drop=True) for k, g in d.groupby("day")}
    rng = np.random.default_rng(7)
    res = []
    for rule in ("BREAKOUT", "BOUNCE", "OPEN_BIAS"):
        rows = []
        for day, b in days.items():
            if day not in lv.index or len(b) < 20:
                continue
            for side, i, e, x, sd, td in day_trades(b, lv.loc[day], rule):
                r = ret(side, e, x)
                # random-timing twin: same direction, same stop/target distances, random entry bar
                o, h, l, c = (b[k].to_numpy() for k in ("open", "high", "low", "close"))
                cand = np.where((b["t"] >= "09:30") & (b["t"] <= "14:00"))[0]
                rr = []
                for _ in range(REPS if rule != "OPEN_BIAS" else 1):
                    j = int(rng.choice(cand))
                    ej = o[j]
                    if sd is None:
                        rr.append(ret(rng.choice([1, -1]), ej, c[-1])); continue
                    st = ej - side * sd; tg = ej + side * td
                    rr.append(ret(side, ej, walk(o, h, l, c, j, side, st, tg)))
                rows.append({"day": pd.Timestamp(day), "rule": rule, "side": side, "r": r, "rand": rr})
        res += rows
    t = pd.DataFrame(res)
    out = []
    for rule, g in t.groupby("rule", sort=False):
        for per, a, z in (("2016-20 IS", "2016", "2020-12-31"), ("2021-26 OOS", "2021", "2026-12-31")):
            x = g[(g.day >= a) & (g.day <= z)]
            if x.empty:
                continue
            yrs = (x.day.max() - x.day.min()).days / 365.25
            real = x.r.sum()
            if rule == "OPEN_BIAS":
                pct = float("nan")
            else:
                sims = np.array([sum(rr[k] for rr in x.rand) for k in range(REPS)])
                pct = (sims < real).mean() * 100
            out.append({"index": name, "rule": rule, "period": per, "trades": len(x),
                        "win%": round((x.r > 0).mean() * 100, 1), "avg %/trade": round(x.r.mean() * 100, 3),
                        "total %/yr": round(real * 100 / yrs, 1),
                        "beats random %": round(pct, 0)})
    return pd.DataFrame(out)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    names = sys.argv[1:] or ["NIFTY", "BANKNIFTY"]
    print(pd.concat([run(n) for n in names]).to_string(index=False))
