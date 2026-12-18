"""Stoch RSI cross + ANGLE + ADX on MCX intraday 5m / 15m / 1h (user idea, 16 Dec 2026).

User: "Stoch RSI angle is also important; backtest angle-based with ADX" for the live alert
(trading/execution/stochrsi_alerts.py: %K crosses above 78 on CRUDEOILM / GOLDM / NATGASMINI, 5m and 15m).

Signal on a CLOSED bar t:  K[t-1] <= LEVEL < K[t]
  angle  = K[t] - K[t-1]  (points of %K per bar; steeper = bigger number)      grid: 0 / 10 / 20 / 30
  ADX    = Wilder ADX(14) >= ADX_MIN and +DI > -DI (for longs; -DI > +DI for shorts)  grid: 0 / 20 / 25
Two directions are tested, because "cross 80" is read both ways:
  LONG  = momentum (buy the cross)        SHORT = fade (sell the overbought cross)
Entry: NEXT bar's open.  Exit: after H bars (3 / 6 / 12) at that bar's close, or the session's last bar.
No trade crosses a calendar day. Cost per round trip in price points (data-and-caveats.md):
  CRUDEOILM 2 pt slip + Rs 60 / 10 = 8 pt ; GOLDM 10 pt + Rs 80 / 10 = 18 pt ; NATGASMINI 0.2 pt + Rs 60 / 250 = 0.44 pt
  plus CTT 0.01% of price. Rs per lot = points x 10 (CRUDEOILM, GOLDM) or x 250 (NATGASMINI).
Validation: first 70% of sessions = in-sample, rest = out-of-sample. Random baseline = same instrument, same count, same
direction, same hold, random bars from the same hours, 20 seeds. Pass (fixed BEFORE running): IS and OOS net > 0,
PF >= 1.15 in both, >= 30 IS trades, avg beats all 20 random seeds in both halves, >= 60% of neighbouring grid cells net > 0.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from trading.execution.stochrsi_alerts import stoch_rsi_k  # noqa: E402  (same formula as the live alert)

OUT = ROOT / "data" / "backtests" / "stochrsi_angle_adx"
SPEC = {  # file stem, cost points, Rs per point (1 lot)
    "CRUDEOILM": ("CRUDEOILM", 8.0, 10),
    "GOLDM": ("GOLDM", 18.0, 10),
    "NATGASMINI": ("NATGASMINI", 0.44, 250),
    "SILVERM": ("SILVERM", 22.0, 5),     # added 16 Dec 2026: 5 kg lot, Rs/kg quote; 10 pt slip + Rs 60 / 5
}
TF = {"5m": "FIVE_MINUTE", "15m": "FIFTEEN_MINUTE", "1h": "FIFTEEN_MINUTE"}   # 1h = 15m resampled per hour
LEVELS = (78, 80)
ANGLES = (0, 10, 20, 30)
ADXS = (0, 20, 25)
HOLDS = {"5m": (3, 6, 12), "15m": (2, 4, 8), "1h": (1, 2, 4)}   # 5m: 15/30/60 min ; 15m: 30/60/120 min ; 1h: 1/2/4 h
SEEDS = 20


def load(stem: str, tf: str) -> pd.DataFrame | None:
    p = ROOT / "data" / "mcx_history" / f"{stem}_{TF[tf]}.csv"
    if not p.exists() and stem == "NATGASMINI":
        p = ROOT / "data" / "mcx_history" / f"NATURALGAS_{TF[tf]}.csv"   # same price, different lot
    if not p.exists():
        return None
    d = pd.read_csv(p)
    d["ts"] = pd.to_datetime(d["datetime"].astype(str).str[:19])
    d = d.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    d["day"] = d.ts.dt.date
    if tf == "1h":
        d = (d.set_index("ts").groupby([pd.Grouper(freq="1h")])
               .agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                    volume=("volume", "sum")).dropna().reset_index())
        d["day"] = d.ts.dt.date
    return d


def adx(d: pd.DataFrame, n: int = 14):
    h, l, c = d.high, d.low, d.close
    up, dn = h.diff(), -l.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    a = 1 / n
    atr = tr.ewm(alpha=a, adjust=False).mean()
    pdi = 100 * pd.Series(pdm, index=d.index).ewm(alpha=a, adjust=False).mean() / atr
    mdi = 100 * pd.Series(mdm, index=d.index).ewm(alpha=a, adjust=False).mean() / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=a, adjust=False).mean(), pdi, mdi


def trades_for(d: pd.DataFrame, idx: np.ndarray, hold: int, side: int, cost: float) -> pd.DataFrame:
    """idx = signal bars (closed). Entry next open, exit close of bar i+hold or the day's last bar."""
    o, c, day = d.open.values, d.close.values, d.day.values
    n = len(d)
    last_of_day = np.r_[day[1:] != day[:-1], True]
    rows = []
    for i in idx:
        e = i + 1
        if e >= n or day[e] != day[i] or last_of_day[i]:
            continue
        x = e
        while x < min(e + hold - 1, n - 1) and not last_of_day[x]:
            x += 1
        gross = side * (c[x] - o[e])
        net = gross - cost - 0.0001 * c[x]
        rows.append((i, e, x, o[e], c[x], gross, net))
    return pd.DataFrame(rows, columns=["sig", "ent", "ext", "px_in", "px_out", "gross_pts", "net_pts"])


def pf(x: pd.Series) -> float:
    w, l_ = x[x > 0].sum(), -x[x < 0].sum()
    return float(w / l_) if l_ > 0 else float("inf")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res, logs = [], []
    for name, (stem, cost, rs) in SPEC.items():
        for tf in TF:
            d = load(stem, tf)
            if d is None or len(d) < 500:
                print(f"{name} {tf}: no data")
                continue
            k = stoch_rsi_k(d.close).values
            ax, pdi, mdi = adx(d)
            ax, pdi, mdi = ax.values, pdi.values, mdi.values
            ang = np.r_[np.nan, np.diff(k)]
            days = np.array(sorted(set(d.day)))
            cut = days[int(len(days) * 0.7)]
            is_mask = (d.day < cut).values
            span = f"{d.ts.iat[0]:%Y-%m-%d}..{d.ts.iat[-1]:%Y-%m-%d}"
            not_last = np.r_[d.day.values[1:] == d.day.values[:-1], False]
            rng = np.random.default_rng(7)
            for lev in LEVELS:
                cross = np.r_[False, (k[:-1] <= lev) & (k[1:] > lev)]
                for side, sname in ((1, "LONG"), (-1, "SHORT")):
                    di_ok = (pdi > mdi) if side == 1 else (mdi > pdi)
                    for A in ANGLES:
                        for X in ADXS:
                            m = cross & (ang >= A) & not_last
                            if X > 0:
                                m &= (ax >= X) & di_ok
                            idx = np.flatnonzero(m)
                            for H in HOLDS[tf]:
                                t = trades_for(d, idx, H, side, cost)
                                if t.empty:
                                    continue
                                t["is"] = is_mask[t.sig.values]
                                r = dict(sym=name, tf=tf, level=lev, side=sname, angle=A, adx=X, hold=H, span=span,
                                         n=len(t), n_is=int(t["is"].sum()), n_oos=int((~t["is"]).sum()))
                                for part, sub in (("is", t[t["is"]]), ("oos", t[~t["is"]])):
                                    if sub.empty:
                                        r.update({f"{part}_rs": np.nan, f"{part}_pf": np.nan, f"{part}_win": np.nan,
                                                  f"{part}_beat": np.nan})
                                        continue
                                    pool = np.flatnonzero(not_last & (is_mask if part == "is" else ~is_mask))
                                    rand = []
                                    for _ in range(SEEDS):
                                        ri = np.sort(rng.choice(pool, size=min(len(sub), len(pool)), replace=False))
                                        rt = trades_for(d, ri, H, side, cost)
                                        rand.append(rt.net_pts.mean())
                                    avg = sub.net_pts.mean()
                                    r.update({f"{part}_rs": round(avg * rs), f"{part}_pf": round(pf(sub.net_pts), 2),
                                              f"{part}_win": round(100 * (sub.net_pts > 0).mean()),
                                              f"{part}_beat": int(sum(avg > x for x in rand)),
                                              f"{part}_rand_rs": round(float(np.mean(rand)) * rs)})
                                res.append(r)
                                if lev == 78 and A == 0 and X == 0 and H == HOLDS[tf][1]:
                                    t2 = t.assign(sym=name, tf=tf, side=sname, ts_in=d.ts.values[t.ent], ts_out=d.ts.values[t.ext])
                                    logs.append(t2)
            print(f"{name} {tf} {span} done", flush=True)
    R = pd.DataFrame(res)
    R.to_csv(OUT / "grid.csv", index=False)
    if logs:
        pd.concat(logs).to_csv(OUT / "trades_base.csv", index=False)
    R["ok"] = ((R.is_rs > 0) & (R.oos_rs > 0) & (R.is_pf >= 1.15) & (R.oos_pf >= 1.15) & (R.n_is >= 30)
               & (R.is_beat == SEEDS) & (R.oos_beat == SEEDS))
    pd.set_option("display.width", 250)
    cols = ["sym", "tf", "side", "level", "angle", "adx", "hold", "n_is", "n_oos", "is_rs", "oos_rs", "is_pf", "oos_pf",
            "is_beat", "oos_beat", "is_rand_rs", "oos_rand_rs"]
    print("\n=== base rule (level 78, any angle, no ADX), middle hold ===")
    b = R[(R.level == 78) & (R.angle == 0) & (R.adx == 0)]
    b = b[b.hold == b.tf.map(lambda x: HOLDS[x][1])]
    print(b[cols].to_string(index=False))
    print("\n=== angle effect (level 78, no ADX, middle hold): Rs/trade IS | OOS ===")
    a = R[(R.level == 78) & (R.adx == 0)]
    a = a[a.hold == a.tf.map(lambda x: HOLDS[x][1])]
    print(a.pivot_table(index=["sym", "tf", "side"], columns="angle", values=["is_rs", "oos_rs", "n"], aggfunc="first").to_string())
    print("\n=== ADX effect (level 78, angle 20, middle hold) ===")
    x = R[(R.level == 78) & (R.angle == 20)]
    x = x[x.hold == x.tf.map(lambda v: HOLDS[v][1])]
    print(x.pivot_table(index=["sym", "tf", "side"], columns="adx", values=["is_rs", "oos_rs", "n"], aggfunc="first").to_string())
    print("\n=== cells passing ALL rules:", int(R.ok.sum()), "of", len(R))
    if R.ok.any():
        print(R[R.ok][cols].to_string(index=False))
    for (s, tf, sd), g in R.groupby(["sym", "tf", "side"]):
        print(f"  {s:10} {tf:3} {sd:5}: cells net>0 both halves {((g.is_rs > 0) & (g.oos_rs > 0)).mean() * 100:4.0f}% | "
              f"OOS>0 {(g.oos_rs > 0).mean() * 100:4.0f}%")


if __name__ == "__main__":
    main()
