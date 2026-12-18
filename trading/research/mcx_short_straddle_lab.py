"""MCX intraday SHORT STRADDLE timing lab: CRUDEOIL, NATURALGAS, GOLD options (user request, 16 Dec 2026).

REAL option prices: Angel One 5-minute candles of every listed strike near the money (download_crude_options.py
--expiry X -> data/mcx_options/<NAME>_<EXPIRY>/). Angel serves only still-listed contracts, so the sample is the
last ~2.5 months (Oct-Dec 2026), 2 expiries per commodity. Small sample -> treat results as a first look.

Each trading day, for each ENTRY time T and EXIT time X (X > T):
  expiry  : nearest expiry with > 2 calendar days left (no expiry-day trades)
  strike  : ATM = listed strike nearest the futures price at the close of the candle before T
  entry   : SELL CE + PE at the OPEN of the 5m candle starting at T (both legs must trade in that candle, else skip)
  stop    : none / combined premium >= 1.3x / 1.5x entry credit (checked on 5m closes, legs forward-filled;
            filled at the next candle's open, or that close if none)
  exit    : last close at or before X (legs forward-filled)
Costs: slippage per leg per side (CRUDEOIL 1 pt, NATURALGAS 0.3 pt, GOLD 15 pt), Rs 20 per order, CTT 0.05% of
sold premium. Money per BIG lot (CRUDEOIL 100 bbl, NATURALGAS 1250 mmBtu, GOLD 1 kg quoted per 10 g = x100) and per
MINI lot (CRUDEOILM 10, NATGASMINI 250, GOLDM 100 g) assuming the same option prices.
Split: first half of the days vs second half. A timing is only interesting if it is positive in BOTH halves and its
neighbouring entry times are positive too.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "backtests" / "mcx_short_straddle"
SPEC = {  # slippage pts per leg per side, Rs per point big lot, Rs per point mini lot, mini name
    "CRUDEOIL": (1.0, 100, 10, "CRUDEOILM"),
    "NATURALGAS": (0.3, 1250, 250, "NATGASMINI"),
    "GOLD": (15.0, 100, 10, "GOLDM"),
}
ENTRIES = ["09:15", "10:00", "11:00", "12:00", "13:00", "14:00", "15:00", "16:00", "17:00", "18:00", "19:00", "20:00", "21:00"]
EXITS = ["15:00", "17:00", "19:00", "21:00", "23:00"]
STOPS = [0, 1.3, 1.5]


def load(name: str):
    opts, futs = [], []
    for d in sorted((ROOT / "data" / "mcx_options").glob(f"{name}_*")):
        exp = pd.Timestamp(pd.to_datetime(d.name.split("_")[1], format="%d%b%Y"))
        if not (d / "opt_5m.csv").exists():
            continue
        o = pd.read_csv(d / "opt_5m.csv")
        o["exp"] = exp
        opts.append(o)
        f = pd.read_csv(d / "fut_5m.csv")
        f["exp"] = exp
        futs.append(f)
    if not opts:
        return None, None
    o = pd.concat(opts, ignore_index=True)
    f = pd.concat(futs, ignore_index=True)
    for x in (o, f):
        x["ts"] = pd.to_datetime(x["datetime"].astype(str).str[:19])
        x["day"] = x.ts.dt.normalize()
        x["hm"] = x.ts.dt.strftime("%H:%M")
    return o, f


def simulate(o, f, name):
    slip, _, _, _ = SPEC[name]
    rows = []
    for day, fd in f.groupby("day"):
        exps = sorted(e for e in fd.exp.unique() if (e - day).days > 2)
        if not exps:
            continue
        exp = exps[0]
        fu = fd[fd.exp == exp].sort_values("ts")
        od = o[(o.day == day) & (o.exp == exp)]
        if fu.empty or od.empty:
            continue
        piv = {t: g.pivot_table(index="ts", columns="strike", values=["open", "close"], aggfunc="first")
               for t, g in od.groupby("type")}
        if set(piv) != {"CE", "PE"}:
            continue
        strikes = np.array(sorted(set(od.strike)))
        for T in ENTRIES:
            tT = day + pd.Timedelta(hours=int(T[:2]), minutes=int(T[3:]))
            before = fu[fu.ts < tT]
            if before.empty:
                continue
            F = before.close.iat[-1]
            K = strikes[np.abs(strikes - F).argmin()]
            legs = {}
            for typ in ("CE", "PE"):
                p = piv[typ]
                if ("open", K) not in p.columns or tT not in p.index or pd.isna(p.at[tT, ("open", K)]):
                    break
                legs[typ] = p[("close", K)].ffill()
                legs[typ + "_in"] = float(p.at[tT, ("open", K)])
            else:
                credit = legs["CE_in"] + legs["PE_in"]
                path = (legs["CE"].add(legs["PE"], fill_value=np.nan)).dropna()
                path = path[path.index >= tT]
                if path.empty:
                    continue
                opn = {typ: piv[typ][("open", K)] for typ in ("CE", "PE")}
                for X in EXITS:
                    tX = day + pd.Timedelta(hours=int(X[:2]), minutes=int(X[3:]))
                    if tX <= tT + pd.Timedelta(minutes=30):
                        continue
                    seg = path[path.index < tX]          # candles that CLOSE by X (start < X)
                    if seg.empty:
                        continue
                    for S in STOPS:
                        exit_val, why = None, "time"
                        if S:
                            hit = seg[seg >= S * credit]
                            if len(hit):
                                h = hit.index[0]
                                nxt = [ts for ts in path.index if ts > h]
                                if nxt:
                                    n0 = nxt[0]
                                    vals = [opn[t].get(n0, np.nan) for t in ("CE", "PE")]
                                    exit_val = float(np.nansum(vals)) if not any(np.isnan(vals)) else float(path[n0])
                                else:
                                    exit_val = float(hit.iat[0])
                                why = "stop"
                        if exit_val is None:
                            exit_val = float(seg.iat[-1])
                        gross = credit - exit_val
                        net = gross - 4 * slip
                        rows.append(dict(day=day.date(), exp=exp.date(), entry=T, exit=X, stop=S, strike=K, fut=F,
                                         credit=round(credit, 2), exit_val=round(exit_val, 2), why=why,
                                         gross_pts=round(gross, 2), net_pts=round(net, 2)))
    return pd.DataFrame(rows)


def money(t, name):
    _, big, mini, _ = SPEC[name]
    # Rs 20 x 4 orders, CTT 0.05% on sold premium (both legs)
    fixed_big = 80 + 0.0005 * t.credit * big
    fixed_mini = 80 + 0.0005 * t.credit * mini
    t["rs_big"] = (t.net_pts * big - fixed_big).round()
    t["rs_mini"] = (t.net_pts * mini - fixed_mini).round()
    return t


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    allres = []
    for name in SPEC:
        o, f = load(name)
        if o is None:
            print(name, "no option data")
            continue
        t = simulate(o, f, name)
        if t.empty:
            print(name, "no trades")
            continue
        t = money(t, name)
        t.to_csv(OUT / f"{name}_trades.csv", index=False)
        days = sorted(t.day.unique())
        half = days[len(days) // 2]
        print(f"\n===== {name}: {len(days)} days {days[0]} .. {days[-1]} (mini = {SPEC[name][3]}) =====")
        g = t.groupby(["entry", "exit", "stop"])
        res = g[[c for c in t.columns if c not in ("entry", "exit", "stop")]].apply(lambda x: pd.Series(dict(
            n=len(x), win=round(100 * (x.rs_big > 0).mean()), avg_mini=round(x.rs_mini.mean()),
            h1_mini=np.round(x[x.day < half].rs_mini.mean()), h2_mini=np.round(x[x.day >= half].rs_mini.mean()),
            worst_mini=x.rs_mini.min(), credit_pts=round(x.credit.mean(), 1)))).reset_index()
        res["name"] = name
        allres.append(res)
        best = res[(res.h1_mini > 0) & (res.h2_mini > 0)].sort_values("avg_mini", ascending=False)
        pd.set_option("display.width", 220)
        print("Rs per MINI lot per day, no stop, by entry (rows) x exit (cols):")
        print(res[res.stop == 0].pivot(index="entry", columns="exit", values="avg_mini").reindex(ENTRIES).to_string())
        print("\npositive in BOTH halves (top 12):")
        print(best.head(12)[["entry", "exit", "stop", "n", "win", "avg_mini", "h1_mini", "h2_mini", "worst_mini", "credit_pts"]].to_string(index=False))
        print(f"cells positive in both halves: {len(best)} of {len(res)}")
    if allres:
        pd.concat(allres).to_csv(OUT / "summary.csv", index=False)


if __name__ == "__main__":
    main()
