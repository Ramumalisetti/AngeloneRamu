"""MORNING CCI + HIGH-BREAK (user, 18 Dec 2026): "CCI cross on the 09:15 first candle, then price crosses
that candle's HIGH by ~0.2% -> buy CE". Mirror (PE) tested too: CCI cross down, LOW broken by X%.

Data: data/index_intraday/<NAME>_15m.csv (spot 15m, 2016-2026). CCI(20) on 15m, continuous across days.
Signal day: on the 09:15 bar CCI crosses ABOVE +L (prev bar = yesterday's last bar <= L < 09:15 bar).
Variants: L in {0, 90, 100}; "ABOVE" (09:15 CCI > 100, no cross needed); "NONE" (no CCI filter = ablation).
Entry: buy-stop at high0 x (1+X), X in {0.1, 0.2, 0.3}%, on any bar from 09:30 that STARTS <= 14:00.
  fill = max(bar open, trigger) (gap-through fills at the open). No look-ahead: trigger fixed at 09:30.
Exit: EOD (last bar close) or STOP at 09:15 low (checked from the bar AFTER entry; entry-bar close below stop exits at close).
Cost (index futures proxy): NIFTY 2 pts + 60/65 + STT 0.02%; BANKNIFTY 6 pts + 60/30 + 0.02%.
CE note: an ATM CE moves ~0.5x the index, pays theta; futures points are the cleanest test of the direction edge.
Split: first 70% of days IS, rest OOS. Baseline: 20 seeds, same signal days, random entry bar 09:30-14:00, same exit.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from trading.execution.stochrsi_alerts import cci  # noqa: E402
from trading.research.stochrsi_angle_adx_mcx_lab import adx  # noqa: E402

SPEC = {"NIFTY": (2.0 + 60 / 65, 65), "BANKNIFTY": (6.0 + 60 / 30, 30)}
OUT = ROOT / "data" / "backtests" / "morning_cci_break"
SEEDS = 20


def load(name):
    d = pd.read_csv(ROOT / "data" / "index_intraday" / f"{name}_15m.csv")
    d["ts"] = pd.to_datetime(d["datetime"].astype(str).str[:19])
    d = d.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    d["day"] = d.ts.dt.date
    d["cci"] = cci(d).values
    a, pdi, mdi = adx(d)
    d["adx"], d["pdi"], d["mdi"] = a.values, pdi.values, mdi.values
    return d


def day_trade(g, side, X, stop_mode, entry_j=None, okj=None):
    """g = one day's bars (reset index). Returns (entry_px, exit_px, entry_j) or None."""
    o, h, l, c = g.open.values, g.high.values, g.low.values, g.close.values
    last_ok = np.flatnonzero(g.ts.dt.time.values <= pd.Timestamp("14:00").time())
    if len(last_ok) < 2:
        return None
    jmax = last_ok[-1]
    if entry_j is None:
        trig = h[0] * (1 + X) if side == 1 else l[0] * (1 - X)
        for j in range(1, jmax + 1):
            if okj is not None and not okj[j]:
                continue
            if (side == 1 and h[j] >= trig) or (side == -1 and l[j] <= trig):
                px = max(o[j], trig) if side == 1 else min(o[j], trig)
                break
        else:
            return None
    else:
        j, px = entry_j, o[entry_j]
    stop = l[0] if side == 1 else h[0]
    if stop_mode == "STOP":
        if (side == 1 and c[j] < stop) or (side == -1 and c[j] > stop):
            return px, c[j], j
        for k in range(j + 1, len(g)):
            if (side == 1 and l[k] <= stop) or (side == -1 and h[k] >= stop):
                ex = min(o[k], stop) if side == 1 else max(o[k], stop)
                return px, ex, j
    return px, c[-1], j


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, keep = [], {}
    for name, (fixed, rs) in SPEC.items():
        d = load(name)
        days = sorted(d.day.unique())
        cut = days[int(len(days) * 0.7)]
        groups = {k: g.reset_index(drop=True) for k, g in d.groupby("day")}
        prev_cci = d.cci.shift(1)
        first_idx = d.groupby("day").head(1).index
        f = pd.DataFrame({"day": d.day[first_idx].values, "c0": d.cci[first_idx].values,
                          "cp": prev_cci[first_idx].values}).dropna()
        nyears = (pd.Timestamp(days[-1]) - pd.Timestamp(days[0])).days / 365.25
        for side in (1, -1):
            for filt in ("CROSS0", "CROSS90", "CROSS100", "ABOVE100", "NONE"):
                if filt == "NONE":
                    sig = f
                elif filt == "ABOVE100":
                    sig = f[f.c0 * side > 100]
                else:
                    L = int(filt[5:])
                    sig = f[(f.cp * side <= L) & (f.c0 * side > L)]
                for X in (0.001, 0.002, 0.003):
                    for stop_mode in ("EOD", "STOP"):
                        tr = []
                        for day in sig.day:
                            r = day_trade(groups[day], side, X, stop_mode)
                            if r:
                                px, ex, j = r
                                net = side * (ex - px) - fixed - 0.0002 * px
                                tr.append((day, j, px, ex, net))
                        if len(tr) < 10:
                            continue
                        t = pd.DataFrame(tr, columns=["day", "j", "px", "ex", "net"])
                        t["is"] = t.day < cut
                        # random baseline: same traded days, random entry bar 09:30..14:00
                        rng = np.random.default_rng(7)
                        base = {"is": [], "oos": []}
                        for s in range(SEEDS):
                            bn = []
                            for day in t.day:
                                g = groups[day]
                                jmax = np.flatnonzero(g.ts.dt.time.values <= pd.Timestamp("14:00").time())[-1]
                                jr = int(rng.integers(1, jmax + 1))
                                px, ex, _ = day_trade(g, side, X, stop_mode, entry_j=jr)
                                bn.append(side * (ex - px) - fixed - 0.0002 * px)
                            bn = np.array(bn)
                            base["is"].append(bn[t["is"].values].mean())
                            base["oos"].append(bn[~t["is"].values].mean())
                        r = dict(sym=name, side="CE" if side == 1 else "PE", cci=filt, X=f"{X*100:.1f}%", exit=stop_mode,
                                 days=len(sig), trades=len(t), per_yr=round(len(t) / nyears, 1),
                                 win=round((t.net > 0).mean() * 100), avg_pts=round(t.net.mean(), 1),
                                 rs_yr=round(t.net.sum() * rs / nyears))
                        for p, sub in (("is", t[t["is"]]), ("oos", t[~t["is"]])):
                            r[f"{p}_n"] = len(sub)
                            r[f"{p}_avg"] = round(sub.net.mean(), 1)
                            r[f"{p}_beats"] = int(sum(sub.net.mean() > b for b in base[p]))
                        cum = (t.net * rs).cumsum()
                        r["maxdd_rs"] = round((cum - cum.cummax()).min())
                        rows.append(r)
                        keep[(name, r["side"], filt, r["X"], stop_mode)] = t
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "grid.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 500)
    print(R.to_string(index=False))
    t = keep.get(("NIFTY", "CE", "CROSS100", "0.2%", "EOD"))
    if t is not None:
        t.to_csv(OUT / "nifty_ce_cross100_0.2_eod.csv", index=False)
        print("\nsample trades:\n", t.tail(8).to_string(index=False))




def main_dmi():
    """User add-on (18 Dec 2026): +DI > -DI and ADX > 25 (CE); mirror -DI > +DI, ADX > 25 (PE).
    DMI(14)/ADX(14) Wilder on 15m. WHERE: 'AT915' = on the closed 09:15 bar; 'ATENTRY' = on the last CLOSED bar
    before the breakout bar (j-1), so no look-ahead. ADX 20/25/30 for robustness. X 0.2%, both exits."""
    rows = []
    for name, (fixed, rs) in SPEC.items():
        d = load(name)
        days = sorted(d.day.unique())
        cut = days[int(len(days) * 0.7)]
        nyears = (pd.Timestamp(days[-1]) - pd.Timestamp(days[0])).days / 365.25
        groups = {k: g.reset_index(drop=True) for k, g in d.groupby("day")}
        prev_cci = d.cci.shift(1)
        fi = d.groupby("day").head(1).index
        f = pd.DataFrame({"day": d.day[fi].values, "c0": d.cci[fi].values, "cp": prev_cci[fi].values}).dropna()
        for side in (1, -1):
            for filt in ("CROSS0", "CROSS100", "NONE"):
                sig = f if filt == "NONE" else f[(f.cp * side <= int(filt[5:])) & (f.c0 * side > int(filt[5:]))]
                for where in ("OFF", "AT915", "ATENTRY"):
                    for A in ((25,) if where == "OFF" else (20, 25, 30)):
                        for X in (0.002,):
                            for stop_mode in ("EOD", "STOP"):
                                tr = []
                                for day in sig.day:
                                    g = groups[day]
                                    di_ok = ((g.pdi - g.mdi) * side > 0) & (g.adx > A)
                                    okj = None
                                    if where == "AT915" and not di_ok.iat[0]:
                                        continue
                                    if where == "ATENTRY":
                                        okj = np.r_[False, di_ok.values[:-1]]   # bar j allowed if bar j-1 (closed) qualifies
                                    r = day_trade(g, side, X, stop_mode, okj=okj)
                                    if r:
                                        px, ex, j = r
                                        tr.append((day, j, px, ex, side * (ex - px) - fixed - 0.0002 * px))
                                if len(tr) < 10:
                                    continue
                                t = pd.DataFrame(tr, columns=["day", "j", "px", "ex", "net"])
                                t["is"] = t.day < cut
                                rng = np.random.default_rng(7)
                                base = {"is": [], "oos": []}
                                for s in range(SEEDS):
                                    bn = []
                                    for day in t.day:
                                        g = groups[day]
                                        jmax = np.flatnonzero(g.ts.dt.time.values <= pd.Timestamp("14:00").time())[-1]
                                        px, ex, _ = day_trade(g, side, X, stop_mode, entry_j=int(rng.integers(1, jmax + 1)))
                                        bn.append(side * (ex - px) - fixed - 0.0002 * px)
                                    bn = np.array(bn)
                                    base["is"].append(bn[t["is"].values].mean())
                                    base["oos"].append(bn[~t["is"].values].mean())
                                cum = (t.net * rs).cumsum()
                                r = dict(sym=name, side="CE" if side == 1 else "PE", cci=filt, dmi=where, adx=A, exit=stop_mode,
                                         trades=len(t), per_yr=round(len(t) / nyears, 1), win=round((t.net > 0).mean() * 100),
                                         avg_pts=round(t.net.mean(), 1), rs_yr=round(t.net.sum() * rs / nyears),
                                         maxdd_rs=round((cum - cum.cummax()).min()))
                                for p, sub in (("is", t[t["is"]]), ("oos", t[~t["is"]])):
                                    r[f"{p}_n"], r[f"{p}_avg"] = len(sub), round(sub.net.mean(), 1)
                                    r[f"{p}_beats"] = int(sum(sub.net.mean() > b for b in base[p]))
                                rows.append(r)
                                if (name, side, filt, where, A, stop_mode) == ("NIFTY", 1, "CROSS100", "AT915", 25, "EOD"):
                                    t.to_csv(OUT / "nifty_ce_cross100_dmi915_eod.csv", index=False)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "grid_dmi.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 500)
    print(R.to_string(index=False))


if __name__ == "__main__":
    main_dmi() if "--dmi" in sys.argv else main()
