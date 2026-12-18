"""Gap-up -> fall -> reversal (re-entry long), Nifty 50 5m, Jun 2025 - Dec 2026 (8 Dec 2026).

Day qualifies: open >= prev day high * (1 + GAP).
Fall: price trades down to FALL level  (A) below VWAP, (B) fills >= 50% of the gap (prev close .. open), (C) below prev close.
Reversal trigger (on a closed candle, after the fall, before CUTOFF):
  VWAP  : first close back above VWAP
  OPEN  : first close back above the day open
  HH3   : first close above the high of the previous 3 candles
Entry next candle open. SL = day low so far. Exits: T1 1R (half, SL to cost) / T2 2R, or hold to 15:15 ("EOD").
Cost 0.05%/side. Random twin: same day, random entry candle after the fall and before cutoff, same % risk, same exits.
Split: tune < 2026-06-01, OOS after. Pass: expectancy > 0 in both, beats random >= 95% in both.

    python trading/research/gap_reversal_lab.py
"""
from __future__ import annotations

import itertools
import numpy as np
import pandas as pd

from trading.research.gap_pullback_lab import TICKERS, load, manage, COST, TUNE_END

RNG = np.random.default_rng(9)


def eod(x, e, entry, sl):
    o, l, hm = x.open.to_numpy(), x.low.to_numpy(), x.hm.to_numpy()
    R = entry - sl
    for j in range(e, len(x)):
        if hm[j] >= "15:15":
            return (o[j] - entry) / R, o[j]
        if l[j] <= sl:
            return -1.0, sl
    return (x.close.iat[-1] - entry) / R, x.close.iat[-1]


def signal(x, ph, pc, gap, fall, trig, cutoff):
    o0 = x.open.iat[0]
    if o0 < ph * (1 + gap):
        return None
    fell = None
    for i in range(1, len(x) - 1):
        if x.hm.iat[i] > cutoff:
            return None
        c = x.close.iat[i]
        if fell is None:
            lo = x.low.iat[i]
            hit = {"VWAP": c < x.vwap.iat[i], "HALFGAP": lo <= o0 - 0.5 * (o0 - pc), "PREVCLOSE": lo < pc}[fall]
            if hit:
                fell = i
            continue
        t = {"VWAP": c > x.vwap.iat[i], "OPEN": c > o0, "HH3": c > x.high.iloc[max(fell, i - 3):i].max()}[trig]
        if t and i > fell:
            e = i + 1; entry = x.open.iat[e]; sl = x.low.iloc[: i + 1].min()
            if entry > sl:
                return fell, e, entry, sl
    return None


def main():
    pd.set_option("display.width", 220)
    data = {s: load(s) for s in TICKERS}
    rows = []
    for gap, fall, trig, cut, ex in itertools.product([0.005, 0.01], ["VWAP", "HALFGAP", "PREVCLOSE"],
                                                       ["VWAP", "OPEN", "HH3"], ["11:00", "13:00"], ["2R", "EOD"]):
        tr, rd = [], []
        for sym, days in data.items():
            for k in range(1, len(days)):
                day, x = days[k]; px = days[k - 1][1]
                s = signal(x, px.high.max(), px.close.iat[-1], gap, fall, trig, cut)
                if s is None:
                    continue
                fell, e, entry, sl = s
                f = (lambda a, b, c_: manage(x, a, b, c_, 1.0, 2.0)) if ex == "2R" else (lambda a, b, c_: eod(x, a, b, c_))
                g, xp = f(e, entry, sl)
                tr.append((day, g - COST * (entry + xp) / (entry - sl)))
                cand = np.where((np.arange(len(x)) > fell + 1) & (x.hm.to_numpy() <= cut))[0]
                riskp = (entry - sl) / entry
                for ee in RNG.choice(cand, min(10, len(cand)), replace=True) if len(cand) else []:
                    en = x.open.iat[ee]; s2 = en * (1 - riskp)
                    g2, xp2 = f(int(ee), en, s2)
                    rd.append((day, g2 - COST * (en + xp2) / (en - s2)))
        t = pd.DataFrame(tr, columns=["date", "R"]); r = pd.DataFrame(rd, columns=["date", "R"])
        res = {"gap": gap, "fall": fall, "trigger": trig, "cutoff": cut, "exit": ex}
        ok = True
        for lab, m in (("tune", lambda z: pd.to_datetime(z.date) < TUNE_END), ("oos", lambda z: pd.to_datetime(z.date) >= TUNE_END)):
            a, b = t[m(t)] if len(t) else t, r[m(r)] if len(r) else r
            if len(a) < 10 or len(b) == 0:
                res.update({f"{lab} n": len(a)}); ok = False; continue
            sims = np.array([b.R.sample(len(a), replace=True, random_state=i).mean() for i in range(500)])
            pct = (sims < a.R.mean()).mean() * 100
            res.update({f"{lab} n": len(a), f"{lab} expR": round(a.R.mean(), 3), f"{lab} win%": round(100 * (a.R > 0).mean()),
                        f"{lab} vsRand": round(pct)})
            ok &= a.R.mean() > 0 and pct >= 95
        res["PASS"] = "YES" if ok else ""
        rows.append(res)
    out = pd.DataFrame(rows)
    out.to_csv("data/backtests/gap_pullback/gap_reversal_sweep.csv", index=False)
    print(f"combos {len(out)} | PASS {(out.PASS == 'YES').sum()} | tune expR>0 {(out['tune expR'] > 0).sum()} | "
          f"oos expR>0 {(out['oos expR'] > 0).sum()} | both>0 {((out['tune expR'] > 0) & (out['oos expR'] > 0)).sum()}")
    print("median expR tune", round(out["tune expR"].median(), 3), "oos", round(out["oos expR"].median(), 3))
    print(out.sort_values("tune expR", ascending=False).head(10).to_string(index=False))
    if (out.PASS == "YES").any():
        print("\nPASS rows:\n" + out[out.PASS == "YES"].to_string(index=False))


if __name__ == "__main__":
    main()
