"""MCX BTST (overnight) STRADDLE, SHORT and LONG: CRUDEOIL, NATURALGAS, GOLD options (user request, 17 Dec 2026).

Same real 5m option data and conventions as mcx_short_straddle_lab.py:
  day D, entry time T (evening), ATM strike = nearest listed strike to the futures close before T,
  nearest expiry with > 2 calendar days left on D, both legs must trade in the 5m candle starting at T (fill = open).
  "LAST" entry = the open of the session's last 5m candle in which both legs trade.
  exit on the NEXT session D+1 at time X: "OPEN" = open of the first 5m candle in which both legs trade
  (fallback: first close), otherwise the last close of candles starting before X (legs forward-filled).
SHORT net = credit - exit - 4 x slippage ; LONG net = exit - debit - 4 x slippage.
Rs 80 brokerage (4 orders) + CTT 0.05% on the SOLD premium (short: entry, long: exit). Money per MINI lot.
Split: first half of nights vs second half.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from trading.research.mcx_short_straddle_lab import SPEC, load  # noqa: E402

OUT = ROOT / "data" / "backtests" / "mcx_btst_straddle"
ENTRIES = ["20:00", "21:00", "22:00", "23:00", "LAST"]
EXITS = ["OPEN", "09:30", "10:00", "11:00", "13:00", "15:00"]


def simulate(o, f, name):
    slip = SPEC[name][0]
    days = sorted(f.day.unique())
    rows = []
    for D, D2 in zip(days[:-1], days[1:]):
        exps = sorted(e for e in f[f.day == D].exp.unique() if (e - D).days > 2)
        if not exps:
            continue
        exp = exps[0]
        fu = f[(f.day == D) & (f.exp == exp)].sort_values("ts")
        od = o[(o.exp == exp) & (o.day.isin([D, D2]))]
        if fu.empty or od.empty:
            continue
        strikes = np.array(sorted(set(od.strike)))
        piv = {t: g.pivot_table(index="ts", columns="strike", values=["open", "close"], aggfunc="first")
               for t, g in od.groupby("type")}
        if set(piv) != {"CE", "PE"}:
            continue
        for T in ENTRIES:
            if T == "LAST":
                tT = None
            else:
                tT = D + pd.Timedelta(hours=int(T[:2]), minutes=int(T[3:]))
            before = fu[fu.ts < tT] if tT is not None else fu
            if before.empty:
                continue
            F = before.close.iat[-1]
            K = strikes[np.abs(strikes - F).argmin()]
            ce_o, pe_o = piv["CE"].get(("open", K)), piv["PE"].get(("open", K))
            if ce_o is None or pe_o is None:
                continue
            both = (ce_o.notna() & pe_o.notna())
            if tT is None:                                   # last 5m candle of D where both legs trade
                cand = both[(both.index.normalize() == D) & both]
                if cand.empty:
                    continue
                tT = cand.index[-1]
            if tT not in both.index or not both.get(tT, False):
                continue
            entry_val = float(ce_o[tT] + pe_o[tT])
            ix = piv["CE"].index.union(piv["PE"].index)
            ce_c = piv["CE"][("close", K)].reindex(ix).ffill()
            pe_c = piv["PE"][("close", K)].reindex(ix).ffill()
            ce_o, pe_o = ce_o.reindex(ix), pe_o.reindex(ix)
            both = ce_o.notna() & pe_o.notna()
            nxt_idx = both.index[both.index.normalize() == D2]
            if len(nxt_idx) == 0:
                continue
            for X in EXITS:
                if X == "OPEN":
                    ok = both[(both.index.normalize() == D2) & both]
                    if ok.empty:
                        continue
                    ex_t = ok.index[0]
                    exit_val = float(ce_o[ex_t] + pe_o[ex_t])
                else:
                    tX = D2 + pd.Timedelta(hours=int(X[:2]), minutes=int(X[3:]))
                    sm = ce_c + pe_c
                    seg = sm[(sm.index.normalize() == D2) & (sm.index < tX)].dropna()
                    if seg.empty:
                        continue
                    ex_t, exit_val = seg.index[-1], float(seg.iat[-1])
                gross_short = entry_val - exit_val
                rows.append(dict(day=D.date(), next_day=D2.date(), exp=exp.date(), entry=T, entry_ts=tT, exit=X, exit_ts=ex_t,
                                 strike=K, fut=F, entry_val=round(entry_val, 2), exit_val=round(exit_val, 2),
                                 short_pts=round(gross_short - 4 * slip, 2), long_pts=round(-gross_short - 4 * slip, 2)))
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    mini = SPEC[name][2]
    t["short_rs"] = (t.short_pts * mini - 80 - 0.0005 * t.entry_val * mini).round()
    t["long_rs"] = (t.long_pts * mini - 80 - 0.0005 * t.exit_val * mini).round()
    return t


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    for name in SPEC:
        o, f = load(name)
        if o is None:
            continue
        t = simulate(o, f, name)
        if t.empty:
            print(name, "no trades")
            continue
        t.to_csv(OUT / f"{name}_trades.csv", index=False)
        nights = sorted(t.day.unique())
        half = nights[len(nights) // 2]
        print(f"\n===== {name}: {len(nights)} nights {nights[0]} .. {nights[-1]} (Rs per {SPEC[name][3]} lot) =====")
        for side in ("short", "long"):
            col = f"{side}_rs"
            print(f"--- {side.upper()} straddle, avg Rs per night: entry (rows) x next-day exit (cols)")
            print(t.pivot_table(index="entry", columns="exit", values=col, aggfunc="mean").reindex(index=ENTRIES, columns=EXITS)
                  .round(0).to_string())
            g = t.groupby(["entry", "exit"])[[col, "day"]].apply(lambda x: pd.Series(dict(
                n=len(x), win=round(100 * (x[col] > 0).mean()), avg=round(x[col].mean()),
                h1=np.round(x[x.day < half][col].mean()), h2=np.round(x[x.day >= half][col].mean()),
                worst=x[col].min(), best=x[col].max()))).reset_index()
            ok = g[(g.h1 > 0) & (g.h2 > 0)].sort_values("avg", ascending=False)
            print(f"positive in BOTH halves: {len(ok)} of {len(g)}")
            if len(ok):
                print(ok.head(6).to_string(index=False))


if __name__ == "__main__":
    main()
