"""User rule (10 Dec 2026): stock is up >= 3% by 10:00; later EFI crosses below 0 -> buy ATM PE.

Nifty 50 stocks, 5m (Jun 2025 - Dec 2026). Up-3% = 09:55 candle close vs previous day close.
Signal: first 5m bar (10:00-14:30) where EFI (span 13, also span 2) closes below 0 after being >= 0; entry = next bar open.
Exits (short stock = long PE): EFI back above 0 | 15 / 30 / 60 min | 15:20 close | target -0.3% stock (~Rs 900/lot).
Option P&L ~ 0.5 x stock move x Rs 6L lot; cost Rs 500/lot (charges + spread) = 0.167% stock move.
Baselines: (A) same up-3% stock-day, short at a random bar 10:00-14:30 (is EFI timing useful?)
           (B) any stock-day, short at the same clock time (is the up-3% condition useful?)
IS = Jun 2025-Feb 2026, OOS = Mar-Dec 2026.

    python -m trading.research.gap3_efi_short_lab
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
COST = 0.00167
NOT = 600_000
rng = np.random.default_rng(5)
import os
MODES = os.getenv("MODES", "efi_up,15,30,60,eod,tgt0.3").split(",")
MODES = [int(m) if m.isdigit() else m for m in MODES]


def short_ret(o, h, lo, c, e_, i, mode):
    """Short from open[i]; returns stock-move profit (positive = PE gains)."""
    n = len(o)
    if i >= n:
        return None
    en = o[i]
    if mode == "efi_up":
        for j in range(i, n):
            if e_[j] > 0:
                return -(c[j] / en - 1)
        return -(c[-1] / en - 1)
    if mode == "tgt0.3":
        for j in range(i, n):
            if lo[j] <= en * 0.997:
                return 0.003
        return -(c[-1] / en - 1)
    if isinstance(mode, str) and mode.startswith("T"):
        T, S = (float(v) / 100 for v in mode[1:].split("/S"))
        for j in range(i, n):
            if h[j] >= en * (1 + S):
                return -S
            if lo[j] <= en * (1 - T):
                return T
        return -(c[-1] / en - 1)
    if mode == "eod":
        return -(c[-1] / en - 1)
    k = min(n - 1, i + mode // 5 - 1)
    return -(c[k] / en - 1)


def main():
    days = []  # (sym, day, arrays..., ok3, sig_idx, efi13, efi2)
    for f in sorted((ROOT / "data/stock_5m").glob("*.csv")):
        d = pd.read_csv(f)
        d["dt"] = pd.to_datetime(d["datetime"].str[:19])
        d["e13"] = (d.close.diff() * d.volume).ewm(span=13, adjust=False).mean()
        d["e2"] = (d.close.diff() * d.volume).ewm(span=2, adjust=False).mean()
        d["day"] = d.dt.dt.date
        d["hm"] = d.dt.dt.strftime("%H:%M")
        prev = None
        for day, x in d.groupby("day"):
            x = x[x.hm <= "15:20"].reset_index(drop=True)
            if prev is not None and (x.hm == "09:55").any() and len(x) > 60:
                chg = x.loc[x.hm == "09:55", "close"].iat[0] / prev - 1
                days.append(dict(sym=f.stem, day=day, chg=chg, x=x))
            prev = d.loc[d.day == day, "close"].iat[-1]
    print("stock-days:", len(days), " up>=3% by 10:00:", sum(r["chg"] >= 0.03 for r in days))
    allx = days
    rows = []
    for efi_col in ("e13", "e2"):
        for r in days:
            if r["chg"] < 0.03:
                continue
            x = r["x"]
            o, h, lo, c, e_ = (x[k].values for k in ("open", "high", "low", "close", efi_col))
            win = np.flatnonzero((x.hm >= "10:00").values & (x.hm <= "14:30").values)
            sig = [j for j in win if e_[j] < 0 and e_[j - 1] >= 0]
            if not sig or sig[0] + 1 >= len(o):
                continue
            i = sig[0] + 1
            hm = x.hm.iat[i]
            for mode in MODES:
                ret = short_ret(o, h, lo, c, e_, i, mode)
                ra = [short_ret(o, h, lo, c, e_, int(rng.choice(win)) + 1, mode) for _ in range(20)]
                rb = []
                for _ in range(20):
                    q = allx[rng.integers(len(allx))]["x"]
                    j = np.searchsorted(q.hm.values, hm)
                    if j < len(q) - 1:
                        rb.append(short_ret(q.open.values, q.high.values, q.low.values, q.close.values,
                                            q[efi_col].values, j, mode))
                rows.append(dict(efi=efi_col, mode=str(mode), sym=r["sym"], day=r["day"], hm=hm,
                                 per="IS" if pd.Timestamp(r["day"]) < pd.Timestamp("2026-03-01") else "OOS",
                                 ret=ret, baseA=np.nanmean([v for v in ra if v is not None]), baseB=np.mean(rb)))
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "data/backtests/gap3_efi_short.csv", index=False)

    def agg(g):
        net = g.ret - COST
        ea, eb = g.ret - g.baseA, g.ret - g.baseB
        se = lambda s: s.mean() / (s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 2 else 0
        return pd.Series(dict(n=len(g), stock_pct=round(100 * g.ret.mean(), 3), win=round(100 * (net > 0).mean()),
                              rs_lot_net=round(0.5 * net.mean() * NOT), edgeA=round(100 * ea.mean(), 3),
                              tA=round(se(ea), 2), edgeB=round(100 * eb.mean(), 3), tB=round(se(eb), 2)))
    pd.set_option("display.width", 200)
    print(t.groupby(["efi", "mode", "per"]).apply(agg, include_groups=False).to_string())


if __name__ == "__main__":
    main()
