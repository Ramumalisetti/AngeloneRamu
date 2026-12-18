"""User's NIFTYBEES ladder (17 Dec 2026):
  Nifty falls DROP points in a day -> buy 500 NIFTYBEES. If it falls DROP more -> buy another 500 (average down).
  When Nifty is UP by RISE points (from the last buy level) -> sell everything.
Mechanics (decided before running):
  - signal on Nifty daily CLOSE; NIFTYBEES fill at the next day's OPEN (also shown: same-day close ~ 3:20 buy).
  - first buy: Nifty close <= previous close - DROP. Next buys: Nifty close <= last BUY level - DROP.
  - sell all: Nifty close >= last buy level + RISE (variant: >= average buy level + RISE; variant: any up day).
  - Points scale with the index: DROP/RISE are given at Nifty 25,700 and converted to % (300 pts = 1.17%), so 2012
    (Nifty 5,000) is not tested with a 6% "300 points". Raw-points version shown for 2021-26 only.
  - cost 0.05% per side; idle money earns nothing (shown separately). Compared with buying the same peak units once.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
UNITS, COST, REF = 500, 0.0005, 25700.0


def load():
    n = pd.read_csv(ROOT / "data" / "index_daily" / "NIFTY_1D.csv")
    n["dt"] = pd.to_datetime(n.datetime.astype(str).str[:10])
    b = pd.read_csv(ROOT / "data" / "etf_daily" / "NIFTYBEES.csv", parse_dates=["dt"])
    d = n[["dt", "close"]].rename(columns={"close": "nifty"}).merge(
        b[["dt", "open", "close"]].rename(columns={"open": "b_open", "close": "b_close"}), on="dt")
    return d[(d.b_open > 0) & (d.b_close > 0)].reset_index(drop=True)


def run(d, drop, rise, mode="last", fill="next", points=False):
    nf, bo, bc = d.nifty.values, d.b_open.values, d.b_close.values
    lots, out, units_curve = [], [], []          # lots: (nifty_level, buy_px)
    for i in range(1, len(d) - 1):
        dp = drop if points else drop / REF * nf[i]
        rp = rise if points else rise / REF * nf[i]
        fi, px = (i + 1, bo[i + 1]) if fill == "next" else (i, bc[i])
        if lots:
            lvl = lots[-1][0] if mode == "last" else np.mean([x[0] for x in lots])
            up = nf[i] > nf[i - 1] if mode == "upday" else nf[i] >= lvl + rp
            if up:
                sell = px * (1 - COST)
                pnl = sum(UNITS * (sell - b * (1 + COST)) for _, b, _ in lots)
                out.append(dict(buy_dt=d.dt.iat[lots[0][2]], sell_dt=d.dt.iat[fi], lots=len(lots), pnl=pnl,
                                days=(d.dt.iat[fi] - d.dt.iat[lots[0][2]]).days))
                lots = []
                units_curve.append(0)
                continue
        ref = lots[-1][0] if lots else nf[i - 1]
        if nf[i] <= ref - dp:
            lots.append((nf[i], px, fi))
        units_curve.append(len(lots) * UNITS)
    t = pd.DataFrame(out)
    open_pnl = sum(UNITS * (bc[-1] - b) for _, b, _ in lots)
    return t, open_pnl, len(lots), max(units_curve) if units_curve else 0


def main():
    d = load()
    pd.set_option("display.width", 220)
    rows = []
    for per, sub in (("2011-18", d[(d.dt >= "2011-01-01") & (d.dt < "2019-01-01")]), ("2019-26", d[d.dt >= "2019-01-01"]),
                     ("2021-26", d[d.dt >= "2021-01-01"])):
        sub = sub.reset_index(drop=True)
        yrs = (sub.dt.iat[-1] - sub.dt.iat[0]).days / 365.25
        for drop in (200, 300, 400):
            for rise, mode in ((None, "upday"), (300, "last"), (400, "last"), (400, "avg"), (600, "last")):
                for points in ((False, True) if per == "2021-26" else (False,)):
                    t, op, still, peak = run(sub, drop, rise or 0, mode, "next", points)
                    if t.empty:
                        continue
                    peak_cap = peak * sub.b_close.max()
                    rows.append(dict(period=per, pts_raw=points, drop=drop, sell=("next up day" if mode == "upday" else f"+{rise} from {mode}"),
                                     cycles=len(t), win=round(100 * (t.pnl > 0).mean()), max_lots=int(peak / UNITS),
                                     booked=round(t.pnl.sum()), open_now=round(op), lots_open=still,
                                     per_yr=round((t.pnl.sum() + op) / yrs), peak_cap=round(peak_cap),
                                     ret_on_peak_pct=round(100 * (t.pnl.sum() + op) / yrs / peak_cap, 1) if peak_cap else np.nan,
                                     worst_cycle=round(t.pnl.min()), max_days=int(t.days.max())))
        bh = 100 * ((sub.b_close.iat[-1] / sub.b_open.iat[0]) ** (1 / yrs) - 1)
        print(f"{per}: NIFTYBEES buy & hold {bh:.1f}% per yr")
    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "data" / "backtests" / "niftybees_ladder.csv", index=False)
    print(R.to_string(index=False))


if __name__ == "__main__":
    main()
