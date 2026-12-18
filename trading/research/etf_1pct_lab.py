"""ETF "1% strategy" (user request 17 Dec 2026): buy a fixed Rs 10,000 lot of an ETF every time it CLOSES >= DROP%
below the previous close; sell EACH lot separately when it reaches +TARGET% (no stop loss). Popular YouTube version:
DROP 1%, TARGET 1-3%.
Fills: buy at the NEXT day's open; a lot sells on the first later day whose high >= target (fill = max(open, target)).
Costs 0.05% per side. Idle money earns nothing in the strategy (shown separately) .
Compared with buying the same ETF once (lump sum of the strategy's peak capital) and with a Rs 10k/month SIP.
Real Angel daily ETF prices, data/etf_daily. Split 2011-2018 vs 2019-2026.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ETFS = ["NIFTYBEES", "BANKBEES", "JUNIORBEES", "GOLDBEES", "MON100", "ITBEES", "SILVERBEES", "PSUBNKBEES", "CPSEETF"]
LOT, COST = 10_000.0, 0.0005


def load(name):
    d = pd.read_csv(ROOT / "data" / "etf_daily" / f"{name}.csv", parse_dates=["dt"]).sort_values("dt").reset_index(drop=True)
    return d[(d.close > 0) & (d.open > 0)].reset_index(drop=True)


def run(d, drop, target):
    o, h, c = d.open.values, d.high.values, d.close.values
    open_lots, closed, cap_curve = [], [], []
    for i in range(1, len(d)):
        still = []
        for (bi, px, units) in open_lots:                 # sell lots that hit target (only days after the buy)
            tg = px * (1 + target / 100)
            if i > bi and h[i] >= tg:
                fill = max(o[i], tg)
                closed.append((bi, i, units * fill * (1 - COST) - LOT))
            else:
                still.append((bi, px, units))
        open_lots = still
        if c[i - 1] > 0 and i >= 2 and c[i - 1] / c[i - 2] - 1 <= -drop / 100:   # yesterday closed >= drop% down -> buy today's open
            open_lots.append((i, o[i], LOT * (1 - COST) / o[i]))
        cap_curve.append(len(open_lots) * LOT)
    cap = np.array(cap_curve)
    profit = sum(x[2] for x in closed)
    unreal = sum(u * c[-1] - LOT for (_, _, u) in open_lots)
    years = (d.dt.iat[-1] - d.dt.iat[0]).days / 365.25
    peak = cap.max() if len(cap) else 0
    hold = [(d.dt.iat[x[1]] - d.dt.iat[x[0]]).days for x in closed]
    return dict(buys=len(closed) + len(open_lots), sold=len(closed), stuck=len(open_lots), peak_cap=peak,
                booked=profit, unreal=unreal, total=profit + unreal,
                cagr_on_peak=100 * ((1 + (profit + unreal) / peak) ** (1 / years) - 1) if peak else np.nan,
                avg_cap=cap.mean(), med_hold_days=np.median(hold) if hold else np.nan,
                max_hold_days=max(hold) if hold else np.nan, years=years)


def main():
    pd.set_option("display.width", 220)
    rows = []
    for e in ETFS:
        p = ROOT / "data" / "etf_daily" / f"{e}.csv"
        if not p.exists():
            continue
        full = load(e)
        for per, d in (("2011-18", full[(full.dt >= "2011-01-01") & (full.dt < "2019-01-01")]),
                       ("2019-26", full[full.dt >= "2019-01-01"])):
            d = d.reset_index(drop=True)
            if len(d) < 400:
                continue
            years = (d.dt.iat[-1] - d.dt.iat[0]).days / 365.25
            bh = 100 * ((d.close.iat[-1] / d.open.iat[0]) ** (1 / years) - 1)
            for drop in (1.0, 1.5, 2.0):
                for tg in (1.0, 2.0, 3.0, 5.0):
                    r = run(d, drop, tg)
                    rows.append(dict(etf=e, period=per, drop=drop, target=tg, **r, buyhold_cagr=bh))
    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "data" / "backtests" / "etf_1pct.csv", index=False)
    R["beat"] = R.cagr_on_peak > R.buyhold_cagr
    show = R[R["drop"] == 1.0]
    print("=== DROP 1% buy, sell each lot at +TARGET% — CAGR on peak capital vs buy & hold of the same ETF ===")
    print(show[["etf", "period", "target", "buys", "sold", "stuck", "peak_cap", "booked", "unreal", "cagr_on_peak",
                "buyhold_cagr", "med_hold_days", "max_hold_days"]].round(1).to_string(index=False))
    print("\ncells beating buy & hold, by period:")
    print(R.groupby("period").beat.agg(["sum", "count"]).to_string())


if __name__ == "__main__":
    main()
