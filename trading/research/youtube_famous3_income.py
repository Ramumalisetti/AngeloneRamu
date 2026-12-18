"""Regular-income view of youtube_famous3_lab.py trades: Rs10L, 10 slots of Rs1L, take a signal only when a slot is free
(signals of the same day in symbol order), book P&L in the exit month.  Reports monthly income stats per strategy.

    python -m trading.research.youtube_famous3_income
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SLOTS, SLOT_RS = 10, 100_000


def portfolio(t):
    t = t.sort_values(["dt", "sym"]).reset_index(drop=True)
    t["exit"] = t["dt"] + pd.to_timedelta(t["days"] * 1.45, unit="D")      # trading days -> calendar days (approx)
    open_until, booked = [], []
    for r in t.itertuples():
        open_until = [x for x in open_until if x > r.dt]
        if len(open_until) >= SLOTS:
            continue
        open_until.append(r.exit)
        booked.append((r.exit, r.r * SLOT_RS))
    b = pd.DataFrame(booked, columns=["exit", "rs"])
    m = b.groupby(b["exit"].dt.to_period("M"))["rs"].sum()
    full = pd.period_range("2015-01", "2026-12", freq="M")
    return m.reindex(full, fill_value=0.0), len(b)


def main():
    t = pd.read_csv(ROOT / "data/backtests/youtube_famous3_trades.csv", parse_dates=["dt"])
    rows = []
    for k, g in t.groupby("kind"):
        m, n = portfolio(g)
        y = m.groupby(m.index.year).sum()
        for lab, mm in (("2015-20", m[m.index.year <= 2020]), ("2021-26", m[m.index.year >= 2021])):
            rows.append({"strategy": k, "period": lab, "trades_taken": n, "avg_month_rs": round(mm.mean()),
                         "median_month_rs": round(mm.median()), "positive_months%": round(100 * (mm > 0).mean()),
                         "worst_month_rs": round(mm.min()), "worst_year_rs": round(y[(y.index <= 2020) if lab == "2015-20" else (y.index >= 2021)].min()),
                         "yearly_%_on_10L": round(100 * mm.mean() * 12 / 1e6, 1)})
    d = pd.DataFrame(rows)
    d.to_csv(ROOT / "data/backtests/youtube_famous3_income.csv", index=False)
    pd.set_option("display.width", 200)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
