"""Portfolio B vs monthly momentum rotation — same Rs 3,00,000, same Nifty 500 data, same 0.30% round-trip cost.

Portfolio B: the live engine (model_portfolio.py --variant B) replayed from 2015-01-01 into
data/backtests/pb_vs_mom/pb_replay (1% risk per trade, max 10 stocks, 50-DMA exit, next-open fills).
Momentum: factor_rotation_lab.py monthly returns (top 30 / top 10; top 30 with the Rs 25 cr/day
liquidity-at-the-time filter as the bias-reduced version), saved in data/backtests/pb_vs_mom/.
Both use today's Nifty 500 list -> both are survivorship-inflated.

Usage: python trading/research/pb_vs_momentum.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
D = PROJECT_ROOT / "data" / "backtests" / "pb_vs_mom"
CAP = 300_000


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    eq = (1 + r).cumprod()
    yrs = len(r) / 12
    return {"CAGR %": round((eq.iat[-1] ** (1 / yrs) - 1) * 100, 1),
            "Sharpe": round(r.mean() / r.std() * np.sqrt(12), 2) if r.std() > 0 else 0,
            "Worst fall %": round((eq / eq.cummax() - 1).min() * 100, 1),
            "Worst month %": round(r.min() * 100, 1),
            "Rs 3L becomes": f"{CAP * eq.iat[-1]:,.0f}"}


def main():
    s = json.loads((D / "pb_replay" / "state.json").read_text(encoding="utf-8"))
    h = pd.DataFrame(s["history"])
    h["date"] = pd.to_datetime(h["date"])
    h = h.set_index("date")
    me = h["equity"].resample("ME").last()
    pb = me.pct_change()
    pb.iloc[0] = me.iat[0] / CAP - 1
    pb.index = pb.index.to_period("M").to_timestamp()
    invested = (1 - h["cash"] / h["equity"]).resample("ME").mean()
    invested.index = invested.index.to_period("M").to_timestamp()

    M = pd.DataFrame({"Portfolio B": pb})
    for name, f in (("Momentum top 30", "mom_top30.csv"), ("Momentum top 10", "mom_top10.csv"),
                    ("Momentum top 30 (liquid only)", "mom_top30_tv25.csv")):
        x = pd.read_csv(D / f, index_col=0, parse_dates=True)
        M[name] = x["MOM 12-1"]
        if name == "Momentum top 30":
            M["Momentum top 30 + NIFTY 200-DMA"] = x["MOM 12-1 + NIFTY 200DMA"]
            M["NIFTY index"] = x["NIFTY index"]
            M["Equal weight all"] = x["EQUAL WEIGHT ALL"]
    M = M[(M.index >= "2015-01-01")].dropna(subset=["Portfolio B", "Momentum top 30"])
    M["50/50 B + Momentum 30"] = 0.5 * M["Portfolio B"] + 0.5 * M["Momentum top 30"]

    pd.set_option("display.width", 220)
    print(f"Months compared: {M.index.min():%b %Y} - {M.index.max():%b %Y} ({len(M)})")
    print(f"Portfolio B average invested: {invested.reindex(M.index).mean() * 100:.0f}% of equity "
          f"(closed trades: {len(pd.read_csv(D / 'pb_replay' / 'ledger.csv')) if (D / 'pb_replay' / 'ledger.csv').exists() else 0})")
    rows = []
    for per, m in (("2015-20", M.index <= "2020-12-31"), ("2021-26", M.index > "2020-12-31"), ("2015-26 all", M.index >= M.index.min())):
        for c in M.columns:
            rows.append({"Period": per, "Strategy": c, **stats(M.loc[m, c])})
    T = pd.DataFrame(rows)
    print(T.to_string(index=False))
    print("\nCorrelation of monthly returns, Portfolio B vs Momentum top 30:",
          round(M["Portfolio B"].corr(M["Momentum top 30"]), 2))
    yr = M.groupby(M.index.year).apply(lambda x: ((1 + x).prod() - 1) * 100).round(1)
    print("\nCalendar-year returns %")
    print(yr[["Portfolio B", "Momentum top 30", "Momentum top 30 (liquid only)", "Momentum top 10",
              "50/50 B + Momentum 30", "NIFTY index"]].to_string())
    T.to_csv(D / "comparison.csv", index=False)
    M.to_csv(D / "monthly_returns.csv")


if __name__ == "__main__":
    main()
