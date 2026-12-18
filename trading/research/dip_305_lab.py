"""User pattern (9 Dec 2026): a liquid stock is up >= 2% on the day; around 15:05-15:08 it dips; buy the ATM CE and
target Rs 800-1,000 per lot.

Nifty 50 stocks, 5m (Jun 2025 - Dec 2026). Day change measured at the 15:00 candle's close vs the previous close.
DIP: the 15:05 candle closes below the 15:00 close (red)  |  DEEP DIP: 15:05 low <= 15:00 close - 0.2%.
Entry at the 15:10 candle's open. Exit at a target or the 15:25 candle's close (~3:30).
Option P&L per lot ~ 0.5 (ATM delta) x stock move x Rs 6 lakh lot notional; target Rs 900/lot = stock +0.30%.
Costs: Rs 200 charges (user's figure) + bid-ask ~0.05% of notional (Rs 300) = Rs 500/lot; Rs 200-only shown too.
Comparisons: same dip on days NOT up 2% ; +2% days WITHOUT a dip ; every day (entry 15:10 regardless).

    python -m trading.research.dip_305_lab
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
NOTIONAL = 600_000
TGT = 0.003


def days_of(f):
    d = pd.read_csv(f)
    d["dt"] = pd.to_datetime(d["datetime"].str[:19]); d["day"] = d.dt.dt.date; d["hm"] = d.dt.dt.strftime("%H:%M")
    out = []
    prev_close = None
    for day, x in d.groupby("day"):
        x = x.set_index("hm")
        if prev_close and all(k in x.index for k in ("15:00", "15:05", "15:10", "15:25")):
            c300 = x.at["15:00", "close"]
            en = x.at["15:10", "open"]
            path = x.loc["15:10":"15:25"]
            hit = (path.high >= en * (1 + TGT)).any()
            mv = TGT if hit else path.close.iat[-1] / en - 1
            out.append({"day": day, "chg": c300 / prev_close - 1, "dip": x.at["15:05", "close"] < c300,
                        "deep": x.at["15:05", "low"] <= c300 * 0.998, "mv": mv, "hit": hit,
                        "mv_close": path.close.iat[-1] / en - 1})
        prev_close = x.close.iat[-1]
    return out


def main():
    rows = []
    for f in sorted((ROOT / "data" / "stock_5m").glob("*.csv")):
        for r in days_of(f):
            r["sym"] = f.stem; rows.append(r)
    t = pd.DataFrame(rows)
    t["h"] = np.where(pd.to_datetime(t.day) < pd.Timestamp("2026-03-01"), "Jun25-Feb26", "Mar26-Dec26")
    t["rs_gross"] = 0.5 * t.mv * NOTIONAL
    up = t.chg >= 0.02
    groups = {"+2% day AND 15:05 dip (your pattern)": up & t.dip, "+2% day AND deep dip (0.2%)": up & t.deep,
              "+2% day, NO dip": up & ~t.dip, "dip on any day (not +2%)": ~up & t.dip, "every day, buy 15:10": t.chg > -9}
    for k, m in groups.items():
        x = t[m]
        line = f"{k:40s} n {len(x):5d} | target hit {100*x.hit.mean():3.0f}% | gross Rs {x.rs_gross.mean():+5.0f}/lot"
        line += f" | after Rs200 {x.rs_gross.mean()-200:+5.0f} | after Rs500 {x.rs_gross.mean()-500:+5.0f}"
        line += " | halves(after 500): " + ", ".join(f"{h} {g.rs_gross.mean()-500:+.0f} (n {len(g)})" for h, g in x.groupby("h"))
        print(line)
    x = t[up & t.dip]
    print("\nyour pattern: stock move 15:10 -> 15:30 (no target): avg {:+.3f}%, up {:.0f}% of days".format(
        100 * x.mv_close.mean(), 100 * (x.mv_close > 0).mean()))


if __name__ == "__main__":
    main()
