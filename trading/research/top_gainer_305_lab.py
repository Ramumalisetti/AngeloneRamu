"""User rule (10 Dec 2026): each day take the Nifty 50 stock with the BIGGEST gain that is still within 1-3%
(gain at the 15:05 candle open = ~3:05 vs previous close). If it dips 3:05-3:10 (15:05 candle red), buy ATM CE at
15:10 open; it should rise into the close.

Option P&L/lot ~ 0.5 x stock move x Rs 6L notional. Exits: target +0.30% stock (~Rs 900/lot), optional stop, else
15:25 candle close. Costs Rs 200 (charges) and Rs 500 (charges + bid-ask).
Comparisons: same top stock on days WITHOUT a dip; a random 1-3% stock with a dip; every stock-day buy 15:10.

    python -m trading.research.top_gainer_305_lab
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
NOT, TGT = 600_000, 0.003
rng = np.random.default_rng(3)


def rows_of(f):
    d = pd.read_csv(f)
    d["dt"] = pd.to_datetime(d["datetime"].str[:19]); d["day"] = d.dt.dt.date; d["hm"] = d.dt.dt.strftime("%H:%M")
    out, prev = [], None
    for day, x in d.groupby("day"):
        x = x.set_index("hm")
        if prev and all(k in x.index for k in ("15:05", "15:10", "15:25")):
            en = x.at["15:10", "open"]
            p = x.loc["15:10":"15:25"]
            r = {"day": day, "sym": f.stem, "chg": x.at["15:05", "open"] / prev - 1,
                 "dip": x.at["15:05", "close"] < x.at["15:05", "open"], "en": en,
                 "hs": (p.high.values / en - 1), "ls": (p.low.values / en - 1), "cl": p.close.iat[-1] / en - 1}
            out.append(r)
        prev = x.close.iat[-1]
    return out


def pnl(r, stop):
    for h, l in zip(r["hs"], r["ls"]):
        if stop and l <= -stop:
            return -stop
        if h >= TGT:
            return TGT
    return r["cl"]


def report(name, x, stop):
    if not len(x):
        return
    mv = np.array([pnl(r, stop) for r in x.to_dict("records")])
    rs = 0.5 * mv * NOT
    half = pd.to_datetime(x.day).values < np.datetime64("2026-03-01")
    hs = ", ".join(f"{lbl} {rs[m].mean()-200:+.0f} (n {m.sum()})" for lbl, m in (("H1", half), ("H2", ~half)) if m.sum())
    print(f"{name:38s} n {len(x):4d} | target {100*(mv>=TGT).mean():3.0f}% | win {100*(mv>0).mean():3.0f}% | "
          f"gross {rs.mean():+5.0f} | -200: {rs.mean()-200:+5.0f} | -500: {rs.mean()-500:+5.0f} | halves(-200) {hs}")


def main():
    t = pd.DataFrame([r for f in sorted((ROOT / "data/stock_5m").glob("*.csv")) for r in rows_of(f)])
    band = t[(t.chg >= 0.01) & (t.chg <= 0.03)]
    top = band.loc[band.groupby("day").chg.idxmax()]
    rnd = band[band.dip].groupby("day").sample(1, random_state=1)
    print(f"days {t.day.min()}..{t.day.max()}, top-in-band days {len(top)}, with dip {top.dip.sum()}")
    for stop in (None, 0.002, 0.003):
        print(f"\n--- stop {'none' if not stop else f'{stop:.1%} (~Rs {int(stop*NOT/2)}/lot)'} ---")
        report("YOUR RULE: top 1-3% + dip", top[top.dip], stop)
        report("top 1-3%, NO dip", top[~top.dip], stop)
        report("random 1-3% stock with dip", rnd, stop)
        report("every stock, every day, 15:10", t, stop)


if __name__ == "__main__":
    main()
