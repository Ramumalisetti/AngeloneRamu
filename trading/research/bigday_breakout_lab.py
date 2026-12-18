"""'NRB / Aarti Drugs type' day (8 Dec 2026): a stock jumps >= 5% on >= 2x volume while already strong. Buy next open?

Events (signal day, entry at the NEXT open, exit at the close 5 / 20 / 60 sessions later, cost 0.3% round trip):
  BIG DAY         up >= 5%, volume >= 2x its 50-day average
  + NEAR HIGH     ... and close within 10% of the prior 52-week high (or above it)
  + NEW HIGH      ... and close above the prior 52-week high
  + STRONG 1M     NEAR HIGH and the 1-month return (before the day) >= +10%   (what NRB / Aarti looked like today)
One event per stock per 20 sessions. Universes: Nifty 500 and the 352 extra stocks >= Rs 3,000 cr (data/stock_daily_3000cr).
Baseline: 300 random groups drawn from all stocks in the same universe on the same days ("beats random %").
Split 2016-20 / 2021-26.

    python -m trading.research.bigday_breakout_lab
"""
from pathlib import Path

import numpy as np
import pandas as pd

import trading.research.promoter_delivery_lab as PD

ROOT = Path(__file__).resolve().parents[2]
PD.H = (5, 20, 60)
PD.SIMS = 300


def load_dir(name):
    px = {}
    for f in (ROOT / "data" / name).glob("*.csv"):
        d = pd.read_csv(f)
        d.index = pd.to_datetime(d.iloc[:, 0].astype(str).str[:10])
        d = d.iloc[:, 1:6].set_axis(["open", "high", "low", "close", "volume"], axis=1)
        d = d[~d.index.duplicated()].sort_index()
        if len(d) >= 300:
            px[f.stem] = d
    return px


def events(px):
    out = {k: [] for k in ("BIG DAY", "+ NEAR HIGH", "+ NEW HIGH", "+ STRONG 1M")}
    for s, p in px.items():
        r = p.close.pct_change()
        v50 = p.volume.rolling(50).mean().shift(1)
        hi = p.high.rolling(252, min_periods=200).max().shift(1)
        m1 = p.close.shift(1) / p.close.shift(22) - 1
        big = (r >= 0.05) & (p.volume >= 2 * v50) & (r < 0.5)          # r < 50%: skip split artefacts
        near = big & (p.close >= 0.9 * hi)
        masks = {"BIG DAY": big, "+ NEAR HIGH": near, "+ NEW HIGH": big & (p.close > hi), "+ STRONG 1M": near & (m1 >= 0.10)}
        for k, m in masks.items():
            last = -99
            for i in np.where(m.fillna(False).to_numpy())[0]:
                if i - last >= 20:
                    out[k].append((s, p.index[i])); last = i
    return {k: pd.DataFrame(v, columns=["symbol", "day"]) for k, v in out.items()}


def main():
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    rng = np.random.default_rng(17)
    rows = []
    for uni, name in (("Nifty 500", "stock_daily_n500"), ("Rs 3,000cr+ outside N500", "stock_daily_3000cr")):
        px = load_dir(name); F = PD.fwd_table(px)
        for k, ev in events(px).items():
            for r in PD.evaluate(ev, F, f"{uni} | {k}", rng):
                rows.append(r)
        print("done", uni, flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "data" / "backtests" / "bigday_breakout_summary.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
