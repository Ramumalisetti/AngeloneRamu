"""Can a MONTHLY candle breakout predict next month's direction? (user question, 12 Dec 2026)

Nifty 500 (today's list, data/stock_daily_n500), monthly candles 2015-2026.
Signals at a month's close:
  BULL-1M : close > previous month's high          BEAR-1M : close < previous month's low
  BULL-12M: close > highest high of previous 12 m   BEAR-12M: close < lowest low of previous 12 m
Trade: enter next month's first open, exit that month's last close (and a 3-month hold). Cost 0.30% round trip.
Benchmark: every stock that month (equal weight) and 500 random same-size picks per month -> percentile.
Halves 2015-20 / 2021-26. Bear = would you profit by AVOIDING / shorting: we report the stock return (lower = better bear call).

    python -m trading.research.monthly_breakout_lab
"""
from pathlib import Path

import numpy as np
import pandas as pd

from trading.research.efi_obv_vp_strategy import load_stock

ROOT = Path(__file__).resolve().parents[2]
COST = 0.003
rng = np.random.default_rng(17)


def main():
    rows = []
    for p in sorted((ROOT / "data/stock_daily_n500").glob("*.csv")):
        try:
            d = load_stock(p)
        except Exception:
            continue
        m = d.set_index("date").resample("ME").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        if len(m) < 15:
            continue
        m["sym"] = p.stem
        m["ph1"], m["pl1"] = m.high.shift(1), m.low.shift(1)
        m["ph12"] = m.high.shift(1).rolling(12).max()
        m["pl12"] = m.low.shift(1).rolling(12).min()
        m["fwd1"] = m.close.shift(-1) / m.open.shift(-1) - 1
        m["fwd3"] = m.close.shift(-3) / m.open.shift(-1) - 1
        rows.append(m)
    t = pd.concat(rows).reset_index().rename(columns={"date": "month"})
    t = t[(t.month >= "2015-01-01") & t.fwd1.notna()]
    t["BULL-1M"] = t.close > t.ph1
    t["BEAR-1M"] = t.close < t.pl1
    t["BULL-12M"] = t.close > t.ph12
    t["BEAR-12M"] = t.close < t.pl12
    t["half"] = np.where(t.month < "2021-01-01", "2015-20", "2021-26")
    print(f"stock-months: {len(t)}, stocks {t.sym.nunique()}, {t.month.min().date()}..{t.month.max().date()}")
    out = []
    for sig in ("BULL-1M", "BEAR-1M", "BULL-12M", "BEAR-12M"):
        for h in ("2015-20", "2021-26"):
            for fw in ("fwd1", "fwd3"):
                x = t[(t.half == h) & t[fw].notna()]
                months = []
                for mo, g in x.groupby("month"):
                    s = g[g[sig]]
                    if len(s) < 3:
                        continue
                    r = s[fw].mean() - COST
                    allr = g[fw].mean() - COST
                    vals = g[fw].values
                    rnd = np.array([vals[rng.choice(len(vals), len(s), replace=False)].mean() for _ in range(200)]) - COST
                    months.append((r, allr, (rnd < r).mean(), (s[fw] > 0).mean(), len(s)))
                a = np.array(months)
                ex = a[:, 0] - a[:, 1]
                out.append(dict(signal=sig, half=h, hold=fw, months=len(a), avg_stocks=round(a[:, 4].mean()),
                                sig_ret=round(100 * a[:, 0].mean(), 2), all_ret=round(100 * a[:, 1].mean(), 2),
                                excess=round(100 * ex.mean(), 2), t=round(ex.mean() / (ex.std(ddof=1) / np.sqrt(len(ex))), 2),
                                beat_all_pct_months=round(100 * (ex > 0).mean()), stock_up_pct=round(100 * a[:, 3].mean()),
                                avg_rand_pctile=round(100 * a[:, 2].mean())))
    o = pd.DataFrame(out)
    pd.set_option("display.width", 220)
    print(o.to_string(index=False))
    o.to_csv(ROOT / "data/backtests/monthly_breakout.csv", index=False)


if __name__ == "__main__":
    main()
