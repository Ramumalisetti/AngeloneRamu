"""User idea 18 Dec 2026: stock 5m CCI(20) crosses ABOVE +100 on the 09:15 candle -> BUY 09:20 open,
exit when profit reaches Rs 1,000 (limit at target price) or at 10:00 (open of 10:00 bar), whichever first.
Capital per trade Rs 1,00,000 (Rs 1,000 = +1.0%) and Rs 2,00,000 (= +0.5%) intraday; also a 15:15 time-exit version.
No stop (as asked) + a version with stop = 09:15 candle low. Cost 0.10% of turnover round trip.
Baseline: same rule on ALL days (no CCI condition). Data: 50 stocks 5m Jun 2025-Dec 2026 + real NEWS+ days (Dec 2026).
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from trading.execution.stochrsi_alerts import cci

ROOT = Path(__file__).resolve().parents[2]


def sim(x, tgt_pct, end, stop_low):
    e = x.open.iat[1]
    tp = e * (1 + tgt_pct / 100)
    for j in range(1, len(x)):
        b = x.iloc[j]
        if b.ts.strftime("%H:%M") >= end:
            return (b.open / e - 1) * 100, "time"
        if stop_low and b.low <= x.low.iat[0]:
            return (min(b.open, x.low.iat[0]) / e - 1) * 100, "stop"
        if b.high >= tp:
            return tgt_pct, "target"
    return (x.close.iat[-1] / e - 1) * 100, "time"


def main():
    rows = []
    files = [(f, "N50") for f in glob.glob(str(ROOT / "data/stock_5m/*.csv"))] + \
            [(f, "NEWSDEC") for f in glob.glob(str(ROOT / "data/news_5m/*.csv"))]
    for f, src in files:
        d = pd.read_csv(f)
        if d.empty:
            continue
        d["ts"] = pd.to_datetime(d.iloc[:, 0].astype(str).str[:19])
        d = d.sort_values("ts").reset_index(drop=True)
        d["cci"] = cci(d).values
        d["date"] = d.ts.dt.date
        for day, x in d.groupby("date"):
            x = x.reset_index(drop=True)
            if len(x) < 20 or x.ts.iat[0].strftime("%H:%M") != "09:15":
                continue
            i0 = d.index[d.ts == x.ts.iat[0]][0]
            if i0 < 1:
                continue
            cross = d.cci.iat[i0 - 1] <= 100 < d.cci.iat[i0]
            above = d.cci.iat[i0] > 100
            for cap, tgt in ((100000, 1.0), (200000, 0.5)):
                for end in ("10:00", "15:15"):
                    for stop in (False, True):
                        r, why = sim(x, tgt, end, stop)
                        rows.append(dict(src=src, sym=Path(f).stem, day=day, cross=cross, above=above, cap=cap, end=end,
                                         stop=stop, ret=r - 0.10, rs=(r - 0.10) / 100 * cap, why=why))
    T = pd.DataFrame(rows)
    T["half"] = np.where(pd.to_datetime(T.day) < pd.Timestamp("2026-03-15"), "H1", "H2")
    T.loc[T.src == "NEWSDEC", "half"] = "DEC-news"
    T.to_csv(ROOT / "data/backtests/cci_915_target.csv", index=False)
    pd.set_option("display.width", 220)
    g = []
    for (src, half, cap, end, stop), y in T.groupby(["src", "half", "cap", "end", "stop"]):
        for lab, z in (("ALL days", y), ("CCI cross>100 @9:15", y[y.cross]), ("CCI>100 @9:15", y[y.above])):
            if len(z) < 5:
                continue
            g.append(dict(src=src, half=half, capital=cap, exit=end, stop="9:15 low" if stop else "none", rule=lab, n=len(z),
                          target_hit=round(100 * (z.why == "target").mean()), win=round(100 * (z.rs > 0).mean()),
                          avg_rs=round(z.rs.mean()), worst_rs=round(z.rs.min())))
    G = pd.DataFrame(g)
    print(G[(G.capital == 100000)].to_string(index=False))
    print("\n(Rs 2L capital, 0.5% target:)")
    print(G[(G.capital == 200000) & (G.exit == "10:00")].to_string(index=False))


if __name__ == "__main__":
    main()
