"""NIFTY price-action breakout + Elder Force Index (9 Dec 2026).

Index candles carry no volume, so EFI is built from the 50 Nifty-50 stocks' combined Rs turnover:
    EFI(n) = EMA_n( NIFTY close change x total constituent turnover )

DAILY (2015-2026): breakout = close above the prior 20-day high (also 55-day). Filters: none | EFI13 > 0 |
EFI2 > 0 | EFI13 at a 20-day high. Buy next open, hold 5/10/20 sessions. Cost 0.03% (futures).
Baseline: buy every day, same hold. IS 2015-2020 / OOS 2021-2026.

INTRADAY 5m (Jun 2025 - Dec 2026): breakout = first 5m close above the previous day high, or above the 12-bar high.
Long and mirrored short. Filters: none | EFI13 (5m) same sign. Entry next candle open, exit after 15/30/60 min
or 15:25. Cost = ATM option ~Rs 150/lot = 4.6 index points. Baseline: every candle 09:30-14:55.

    python -m trading.research.index_efi_breakout_lab
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SYMS = [f.stem for f in sorted((ROOT / "data" / "stock_5m").glob("*.csv"))]


def ts(s):
    return pd.to_datetime(s.astype(str).str[:19])


def daily():
    n = pd.read_csv(ROOT / "data" / "index_daily" / "NIFTY_1D.csv")
    n.index = ts(n.datetime).dt.normalize(); n = n[["open", "high", "low", "close"]]
    tov = []
    for s in SYMS:
        f = ROOT / "data" / "stock_daily_n500" / f"{s}.csv"
        if f.exists():
            d = pd.read_csv(f); d.index = ts(d.datetime).dt.normalize()
            tov.append((d.close * d.volume).rename(s))
    t = pd.concat(tov, axis=1).sum(axis=1, min_count=20)
    n = n.join(t.rename("tov"), how="inner").dropna()
    raw = n.close.diff() * n.tov
    n["efi13"] = raw.ewm(span=13).mean(); n["efi2"] = raw.ewm(span=2).mean()
    n["efi13_hi"] = n.efi13 >= n.efi13.rolling(20).max()
    for L in (20, 55):
        n[f"bo{L}"] = n.close > n.high.shift(1).rolling(L).max()
    nxt = n.open.shift(-1)
    rows = []
    for H in (5, 10, 20):
        r = n.close.shift(-H) / nxt - 1 - 0.0003
        per = np.where(n.index < "2021-01-01", "IS 15-20", "OOS 21-26")
        base = r.notna()
        for L in (20, 55):
            filt = {"no filter": n[f"bo{L}"], "EFI13>0": n[f"bo{L}"] & (n.efi13 > 0),
                    "EFI2>0": n[f"bo{L}"] & (n.efi2 > 0), "EFI13 20d high": n[f"bo{L}"] & n.efi13_hi}
            for k, m in filt.items():
                m = m & base
                row = {"tf": "daily", "setup": f"{L}d high break", "filter": k, "hold": f"{H}d", "n": int(m.sum())}
                for p in ("IS 15-20", "OOS 21-26"):
                    mm = m & (per == p); bb = base & (per == p)
                    row[p] = 100 * r[mm].mean(); row[p + " base"] = 100 * r[bb].mean()
                row["win%"] = 100 * (r[m] > 0).mean()
                rows.append(row)
    return pd.DataFrame(rows)


def intraday():
    n1 = pd.read_csv(ROOT / "data" / "index_1m" / "NIFTY_1m.csv")
    n1.index = ts(n1.datetime)
    n = n1.resample("5min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    tov = []
    for s in SYMS:
        d = pd.read_csv(ROOT / "data" / "stock_5m" / f"{s}.csv"); d.index = ts(d.datetime)
        tov.append((d.close * d.volume).rename(s))
    t = pd.concat(tov, axis=1).sum(axis=1, min_count=40)
    n = n.join(t.rename("tov"), how="inner").dropna()
    n["day"] = n.index.normalize(); n["hm"] = n.index.strftime("%H:%M")
    n = n[(n.hm >= "09:15") & (n.hm <= "15:25")]
    g = n.groupby("day")
    raw = g.close.diff().fillna(0) * n.tov
    n["efi"] = raw.groupby(n.day).transform(lambda s: s.ewm(span=13).mean())
    dh = g.high.max().shift(1); dl = g.low.min().shift(1)
    n["pdh"] = n.day.map(dh); n["pdl"] = n.day.map(dl)

    def first(m):
        return m & ~m.groupby(n.day).transform(lambda s: s.shift(1, fill_value=False).cummax())
    hh = g.high.transform(lambda s: s.shift(1).rolling(12).max()); ll = g.low.transform(lambda s: s.shift(1).rolling(12).min())
    sig = {("PDH break", 1): first(n.close > n.pdh), ("PDL break", -1): first(n.close < n.pdl),
           ("12-bar high break", 1): n.close > hh, ("12-bar low break", -1): n.close < ll}
    nxt = g.open.shift(-1)
    ok = (n.hm >= "09:30") & (n.hm <= "14:55") & nxt.notna()
    half = np.where(n.day < "2026-03-01", "H1", "H2")
    rows = []
    for h in (3, 6, 12):
        ex = g.close.shift(-h).fillna(g.close.transform("last"))
        pts = ex - nxt
        for (name, sgn), m in sig.items():
            for k, f in {"no filter": m, "EFI same side": m & (sgn * n.efi > 0)}.items():
                mm = f & ok
                p = sgn * pts[mm] - 4.6
                b = sgn * pts[ok] - 4.6
                rows.append({"tf": "5m", "setup": name, "filter": k, "hold": f"{5*h}m", "n": int(mm.sum()),
                             "H1 pts": p[half[mm] == "H1"].mean(), "H2 pts": p[half[mm] == "H2"].mean(),
                             "base pts": b.mean(), "win%": 100 * (p > 0).mean(),
                             "Rs/lot": 0.5 * 65 * (p.mean() + 4.6) - 150})
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
    d = daily(); i = intraday()
    out = ROOT / "data" / "backtests"
    d.round(3).to_csv(out / "index_efi_breakout_daily.csv", index=False)
    i.round(2).to_csv(out / "index_efi_breakout_5m.csv", index=False)
    print("DAILY (avg % per trade after 0.03% cost; base = buy any day)")
    print(d.round(2).to_string(index=False))
    print("\nINTRADAY 5m (NIFTY points per trade after 4.6-pt option cost)")
    print(i.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
