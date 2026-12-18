"""Does stock-futures OI build-up predict the next days? (the 'Long build-up / Short build-up' screens)

Data: NSE F&O bhavcopies 2019-2026 (download_fo_oi.py): stock futures OI summed over all expiries (so monthly
rollover nets out) + split-adjusted cash prices from data/stock_daily_n500.

Day classes (cash close-to-close change, OI change):
  LONG BUILD-UP     price >= +P%, OI >= +O%
  SHORT COVERING    price >= +P%, OI <= 0          (same price jump, OI falling)
  SHORT BUILD-UP    price <= -P%, OI >= +O%
  LONG UNWINDING    price <= -P%, OI <= 0
Grid P = 1, 2, 3 ; O = 5, 10, 15 (fixed in advance).
Outcome: abnormal return (stock - NIFTY) from the NEXT open over +5, +10, +20 sessions.
The key test: LONG BUILD-UP vs SHORT COVERING (and SHORT BUILD-UP vs LONG UNWINDING) for the same price move
— if OI adds information, the build-up rows must differ in the predicted direction. Also vs all F&O stock-days.
As a trade: buy next open after LONG BUILD-UP (or short after SHORT BUILD-UP), hold 10 sessions, 0.30% cost.
Split: 2019-22 (in-sample) / 2023-26 (out-of-sample). Days right after a monthly expiry can show OI drops
(expired contracts vanish); that mislabels some days as unwinding/covering, never as build-up.

Usage:
  python trading/research/oi_buildup_lab.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import trading.research.efi_obv_vp_strategy as st

OI_DIR = PROJECT_ROOT / "data" / "nse_fo_oi"
PX_DIR = PROJECT_ROOT / "data" / "stock_daily_n500"
OUT_DIR = PROJECT_ROOT / "data" / "backtests" / "oi_buildup"
IS_END = pd.Timestamp("2022-12-31")
H = (5, 10, 20)
COST = 0.3


def load_nifty() -> pd.DataFrame:
    n = pd.read_csv(PROJECT_ROOT / "data" / "index_daily" / "NIFTY_1D.csv")
    n["date"] = pd.to_datetime(n["datetime"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
    return n.set_index("date")[["open", "close"]]


def build() -> pd.DataFrame:
    oi = pd.concat([pd.read_csv(p) for p in sorted(OI_DIR.glob("futstk_*.csv"))], ignore_index=True)
    oi["date"] = pd.to_datetime(oi["date"])
    oi = oi.drop_duplicates(["date", "symbol"]).sort_values(["symbol", "date"])
    nifty = load_nifty()
    rows = []
    for sym, g in oi.groupby("symbol"):
        f = PX_DIR / f"{sym}.csv"
        if not f.exists():
            continue
        import contextlib, io as _io
        with contextlib.redirect_stdout(_io.StringIO()):
            px = st.load_stock(f).set_index("date")
        d = g.set_index("date")[["oi"]].join(px[["open", "close"]], how="inner")
        if len(d) < 60:
            continue
        # OI change only between consecutive F&O sessions of this stock (ban days / gaps break the chain)
        d["oi_pct"] = d["oi"].pct_change() * 100
        d["px_pct"] = d["close"].pct_change() * 100
        d.loc[d["oi"].shift(1) <= 0, "oi_pct"] = np.nan
        gap = d.index.to_series().diff().dt.days
        d.loc[(gap > 6).values, ["oi_pct", "px_pct"]] = np.nan   # missing days: no change measured
        no, nc = nifty["open"].reindex(d.index).values, nifty["close"].reindex(d.index).values
        o, c = d["open"].values, d["close"].values
        n = len(d)
        for h in H:
            a = np.full(n, np.nan)
            for i in range(n - h - 1):
                if np.isfinite(no[i + 1]) and np.isfinite(nc[i + h]) and o[i + 1] > 0:
                    a[i] = ((c[i + h] / o[i + 1]) - (nc[i + h] / no[i + 1])) * 100
            d[f"abn{h}"] = a
            r = np.full(n, np.nan)
            for i in range(n - h - 1):
                if o[i + 1] > 0:
                    r[i] = (c[i + h] / o[i + 1] - 1) * 100
            d[f"raw{h}"] = r
        d["symbol"] = sym
        rows.append(d.reset_index())
    D = pd.concat(rows, ignore_index=True)
    D = D[D["oi_pct"].abs() < 200]                        # splits / data errors
    D["period"] = np.where(D["date"] <= IS_END, "2019-22", "2023-26")
    return D


def classify(D: pd.DataFrame, P: float, O: float) -> pd.Series:
    lab = pd.Series("", index=D.index)
    up, dn = D["px_pct"] >= P, D["px_pct"] <= -P
    lab[up & (D["oi_pct"] >= O)] = "LONG BUILD-UP"
    lab[up & (D["oi_pct"] <= 0)] = "SHORT COVERING"
    lab[dn & (D["oi_pct"] >= O)] = "SHORT BUILD-UP"
    lab[dn & (D["oi_pct"] <= 0)] = "LONG UNWINDING"
    return lab


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    D = build()
    print(f"F&O stocks {D['symbol'].nunique()} | stock-days {len(D):,} | {D['date'].min():%Y-%m-%d} .. {D['date'].max():%Y-%m-%d}")

    base = D.groupby("period")[[f"abn{h}" for h in H]].mean().round(2)
    print("\nALL F&O stock-days, abnormal % vs NIFTY:\n" + base.to_string())

    print("\nMAIN TABLE (P = 2%, O = 10%): abnormal % vs NIFTY from the next open")
    lab = classify(D, 2, 10)
    t = D[lab != ""].assign(cls=lab[lab != ""])
    g = t.groupby(["period", "cls"]).agg(n=("abn10", "size"), **{f"+{h}d": (f"abn{h}", "mean") for h in H},
                                          win10=("abn10", lambda x: (x > 0).mean() * 100)).round(2)
    print(g.to_string())

    print("\nROBUSTNESS GRID: (LONG BUILD-UP minus SHORT COVERING) and (SHORT BUILD-UP minus LONG UNWINDING), +10d abnormal %")
    print("  OI adds information if the first is > 0 and the second < 0, in both periods")
    grid = []
    for P in (1, 2, 3):
        for O in (5, 10, 15):
            lab = classify(D, P, O)
            for per in ("2019-22", "2023-26"):
                m = D["period"] == per
                mean = lambda k: D.loc[m & (lab == k), "abn10"].mean()
                grid.append({"P%": P, "O%": O, "period": per,
                             "LBU n": int((m & (lab == "LONG BUILD-UP")).sum()),
                             "LBU - SC": round(mean("LONG BUILD-UP") - mean("SHORT COVERING"), 2),
                             "SBU n": int((m & (lab == "SHORT BUILD-UP")).sum()),
                             "SBU - LU": round(mean("SHORT BUILD-UP") - mean("LONG UNWINDING"), 2),
                             "LBU abn10": round(mean("LONG BUILD-UP"), 2), "SBU abn10": round(mean("SHORT BUILD-UP"), 2)})
    G = pd.DataFrame(grid)
    print(G.to_string(index=False))
    G.to_csv(OUT_DIR / "grid.csv", index=False)

    print("\nAS A TRADE (hold 10 sessions, cost 0.30%, raw % not vs NIFTY): avg % per trade / win%")
    tr = []
    for P, O in ((2, 10), (3, 15)):
        lab = classify(D, P, O)
        for per in ("2019-22", "2023-26"):
            m = D["period"] == per
            lb = D.loc[m & (lab == "LONG BUILD-UP"), "raw10"].dropna() - COST
            sb = -D.loc[m & (lab == "SHORT BUILD-UP"), "raw10"].dropna() - COST
            allb = D.loc[m, "raw10"].dropna() - COST
            tr.append({"P/O": f"{P}%/{O}%", "period": per,
                       "BUY after LBU": f"{lb.mean():+.2f}% ({(lb > 0).mean()*100:.0f}% win, n={len(lb)})",
                       "SELL after SBU": f"{sb.mean():+.2f}% ({(sb > 0).mean()*100:.0f}% win, n={len(sb)})",
                       "BUY any day (random)": f"{allb.mean():+.2f}%"})
    print(pd.DataFrame(tr).to_string(index=False))


if __name__ == "__main__":
    main()
