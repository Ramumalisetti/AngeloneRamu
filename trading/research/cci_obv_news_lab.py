"""CCI + OBV breakout + NEWS (user, 18 Dec 2026), Nifty 500 daily, 2015-2026.

Real headline news exists only from 8 Dec 2026 (data/news_agent, 9 days) -> cannot be backtested.
Historical "news" proxies available in the repo:
  RES_GOOD10 : results-reaction day (pead_lab events.csv proxy) with GOOD surprise (EAR >= +4%, close top half)
               in the last 10 sessions incl. today
  RES_ANY10  : any proxy results-reaction day in the last 10 sessions
  PROM90     : promoter / promoter-group MARKET PURCHASE >= Rs 0.1 cr filed in the last 90 days (SEBI PIT, to Apr 2026)
  PROM90_1CR : same, >= Rs 1 cr
Base signals (cci_obv_breakout_lab.py): CCI150+OBV120 same day (best) and CCI100+OBV50 same day; close > 50-DMA.
Exit: 3-day-low - 0.5 ATR stop, then close < 50-DMA (Portfolio B exit), max 120 days. Cost 0.30%. IS <= 2020.
Random baseline = 20 seeds already in cci_obv_breakout_lab (DMA50: IS 3.25% / OOS 2.82%). Portfolio B same engine 7.65%.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import trading.research.efi_obv_vp_strategy as st  # noqa: E402
import trading.research.institutional_footprint_lab as fp  # noqa: E402
from trading.research.cci_obv_breakout_lab import cci, run, IS_END  # noqa: E402

OUT = ROOT / "data" / "backtests" / "cci_obv_breakout"


def promoter_days(min_cr):
    rows = []
    for f in sorted(glob.glob(str(ROOT / "data" / "nse_pit" / "*.json"))):
        rows += json.load(open(f, encoding="utf-8"))
    d = pd.DataFrame(rows)
    d["val"] = pd.to_numeric(d["secVal"], errors="coerce") / 1e7
    d["filed"] = pd.to_datetime(d["date"], format="%d-%b-%Y %H:%M", errors="coerce").dt.normalize()
    d = d.dropna(subset=["filed", "val"])
    m = d.personCategory.isin(["Promoters", "Promoter Group"]) & (d.acqMode == "Market Purchase") & (d.tdpTransactionType == "Buy")
    g = d[m].groupby(["symbol", "filed"])["val"].sum().reset_index()
    g = g[g.val >= min_cr]
    return {s: set(x.filed) for s, x in g.groupby("symbol")}


def recent(flag_dates: set, dates: np.ndarray, window_days: int) -> np.ndarray:
    """True on day i if any event date in (dates[i] - window_days, dates[i]] (calendar days; filing known that day)."""
    if not flag_dates:
        return np.zeros(len(dates), bool)
    ev = np.array(sorted(flag_dates), dtype="datetime64[ns]")
    dd = dates.astype("datetime64[ns]")
    hi = np.searchsorted(ev, dd, "right")
    lo = np.searchsorted(ev, dd - np.timedelta64(window_days, "D"), "right")
    return hi > lo


def main():
    ev = pd.read_csv(ROOT / "data" / "backtests" / "pead" / "events.csv", parse_dates=["date"])
    res_any = {s: set(x.date) for s, x in ev.groupby("symbol")}
    res_good = {s: set(x.date) for s, x in ev[ev.good].groupby("symbol")}
    p01, p1 = promoter_days(0.1), promoter_days(1.0)
    trades = {}
    for f in sorted((ROOT / "data" / "stock_daily_n500").glob("*.csv")):
        try:
            raw = st.load_stock(f)
        except Exception:
            continue
        if len(raw) < 300:
            continue
        sym = f.stem
        d = fp.prepare(raw).reset_index(drop=True)
        c, v = d["close"], d["volume"].astype(float)
        cc = cci(d["high"], d["low"], c)
        obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
        up = (c > d["sma50"]).values
        dates = d["date"].values
        base = {"CCI150+OBV120": ((cc > 150) & (cc.shift(1) <= 150)).values & (obv > obv.rolling(120).max().shift(1)).values,
                "CCI100+OBV50": ((cc > 100) & (cc.shift(1) <= 100)).values & (obv > obv.rolling(50).max().shift(1)).values}
        # results flags: event within the last 10 SESSIONS
        def sess10(evset):
            m = np.isin(dates.astype("datetime64[D]"), np.array(sorted(evset), dtype="datetime64[D]")) if evset else np.zeros(len(d), bool)
            return pd.Series(m).rolling(10, min_periods=1).max().astype(bool).values
        news = {"NONE": np.ones(len(d), bool),
                "RES_GOOD10": sess10(res_good.get(sym, set())),
                "RES_ANY10": sess10(res_any.get(sym, set())),
                "PROM90": recent(p01.get(sym, set()), dates, 90),
                "PROM90_1CR": recent(p1.get(sym, set()), dates, 90)}
        for bk, b in base.items():
            for nk, nf in news.items():
                trades.setdefault((bk, nk), []).extend((sym,) + t for t in run(d, b & up & nf, "DMA50"))
    rows = []
    for (bk, nk), tr in trades.items():
        t = pd.DataFrame(tr, columns=["sym", "date", "days", "ret"])
        if nk.startswith("PROM"):
            t = t[t.date <= pd.Timestamp("2026-04-30")]           # PIT data ends Apr 2026
        if t.empty:
            continue
        r = dict(base=bk, news=nk, trades=len(t), per_yr=round(len(t) / 11.9, 1), win=round((t.ret > 0).mean() * 100, 1),
                 avg=round(t.ret.mean(), 2), median=round(t.ret.median(), 2), days=round(t.days.mean(), 1),
                 pct_day=round(t.ret.sum() / max(t.days.sum(), 1), 3))
        for p, sub in (("is", t[t.date <= IS_END]), ("oos", t[t.date > IS_END])):
            r[f"{p}_n"], r[f"{p}_avg"] = len(sub), round(sub.ret.mean(), 2) if len(sub) else np.nan
        rows.append(r)
        t.to_csv(OUT / f"news_{bk.replace('+', '_')}_{nk}.csv", index=False)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "grid_news.csv", index=False)
    pd.set_option("display.width", 220)
    print(R.to_string(index=False))
    print("\nrandom baseline (DMA50, 20 seeds): IS 3.25% / OOS 2.82% | Portfolio B same engine: 7.65% (IS 5.85 / OOS 8.76)")


if __name__ == "__main__":
    main()
