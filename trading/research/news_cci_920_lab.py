"""User idea 18 Dec 2026: NEWS+ stock + CCI -> BUY 9:20, SELL 9:30.

Part A (real news, tiny sample): news-agent files 8-17 Dec 2026 (score >= +3 = NEWS+, <= -3 = NEWS-), trade on the NEXT
trading day. 5m candles fetched from Angel One (cached in data/news_5m). CCI(20) on 5m using earlier days' bars.
  entry = open of the 09:20 bar, exit = open of the 09:30 bar (10 minutes). Cost 0.10% round trip (intraday + slippage).
  Variants: all NEWS+ | NEWS+ & CCI(9:15 bar) > 100 | NEWS+ & CCI > 0 | NEWS- (reference) | ALL fetched stocks (baseline).
Part B (long history proxy, 50 stocks 5m Jun 2025-Dec 2026): "news day" proxy = gap >= +2% at open (no headline data);
  same entry/exit and CCI variants, vs all stock-days. Halves by date.

    python -m trading.research.news_cci_920_lab
"""
import glob
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from trading.execution.stochrsi_alerts import cci

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "news_5m"
COST = 0.10


def news_days():
    files = sorted(glob.glob(str(ROOT / "data/news_agent/20*.json")))
    out = []
    for f in files:
        j = json.loads(Path(f).read_text(encoding="utf-8"))
        for s in j.get("stocks", []):
            if abs(s.get("score", 0)) >= 3:
                out.append(dict(news_date=Path(f).stem, symbol=s["symbol"], score=s["score"]))
    return pd.DataFrame(out)


def fetch(symbols):
    from trading.execution.daily_scanner import _create_api_client
    from trading.execution.portfolio_b_preclose import tokens
    cl = _create_api_client()
    tok = {v: k for k, v in tokens(symbols).items()}
    for s in symbols:
        p = CACHE / f"{s}.csv"
        if p.exists() or s not in tok:
            continue
        for a in range(3):
            r = cl.get_candle_data("NSE", tok[s], "FIVE_MINUTE", "2026-11-20 09:15", "2026-12-18 15:30")
            if r.get("data"):
                break
            time.sleep(3)
        pd.DataFrame(r.get("data") or [], columns=["ts", "open", "high", "low", "close", "volume"]).to_csv(p, index=False)
        time.sleep(1.1)


def day_trade(d, day):
    """d: 5m bars with cci; returns (ret%, cci at 9:15 bar close, gap%) for 'day'."""
    x = d[d.ts.dt.date == day]
    if len(x) < 4 or x.ts.iat[0].strftime("%H:%M") != "09:15":
        return None
    prev = d[d.ts.dt.date < day]
    if prev.empty:
        return None
    b915, b920, b930 = x.iloc[0], x.iloc[1], x.iloc[3]
    return dict(ret=(b930.open / b920.open - 1) * 100 - COST, cci915=b915.cci, gap=(b915.open / prev.close.iat[-1] - 1) * 100)


def part_a():
    nd = news_days()
    fetch(sorted(set(nd.symbol)))
    rows = []
    for s in sorted(set(nd.symbol)):
        p = CACHE / f"{s}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        if d.empty:
            continue
        d["ts"] = pd.to_datetime(d.ts.astype(str).str[:19])
        d["cci"] = cci(d).values
        days = sorted(set(d.ts.dt.date))
        for r in nd[nd.symbol == s].itertuples():
            nxt = [x for x in days if str(x) > r.news_date]
            if not nxt:
                continue
            t = day_trade(d, nxt[0])
            if t:
                rows.append(dict(symbol=s, news_date=r.news_date, day=str(nxt[0]), score=r.score, **t))
        for dd in days[5:]:                                      # baseline: every fetched stock-day
            t = day_trade(d, dd)
            if t and str(dd) >= "2026-12-09":
                rows.append(dict(symbol=s, news_date="", day=str(dd), score=0, **t))
    T = pd.DataFrame(rows)
    T.to_csv(ROOT / "data/backtests/news_cci_920_A.csv", index=False)
    g = {"ALL stock-days (baseline)": T[T.score == 0],
         "NEWS+": T[T.score >= 3], "NEWS+ & CCI>100": T[(T.score >= 3) & (T.cci915 > 100)],
         "NEWS+ & CCI>0": T[(T.score >= 3) & (T.cci915 > 0)], "NEWS+ & gap>0 & CCI>100": T[(T.score >= 3) & (T.cci915 > 100) & (T.gap > 0)],
         "NEWS-": T[T.score <= -3]}
    print("\n=== PART A: real news, 9 Dec - 18 Dec 2026, buy 9:20 sell 9:30, net of 0.10% ===")
    for k, v in g.items():
        if len(v):
            print(f"{k:28s} n={len(v):4d} avg {v.ret.mean():+.3f}%  win {100*(v.ret>0).mean():.0f}%  median {v.ret.median():+.3f}%")


def part_b():
    rows = []
    for f in glob.glob(str(ROOT / "data/stock_5m/*.csv")):
        d = pd.read_csv(f)
        d["ts"] = pd.to_datetime(d.iloc[:, 0].astype(str).str[:19])
        d = d.sort_values("ts").reset_index(drop=True)
        d["cci"] = cci(d).values
        d["date"] = d.ts.dt.date
        first = d.groupby("date").head(4)
        for day, x in first.groupby("date"):
            if len(x) < 4 or x.ts.iat[0].strftime("%H:%M") != "09:15":
                continue
            i0 = x.index[0]
            if i0 == 0:
                continue
            pc = d.close.iat[i0 - 1]
            rows.append(dict(sym=Path(f).stem, day=day, ret=(x.open.iat[3] / x.open.iat[1] - 1) * 100 - COST,
                             cci915=x.cci.iat[0], gap=(x.open.iat[0] / pc - 1) * 100))
    T = pd.DataFrame(rows)
    T["half"] = np.where(pd.to_datetime(T.day) < pd.Timestamp("2026-03-15"), "H1 Jun25-Mar26", "H2 Mar26-Dec26")
    print("\n=== PART B: 50 stocks 5m, 'news proxy' = gap >= +2%, buy 9:20 sell 9:30, net of 0.10% ===")
    for h, y in T.groupby("half"):
        for k, v in {"ALL days": y, "CCI>100": y[y.cci915 > 100], "gap>=2%": y[y.gap >= 2],
                     "gap>=2% & CCI>100": y[(y.gap >= 2) & (y.cci915 > 100)], "gap<=-2% (bad news)": y[y.gap <= -2]}.items():
            print(f"{h} {k:22s} n={len(v):5d} avg {v.ret.mean():+.3f}%  win {100*(v.ret>0).mean():.0f}%  gross {v.ret.mean()+COST:+.3f}%")


if __name__ == "__main__":
    part_a()
    part_b()
