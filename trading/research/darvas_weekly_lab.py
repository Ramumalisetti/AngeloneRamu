"""Weekly Darvas Box (as in the @AmitabhJha3 thread) on today's Nifty 500, 2015-2026, vs Portfolio B and random.

Darvas box on WEEKLY bars (classic 3-bar confirmation):
  top     a weekly high that the next 3 weeks fail to exceed
  bottom  after the top is set, a weekly low that the next 3 weeks fail to undercut (top not exceeded meanwhile)
  BUY     next week's open after a weekly CLOSE above a completed box's top
  STOP    the bottom of that box; trailed up to the bottom of each new completed box (never lowered)
  EXIT    next week's open after a weekly close below the stop
Variants:
  DARVAS_52W   box top must be the 52-week high when it is confirmed (Darvas only traded stocks at new highs)
  DARVAS_ANY   any box
Comparisons on the same stocks and years:
  PORTFOLIO B  F52 + accumulation cluster, 50-DMA exit (daily; from f52_results_filter_lab BASE)
  RANDOM       20 seeds: random weeks with close > 30-week average, SAME Darvas trailing exit
Costs 0.30% round trip. Capped average (each trade clipped to +/-50%) guards against one huge winner.

Usage:
  python trading/research/darvas_weekly_lab.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.research.multibagger_study import load_all

OUT_DIR = PROJECT_ROOT / "data" / "backtests" / "darvas_weekly"
COST = 0.3
PERIODS = (("2015-20", "2015-01-01", "2020-12-31"), ("2021-26", "2021-01-01", "2026-12-31"))


def weekly(d: pd.DataFrame) -> pd.DataFrame:
    w = d.set_index("date").resample("W-FRI").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    w["hi52"] = w["high"].rolling(52, min_periods=40).max()
    w["ma30"] = w["close"].rolling(30).mean()
    return w


def boxes(w: pd.DataFrame, need_52w: bool):
    """Per week: breakout flag (+ that box's bottom) and the latest completed box bottom (for trailing)."""
    h, l, c, hi52 = w["high"].values, w["low"].values, w["close"].values, w["hi52"].values
    n = len(w)
    brk = np.zeros(n, bool)
    brk_stop = np.full(n, np.nan)
    last_bottom = np.full(n, np.nan)
    state, top, top_i, bot, bot_i = "top", np.nan, -1, np.nan, -1
    box = None                                       # completed (top, bottom) waiting for breakout
    lb = np.nan
    for i in range(n):
        # breakout / breakdown of a completed box
        if box is not None:
            if c[i] > box[0]:
                brk[i], brk_stop[i] = True, box[1]
                box, state, top, top_i = None, "top", h[i], i
                last_bottom[i] = lb
                continue
            if c[i] < box[1]:
                box, state, top, top_i = None, "top", h[i], i
        if state == "top":
            if np.isnan(top) or h[i] > top:
                top, top_i = h[i], i
            elif i - top_i >= 3:
                if (not need_52w) or (np.isfinite(hi52[i]) and top >= hi52[i] - 1e-9):
                    state, bot, bot_i = "bottom", l[top_i + 1:i + 1].min(), i
                else:
                    top, top_i = h[i], i
        elif state == "bottom":
            if h[i] > top:
                state, top, top_i = "top", h[i], i
            elif l[i] < bot:
                bot, bot_i = l[i], i
            elif i - bot_i >= 3:
                box, lb, state = (top, bot), bot, "done"
        elif state == "done" and box is None:
            state, top, top_i = "top", h[i], i
        last_bottom[i] = lb
    return brk, brk_stop, last_bottom


def run(sym, w, entries, stops, last_bottom):
    o, c = w["open"].values, w["close"].values
    out, i, n = [], 0, len(w)
    idx = np.where(entries)[0]
    k = 0
    while k < len(idx):
        i = idx[k]
        e = i + 1
        if e >= n:
            break
        stop = stops[i] if np.isfinite(stops[i]) else np.nan
        if not np.isfinite(stop) or o[e] <= stop:
            k += 1
            continue
        j = e
        while j < n - 1:
            if np.isfinite(last_bottom[j]):
                stop = max(stop, last_bottom[j])
            if c[j] < stop:
                break
            j += 1
        x = min(j + 1, n - 1)
        out.append({"symbol": sym, "entry_date": w.index[e], "weeks": x - e,
                    "ret_pct": (o[x] / o[e] - 1) * 100 - COST})
        k = np.searchsorted(idx, x)                  # one position per stock at a time
    return out


def stats(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"Trades": 0}
    r = t["ret_pct"]
    pf = r[r > 0].sum() / -r[r <= 0].sum() if (r <= 0).any() else np.inf
    return {"Trades": len(t), "Win%": round((r > 0).mean() * 100, 1), "Avg%": round(r.mean(), 2),
            "Capped avg%": round(r.clip(-50, 50).mean(), 2), "Median%": round(r.median(), 2), "PF": round(pf, 2),
            ">=+50%": int((r >= 50).sum()), "Avg weeks": round(t["weeks"].mean(), 1)}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    stocks = load_all()
    T, R = [], []
    for sym, d in stocks.items():
        w = weekly(d)
        if len(w) < 80:
            continue
        for lab, need in (("DARVAS_52W", True), ("DARVAS_ANY", False)):
            brk, bstop, lastb = boxes(w, need)
            T += [dict(t, rule=lab) for t in run(sym, w, brk, bstop, lastb)]
            if need:
                rnd_base = (w["close"] > w["ma30"]).values
                for s in range(20):
                    g = np.random.default_rng(1000 * s + hash(sym) % 997)
                    pick = rnd_base & (g.random(len(w)) < 0.03)
                    # random entries start with the latest completed box bottom as stop (else 10% below)
                    st0 = np.where(np.isfinite(lastb), lastb, w["close"].values * 0.9)
                    st0 = np.where(st0 < w["close"].values, st0, w["close"].values * 0.9)
                    R += [dict(t, rule=f"R{s}") for t in run(sym, w, pick, st0, lastb)]
    T, R = pd.DataFrame(T), pd.DataFrame(R)
    T.to_csv(OUT_DIR / "trades.csv", index=False)
    pb = Path(PROJECT_ROOT / "data" / "backtests" / "pead" / "f52_filter_trades.csv")
    PB = pd.read_csv(pb, parse_dates=["entry_date"]) if pb.exists() else pd.DataFrame()
    rows = []
    for lab, s, e in PERIODS:
        for rule in ("DARVAS_52W", "DARVAS_ANY"):
            t = T[(T["rule"] == rule) & (T["entry_date"] >= s) & (T["entry_date"] <= e)]
            rows.append({"Period": lab, "Rule": rule, **stats(t)})
        if not PB.empty:
            t = PB[(PB["entry"] == "BASE") & (PB["entry_date"] >= s) & (PB["entry_date"] <= e)]
            rows.append({"Period": lab, "Rule": "PORTFOLIO B (daily)", **stats(t.rename(columns={"days": "weeks"}).assign(weeks=lambda x: x["weeks"] / 5))})
        r = R[(R["entry_date"] >= s) & (R["entry_date"] <= e)]
        caps = r.groupby("rule")["ret_pct"].apply(lambda x: x.clip(-50, 50).mean())
        rows.append({"Period": lab, "Rule": "RANDOM (20 seeds), Darvas exit", **stats(r),
                     "Median%": f"best seed capped {caps.max():.2f}"})
    print(pd.DataFrame(rows).to_string(index=False))

    print("\nDARVAS_52W by year (trades, capped avg %):")
    t = T[T["rule"] == "DARVAS_52W"].copy()
    t["yr"] = t["entry_date"].dt.year
    print(t.groupby("yr")["ret_pct"].agg(n="count", capped=lambda x: x.clip(-50, 50).mean()).round(2).T.to_string())


if __name__ == "__main__":
    main()
