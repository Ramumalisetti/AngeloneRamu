"""Nicolas Darvas' book method on DAILY bars, Nifty 500 (today's list), 2016-2026 — persona request 16 Dec 2026.

Book rules (summarised in our own words):
  * Only stocks making NEW 52-week highs (box top must equal the 52w high when confirmed).
  * Box: a high not exceeded for 3 days = top; then a low not broken for 3 days = bottom.
  * Buy when price closes above the box top (we fill at NEXT open — protocol), ideally on rising volume.
  * Stop: the book used a tight stop just under the breakout level; then trail the stop to the bottom of each new box.
  * Stay out in bear markets (he sold everything in 1957 and waited) -> market filter NIFTY > 200-day average.
Variants: STOP = box bottom | STOP = box top - 2% (book-tight); VOL filter on/off; MARKET filter on/off.
Cost 0.3% round trip. Baseline: random entries (stocks above 50-DMA, same count per year) with the SAME exit.
Halves: 2016-20 | 2021-26. Survivorship: today's Nifty 500 -> absolute returns inflated, compare vs random.

    python -m trading.research.darvas_daily_book_lab
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from trading.research.multibagger_study import PROJECT_ROOT, load_all, nifty_close

OUT = PROJECT_ROOT / "data" / "backtests" / "darvas_daily_book"
COST = 0.3
rng = np.random.default_rng(7)


def boxes(h, l, hi52):
    n = len(h)
    brk = np.zeros(n, bool); top_at = np.full(n, np.nan); bot_at = np.full(n, np.nan); last_bot = np.full(n, np.nan)
    state, top, ti, bot, bi, box, lb = "top", np.nan, -1, np.nan, -1, None, np.nan
    for i in range(n):
        if box is not None:
            if h[i] > box[0] and i > 0:            # judged on close below; here flag on high, confirm on close in run()
                pass
        if state == "top":
            if np.isnan(top) or h[i] > top:
                top, ti = h[i], i
            elif i - ti >= 3:
                if np.isfinite(hi52[i]) and top >= hi52[i] - 1e-9:
                    state, bot, bi = "bottom", l[ti + 1:i + 1].min(), i
                else:
                    top, ti = h[i], i
        elif state == "bottom":
            if h[i] > top:
                state, top, ti = "top", h[i], i
            elif l[i] < bot:
                bot, bi = l[i], i
            elif i - bi >= 3:
                box, lb, state = (top, bot), bot, "done"
        elif state == "done":
            pass
        last_bot[i] = lb
        if box is not None:
            top_at[i], bot_at[i] = box
            if h[i] > box[0] or l[i] < box[1]:
                brk[i] = h[i] > box[0]
                box, state, top, ti = None, "top", h[i], i
    return top_at, bot_at, last_bot


def trades(sym, d, mkt_ok, stop_mode, vol_need, use_mkt):
    o, h, l, c, v, v50 = (d[k].values for k in ("open", "high", "low", "close", "volume", "vol50"))
    hi52 = pd.Series(h).rolling(250, min_periods=200).max().values
    top_at, bot_at, last_bot = boxes(h, l, hi52)
    out, n, i = [], len(d), 1
    while i < n - 2:
        t = top_at[i - 1]
        if np.isfinite(t) and c[i] > t and (not vol_need or v[i] > 1.5 * v50[i]) and (not use_mkt or mkt_ok[i]):
            e = i + 1
            stop = bot_at[i - 1] if stop_mode == "bottom" else t * 0.98
            if o[e] <= stop:
                i += 1; continue
            j = e
            while j < n - 1:
                if np.isfinite(last_bot[j]) and last_bot[j] > stop and last_bot[j] < c[j]:
                    stop = last_bot[j]
                if c[j] < stop:
                    break
                j += 1
            x = min(j + 1, n - 1)
            out.append({"symbol": sym, "entry": d["date"].iat[e], "days": x - e, "ret": (o[x] / o[e] - 1) * 100 - COST})
            i = x
        i += 1
    return out


def random_trades(sym, d, k_dates, stop_mode):
    """Random entry on a day with close > 50-DMA, stop 8% (bottom-like) or 2%, same box trailing."""
    o, h, l, c = (d[k].values for k in ("open", "high", "low", "close"))
    hi52 = pd.Series(h).rolling(250, min_periods=200).max().values
    _, _, last_bot = boxes(h, l, hi52)
    ok = np.flatnonzero((d["close"] > d["sma50"]).values[:-2])
    out = []
    for e in rng.choice(ok, size=min(k_dates, len(ok)), replace=False) + 1 if len(ok) else []:
        stop = o[e] * (0.92 if stop_mode == "bottom" else 0.98)
        j = e
        while j < len(d) - 1:
            if np.isfinite(last_bot[j]) and last_bot[j] > stop and last_bot[j] < c[j]:
                stop = last_bot[j]
            if c[j] < stop:
                break
            j += 1
        x = min(j + 1, len(d) - 1)
        out.append({"symbol": sym, "entry": d["date"].iat[e], "days": x - e, "ret": (o[x] / o[e] - 1) * 100 - COST})
    return out


def stat(t):
    if t.empty:
        return dict(n=0)
    r = t.ret.clip(-50, 100)
    return dict(n=len(t), win=round(100 * (t.ret > 0).mean()), avg=round(r.mean(), 2), med=round(t.ret.median(), 2),
                days=round(t.days.mean()), per_wk=round(r.mean() / max(t.days.mean() / 5, 1e-9), 3),
                t=round(r.mean() / (r.std(ddof=1) / np.sqrt(len(r))), 2) if len(r) > 2 else np.nan)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stocks = load_all()
    nif = nifty_close()
    mk = (nif > nif.rolling(200).mean())
    rows, allt = [], []
    for stop_mode in ("bottom", "tight2pct"):
        for vol_need in (False, True):
            for use_mkt in (False, True):
                lab = f"stop={stop_mode} vol={'Y' if vol_need else 'N'} mkt={'Y' if use_mkt else 'N'}"
                T = []
                for sym, d in stocks.items():
                    d = d[d.date >= "2015-01-01"].reset_index(drop=True)
                    m = mk.reindex(d.date).ffill().fillna(False).values
                    T += trades(sym, d, m, stop_mode, vol_need, use_mkt)
                T = pd.DataFrame(T)
                T["rule"] = lab
                allt.append(T)
                # random: same number of trades per stock
                R = []
                cnt = T.groupby("symbol").size()
                for sym, k in cnt.items():
                    d = stocks[sym]; d = d[d.date >= "2015-01-01"].reset_index(drop=True)
                    R += random_trades(sym, d, int(k), stop_mode)
                R = pd.DataFrame(R)
                for per, a, b in (("2016-20", "2016-01-01", "2020-12-31"), ("2021-26", "2021-01-01", "2026-12-31")):
                    tt = T[(T.entry >= a) & (T.entry <= b)]; rr = R[(R.entry >= a) & (R.entry <= b)]
                    s, sr = stat(tt), stat(rr)
                    diff_t = np.nan
                    if len(tt) > 2 and len(rr) > 2:
                        x, y = tt.ret.clip(-50, 100), rr.ret.clip(-50, 100)
                        diff_t = round((x.mean() - y.mean()) / np.sqrt(x.var() / len(x) + y.var() / len(y)), 2)
                    rows.append({"rule": lab, "period": per, **s, "rand_avg": sr.get("avg"), "rand_per_wk": sr.get("per_wk"),
                                 "t_vs_rand": diff_t})
                print(lab, "done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "summary.csv", index=False)
    pd.concat(allt).to_csv(OUT / "trades.csv", index=False)
    pd.set_option("display.width", 220)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
