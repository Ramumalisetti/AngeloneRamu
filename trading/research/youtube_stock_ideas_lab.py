"""YouTube / broker-blog stock ideas #6, #7, #8 from research_notes/youtube_strategy_ideas.md (11 Dec 2026).

Rules kept as written, "(proposed)" values used, nothing tuned.

#6 BTST (Nifty 50 5m, Jun 2025-Dec 2026): at 15:15 (15:10 candle closed) stock >= +1% vs prev close and
   close in top 20% of the 09:15-15:15 range -> buy 15:15 open, sell 09:45 open next day; stop -1.5% from entry
   checked on every 5m bar after entry (fill at stop, or at bar open if it gaps through). Cost 0.10%.
   Proxy on Nifty 500 daily 2015-26: up >= 1% and close in top 20% of day range -> buy close, sell next open.
#7 52w-high breakout + volume + retest (Nifty 500 daily, 2015-26, TODAY's list = survivorship bias):
   breakout day: close > prior 252-day high AND volume >= 2x prior 20-day avg. Within the next 5 sessions the
   first down-close day (close < prev close) whose close stays above the breakout level (any close below the level
   first cancels the setup) -> buy next open. Exit next open after a close below 20-EMA, or after 40 sessions.
   One position per stock at a time. Cost 0.30%.
#8 Gap-day 10:00 range breakout (Nifty 50 5m): |gap| >= 1% (09:15 open vs prev close). Range = 09:15-09:55 candles.
   From the 10:00 candle on, first 5m close beyond the range in the gap direction -> enter next bar open
   (no new entries after 15:00, proposed). Stop opposite range edge, target 2R, else exit 15:15 open.
   Same-bar stop and target -> stop first. Cost 0.05%.

Random baseline: per trade 20 draws of the SAME holding rule from random stock-days in the same half
(intraday/BTST: same entry clock time; swing: same calendar month). Edge = trade - mean(draws); t over trades.
Halves: intraday/BTST before / from 2026-03-01; swing 2015-20 / 2021-26.
PASS = edge > 0 with t >= 2 AND net > 0 in both halves.

    python -m trading.research.youtube_stock_ideas_lab
"""
from pathlib import Path

import numpy as np
import pandas as pd

from trading.research.efi_obv_vp_strategy import load_stock

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/backtests/youtube_stock_ideas.csv"
rng = np.random.default_rng(42)
NDRAW = 20
SPLIT_INTRA = pd.Timestamp("2026-03-01")


# ----------------------------------------------------------------------------------------- 5m loading
def load_5m():
    days = {}  # (sym, date) -> dict of arrays
    order = {}
    for f in sorted((ROOT / "data/stock_5m").glob("*.csv")):
        d = pd.read_csv(f)
        d["dt"] = pd.to_datetime(d["datetime"].str[:19])
        d["day"] = d.dt.dt.normalize()
        d["hm"] = d.dt.dt.strftime("%H:%M")
        keys = []
        for day, x in d.groupby("day", sort=True):
            days[(f.stem, day)] = {"hm": x.hm.values, "o": x.open.values, "h": x.high.values,
                                   "l": x.low.values, "c": x.close.values}
            keys.append(day)
        order[f.stem] = keys
    return days, order


# ----------------------------------------------------------------------------------------- #6 BTST
def btst_ret(today, nxt, stop=0.015):
    """Buy today's 15:15 open, sell next day's 09:45 open, -1.5% stop on 5m bars. None if bars missing."""
    hm = today["hm"]
    if "15:15" not in hm or nxt is None or "09:45" not in nxt["hm"]:
        return None
    i = int(np.where(hm == "15:15")[0][0])
    en = today["o"][i]
    sp = en * (1 - stop)
    for j in range(i, len(hm)):
        if today["l"][j] <= sp:
            return -stop
    k = int(np.where(nxt["hm"] == "09:45")[0][0])
    for j in range(0, k):
        if nxt["l"][j] <= sp:
            return min(nxt["o"][j], sp) / en - 1
    return nxt["o"][k] / en - 1


def run_btst(days, order):
    COST = 0.0010
    rows = []
    for sym, keys in order.items():
        for a, b, pday in zip(keys[1:], keys[2:] + [None], keys[:-1]):
            t = days[(sym, a)]
            prevc = days[(sym, pday)]["c"][-1]
            hm = t["hm"]
            if "15:10" not in hm:
                continue
            i = int(np.where(hm == "15:10")[0][0])
            c = t["c"][i]
            H, L = t["h"][: i + 1].max(), t["l"][: i + 1].min()
            r = btst_ret(t, days[(sym, b)] if b is not None else None)
            if r is None:
                continue
            sig = (c / prevc - 1 >= 0.01) and H > L and (c - L) / (H - L) >= 0.8
            rows.append({"sym": sym, "date": a, "sig": sig, "gross": r})
    t = pd.DataFrame(rows)
    t["net"] = t.gross - COST
    t["half"] = np.where(t.date < SPLIT_INTRA, "H1", "H2")
    tr = t[t.sig].copy()
    # random baseline: any stock-day in same half, same 15:15 -> 09:45 rule
    tr["rand"] = [rng.choice(t.net[t.half == h].values, NDRAW).mean() for h in tr.half]
    tr["idea"] = "6_BTST_N50_5m"
    return tr


def run_btst_daily(stocks):
    """Daily proxy: buy close (signal day), sell next open. Random = random stock-day same calendar month."""
    COST = 0.0010
    frames = []
    for sym, d in stocks.items():
        x = d.copy()
        x["sym"] = sym
        pc = x.close.shift(1)
        rngd = (x.high - x.low)
        x["sig"] = (x.close / pc - 1 >= 0.01) & (rngd > 0) & ((x.close - x.low) / rngd >= 0.8)
        x["net"] = x.open.shift(-1) / x.close - 1 - COST
        frames.append(x[["sym", "date", "sig", "net"]].dropna())
    t = pd.concat(frames)
    t = t[t.date >= "2015-02-01"]
    t["ym"] = t.date.dt.to_period("M")
    pools = {k: v.values for k, v in t.groupby("ym").net}
    tr = t[t.sig].copy()
    tr["rand"] = [rng.choice(pools[m], NDRAW).mean() for m in tr.ym]
    tr["half"] = np.where(tr.date.dt.year <= 2020, "H1", "H2")
    tr["idea"] = "6_BTST_N500_daily_proxy(close->open)"
    return tr.drop(columns="ym")


# ----------------------------------------------------------------------------------------- #8 gap 10:00 ORB
def path_ret(t, i, side, stop_pct, tgt_pct):
    """Enter t open[i]; stop/target in % of entry; exit 15:15 open. Returns gross % (side-signed)."""
    hm, o, h, l = t["hm"], t["o"], t["h"], t["l"]
    en = o[i]
    for j in range(i, len(hm)):
        if hm[j] >= "15:15":
            return side * (o[j] / en - 1)
        if side > 0:
            if l[j] <= en * (1 - stop_pct):
                return min(o[j] / en - 1, -stop_pct) if j > i else -stop_pct
            if h[j] >= en * (1 + tgt_pct):
                return tgt_pct
        else:
            if h[j] >= en * (1 + stop_pct):
                return -max(o[j] / en - 1, stop_pct) if j > i else -stop_pct
            if l[j] <= en * (1 - tgt_pct):
                return tgt_pct
    return side * (t["c"][-1] / en - 1)


def run_gap(days, order):
    COST = 0.0005
    rows = []
    by_time = {}  # entry hm -> list of (sym, day) usable for random draws
    for sym, keys in order.items():
        for pday, day in zip(keys[:-1], keys[1:]):
            t = days[(sym, day)]
            hm = t["hm"]
            for k, v in enumerate(hm):
                by_time.setdefault(v, []).append((sym, day, k))
            if hm[0] != "09:15" or "09:55" not in hm:
                continue
            gap = t["o"][0] / days[(sym, pday)]["c"][-1] - 1
            if abs(gap) < 0.01:
                continue
            side = 1 if gap > 0 else -1
            k10 = int(np.where(hm == "09:55")[0][0])
            RH, RL = t["h"][: k10 + 1].max(), t["l"][: k10 + 1].min()
            for j in range(k10 + 1, len(hm) - 1):
                if hm[j] >= "15:00":
                    break
                c = t["c"][j]
                if (side > 0 and c > RH) or (side < 0 and c < RL):
                    i = j + 1
                    en = t["o"][i]
                    risk = (en - RL) if side > 0 else (RH - en)
                    if risk <= 0:
                        break  # entry already beyond stop: skip
                    sp = risk / en
                    g = path_ret(t, i, side, sp, 2 * sp)
                    rows.append({"sym": sym, "date": day, "side": side, "gap": gap, "entry_hm": hm[i],
                                 "stop_pct": sp, "gross": g})
                    break
    tr = pd.DataFrame(rows)
    tr["net"] = tr.gross - COST
    tr["half"] = np.where(tr.date < SPLIT_INTRA, "H1", "H2")
    rands = []
    for r in tr.itertuples():
        pool = [p for p in by_time[r.entry_hm] if (p[1] < SPLIT_INTRA) == (r.date < SPLIT_INTRA)]
        idx = rng.integers(0, len(pool), NDRAW)
        rands.append(np.mean([path_ret(days[pool[q][:2]], pool[q][2], r.side, r.stop_pct, 2 * r.stop_pct) - COST
                              for q in idx]))
    tr["rand"] = rands
    tr["idea"] = "8_gap_10am_ORB_N50_5m"
    return tr


# ----------------------------------------------------------------------------------------- #7 52w retest
def swing_exit_returns(d, cost=0.003):
    """Return array: net return for buying at open[i] with 20-EMA close exit (next open) or 40-session cap."""
    c, o = d.close.values, d.open.values
    ema = d.close.ewm(span=20, adjust=False).mean().values
    n = len(c)
    below = c < ema
    nb = np.full(n, n, dtype=int)
    nxt = n
    for k in range(n - 1, -1, -1):
        if below[k]:
            nxt = k
        nb[k] = nxt
    out = np.full(n, np.nan)
    hold = np.full(n, -1)
    for i in range(n):
        e = min(nb[i], i + 39)
        if e + 1 < n:
            out[i] = o[e + 1] / o[i] - 1 - cost
            hold[i] = e + 1 - i
    return out, hold


def run_52w(stocks):
    rows, pools = [], {}
    for sym, d in stocks.items():
        ret, hold = swing_exit_returns(d)
        dates = d.date.values
        for i in range(len(d)):
            if not np.isnan(ret[i]):
                pools.setdefault(pd.Timestamp(dates[i]).to_period("M"), []).append(ret[i])
        hi252 = d.high.shift(1).rolling(252).max().values
        v20 = d.volume.shift(1).rolling(20).mean().values
        c, v = d.close.values, d.volume.values
        n = len(d)
        busy_until = -1
        for b in range(253, n):
            if not (c[b] > hi252[b] and v[b] >= 2 * v20[b] and v20[b] > 0):
                continue
            lvl = hi252[b]
            ent = None
            for p in range(b + 1, min(b + 6, n)):
                if c[p] <= lvl:
                    break
                if c[p] < c[p - 1]:
                    ent = p + 1
                    break
            if ent is None or ent >= n or ent <= busy_until or np.isnan(ret[ent]):
                continue
            busy_until = ent + hold[ent]
            rows.append({"sym": sym, "date": pd.Timestamp(dates[ent]), "breakout_date": pd.Timestamp(dates[b]),
                         "net": ret[ent], "hold": hold[ent]})
    tr = pd.DataFrame(rows)
    pools = {k: np.array(v) for k, v in pools.items()}
    tr["rand"] = [rng.choice(pools[m.to_period("M")], NDRAW).mean() for m in tr.date]
    tr["half"] = np.where(tr.date.dt.year <= 2020, "H1", "H2")
    tr["idea"] = "7_52w_breakout_retest_N500"
    return tr


# ----------------------------------------------------------------------------------------- report
def stats(x):
    e = x.net - x.rand
    t = e.mean() / (e.std(ddof=1) / np.sqrt(len(e))) if len(e) > 2 else np.nan
    return len(x), 100 * (x.net > 0).mean(), 100 * x.net.mean(), 100 * x.rand.mean(), 100 * e.mean(), t


def report(tr, labels):
    print(f"\n=== {tr.idea.iat[0]} ===")
    ok = True
    for h in ("H1", "H2", None):
        x = tr if h is None else tr[tr.half == h]
        if not len(x):
            ok = False
            continue
        n, w, a, rr, e, t = stats(x)
        lab = "ALL" if h is None else labels[h]
        print(f"  {lab:12s} n {n:5d} | win {w:4.1f}% | avg net {a:+.3f}% | random {rr:+.3f}% | edge {e:+.3f}% | t {t:+.2f}")
        if h is not None:
            ok &= (e > 0) and (t >= 2) and (a > 0)
    print(f"  -> {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    import time
    t0 = time.time()
    print("loading Nifty 50 5m ...")
    days, order = load_5m()
    li = {"H1": "<2026-03", "H2": ">=2026-03"}
    ls = {"H1": "2015-20", "H2": "2021-26"}
    b = run_btst(days, order)
    report(b, li)
    g = run_gap(days, order)
    report(g, li)
    for s in (1, -1):
        x = g[g.side == s]
        if len(x):
            n, w, a, rr, e, t = stats(x)
            print(f"    {'gap-up long ' if s > 0 else 'gap-dn short'} n {n} win {w:.0f}% net {a:+.3f}% edge {e:+.3f}% t {t:+.2f}")
    print(f"  [{time.time()-t0:.0f}s] loading Nifty 500 daily ...")
    import contextlib, io
    stocks = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for f in sorted((ROOT / "data/stock_daily_n500").glob("*.csv")):
            d = load_stock(f)
            if len(d) > 300:
                stocks[f.stem] = d
    w = run_52w(stocks)
    report(w, ls)
    print(f"    avg hold {w.hold.mean():.1f} sessions; per-year net% / edge%:")
    yy = w.assign(y=w.date.dt.year, e=w.net - w.rand).groupby("y").agg(n=("net", "size"), net=("net", "mean"), e=("e", "mean"))
    print((yy.assign(net=100 * yy.net, e=100 * yy.e)).round(2).T.to_string())
    bd = run_btst_daily(stocks)
    report(bd, ls)
    allt = pd.concat([b, g, w, bd], ignore_index=True, sort=False)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    allt.to_csv(OUT, index=False)
    print(f"\nsaved {len(allt)} trades -> {OUT}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
