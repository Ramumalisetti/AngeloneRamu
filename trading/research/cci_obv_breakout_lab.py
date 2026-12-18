"""CCI + OBV BREAKOUT swing on Nifty 500 daily (user, 18 Dec 2026).

Signal on day i (decided at the close, entry next open), all with trend filter close > 50-DMA:
  CCI   : CCI(20) crosses above +L          (L in 0 / 100 / 150)
  OBV   : OBV closes above its highest value of the previous N days (N in 20 / 50 / 120)
  combos: CCI_X & OBV_BO on the same day; CCI_X & OBV_BO both within the last 3 days (incl. today);
          and the same + PRICE breakout (close > previous 20-day high).
Exits (two families):
  TRAIL : footprint engine - stop = 3-day low - 0.5 ATR, trail close < 20-EMA, max 40 days  (exit next open)
  DMA50 : same initial stop, then exit on close < 50-DMA (Portfolio B style), max 120 days
Benchmarks on the SAME engine: Portfolio B entry (first 52w-high cross after 120 sessions + accumulation cluster)
and a 20-seed random baseline (random days with close > 50-DMA, same count per stock-period, same exits).
Cost 0.30% round trip. IS 2015-2020, OOS 2021+. Survivorship: today's Nifty 500 list (inflates all numbers equally).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import trading.research.efi_obv_vp_strategy as st  # noqa: E402
import trading.research.institutional_footprint_lab as fp  # noqa: E402

COST = 0.003
IS_END = pd.Timestamp("2020-12-31")
OUT = ROOT / "data" / "backtests" / "cci_obv_breakout"
SEEDS = 20


def cci(h, l, c, n=20):
    tp = (h + l + c) / 3
    sma = tp.rolling(n).mean()
    mad = tp.rolling(n).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    return (tp - sma) / (0.015 * mad.replace(0, np.nan))


def run(d, entries, exit_mode):
    o, l, c = d["open"].values, d["low"].values, d["close"].values
    ema20, sma50, atr = d["ema20"].values, d["sma50"].values, d["atr"].values
    maxd = 40 if exit_mode == "TRAIL" else 120
    n, out, i = len(d), [], 200
    while i < n - 1:
        if not entries[i]:
            i += 1
            continue
        e = i + 1
        ep = o[e]
        stop = l[i - 2:i + 1].min() - 0.5 * atr[i]
        if ep <= stop:
            i += 1
            continue
        j = e
        while j < n - 1:
            if c[j] < stop:
                break
            if j > e and ((exit_mode == "TRAIL" and c[j] < ema20[j]) or (exit_mode == "DMA50" and c[j] < sma50[j])):
                break
            if j - e >= maxd:
                break
            j += 1
        x = min(j + 1, n - 1)
        xp = o[x] if x > j else c[j]
        out.append((d["date"].iat[e], x - e, (xp / ep - 1 - COST) * 100))
        i = x
    return out


def fno_names() -> set:
    import json
    sc = json.loads((ROOT / "scrip_master.json").read_text(encoding="utf-8"))
    return {x["name"] for x in sc if x.get("exch_seg") == "NFO" and x.get("instrumenttype") == "OPTSTK"}


def main():
    global OUT
    files = sorted((ROOT / "data" / "stock_daily_n500").glob("*.csv"))
    if "--fno" in sys.argv:                      # user 18 Dec: same test on F&O stocks only (today's F&O list)
        fno = fno_names()
        files = [f for f in files if f.stem in fno]
        OUT = OUT / "fno"
        print(f"F&O universe: {len(files)} stocks")
    OUT.mkdir(parents=True, exist_ok=True)
    sigs = {}
    for L in (0, 100, 150):
        sigs[f"CCI{L}"] = ("cci", L, None)
    for N in (20, 50, 120):
        sigs[f"OBV{N}"] = ("obv", None, N)
        for L in (0, 100, 150):
            sigs[f"CCI{L}+OBV{N} same day"] = ("same", L, N)
            sigs[f"CCI{L}+OBV{N} within 3d"] = ("win3", L, N)
            sigs[f"CCI{L}+OBV{N}+PRICE20"] = ("price", L, N)
    trades = {(k, ex): [] for k in list(sigs) + ["PORTFOLIO_B"] for ex in ("TRAIL", "DMA50")}
    rand = {ex: {s: [] for s in range(SEEDS)} for ex in ("TRAIL", "DMA50")}
    rng = np.random.default_rng(11)
    for f in files:
        try:
            raw = st.load_stock(f)
        except Exception:
            continue
        if len(raw) < 300:
            continue
        d = fp.prepare(raw).reset_index(drop=True)
        c, v = d["close"], d["volume"].astype(float)
        cc = cci(d["high"], d["low"], c)
        obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
        up = (c > d["sma50"]).values
        price_bo = (c > d["high"].rolling(20).max().shift(1)).values
        # Portfolio B entry, exactly as model_portfolio.py
        acc = ((v >= 2 * d["vol50"]) & (c / c.shift(1) - 1 >= 0.01) & (d["clv"] >= 0.75))
        c10 = acc.astype(int).rolling(10).sum()
        clu = (c10 >= 2) & (c10.shift(1) < 2) & acc & (c > d["sma50"])
        hh = d["high"].rolling(252).max().shift(1)
        nh = (c > hh).astype(float)
        fc = (nh == 1) & (nh.shift(1).rolling(120).max() == 0) & hh.notna()
        f52 = (fc & clu.astype(int).rolling(10, min_periods=1).max().astype(bool)).values
        cx = {L: ((cc > L) & (cc.shift(1) <= L)).values for L in (0, 100, 150)}
        ob = {N: (obv > obv.rolling(N).max().shift(1)).values for N in (20, 50, 120)}
        for k, (kind, L, N) in sigs.items():
            if kind == "cci":
                e = cx[L]
            elif kind == "obv":
                e = ob[N]
            elif kind == "same":
                e = cx[L] & ob[N]
            elif kind == "win3":
                rc = pd.Series(cx[L]).rolling(3, min_periods=1).max().astype(bool).values
                ro = pd.Series(ob[N]).rolling(3, min_periods=1).max().astype(bool).values
                e = rc & ro & (cx[L] | ob[N])          # fires on the day the second condition arrives
            else:
                e = cx[L] & ob[N] & price_bo
            e = e & up
            for ex in ("TRAIL", "DMA50"):
                trades[(k, ex)] += [(f.stem,) + t for t in run(d, e, ex)]
        for ex in ("TRAIL", "DMA50"):
            trades[("PORTFOLIO_B", ex)] += [(f.stem,) + t for t in run(d, f52 & up, ex)]
        # random baseline: per stock, as many random uptrend days per period as the CCI100+OBV50 same-day rule had signals
        ref = cx[100] & ob[50] & up
        dates = d["date"].values
        is_mask = dates <= np.datetime64(IS_END)
        pool_is, pool_oos = np.flatnonzero(up & is_mask), np.flatnonzero(up & ~is_mask)
        k_is, k_oos = int((ref & is_mask).sum()), int((ref & ~is_mask).sum())
        for s in range(SEEDS):
            e = np.zeros(len(d), bool)
            if k_is and len(pool_is):
                e[rng.choice(pool_is, min(k_is, len(pool_is)), replace=False)] = True
            if k_oos and len(pool_oos):
                e[rng.choice(pool_oos, min(k_oos, len(pool_oos)), replace=False)] = True
            for ex in ("TRAIL", "DMA50"):
                rand[ex][s] += run(d, e, ex)
    base = {}
    for ex in ("TRAIL", "DMA50"):
        b_is, b_oos = [], []
        for s in range(SEEDS):
            t = pd.DataFrame(rand[ex][s], columns=["date", "days", "ret"])
            b_is.append(t[t.date <= IS_END].ret.mean())
            b_oos.append(t[t.date > IS_END].ret.mean())
        base[ex] = (np.array(b_is), np.array(b_oos))
    rows = []
    for (k, ex), tr in trades.items():
        t = pd.DataFrame(tr, columns=["sym", "date", "days", "ret"])
        if len(t) < 20:
            continue
        r = dict(signal=k, exit=ex, trades=len(t), win=round((t.ret > 0).mean() * 100, 1),
                 avg=round(t.ret.mean(), 2), days=round(t.days.mean(), 1),
                 pct_day=round(t.ret.sum() / max(t.days.sum(), 1), 3))
        for p, sub, b in (("is", t[t.date <= IS_END], base[ex][0]), ("oos", t[t.date > IS_END], base[ex][1])):
            r[f"{p}_n"] = len(sub)
            r[f"{p}_avg"] = round(sub.ret.mean(), 2) if len(sub) else np.nan
            r[f"{p}_pf"] = round(sub.ret[sub.ret > 0].sum() / -sub.ret[sub.ret <= 0].sum(), 2) if len(sub) else np.nan
            r[f"{p}_beats"] = int((sub.ret.mean() > b).sum()) if len(sub) else 0
        rows.append(r)
        if (k, ex) in (("CCI100+OBV50 same day", "DMA50"), ("PORTFOLIO_B", "DMA50")):
            t.to_csv(OUT / f"trades_{k.replace(' ', '_').replace('+', '_')}_{ex}.csv", index=False)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "grid.csv", index=False)
    for ex in ("TRAIL", "DMA50"):
        print(f"\nrandom baseline {ex}: IS avg {base[ex][0].mean():.2f}% (max {base[ex][0].max():.2f}) | "
              f"OOS avg {base[ex][1].mean():.2f}% (max {base[ex][1].max():.2f})")
    pd.set_option("display.width", 250, "display.max_rows", 300)
    print(R.sort_values(["exit", "signal"]).to_string(index=False))


if __name__ == "__main__":
    main()
