"""Classic candlestick price action on daily bars — Nifty 500 stocks and NIFTY / BANKNIFTY, 2015-2026.

Patterns (signal on the close, trade from the next open):
  BULL_ENGULF   red day then a green body that engulfs it                      (long)
  HAMMER        lower wick >= 2x body, upper wick <= 0.5x body, close in top 1/3 (long)
  INSIDE_BRK    yesterday inside the prior day's range; today closes above the mother bar high (long)
  NR7_BRK       yesterday had the narrowest range of 7; today closes above its high          (long)
  BEAR_ENGULF   green day then a red body engulfing it                          (short)
  SHOOT_STAR    upper wick >= 2x body, lower wick <= 0.5x body, close in bottom 1/3   (short)
Context (the textbook version): reversal patterns only count AT SUPPORT/RESISTANCE — bullish ones when the
low is within 1% of the 20-day low (or touches the 50-DMA in an uptrend); bearish ones within 1% of the
20-day high. Breakout patterns (INSIDE/NR7) require close > 50-DMA.
Trade: stop beyond the pattern bar (low for longs, high for shorts), target 2R, else exit after 10 sessions.
Costs 0.30% round trip on stocks, 0.05% on index futures. Compared with RANDOM entries (same stop/target
construction from the same day's bar, 20 seeds) and split 2015-20 / 2021-26.

Usage:
  python trading/research/price_action_lab.py
"""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import trading.research.efi_obv_vp_strategy as st

IS_END = pd.Timestamp("2020-12-31")
PATTERNS = ["BULL_ENGULF", "HAMMER", "INSIDE_BRK", "NR7_BRK", "BEAR_ENGULF", "SHOOT_STAR"]
SIDE = {"BEAR_ENGULF": -1, "SHOOT_STAR": -1}


def patterns(d: pd.DataFrame) -> dict:
    o, h, l, c = d["open"], d["high"], d["low"], d["close"]
    body = (c - o).abs()
    up_w = h - np.maximum(o, c)
    lo_w = np.minimum(o, c) - l
    rng = (h - l).replace(0, np.nan)
    pos = (c - l) / rng
    sma50 = c.rolling(50).mean()
    low20, high20 = l.rolling(20).min(), h.rolling(20).max()
    at_sup = (l <= low20 * 1.01) | ((l <= sma50) & (c > sma50))
    at_res = h >= high20 * 0.99
    red_prev, green_prev = c.shift(1) < o.shift(1), c.shift(1) > o.shift(1)
    rng_ = h - l
    inside_prev = (h.shift(1) <= h.shift(2)) & (l.shift(1) >= l.shift(2))
    nr7_prev = rng_.shift(1) <= rng_.rolling(7).min().shift(1)
    return {
        "BULL_ENGULF": (red_prev & (c > o) & (c >= o.shift(1)) & (o <= c.shift(1)) & at_sup).values,
        "HAMMER": ((lo_w >= 2 * body) & (up_w <= 0.5 * body.clip(lower=1e-9)) & (pos >= 0.67) & (body > 0) & at_sup).values,
        "INSIDE_BRK": (inside_prev & (c > h.shift(2)) & (c > sma50)).values,
        "NR7_BRK": (nr7_prev & (c > h.shift(1)) & (c > sma50)).values,
        "BEAR_ENGULF": (green_prev & (c < o) & (c <= o.shift(1)) & (o >= c.shift(1)) & at_res).values,
        "SHOOT_STAR": ((up_w >= 2 * body) & (lo_w <= 0.5 * body.clip(lower=1e-9)) & (pos <= 0.33) & (body > 0) & at_res).values,
    }


def trades(d: pd.DataFrame, sig: np.ndarray, side: int, cost: float) -> list:
    o, h, l, c = d["open"].values, d["high"].values, d["low"].values, d["close"].values
    out, n, i = [], len(d), 60
    while i < n - 2:
        if not sig[i]:
            i += 1
            continue
        e = i + 1
        ep = o[e]
        stop = l[i] if side > 0 else h[i]
        risk = (ep - stop) * side
        if risk <= 0 or risk / ep > 0.08:
            i += 1
            continue
        tgt = ep + 2 * risk * side
        j, xp = e, None
        while j < n and j <= e + 9:
            if side > 0:
                if l[j] <= stop: xp = stop if o[j] > stop else o[j]; break
                if h[j] >= tgt: xp = tgt if o[j] < tgt else o[j]; break
            else:
                if h[j] >= stop: xp = stop if o[j] < stop else o[j]; break
                if l[j] <= tgt: xp = tgt if o[j] > tgt else o[j]; break
            j += 1
        if xp is None:
            j = min(e + 9, n - 1)
            xp = c[j]
        out.append({"date": d["date"].iat[i], "ret": side * (xp / ep - 1) * 100 - cost * 100,
                    "R": side * (xp - ep) / risk})
        i = j + 1
    return out


def summarize(T: pd.DataFrame, R: pd.DataFrame, label: str) -> list:
    rows = []
    for per, m in (("2015-20", lambda x: x["date"] <= IS_END), ("2021-26", lambda x: x["date"] > IS_END)):
        for p in PATTERNS:
            t = T[(T["pattern"] == p) & m(T)]
            r = R[(R["pattern"] == p) & m(R)]
            if t.empty:
                continue
            seeds = r.groupby("seed")["ret"].mean() if len(r) else pd.Series([np.nan])
            rows.append({"Market": label, "Period": per, "Pattern": p, "Trades": len(t),
                         "Win%": round((t["ret"] > 0).mean() * 100, 1), "Avg %": round(t["ret"].mean(), 2),
                         "Avg R": round(t["R"].mean(), 2),
                         "Random avg % (mean / best)": f"{seeds.mean():.2f} / {seeds.max():.2f}",
                         "Beats all random": "YES" if t["ret"].mean() > seeds.max() else "no"})
    return rows


def run_universe(frames: dict, cost: float, label: str, seeds: int = 20) -> list:
    T, R = [], []
    rng = np.random.default_rng(5)
    for sym, d in frames.items():
        pats = patterns(d)
        for p, sig in pats.items():
            side = SIDE.get(p, 1)
            T += [dict(t, pattern=p) for t in trades(d, sig, side, cost)]
            k = int(sig.sum())
            if k == 0:
                continue
            for s in range(seeds):
                pick = np.zeros(len(d), bool)
                pick[rng.choice(np.arange(60, len(d) - 2), size=min(k, len(d) - 62), replace=False)] = True
                R += [dict(t, pattern=p, seed=s) for t in trades(d, pick, side, cost)]
    return summarize(pd.DataFrame(T), pd.DataFrame(R), label)


def load_index(name: str) -> pd.DataFrame:
    n = pd.read_csv(PROJECT_ROOT / "data" / "index_daily" / f"{name}_1D.csv")
    n["date"] = pd.to_datetime(n["datetime"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
    return n[n["date"] >= "2015-01-01"].reset_index(drop=True)


def main():
    pd.set_option("display.width", 230)
    frames = {}
    for f in sorted((PROJECT_ROOT / "data" / "stock_daily_n500").glob("*.csv")):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                d = st.load_stock(f)
        except Exception:
            continue
        if len(d) >= 300:
            frames[f.stem] = d
    rows = run_universe(frames, 0.003, "Nifty 500 stocks", seeds=5)
    rows += run_universe({"NIFTY": load_index("NIFTY")}, 0.0005, "NIFTY", seeds=50)
    rows += run_universe({"BANKNIFTY": load_index("BANKNIFTY")}, 0.0005, "BANKNIFTY", seeds=50)
    out = pd.DataFrame(rows)
    out.to_csv(PROJECT_ROOT / "data" / "backtests" / "price_action.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
