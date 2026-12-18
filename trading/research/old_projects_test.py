"""Backtest the rules inside the user's earlier projects (C:\\Work\\Developments\\Swing and \\nifty-trader).

1) Swing "Agent Desk" — horizon swing_n50, deterministic engine (scoring.py), TECHNICAL PART ONLY.
   Analyst targets, news and NSE delivery/bulk data have no history here, so they score 0 (the
   engine's own "data unavailable" path). Replicated:
     bull: RVOL>=1.2 -> min(20,(RVOL-1)*12); 52w position >=85 -> 18, >=60 -> 9;
           above SMA20 & short trend up -> 15 (above only -> 7); close in top 30% of day -> 10;
           1-month return >0 -> min(12, ret)
     bear: RVOL<1 -> 14; 52w position <30 -> 20; below SMA20 -> 14; trend down -> 10;
           >=20% below 52w high -> 12; annualised vol >=55% -> 8; close in bottom 30% -> 10
     BUY : bull-bear >= 25 AND bull >= 50 AND (52w position >= 60 OR RVOL >= 2.5)
     plan: entry next open; stop = entry-1.5 ATR, or the 20-session low if wider; target 2R; 15 days
   Short trend "up" = SMA20 above its value 5 sessions ago; RVOL = volume / 20-day average.
   Compared with random entries (same exits, 20 seeds), 2015-20 vs 2021-26, 0.3% costs.

2) nifty-trader — NIFTY 10-minute bars: LONG when TEMA(9) crosses above SMA(9) while RSI(14) crosses
   above 50 (both on the same bar, per strategy.py's description); exit when TEMA crosses back below
   SMA(9) or at 15:15. P&L in NIFTY points (futures-equivalent), costs 2 pts round trip. The live bot
   trades a bull call spread; the spread only scales this P&L, it cannot create an edge.

Usage:
  python trading/research/old_projects_test.py
"""

from __future__ import annotations

import sys
from datetime import time as dtime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import trading.research.efi_obv_vp_strategy as st
from trading.research.indicators import atr_wilder, rsi_wilder

COST = 0.003
IS_END = pd.Timestamp("2020-12-31")


# ─────────────────────────────── 1) Swing Agent Desk ───────────────────────────────

def agentdesk_signals(d: pd.DataFrame) -> pd.DataFrame:
    c, h, l, v = d["close"], d["high"], d["low"], d["volume"].astype(float)
    f = pd.DataFrame({"date": d["date"], "open": d["open"], "high": h, "low": l, "close": c})
    rvol = v / v.rolling(20).mean()
    hi52, lo52 = h.rolling(252).max(), l.rolling(252).min()
    pos = (c - lo52) / (hi52 - lo52).replace(0, np.nan) * 100
    sma20 = c.rolling(20).mean()
    vs_sma = (c / sma20 - 1) * 100
    trend_up = sma20 > sma20.shift(5)
    trend_dn = sma20 < sma20.shift(5)
    rng = (h - l).replace(0, np.nan)
    close_pos = (c - l) / rng * 100
    ret1m = (c / c.shift(21) - 1) * 100
    vol_ann = c.pct_change().rolling(20).std() * np.sqrt(252) * 100
    from_high = (c / hi52 - 1) * 100

    bull = (np.where(rvol >= 1.2, np.clip(((rvol - 1) * 12).fillna(0).astype(int), 0, 20), 0)
            + np.where(pos >= 85, 18, np.where(pos >= 60, 9, 0))
            + np.where((vs_sma > 0) & trend_up, 15, np.where(vs_sma > 0, 7, 0))
            + np.where(close_pos >= 70, 10, 0)
            + np.where(ret1m > 0, np.clip(ret1m.fillna(0).astype(int), 0, 12), 0))
    bear = (np.where(rvol < 1.0, 14, 0) + np.where(pos < 30, 20, 0) + np.where(vs_sma < 0, 14, 0)
            + np.where(trend_dn, 10, 0) + np.where(from_high <= -20, 12, 0)
            + np.where(vol_ann >= 55, 8, 0) + np.where(close_pos <= 30, 10, 0))
    lead = (pos >= 60) | (rvol >= 2.5)
    f["buy"] = ((bull - bear) >= 25) & (bull >= 50) & lead
    f["atr"] = atr_wilder(h, l, c, 14)
    f["low20"] = l.rolling(20).min()
    f["up200"] = c > c.rolling(200).mean()
    return f


def run_plan(sym, f, ent):
    o, h, l, c = (f[k].values for k in ("open", "high", "low", "close"))
    atr, low20 = f["atr"].values, f["low20"].values
    out, i, n = [], 252, len(f)
    while i < n - 1:
        if not ent[i]:
            i += 1; continue
        e = i + 1
        ep = o[e]
        stop = ep - 1.5 * atr[i]
        if low20[i] < stop:
            stop = low20[i]                       # wider structural stop, as build_plan does
        R = ep - stop
        if R <= 0:
            i += 1; continue
        tp = ep + 2 * R
        j, xp, why = e, None, "Time"
        while j < n:
            if o[j] <= stop and j > e:
                xp, why = o[j], "Stop"; break
            if l[j] <= stop:
                xp, why = stop, "Stop"; break
            if h[j] >= tp:
                xp, why = max(o[j], tp) if j > e else tp, "Target"; break
            if j - e >= 15:
                xp = c[j]; break
            j += 1
        if xp is None:
            j, xp = n - 1, c[n - 1]
        out.append({"symbol": sym, "entry_date": f["date"].iat[e], "days": j - e + 1,
                    "ret_pct": (xp / ep - 1 - COST) * 100, "reason": why})
        i = j + 1
    return out


def part1():
    stocks = {}
    for fpath in sorted(st.DATA_DIR.glob("*.csv")):
        d = st.load_stock(fpath)
        if len(d) > 300:
            stocks[fpath.stem] = agentdesk_signals(d)
    T = pd.DataFrame([t for s, f in stocks.items() for t in run_plan(s, f, f["buy"].values)])
    base = []
    for seed in range(20):
        g = np.random.default_rng(seed)
        base.append(pd.DataFrame([t for s, f in stocks.items()
                                  for t in run_plan(s, f, f["up200"].values & (g.random(len(f)) < 0.03))]))
    print("=== 1) Swing Agent Desk (swing_n50, technical part), Nifty 50 daily ===")
    for lab, s, e in (("2015-20", None, IS_END), ("2021-26", IS_END + pd.Timedelta(days=1), None)):
        def cut(x):
            m = pd.Series(True, index=x.index)
            if s is not None: m &= x["entry_date"] >= s
            if e is not None: m &= x["entry_date"] <= e
            return x[m]
        t = cut(T); r = t["ret_pct"]
        bav = [cut(b)["ret_pct"].mean() for b in base]
        pf = r[r > 0].sum() / -r[r <= 0].sum()
        print(f"  {lab}: BUY signals traded {len(t)} | win {(r > 0).mean()*100:.1f}% | avg {r.mean():+.2f}% | "
              f"median {r.median():+.2f}% | PF {pf:.2f} | avg hold {t['days'].mean():.1f}d | exits {t['reason'].value_counts().to_dict()} "
              f"| random avg {np.mean(bav):+.2f}% (max {max(bav):+.2f}) -> "
              f"{'BEATS random' if r.mean() > max(bav) else 'does NOT beat random'}")


# ─────────────────────────────── 2) nifty-trader ───────────────────────────────

def tema(s, n):
    e1 = s.ewm(span=n, adjust=False).mean(); e2 = e1.ewm(span=n, adjust=False).mean(); e3 = e2.ewm(span=n, adjust=False).mean()
    return 3 * e1 - 3 * e2 + e3


def part2():
    print("\n=== 2) nifty-trader: TEMA(9) x SMA(9) + RSI(14) x 50 on NIFTY 10-minute bars ===")
    for lab, path in (("2026 Mar-Nov", PROJECT_ROOT / "data" / "2026_mar_nov_intraday" / "NIFTY_5m.csv"),
                      ("2024 Aug-Oct", PROJECT_ROOT / "data" / "aug_oct_intraday" / "NIFTY_aug_oct_5m.csv")):
        d = pd.read_csv(path)
        d["datetime"] = pd.to_datetime(d["datetime"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
        d = d.set_index("datetime").sort_index()
        b = d.resample("10min", origin="start_day", offset="15min").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
        b["t"] = b["datetime"].dt.time
        b["date"] = b["datetime"].dt.date
        c = b["close"]
        tm, ma, rsi = tema(c, 9), c.rolling(9).mean(), rsi_wilder(c, 14)
        cross_up = (tm > ma) & (tm.shift(1) <= ma.shift(1))
        rsi_up = (rsi > 50) & (rsi.shift(1) <= 50)
        sig = (cross_up & rsi_up).values
        sig_loose = (cross_up & (rsi > 50)).values        # same bar cross + RSI above 50
        for name, s_arr in (("strict (both cross same bar)", sig), ("loose (TEMA cross, RSI > 50)", sig_loose)):
            o, cl, t, dd = b["open"].values, c.values, b["t"].values, b["date"].values
            tmv, mav = tm.values, ma.values
            res, i, n = [], 30, len(b)
            while i < n - 1:
                if not s_arr[i] or t[i] >= dtime(15, 0) or dd[i + 1] != dd[i]:
                    i += 1; continue
                e = i + 1; ep = o[e]; j = e
                while j < n - 1 and dd[j + 1] == dd[e] and t[j] < dtime(15, 15) and not (j > e and tmv[j] < mav[j]):
                    j += 1
                xp = o[j + 1] if (j + 1 < n and dd[j + 1] == dd[e] and tmv[j] < mav[j]) else cl[j]
                res.append(xp - ep - 2.0)
                i = j + 1
            r = pd.Series(res)
            if len(r):
                pf = r[r > 0].sum() / -r[r <= 0].sum() if (r <= 0).any() else np.inf
                print(f"  {lab} {name}: trades {len(r)} | win {(r > 0).mean()*100:.1f}% | avg {r.mean():+.1f} pts | "
                      f"total {r.sum():+.0f} pts (= Rs {r.sum()*65:+,.0f} per NIFTY lot, futures-equivalent) | PF {pf:.2f}")


if __name__ == "__main__":
    part1()
    part2()
