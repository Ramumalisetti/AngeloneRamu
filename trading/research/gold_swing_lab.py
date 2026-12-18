"""Gold (MCX GOLDM) swing / trend strategies — long AND short — on 12 years of daily data.

Why: gold fell ~18% in 60 days (Sep-Dec 2026) while the repo only had INTRADAY MCX systems,
which are flat overnight and cannot ride a multi-week trend.

Data: data/mcx_history/GOLDM_ONE_DAY.csv (Angel One continuous front-month, 2015-2026).
Engine: the same daily engine as the NIFTY lab (signal on close, fill next open, costs 0.05% round trip).
Carry: it is unknown whether Angel's continuous series is roll-adjusted. An UNADJUSTED chain gains the
contango (~6%/yr) at every roll, which a real futures holder does not earn. Results are therefore shown
twice: carry 0% (series is adjusted) and carry 6%/yr charged to longs / credited to shorts (unadjusted).

Strategies (L = long only, LS = long and short):
  Aroon 25        cross with the leading line >= 70; exit when the other line leads
  EMA 20/50       cross; exit on the opposite cross
  Donchian 55     55-day breakout with 200-DMA filter, 3 ATR chandelier trail
  200-DMA         long above +1% band, short below -1% band
  Weekly ST       completed-week Supertrend(10, 3) direction
Split: 2015-2020 (select) vs 2021-2026 (judge). Selection rules as in the NIFTY lab.

Usage:
  python trading/research/gold_swing_lab.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import trading.research.nifty_swing_strategies as ns
import trading.research.nifty_ai_lab as lab

OUT_DIR = PROJECT_ROOT / "data" / "backtests" / "gold_swing"
IS_END = pd.Timestamp("2020-12-31")
GOLDM_MULT = 10           # Rs per point for 1 GOLDM lot (quoted per 10 g, 100 g lot)


def load_gold() -> pd.DataFrame:
    d = pd.read_csv(PROJECT_ROOT / "data" / "mcx_history" / "GOLDM_ONE_DAY.csv")
    d["datetime"] = pd.to_datetime(d["datetime"], utc=True).dt.tz_convert("Asia/Kolkata")
    d["date"] = d["datetime"].dt.tz_localize(None).dt.normalize()
    d = d.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    d["vix"] = 0.0                                   # engine expects the column; unused here
    d["before_break"] = (d["date"].shift(-1) - d["date"]).dt.days > 6
    return lab.add_trend_indicators(ns.add_indicators(d[["date", "open", "high", "low", "close", "vix", "before_break"]]))


def _x(a, b, i):
    return a.iat[i] > b.iat[i] and a.iat[i - 1] <= b.iat[i - 1]


def aroon(ls: bool, lvl: float = 70):
    def rule(df, i, pos):
        up, dn = df["aroon_up"], df["aroon_dn"]
        if pos is None:
            if _x(up, dn, i) and up.iat[i] >= lvl:
                return 1
            if ls and _x(dn, up, i) and dn.iat[i] >= lvl:
                return -1
            return None
        if pos["side"] == 1 and dn.iat[i] > up.iat[i]:
            return "exit"
        if pos["side"] == -1 and up.iat[i] > dn.iat[i]:
            return "exit"
        return None
    return rule


def ema_cross(ls: bool, f: int = 20, s: int = 50):
    def rule(df, i, pos):
        a, b = df[f"ema{f}"], df[f"ema{s}"]
        if pos is None:
            if _x(a, b, i):
                return 1
            if ls and _x(b, a, i):
                return -1
            return None
        if pos["side"] == 1 and a.iat[i] < b.iat[i]:
            return "exit"
        if pos["side"] == -1 and a.iat[i] > b.iat[i]:
            return "exit"
        return None
    return rule


def dma200(ls: bool, band: float = 0.01):
    def rule(df, i, pos):
        c, m = df["close"].iat[i], df["sma200"].iat[i]
        if pos is None:
            if c > m * (1 + band):
                return 1
            if ls and c < m * (1 - band):
                return -1
            return None
        if pos["side"] == 1 and c < m * (1 - band):
            return "exit"
        if pos["side"] == -1 and c > m * (1 + band):
            return "exit"
        return None
    return rule


def weekly_st(ls: bool, p: int = 10, m: float = 3.0):
    col = f"wst_{p}_{m}"
    def rule(df, i, pos):
        d = df[col].iat[i]
        if pos is None:
            if d == 1:
                return 1
            if ls and d == -1:
                return -1
            return None
        if pos["side"] == 1 and d == -1:
            return "exit"
        if pos["side"] == -1 and d == 1:
            return "exit"
        return None
    return rule


CANDIDATES = {
    "Aroon 25 L": (aroon(False), [aroon(False, x) for x in (50, 60, 70, 80, 90)]),
    "Aroon 25 LS": (aroon(True), [aroon(True, x) for x in (50, 60, 70, 80, 90)]),
    "EMA 20/50 L": (ema_cross(False), [ema_cross(False, f, s) for f, s in ((10, 30), (10, 50), (20, 50), (20, 100), (50, 200))]),
    "EMA 20/50 LS": (ema_cross(True), [ema_cross(True, f, s) for f, s in ((10, 30), (10, 50), (20, 50), (20, 100), (50, 200))]),
    "Donchian 55 L": (ns.make_s2_donchian(55, 3.0, False), [ns.make_s2_donchian(n, t, False) for n in (40, 55, 70) for t in (2.5, 3.0, 4.0)]),
    "Donchian 55 LS": (ns.make_s2_donchian(55, 3.0, True), [ns.make_s2_donchian(n, t, True) for n in (40, 55, 70) for t in (2.5, 3.0, 4.0)]),
    "200-DMA L": (dma200(False), [dma200(False, b) for b in (0.0, 0.01, 0.02, 0.03)]),
    "200-DMA LS": (dma200(True), [dma200(True, b) for b in (0.0, 0.01, 0.02, 0.03)]),
    "Weekly ST L": (weekly_st(False), [weekly_st(False, p, m) for p in (7, 10, 14) for m in (2.0, 3.0)]),
    "Weekly ST LS": (weekly_st(True), [weekly_st(True, p, m) for p in (7, 10, 14) for m in (2.0, 3.0)]),
}


def evaluate(df: pd.DataFrame, carry: float) -> pd.DataFrame:
    ns.CARRY_ANNUAL = carry
    rows = []
    for name, (rule, grid) in CANDIDATES.items():
        tr, d = ns.backtest(df, rule, name)
        isp = ns.split_perf(tr, d, None, IS_END)
        oos = ns.split_perf(tr, d, IS_END + pd.Timedelta(days=1), None)
        robust = np.mean([ns.split_perf(*ns.backtest(df, g, name), None, IS_END).get("PF", 0) > 1 for g in grid])
        sel = (isp.get("PF", 0) >= 1.15 and isp.get("Sharpe", 0) >= 0.30 and isp.get("Trades", 0) >= 30 and robust >= 0.6)
        near = (not sel and isp.get("PF", 0) >= 1.15 and isp.get("Sharpe", 0) >= 0.30 and robust >= 0.6)
        t = pd.DataFrame([x.__dict__ for x in tr])
        pts_oos = t[t["entry_date"] > IS_END]
        rs_yr = (pts_oos["pts"] * GOLDM_MULT).sum() / max((d.index[-1] - IS_END).days / 365.25, 0.1) if len(pts_oos) else 0
        rows.append({"Strategy": name, "Carry": f"{int(carry*100)}%", "IS Trades": isp.get("Trades", 0),
                     "IS PF": isp.get("PF"), "IS Sharpe": isp.get("Sharpe"), "Robust%": int(robust * 100),
                     "PASS": "YES" if sel else ("near (few trades)" if near else "-"),
                     "OOS Trades": oos.get("Trades", 0), "OOS Win%": oos.get("Win%"), "OOS PF": oos.get("PF"),
                     "OOS CAGR%": oos.get("CAGR %"), "OOS DD%": oos.get("Max DD %"), "OOS Sharpe": oos.get("Sharpe"),
                     "Rs/yr per lot (gross pts)": int(rs_yr)})
    return pd.DataFrame(rows)


def main():
    df = load_gold()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 30)
    res = pd.concat([evaluate(df, 0.0), evaluate(df, 0.06)], ignore_index=True)
    res.to_csv(OUT_DIR / "summary.csv", index=False)
    print(f"GOLDM daily {df['date'].iat[0].date()} .. {df['date'].iat[-1].date()} ({len(df)} sessions)")
    print(res.to_string(index=False))
    bh = ns.buy_and_hold(df)
    for lab_, s, e in (("2015-20", None, IS_END), ("2021-26", IS_END + pd.Timedelta(days=1), None)):
        print(f"Buy & hold gold {lab_}: {ns.series_stats(bh.loc[s:e].iloc[200:] if s is None else bh.loc[s:e])}")

    # Current state of each strategy (carry 0 engine; state does not depend on carry)
    import trading.execution.daily_signals as ds
    ns.CARRY_ANNUAL = 0.0
    print("\nCurrent position by strategy (as of", df["date"].iat[-1].date(), "):")
    for name, (rule, _) in CANDIDATES.items():
        pos, pending = ds.replay_state(df, rule)
        state = ("LONG" if pos and pos["side"] == 1 else "SHORT" if pos else "FLAT")
        since = f" since {df['date'].iat[pos['entry_i']].date()} @ {pos['entry_px']:.0f}" if pos else ""
        nxt = {1: " -> BUY next open", -1: " -> SELL SHORT next open", "exit": " -> EXIT next open"}.get(pending, "")
        print(f"  {name:16s} {state}{since}{nxt}")


if __name__ == "__main__":
    main()
