"""Broad commodity test: many indicator families x 8 MCX commodities x BUY and SELL sides, daily bars 2015-2026.

Why daily: every intraday MCX system tested so far lost after costs (live ST+VWAP+MACD -Rs 3.2L in 15 months),
while daily gold trend rules passed. This asks whether that generalises across commodities and rule types.

Data: Angel One continuous front-month futures (data/mcx_history/<SYM>_ONE_DAY.csv). Roll days can show a
jump; days with |overnight gap| > 12% are zeroed out so a roll is not counted as profit or loss.

Rules (fixed parameters chosen in advance; small grids only to check robustness, nothing tuned to results):
  SMA_N        long when close > SMA(N) * 1.01, short when close < SMA(N) * 0.99     N = 50, 100, 200
  EMA_X        long when EMA(fast) > EMA(slow), short otherwise                     20/50, 50/200
  DONCH_N      long on close above prior N-day high, short below prior N-day low,
               exit on the opposite N/2-day extreme                                 N = 20, 55
  TSMOM_N      sign of the past N-day return (time-series momentum)                N = 63, 126, 252
  WEEKLY_ST    weekly Supertrend(10, 3) direction                                   -
  RSI2_MR      mean reversion: long RSI(2) < 10, short RSI(2) > 90, exit when close crosses 5-day SMA
Signal on the close, position from the next session's open (approximated by next close-to-close return
plus the overnight gap). Cost 0.06% per side (MCX futures charges + slippage). Long and short legs are
reported separately; ALL = both.

Judgement, per rule x commodity x side, 2015-20 (in-sample) and 2021-26 (out-of-sample):
  annual return % on notional, Sharpe, and the share of 20 RANDOM-SIGN seeds it beats (same in/out timing,
  each trade's direction flipped at random -> tests whether the direction call adds anything).
Portfolio view: each commodity scaled to equal volatility (60-day), averaged — the classic diversified
trend-following portfolio.

Usage:
  python trading/research/commodity_broad_lab.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA = PROJECT_ROOT / "data" / "mcx_history"
OUT_DIR = PROJECT_ROOT / "data" / "backtests" / "commodity_broad"
SYMS = ["GOLDM", "SILVERM", "CRUDEOIL", "NATURALGAS", "COPPER", "ZINC", "ALUMINIUM", "LEAD"]
COST = 0.0006
IS_END = pd.Timestamp("2020-12-31")
SEEDS = 20


def load(sym: str) -> pd.DataFrame:
    d = pd.read_csv(DATA / f"{sym}_ONE_DAY.csv")
    d["date"] = pd.to_datetime(d["datetime"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
    d = d.drop_duplicates("date").sort_values("date").set_index("date")[["open", "high", "low", "close"]]
    r = d["close"].pct_change()
    r[r.abs() > 0.12] = 0.0                           # roll jumps / bad prints
    d["ret"] = r.fillna(0.0)
    return d


def supertrend_weekly(d: pd.DataFrame, n=10, m=3.0) -> pd.Series:
    w = d.resample("W-FRI").agg({"high": "max", "low": "min", "close": "last"}).dropna()
    tr = pd.concat([w["high"] - w["low"], (w["high"] - w["close"].shift()).abs(),
                    (w["low"] - w["close"].shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / n, adjust=False).mean()
    mid = (w["high"] + w["low"]) / 2
    up, dn = (mid - m * atr).values, (mid + m * atr).values
    c = w["close"].values
    dirn = np.ones(len(w))
    fu, fd = up.copy(), dn.copy()
    for i in range(1, len(w)):
        fu[i] = max(up[i], fu[i - 1]) if c[i - 1] > fu[i - 1] else up[i]
        fd[i] = min(dn[i], fd[i - 1]) if c[i - 1] < fd[i - 1] else dn[i]
        dirn[i] = 1 if c[i] > fd[i - 1] else (-1 if c[i] < fu[i - 1] else dirn[i - 1])
    s = pd.Series(dirn, index=w.index)
    return s.reindex(d.index, method="ffill").fillna(0)   # known at the weekly close, used from next day


def rsi(c: pd.Series, n=2) -> pd.Series:
    g = c.diff().clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    l = (-c.diff().clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + g / l.replace(0, np.nan))


def stateful(long_in, short_in, long_out, short_out) -> np.ndarray:
    pos = np.zeros(len(long_in))
    p = 0
    for i in range(len(long_in)):
        if p == 1 and long_out[i]:
            p = 0
        elif p == -1 and short_out[i]:
            p = 0
        if p == 0:
            p = 1 if long_in[i] else (-1 if short_in[i] else 0)
        elif p == 1 and short_in[i]:
            p = -1
        elif p == -1 and long_in[i]:
            p = 1
        pos[i] = p
    return pos


def signals(d: pd.DataFrame) -> dict:
    c = d["close"]
    out = {}
    for n in (50, 100, 200):
        s = c.rolling(n).mean()
        out[f"SMA_{n}"] = stateful((c > s * 1.01).values, (c < s * 0.99).values,
                                   (c < s).values, (c > s).values)
    for f, sl in ((20, 50), (50, 200)):
        e1, e2 = c.ewm(span=f, adjust=False).mean(), c.ewm(span=sl, adjust=False).mean()
        x = np.where(e1 > e2, 1.0, -1.0)
        x[:sl] = 0
        out[f"EMA_{f}/{sl}"] = x
    for n in (20, 55):
        hi, lo = d["high"].rolling(n).max().shift(1), d["low"].rolling(n).min().shift(1)
        hx, lx = d["high"].rolling(n // 2).max().shift(1), d["low"].rolling(n // 2).min().shift(1)
        out[f"DONCH_{n}"] = stateful((c > hi).values, (c < lo).values, (c < lx).values, (c > hx).values)
    for n in (63, 126, 252):
        x = np.sign(c / c.shift(n) - 1).fillna(0).values
        out[f"TSMOM_{n}"] = x
    out["WEEKLY_ST"] = supertrend_weekly(d).values
    r2, s5 = rsi(c, 2), c.rolling(5).mean()
    out["RSI2_MR"] = stateful((r2 < 10).values, (r2 > 90).values, (c > s5).values, (c < s5).values)
    return out


def pnl(ret: np.ndarray, pos: np.ndarray) -> np.ndarray:
    held = np.r_[0, pos[:-1]]                       # decided at the close, earns the next day
    turn = np.abs(np.diff(np.r_[0, held]))
    return held * ret - turn * COST


def random_sign(pos: np.ndarray, rng) -> np.ndarray:
    """Same in/out timing, each holding segment's direction chosen at random."""
    out = pos.copy()
    seg = np.r_[0, np.cumsum(np.diff(pos) != 0)]
    flips = rng.choice([-1, 1], size=seg.max() + 1)
    nz = pos != 0
    out[nz] = np.abs(pos[nz]) * flips[seg[nz]]
    return out


def metrics(p: np.ndarray) -> tuple[float, float]:
    if len(p) == 0 or np.std(p) == 0:
        return 0.0, 0.0
    return p.mean() * 252 * 100, p.mean() / p.std() * np.sqrt(252)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    rows, port = [], {}
    for sym in SYMS:
        d = load(sym)
        ret = d["ret"].values
        vol = d["ret"].rolling(60).std().shift(1).values
        scale = np.where(np.isfinite(vol) & (vol > 0), 0.01 / vol, 0)   # 1% daily-vol target
        is_mask = (d.index <= IS_END)
        for rule, pos in signals(d).items():
            for side in ("ALL", "BUY", "SELL"):
                ps = pos if side == "ALL" else (np.where(pos > 0, pos, 0) if side == "BUY" else np.where(pos < 0, pos, 0))
                p = pnl(ret, ps)
                rng = np.random.default_rng(1)
                rnd = [pnl(ret, random_sign(ps, rng)) for _ in range(SEEDS)] if side == "ALL" else None
                row = {"symbol": sym, "rule": rule, "side": side}
                for lab, m in (("IS", is_mask), ("OOS", ~is_mask)):
                    ar, sh = metrics(p[m])
                    row[f"{lab} %/yr"], row[f"{lab} Sharpe"] = round(ar, 1), round(sh, 2)
                    if rnd is not None:
                        row[f"{lab} beats rnd%"] = round(np.mean([sh > metrics(x[m])[1] for x in rnd]) * 100)
                    row[f"{lab} time in mkt%"] = round((ps[m] != 0).mean() * 100)
                rows.append(row)
                if side in ("ALL", "BUY"):
                    port.setdefault((rule, side), []).append(pd.Series(pnl(ret, ps * scale), index=d.index))
        bh = pnl(ret, np.ones(len(ret)))
        rows.append({"symbol": sym, "rule": "BUY&HOLD", "side": "BUY",
                     "IS %/yr": round(metrics(bh[is_mask])[0], 1), "IS Sharpe": round(metrics(bh[is_mask])[1], 2),
                     "OOS %/yr": round(metrics(bh[~is_mask])[0], 1), "OOS Sharpe": round(metrics(bh[~is_mask])[1], 2)})
    R = pd.DataFrame(rows)
    R.to_csv(OUT_DIR / "results.csv", index=False)

    # 1) per rule: how many commodities pass (Sharpe > 0.3 in BOTH periods), per side
    print("PER RULE — commodities (of 8) with Sharpe > 0.3 in BOTH 2015-20 and 2021-26, and median Sharpe")
    summ = []
    for (rule, side), g in R[R["rule"] != "BUY&HOLD"].groupby(["rule", "side"]):
        ok = ((g["IS Sharpe"] > 0.3) & (g["OOS Sharpe"] > 0.3)).sum()
        summ.append({"rule": rule, "side": side, "pass (of 8)": ok,
                     "median IS Sharpe": round(g["IS Sharpe"].median(), 2),
                     "median OOS Sharpe": round(g["OOS Sharpe"].median(), 2),
                     "median OOS %/yr": round(g["OOS %/yr"].median(), 1),
                     "beats random IS/OOS (median %)": f"{g['IS beats rnd%'].median():.0f}/{g['OOS beats rnd%'].median():.0f}"
                     if side == "ALL" else ""})
    S = pd.DataFrame(summ).sort_values(["side", "median OOS Sharpe"], ascending=[True, False])
    print(S.to_string(index=False))
    bh = R[R["rule"] == "BUY&HOLD"]
    print(f"\nBuy & hold median Sharpe: IS {bh['IS Sharpe'].median():.2f}, OOS {bh['OOS Sharpe'].median():.2f}")

    # 2) diversified vol-scaled portfolio per rule
    print("\nDIVERSIFIED PORTFOLIO (8 commodities, equal volatility, 1%/day target each, averaged)")
    prow = []
    for (rule, side), lst in port.items():
        P = pd.concat(lst, axis=1).fillna(0).mean(axis=1)
        e = P.cumsum()
        dd = (e - e.cummax()).min() * 100
        for lab, m in (("IS", P.index <= IS_END), ("OOS", P.index > IS_END)):
            pass
        ai, si = metrics(P[P.index <= IS_END].values)
        ao, so = metrics(P[P.index > IS_END].values)
        yr = P.groupby(P.index.year).sum() * 100
        prow.append({"rule": rule, "side": side, "IS %/yr": round(ai, 1), "IS Sharpe": round(si, 2),
                     "OOS %/yr": round(ao, 1), "OOS Sharpe": round(so, 2), "max DD %": round(dd, 1),
                     "losing years": int((yr < 0).sum()), "2026 %": round(yr.get(2026, np.nan), 1)})
    PR = pd.DataFrame(prow).sort_values(["side", "OOS Sharpe"], ascending=[True, False])
    print(PR.to_string(index=False))
    PR.to_csv(OUT_DIR / "portfolio.csv", index=False)

    # 3) current positions of the best robust rules
    print("\nCURRENT POSITION (as of last bar) for each commodity:")
    cur = []
    for sym in SYMS:
        d = load(sym)
        sg = signals(d)
        cur.append({"symbol": sym, "last": d.index[-1].date(), "close": d["close"].iat[-1],
                    **{k: {1: "LONG", -1: "SHORT", 0: "flat"}[int(v[-1])] for k, v in sg.items()
                       if k in ("SMA_200", "DONCH_55", "TSMOM_126", "WEEKLY_ST", "EMA_50/200")}})
    print(pd.DataFrame(cur).to_string(index=False))


if __name__ == "__main__":
    main()
