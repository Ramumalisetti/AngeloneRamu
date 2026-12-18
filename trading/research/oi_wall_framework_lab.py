"""Backtest of the user's F&O analyst framework (11 Dec 2026) on NIFTY, intraday, no overnight.

Walls from the PREVIOUS day's end-of-day option chain (NSE bhavcopy; intraday OI history does not exist), using the
nearest expiry still alive next day:
  resistance R = strike >= spot with the highest CE OI (variant: highest fresh CE OI addition)
  support    S = strike <= spot with the highest PE OI (variant: highest fresh PE OI addition)
  next walls R2 / S2 = highest CE OI above R / highest PE OI below S (breakout targets)
  bias = sign(fresh PE OI - fresh CE OI) over strikes within +-500 of spot (puts written = bullish)
Regime: skip the day if the average |daily move| of the last 5 days > 2.5%.
Next day, NIFTY 1m -> 15m candles, 09:15-15:15:
  Trigger A (fade at wall): long when a 15m close is above S and (R - c) / (c - (S - BUF)) >= 2; short mirror at R.
  Trigger B (breakout): long on a 15m close above R if (R2 - c) / (c - (R - BUF)) >= 2; short mirror below S.
  Stop = 15m close beyond the stop level; target = touch; time exit 15:15. One position at a time.
Filters (Step 3): A needs ADX(14, 15m) < 25; B needs ADX > 20 with DI in the trade direction. Bias filter optional.
Entry next 1m open after the 15m close. Futures cost 2 pts round trip (Rs 130/lot at 65).
Baseline: same side, same stop/target distances in points, same exits, from the same clock time on a random day.

    python -m trading.research.oi_wall_framework_lab
"""
import numpy as np
import pandas as pd

from trading.research.nifty_double_resistance_lab import load

BUF, COST, LOT = 15.0, 2.0, 65
SPLIT = pd.Timestamp("2025-12-01")
rng = np.random.default_rng(31)
import os
NEAR = float(os.getenv("NEAR", 0)) / 100


def walls(oi, fresh=False):
    out = {}
    for d, g in oi.groupby("date"):
        g = g[g.expiry > d]
        if g.empty:
            continue
        g = g[g.expiry == g.expiry.min()]
        spot = g.und.iat[0]
        ce, pe = g[g.type == "CE"].set_index("strike"), g[g.type == "PE"].set_index("strike")
        col = "oi_chg" if fresh else "oi"
        if NEAR:
            ce = ce[(ce.index >= spot * (1 - NEAR)) & (ce.index <= spot * (1 + NEAR))]
            pe = pe[(pe.index >= spot * (1 - NEAR)) & (pe.index <= spot * (1 + NEAR))]
        up, dn = ce[ce.index >= spot], pe[pe.index <= spot]
        if up.empty or dn.empty:
            continue
        R, S = up[col].idxmax(), dn[col].idxmax()
        a, b = ce[ce.index > R], pe[pe.index < S]
        R2 = a.oi.idxmax() if len(a) else R + (R - S) / 2
        S2 = b.oi.idxmax() if len(b) else S - (R - S) / 2
        near = lambda x: x[(x.index >= spot - 500) & (x.index <= spot + 500)].oi_chg.sum()
        out[pd.Timestamp(d)] = dict(R=R, S=S, R2=R2, S2=S2, bias=np.sign(near(pe) - near(ce)), spot=spot)
    return out


def adx15(b):
    up, dn = b.high.diff(), -b.low.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0); mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([b.high - b.low, (b.high - b.close.shift()).abs(), (b.low - b.close.shift()).abs()], axis=1).max(axis=1)
    a = 1 / 14
    atr = tr.ewm(alpha=a, adjust=False).mean()
    pdi = 100 * pd.Series(pdm, b.index).ewm(alpha=a, adjust=False).mean() / atr
    mdi = 100 * pd.Series(mdm, b.index).ewm(alpha=a, adjust=False).mean() / atr
    adx = (100 * (pdi - mdi).abs() / (pdi + mdi)).ewm(alpha=a, adjust=False).mean()
    return adx, pdi, mdi


def run_trade(g, i, sg, stop, tgt, closes15):
    """Enter open of 1m bar i. Stop on a 15m close beyond stop; target on touch; exit by 15:15 close."""
    o, h, lo, c, tod = g.open.values, g.high.values, g.low.values, g.close.values, g.tod.values
    e = o[i]
    end = int(np.searchsorted(tod, 915))
    end = min(end, len(o) - 1)
    for j in range(i, end + 1):
        if (h[j] >= tgt) if sg > 0 else (lo[j] <= tgt):
            return sg * (tgt - e) - COST
        if closes15[j] and ((c[j] < stop) if sg > 0 else (c[j] > stop)):
            return sg * (c[j] - e) - COST
    return sg * (c[end] - e) - COST


def main():
    oi = pd.concat(pd.read_csv(p) for p in sorted(__import__("pathlib").Path("data/nse_optidx").glob("nifty_*.csv")))
    oi = oi.drop_duplicates(["date", "expiry", "strike", "type"])
    d = load()
    d["tod"] = d.dt.dt.hour * 60 + d.dt.dt.minute
    b15 = d.set_index("dt").resample("15min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    b15["adx"], b15["pdi"], b15["mdi"] = adx15(b15)
    b15["end"] = b15.index + pd.Timedelta(minutes=15)
    days = {k: g.reset_index(drop=True) for k, g in d.groupby("day")}
    keys = sorted(days)
    daily = pd.Series({k: days[k].close.iat[-1] for k in keys})
    avgmove = daily.pct_change().abs().rolling(5).mean().shift(1)
    rows = []
    for wname, fresh in (("maxOI", False), ("freshOI", True)):
        W = walls(oi, fresh)
        wd = sorted(W)
        for k in keys:
            prev = [x for x in wd if x < k]
            if not prev or (k - prev[-1]).days > 5 or avgmove.get(k, 0) > 0.025:
                continue
            w = W[prev[-1]]
            g = days[k]
            bars = b15[(b15.index >= k) & (b15.end <= k + pd.Timedelta(hours=15, minutes=15))]
            # 1m index of each 15m close (last minute of the bar)
            last_min = g.dt.isin(bars.end - pd.Timedelta(minutes=1)).values
            busy_until = -1
            for t, bar in bars.iterrows():
                c = bar.close
                i = int(np.searchsorted(g.dt.values, np.datetime64(bar.end)))
                if i >= len(g) - 1 or i <= busy_until or g.tod.values[i] > 870:
                    continue
                cand = []
                # Trigger A
                if c > w["S"] and c < w["R"]:
                    rr_l = (w["R"] - c) / max(c - (w["S"] - BUF), 1)
                    rr_s = (c - w["S"]) / max((w["R"] + BUF) - c, 1)
                    if rr_l >= 2:
                        cand.append(("A", 1, w["S"] - BUF, w["R"], bar.adx < 25))
                    elif rr_s >= 2:
                        cand.append(("A", -1, w["R"] + BUF, w["S"], bar.adx < 25))
                # Trigger B
                if c > w["R"] and (w["R2"] - c) / max(c - (w["R"] - BUF), 1) >= 2:
                    cand.append(("B", 1, w["R"] - BUF, w["R2"], bar.adx > 20 and bar.pdi > bar.mdi))
                if c < w["S"] and (c - w["S2"]) / max((w["S"] + BUF) - c, 1) >= 2:
                    cand.append(("B", -1, w["S"] + BUF, w["S2"], bar.adx > 20 and bar.mdi > bar.pdi))
                if not cand:
                    continue
                trig, sg, stop, tgt, chart_ok = cand[0]
                r = run_trade(g, i, sg, stop, tgt, last_min)
                e = g.open.values[i]
                base = []
                for _ in range(20):
                    gg = days[keys[rng.integers(len(keys))]]
                    ii = int(np.searchsorted(gg.tod.values, g.tod.values[i]))
                    if ii >= len(gg) - 1:
                        continue
                    ee = gg.open.values[ii]
                    lm = gg.tod.values % 15 == 14
                    base.append(run_trade(gg, ii, sg, ee - (e - stop), ee + (tgt - e), lm))
                rows.append(dict(walls=wname, trig=trig, side=sg, day=k, per="IS" if k < SPLIT else "OOS",
                                 chart_ok=chart_ok, bias_ok=(w["bias"] == sg), r=r, base=np.mean(base),
                                 risk=abs(e - stop), reward=abs(tgt - e)))
                busy_until = i + 10_000  # first trade of the day only (plan given once)
    t = pd.DataFrame(rows)
    t.to_csv("data/backtests/oi_wall_framework.csv", index=False)

    def agg(x):
        e = x.r - x.base
        return pd.Series(dict(n=len(x), pts=round(x.r.mean(), 1), rs_lot=round(x.r.mean() * LOT),
                              win=round(100 * (x.r > 0).mean()), base=round(x.base.mean(), 1), edge=round(e.mean(), 1),
                              t=round(e.mean() / (e.std(ddof=1) / np.sqrt(len(e))), 2) if len(e) > 2 else 0,
                              risk=round(x.risk.mean()), reward=round(x.reward.mean())))
    pd.set_option("display.width", 220)
    for name, m in (("all signals", t.r == t.r), ("+ chart filter", t.chart_ok), ("+ chart + bias", t.chart_ok & t.bias_ok)):
        print(f"\n=== {name} ===")
        print(t[m].groupby(["walls", "trig", "per"]).apply(agg, include_groups=False).to_string())


if __name__ == "__main__":
    main()
