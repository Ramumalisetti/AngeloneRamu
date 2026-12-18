"""Broad intraday scalping sweep (9 Dec 2026): "is there ANY scalping setup that works?"

Universe A: 50 Nifty-50 stocks, 5m candles (Jun 2025 - Dec 2026).
Universe B: NIFTY index, 1m candles resampled to 5m (Dec 2024 - Dec 2026).
Signals are checked on candle CLOSE (09:30-14:55); entry = NEXT candle open; exit = close after H candles
(H = 1, 3, 6 -> 5, 15, 30 min) or at the 15:25 candle. Long and mirrored short versions.

Setups: VWAP cross, EMA 9/21 cross, 6-bar breakout, RSI(2) extreme (mean reversion), big candle continuation,
big candle fade, 15-min ORB first break, volume spike candle.
Baseline: every candle 09:30-14:55 in the same direction (random entry).
Costs (round trip):  stock cash intraday 0.05%  |  stock ATM option ~Rs 500/lot = 0.167% of stock (delta 0.5)
                     NIFTY ATM option ~Rs 150/lot (lot 65, delta 0.5) = 4.6 index points.
PASS = beats cost in BOTH halves AND beats baseline.

    python -m trading.research.scalp_sweep_lab
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SPLIT = pd.Timestamp("2026-03-01")
HS = (1, 3, 6)


def prep(d):
    d = d.copy()
    d["dt"] = pd.to_datetime(d["datetime"].astype(str).str[:19])
    d["day"] = d.dt.dt.normalize(); d["hm"] = d.dt.dt.strftime("%H:%M")
    d = d[(d.hm >= "09:15") & (d.hm <= "15:25")].reset_index(drop=True)
    g = d.groupby("day")
    tp = (d.high + d.low + d.close) / 3
    vol = d.volume.replace(0, np.nan).fillna(1)
    d["vwap"] = (tp * vol).groupby(d.day).cumsum() / vol.groupby(d.day).cumsum()
    d["e9"] = g.close.transform(lambda s: s.ewm(span=9).mean())
    d["e21"] = g.close.transform(lambda s: s.ewm(span=21).mean())
    d["hh6"] = g.high.transform(lambda s: s.shift(1).rolling(6).max())
    d["ll6"] = g.low.transform(lambda s: s.shift(1).rolling(6).min())
    ch = g.close.diff()
    up = ch.clip(lower=0).groupby(d.day).transform(lambda s: s.ewm(alpha=0.5).mean())
    dn = (-ch.clip(upper=0)).groupby(d.day).transform(lambda s: s.ewm(alpha=0.5).mean())
    d["rsi2"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    rng = d.high - d.low
    d["avgrng"] = rng.groupby(d.day).transform(lambda s: s.shift(1).rolling(12, min_periods=6).mean())
    d["body"] = d.close - d.open
    d["avgvol"] = d.volume.groupby(d.day).transform(lambda s: s.shift(1).rolling(12, min_periods=6).mean())
    orb = d[d.hm <= "09:25"].groupby("day").agg(oh=("high", "max"), ol=("low", "min"))
    d = d.join(orb, on="day")
    prevc = d.close.groupby(d.day).shift(1)
    d["orb_up"] = (d.close > d.oh) & ~(d.close > d.oh).groupby(d.day).transform(lambda s: s.shift(1).cummax().fillna(False).astype(bool))
    d["orb_dn"] = (d.close < d.ol) & ~(d.close < d.ol).groupby(d.day).transform(lambda s: s.shift(1).cummax().fillna(False).astype(bool))
    vw_prev = d.vwap.groupby(d.day).shift(1)
    e_prev = (d.e9 - d.e21).groupby(d.day).shift(1)
    big = d.body.abs() > 2 * d.avgrng
    L = {"VWAP cross": (d.close > d.vwap) & (prevc <= vw_prev),
         "EMA 9/21 cross": (d.e9 > d.e21) & (e_prev <= 0),
         "6-bar breakout": d.close > d.hh6,
         "RSI2 oversold (MR)": d.rsi2 < 5,
         "big candle continue": big & (d.body > 0),
         "big candle fade": big & (d.body < 0),
         "ORB 15m first break": d.orb_up,
         "volume spike green": (d.volume > 4 * d.avgvol) & (d.body > 0)}
    S = {"VWAP cross": (d.close < d.vwap) & (prevc >= vw_prev),
         "EMA 9/21 cross": (d.e9 < d.e21) & (e_prev >= 0),
         "6-bar breakout": d.close < d.ll6,
         "RSI2 oversold (MR)": d.rsi2 > 95,
         "big candle continue": big & (d.body < 0),
         "big candle fade": big & (d.body > 0),
         "ORB 15m first break": d.orb_dn,
         "volume spike green": (d.volume > 4 * d.avgvol) & (d.body < 0)}
    nxt_open = d.open.groupby(d.day).shift(-1)
    out = {"base": None}
    ok = (d.hm >= "09:30") & (d.hm <= "14:55") & nxt_open.notna()
    for h in HS:
        ex = d.close.groupby(d.day).shift(-h - 0)  # close of the h-th candle after entry candle
        ex = d.close.groupby(d.day).shift(-h).where(lambda s: s.notna(), d.groupby("day").close.transform("last"))
        d[f"r{h}"] = ex / nxt_open - 1
    d["ok"] = ok
    return d, L, S


def collect(d, L, S, tag):
    rows = []
    half = np.where(d.day < SPLIT, "H1", "H2")
    for side, sig, sgn in (("long", L, 1), ("short", S, -1)):
        base = d.ok
        for h in HS:
            r = sgn * d[f"r{h}"]
            rows.append({"u": tag, "setup": "RANDOM baseline", "side": side, "h": h, "r": r[base], "half": half[base]})
            for k, m in sig.items():
                mm = base & m.fillna(False)
                rows.append({"u": tag, "setup": k, "side": side, "h": h, "r": r[mm], "half": half[mm]})
    return rows


def main():
    acc = {}
    files = sorted((ROOT / "data" / "stock_5m").glob("*.csv"))
    for f in files:
        d, L, S = prep(pd.read_csv(f))
        for row in collect(d, L, S, "stocks"):
            key = (row["u"], row["setup"], row["side"], row["h"])
            acc.setdefault(key, []).append(pd.DataFrame({"r": row["r"].values, "half": row["half"]}))
    n1 = pd.read_csv(ROOT / "data" / "index_1m" / "NIFTY_1m.csv")
    n1["dt"] = pd.to_datetime(n1["datetime"].str[:19])
    n5 = n1.set_index("dt").resample("5min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna().reset_index()
    n5["datetime"] = n5.dt.astype(str)
    d, L, S = prep(n5.drop(columns="dt"))
    lvl = d.close.mean()
    for row in collect(d, L, S, "NIFTY"):
        key = (row["u"], row["setup"], row["side"], row["h"])
        acc.setdefault(key, []).append(pd.DataFrame({"r": row["r"].values, "half": row["half"]}))

    cost = {"stocks": (0.0005, 0.00167), "NIFTY": (0.0, 4.6 / lvl)}
    res = []
    for (u, s, side, h), parts in acc.items():
        x = pd.concat(parts).dropna()
        if len(x) < 50:
            continue
        c_cash, c_opt = cost[u]
        m = x.r.mean()
        res.append({"u": u, "setup": s, "side": side, "min": 5 * h, "n": len(x), "gross_bp": 1e4 * m,
                    "H1_bp": 1e4 * x[x.half == "H1"].r.mean(), "H2_bp": 1e4 * x[x.half == "H2"].r.mean(),
                    "win%": 100 * (x.r > 0).mean(), "opt_cost_bp": 1e4 * c_opt, "cash_cost_bp": 1e4 * c_cash})
    t = pd.DataFrame(res)
    b = t[t.setup == "RANDOM baseline"].set_index(["u", "side", "min"]).gross_bp
    t["vs_base_bp"] = t.gross_bp - t.set_index(["u", "side", "min"]).index.map(b).values
    t["net_opt_bp"] = t.gross_bp - t.opt_cost_bp
    t["PASS_opt"] = (t.H1_bp > t.opt_cost_bp) & (t.H2_bp > t.opt_cost_bp) & (t.vs_base_bp > 0)
    t["PASS_cash"] = (t.H1_bp > t.cash_cost_bp) & (t.H2_bp > t.cash_cost_bp) & (t.vs_base_bp > 0) & (t.u == "stocks")
    out = ROOT / "data" / "backtests" / "scalp_sweep.csv"
    t.round(2).to_csv(out, index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 300)
    cols = ["u", "setup", "side", "min", "n", "gross_bp", "H1_bp", "H2_bp", "vs_base_bp", "win%", "net_opt_bp"]
    print(t.sort_values("gross_bp", ascending=False)[cols].round(1).head(25).to_string(index=False))
    print(f"\ncombos {len(t)} | PASS after option costs: {int(t.PASS_opt.sum())} | PASS after cash-equity costs: {int(t.PASS_cash.sum())}")
    print("NIFTY option cost in bp:", round(1e4 * 4.6 / lvl, 1), "| stock option cost bp 16.7 | cash 5")
    print(t[t.PASS_cash | t.PASS_opt][cols].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
