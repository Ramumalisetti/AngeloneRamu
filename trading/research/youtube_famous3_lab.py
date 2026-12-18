"""Three famous YouTube swing strategies not yet tested (16 Dec 2026), Nifty 500 daily 2015-2026.

S44  Siddharth Bhanushali "44 MA": 44-SMA rising (above its value 5 days ago), signal candle green, its low within
     1% of the 44-SMA (touch) and close above it. Buy-stop above the signal high on the NEXT day (fill at
     max(open, high)); stop = signal low; target 1:2; max 30 sessions.
EMA20 pullback: close > EMA50 > SMA200, low <= EMA20 <= close, green candle; same buy-stop / stop / 1:2 / 30 days.
RSI60 breakout: RSI(14) crosses above 60, close > SMA200; buy next open; exit when RSI < 40 or after 20 sessions.
Stop-entry rule: if the entry day's low also breaks the stop, it is a LOSS at the stop (no look-ahead).
Costs 0.30% round trip. Baseline: for each trade, 10 random N500 stocks entered at the next open of the SAME day
with the SAME % stop / % target / max hold (RSI60: same holding days). Halves 2015-20 | 2021-26.
Survivorship bias: today's Nifty 500 list.

    python -m trading.research.youtube_famous3_lab
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
COST = 0.003
rng = np.random.default_rng(17)


def load():
    out = {}
    for f in sorted((ROOT / "data/stock_daily_n500").glob("*.csv")):
        d = pd.read_csv(f)
        d["dt"] = pd.to_datetime(d["datetime"].str[:10])
        d = d[d["dt"] >= "2014-01-01"].reset_index(drop=True)
        if len(d) < 260:
            continue
        r = d["close"].pct_change().abs()
        if (r > 0.35).any():          # split/bonus artefacts -> skip the stock
            continue
        c = d["close"]
        d["sma44"] = c.rolling(44).mean(); d["sma200"] = c.rolling(200).mean()
        d["ema20"] = c.ewm(span=20, adjust=False).mean(); d["ema50"] = c.ewm(span=50, adjust=False).mean()
        dl = c.diff(); up = dl.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
        dn = (-dl.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
        d["rsi"] = 100 - 100 / (1 + up / dn)
        out[f.stem] = d
    return out


def bracket(d, i, entry, stop, tgt, maxh):
    """Long from bar i (entry already filled at `entry`); stop first on ties. Returns (ret, exit_idx)."""
    o, h, l, c = d["open"].values, d["high"].values, d["low"].values, d["close"].values
    for j in range(i, min(i + maxh, len(d))):
        if l[j] <= stop:
            px = min(o[j], stop) if j > i else stop
            return px / entry - 1 - COST, j
        if h[j] >= tgt:
            px = max(o[j], tgt) if j > i else tgt
            return px / entry - 1 - COST, j
    j = min(i + maxh, len(d)) - 1
    return c[j] / entry - 1 - COST, j


def setups(d, kind):
    c, o, l, h = d["close"], d["open"], d["low"], d["high"]
    if kind == "S44":
        return ((d["sma44"] > d["sma44"].shift(5)) & (c > o) & (l <= d["sma44"] * 1.01) & (c > d["sma44"])).values
    if kind == "EMA20":
        return ((c > d["ema50"]) & (d["ema50"] > d["sma200"]) & (l <= d["ema20"]) & (c >= d["ema20"]) & (c > o)).values
    return ((d["rsi"] > 60) & (d["rsi"].shift() <= 60) & (c > d["sma200"])).values


def run(data, kind):
    names = list(data)
    date_index = {n: {t: k for k, t in enumerate(data[n]["dt"])} for n in names}
    rows = []
    for n, d in data.items():
        sig = setups(d, kind)
        busy = -1
        for i in np.flatnonzero(sig):
            if i <= busy or i + 2 >= len(d) or d["dt"].iat[i] < pd.Timestamp("2015-01-01"):
                continue
            if kind == "RSI60":
                e = d["open"].iat[i + 1]
                rsi = d["rsi"].values
                j = next((k for k in range(i + 1, min(i + 21, len(d))) if rsi[k] < 40), min(i + 20, len(d) - 1))
                r, x = d["close"].iat[j] / e - 1 - COST, j
                spec = ("hold", x - (i + 1))
            else:
                hi, lo = d["high"].iat[i], d["low"].iat[i]
                if d["high"].iat[i + 1] <= hi:
                    continue                      # buy-stop not triggered next day
                e = max(d["open"].iat[i + 1], hi)
                stop, tgt = lo, e + 2 * (e - lo)
                if e <= stop:
                    continue
                r, x = bracket(d, i + 1, e, stop, tgt, 30)
                spec = ("br", stop / e, tgt / e)
            busy = x
            # random baseline on the same day
            t = d["dt"].iat[i + 1]
            rr = []
            for m in rng.choice(names, size=25, replace=False):
                k = date_index[m].get(t)
                dm = data[m]
                if k is None or k + 2 >= len(dm):
                    continue
                em = dm["open"].iat[k]
                if spec[0] == "hold":
                    jj = min(k + max(spec[1], 0), len(dm) - 1)
                    rr.append(dm["close"].iat[jj] / em - 1 - COST)
                else:
                    rr.append(bracket(dm, k, em, em * spec[1], em * spec[2], 30)[0])
                if len(rr) == 10:
                    break
            rows.append({"kind": kind, "sym": n, "dt": t, "r": r, "rand": np.mean(rr) if rr else np.nan,
                         "days": x - i})
    return pd.DataFrame(rows)


def clustered_t(t):
    """t-stat of (r - rand) clustered by month."""
    g = (t["r"] - t["rand"]).groupby(t["dt"].dt.to_period("M")).mean().dropna()
    return g.mean() / (g.std(ddof=1) / np.sqrt(len(g))) if len(g) > 2 else np.nan


def main():
    data = load()
    print(f"{len(data)} stocks")
    res, allt = [], []
    for kind in ("S44", "EMA20", "RSI60"):
        t = run(data, kind)
        allt.append(t)
        for lab, g in (("2015-20", t[t.dt < "2021-01-01"]), ("2021-26", t[t.dt >= "2021-01-01"]), ("ALL", t)):
            res.append({"strategy": kind, "period": lab, "trades": len(g), "win%": round(100 * (g.r > 0).mean()),
                        "avg%": round(100 * g.r.mean(), 2), "random%": round(100 * g.rand.mean(), 2),
                        "edge%": round(100 * (g.r - g.rand).mean(), 2), "t_month_clustered": round(clustered_t(g), 2),
                        "avg_days": round(g.days.mean(), 1),
                        "rs_per_trade_on_1L": round(1e5 * g.r.mean())})
    d = pd.DataFrame(res)
    pd.concat(allt).to_csv(ROOT / "data/backtests/youtube_famous3_trades.csv", index=False)
    d.to_csv(ROOT / "data/backtests/youtube_famous3.csv", index=False)
    pd.set_option("display.width", 200)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
