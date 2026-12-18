"""User rule (11 Dec 2026): after a Bollinger squeeze on NIFTY 5m, Stoch RSI %K crosses above 80 -> buy ATM CE
(mirror: crosses below 20 -> buy ATM PE).

NIFTY 1m (Dec 2024-Dec 2026) -> 5m. BB(20,2) bandwidth; "after squeeze" = bandwidth hit its 50-bar low within the
last W bars (W = 6 / 12). Stoch RSI 14/14/3. Signal on a 5m close (09:45-14:30), entry next 1m open.
ATM option ~ 0.5 x spot points; cost 2.3 option pts. Exits: %K back below 80 (above 20 for PE) on a 5m close |
15 / 30 / 60 min | target +60 / stop -30 spot | 15:15.  Baseline: same side and exit from the same clock time on a
random day (20 draws). Also "no squeeze" version (any 80 cross) to see if the squeeze adds anything.

    python -m trading.research.squeeze_stoch80_lab
"""
import numpy as np
import pandas as pd

from trading.research.nifty_double_resistance_lab import load

DELTA, COST = 0.5, 2.3
SPLIT = pd.Timestamp("2025-12-01")
rng = np.random.default_rng(21)


def stoch_k(c):
    d = c.diff()
    g = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    r = 100 - 100 / (1 + g / l)
    return (100 * (r - r.rolling(14).min()) / (r.rolling(14).max() - r.rolling(14).min())).rolling(3).mean()


def trade(g, i, sg, ex, k5):
    """g: one day 1m frame with column k (5m %K on 5m-close rows, NaN otherwise). Entry open[i]."""
    o, h, lo, c = g.open.values, g.high.values, g.low.values, g.close.values
    end = len(o) - 1
    tod = g.tod.values
    end = min(end, int(np.searchsorted(tod, 915)))
    e = o[i]
    for j in range(i, end + 1):
        if ex in (15, 30, 60) and j - i + 1 >= ex:
            return sg * (c[j] - e)
        if ex == "T60/S30":
            if sg * ((lo[j] if sg > 0 else h[j]) - e) <= -30:
                return -30
            if sg * ((h[j] if sg > 0 else lo[j]) - e) >= 60:
                return 60
        if ex == "k_back" and not np.isnan(k5[j]) and (k5[j] < 80 if sg > 0 else k5[j] > 20):
            return sg * (c[j] - e)
    return sg * (c[end] - e)


def main():
    d = load()
    b5 = d.set_index("dt").resample("5min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    b5["k"] = stoch_k(b5.close)
    mid, sd = b5.close.rolling(20).mean(), b5.close.rolling(20).std()
    bw = 4 * sd / mid
    b5["sqz_bar"] = bw <= bw.rolling(50).min()
    b5["close_t"] = b5.index + pd.Timedelta(minutes=5)  # time the 5m bar is known
    d["tod"] = d.dt.dt.hour * 60 + d.dt.dt.minute
    k_on_1m = b5.set_index(b5.close_t - pd.Timedelta(minutes=1)).k  # stamped on the bar's last minute
    d["k5"] = d.dt.map(k_on_1m)
    days = {k: g.reset_index(drop=True) for k, g in d.groupby("day")}
    keys = sorted(days)
    rows = []
    for W in (6, 12, None):
        recent = b5.sqz_bar.astype(int).rolling(W, min_periods=1).max().astype(bool) if W else pd.Series(True, b5.index)
        for sg in (1, -1):
            kx = (b5.k > 80) & (b5.k.shift() <= 80) if sg > 0 else (b5.k < 20) & (b5.k.shift() >= 20)
            sig_t = b5.close_t[kx & recent]
            sig_t = sig_t[(sig_t.dt.hour * 60 + sig_t.dt.minute >= 585) & (sig_t.dt.hour * 60 + sig_t.dt.minute <= 870)]
            for ts in sig_t:
                g = days.get(ts.normalize())
                if g is None:
                    continue
                i = int(np.searchsorted(g.dt.values, np.datetime64(ts)))
                if i >= len(g) - 2:
                    continue
                for ex in ("k_back", 15, 30, 60, "T60/S30", "eod"):
                    r = trade(g, i, sg, ex, g.k5.values) * DELTA - COST
                    base = []
                    for _ in range(20):
                        gg = days[keys[rng.integers(len(keys))]]
                        ii = int(np.searchsorted(gg.tod.values, g.tod.values[i]))
                        if ii < len(gg) - 2:
                            base.append(trade(gg, ii, sg, ex, gg.k5.values) * DELTA - COST)
                    rows.append(dict(W=str(W), side="CE" if sg > 0 else "PE", exit=str(ex),
                                     per="IS" if ts < SPLIT else "OOS", r=r, base=np.mean(base)))
    t = pd.DataFrame(rows)

    def agg(x):
        e = x.r - x.base
        return pd.Series(dict(n=len(x), opt_pts=round(x.r.mean(), 2), rs_lot=round(x.r.mean() * 65),
                              win=round(100 * (x.r > 0).mean()), base=round(x.base.mean(), 2), edge=round(e.mean(), 2),
                              t=round(e.mean() / (e.std(ddof=1) / np.sqrt(len(e))), 2) if len(e) > 2 else 0))
    pd.set_option("display.width", 200)
    print(t.groupby(["W", "side", "exit", "per"]).apply(agg, include_groups=False).to_string())
    t.to_csv("data/backtests/squeeze_stoch80.csv", index=False)


if __name__ == "__main__":
    main()
