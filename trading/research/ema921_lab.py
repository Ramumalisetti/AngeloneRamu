"""Groww/Claude video demo: 9/21 EMA crossover on NIFTY -> buy ATM CE on bull cross, PE on bear cross, exit on opposite
cross or 15:20. Option P&L = 0.5 x spot - 2.3 pt cost - theta 0.03 pt/min (estimate). Entry next bar open.
Random baseline: same side, same clock time, random day, held same minutes. 1m-data (Dec24-Dec26) 3/5/15m + NIFTY 15m 2016-24."""
import numpy as np, pandas as pd
from trading.research.nifty_double_resistance_lab import load
DELTA, COST, THETA = 0.5, 2.3, 0.03
def bars(m, tf):
    b = m.resample(f"{tf}min", label="left", closed="left").agg({"open":"first","high":"max","low":"min","close":"last"}).dropna()
    b = b[(b.index.time >= pd.Timestamp("09:15").time()) & (b.index.time < pd.Timestamp("15:30").time())]
    b["day"] = b.index.normalize(); b["e9"] = b.close.ewm(span=9, adjust=False).mean(); b["e21"] = b.close.ewm(span=21, adjust=False).mean()
    b["up"] = b.e9 > b.e21; return b.reset_index().rename(columns={"index": "dt", "datetime": "dt"})
def run(b, window=False, rng=np.random.default_rng(3)):
    up = b.up.values; o = b.open.values; c = b.close.values; day = b.day.values; tm = b.dt.dt.time.values
    days = {d: np.flatnonzero(day == d) for d in np.unique(day)}; dl = list(days); res = []
    i = 1
    while i < len(b) - 1:
        if up[i] != up[i-1] and day[i] == day[i-1] and (not window or pd.Timestamp("09:30").time() <= tm[i] <= pd.Timestamp("14:30").time()):
            side = 1 if up[i] else -1; j = i+1
            if day[j] != day[i]: i += 1; continue
            k = j
            while k+1 < len(b) and day[k+1] == day[i] and tm[k] < pd.Timestamp("15:20").time() and up[k] == up[i]: k += 1
            ex = o[k+1] if (up[k] != up[i] and k+1 < len(b) and day[k+1] == day[i]) else c[k]
            nb = k - j + 1; mins = nb * (b.dt.iat[1] - b.dt.iat[0]).total_seconds() / 60
            pts = side * (ex - o[j]); opt = DELTA*pts - COST - THETA*mins
            rr = []
            for _ in range(10):
                idx = days[dl[rng.integers(len(dl))]]; h = idx[tm[idx] == tm[j]]
                if len(h) and h[0] + nb < idx[-1]: rr.append(DELTA*side*(c[min(h[0]+nb, idx[-1])] - o[h[0]]) - COST - THETA*mins)
            res.append(dict(dt=b.dt.iat[j], opt=opt, rnd=np.mean(rr) if rr else np.nan, mins=mins)); i = k+1
        else: i += 1
    return pd.DataFrame(res)
def rep(r, lab, split):
    for h, msk in ((f"<{split}", r.dt < split), (f">={split}", r.dt >= split)):
        x = r[msk]; e = (x.opt - x.rnd).dropna()
        print(f"{lab:22s} {h:12s} n={len(x):4d} Rs/lot={65*x.opt.mean():6.0f} random={65*x.rnd.mean():6.0f} edge_t={e.mean()/e.std()*np.sqrt(len(e)):5.2f} win={100*(x.opt>0).mean():3.0f}% trades/day={len(x)/x.dt.dt.normalize().nunique():.1f}")
m = load().set_index("dt")[["open","high","low","close"]]
for tf in (3, 5, 15):
    for w in (False, True):
        rep(run(bars(m, tf), w), f"{tf}m {'9:30-14:30' if w else 'all day'}", "2025-12-01")
x = pd.read_csv("data/index_intraday/NIFTY_15m.csv"); x["dt"] = pd.to_datetime(x.datetime.str[:19]); x = x[x.dt < "2024-11-01"].set_index("dt")[["open","high","low","close"]]
for w in (False, True): rep(run(bars(x, 15), w), f"15m 2016-24 {'win' if w else 'all'}", "2020-07-01")
