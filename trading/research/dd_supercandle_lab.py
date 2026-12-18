"""'DD system': Supertrend(10,3) + RSI14>70 + close>R1 pivot + close>upper BB(20,2) -> buy CE (mirror PE).
NIFTY index, resampled from 1m. Entry next bar open; exit when bar closes back across Supertrend (next open) or 15:20.
Option P&L ~ DELTA x spot move - COST (premium ~1% of index -> ITM, delta ~0.65). Random baseline: same side, same
clock time on a random day, same Supertrend exit. Halves split 2025-12-01."""
import os, numpy as np, pandas as pd
from trading.research.nifty_double_resistance_lab import load
DELTA, COST = 0.65, 2.5
m = load().set_index("dt")
def ind(tf):
    b = m.resample(f"{tf}min", label="left", closed="left").agg({"open":"first","high":"max","low":"min","close":"last"}).dropna()
    b = b[(b.index.time >= pd.Timestamp("09:15").time()) & (b.index.time < pd.Timestamp("15:30").time())]
    b["day"] = b.index.normalize()
    h, l, c = b.high, b.low, b.close; pc = c.shift()
    tr = pd.concat([h-l, (h-pc).abs(), (l-pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/10, adjust=False).mean(); mid = (h+l)/2
    ub, lb = (mid+3*atr).values, (mid-3*atr).values; cv = c.values
    fu, fl, st, dirn = ub.copy(), lb.copy(), np.zeros(len(b)), np.ones(len(b))
    for i in range(1, len(b)):
        fu[i] = ub[i] if (ub[i] < fu[i-1] or cv[i-1] > fu[i-1]) else fu[i-1]
        fl[i] = lb[i] if (lb[i] > fl[i-1] or cv[i-1] < fl[i-1]) else fl[i-1]
        dirn[i] = 1 if cv[i] > fu[i-1] else (-1 if cv[i] < fl[i-1] else dirn[i-1])
    b["st_dir"] = dirn
    d = c.diff(); up = d.clip(lower=0).ewm(alpha=1/14, adjust=False).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    b["rsi"] = 100 - 100/(1+up/dn)
    sma = c.rolling(20).mean(); sd = c.rolling(20).std(ddof=0); b["bbu"], b["bbl"] = sma+2*sd, sma-2*sd
    dd = b.groupby("day").agg(H=("high","max"), L=("low","min"), C=("close","last")).shift()
    P = (dd.H+dd.L+dd.C)/3; b["R1"] = b.day.map(2*P-dd.L); b["S1"] = b.day.map(2*P-dd.H)
    # ADX14
    pdm = (h.diff()).where((h.diff() > -l.diff()) & (h.diff() > 0), 0); ndm = (-l.diff()).where((-l.diff() > h.diff()) & (-l.diff() > 0), 0)
    a14 = tr.ewm(alpha=1/14, adjust=False).mean()
    pdi = 100*pdm.ewm(alpha=1/14, adjust=False).mean()/a14; ndi = 100*ndm.ewm(alpha=1/14, adjust=False).mean()/a14
    b["adx"] = (100*(pdi-ndi).abs()/(pdi+ndi)).ewm(alpha=1/14, adjust=False).mean()
    return b.reset_index()
def trade(b, i, side):
    """enter at open of bar i+1, exit when close crosses supertrend against side -> next open, or 15:20 bar."""
    day = b.day.iat[i]; j = i+1
    if j >= len(b) or b.day.iat[j] != day: return None
    e = b.open.iat[j]; k = j
    while k+1 < len(b) and b.day.iat[k+1] == day and b.dt.iat[k].time() < pd.Timestamp("15:20").time():
        if b.st_dir.iat[k] != side: return side*(b.open.iat[k+1]-e)
        k += 1
    return side*(b.close.iat[k]-e)
def run(tf, adx=None, window=False, drop=None, breakhigh=False):
    b = ind(tf); t = b.dt.dt.time
    L = (b.st_dir == 1) & (b.close > b.R1); S = (b.st_dir == -1) & (b.close < b.S1)
    if drop != "rsi": L &= b.rsi > 70; S &= b.rsi < 30
    if drop != "bb": L &= b.close > b.bbu; S &= b.close < b.bbl
    if adx: L &= b.adx > adx; S &= b.adx > adx
    if window: ok = (t >= pd.Timestamp("09:30").time()) & (t <= pd.Timestamp("14:30").time()); L &= ok; S &= ok
    sig = np.where(L, 1, np.where(S, -1, 0)); res = []; busy_until = -1
    days_idx = {dday: g.index.values for dday, g in b.groupby("day")}; rng = np.random.default_rng(7); alld = list(days_idx)
    for i in np.flatnonzero(sig):
        if i <= busy_until: continue
        side = sig[i]; ii = i
        if breakhigh:  # require next bar to break signal bar extreme; enter at that bar's close
            if i+1 >= len(b) or b.day.iat[i+1] != b.day.iat[i]: continue
            if not ((side == 1 and b.high.iat[i+1] > b.high.iat[i]) or (side == -1 and b.low.iat[i+1] < b.low.iat[i])): continue
            ii = i+1
        p = trade(b, ii, side)
        if p is None: continue
        # random baseline: same side, same clock time, random day (10 draws)
        rnd = []
        for _ in range(10):
            idx = days_idx[alld[rng.integers(len(alld))]]
            hit = idx[b.dt.iloc[idx].dt.time.values == b.dt.iat[ii].time()]
            if len(hit): q = trade(b, hit[0], side); rnd.append(q if q is not None else np.nan)
        res.append(dict(dt=b.dt.iat[ii], side=side, pts=p, rnd=np.nanmean(rnd) if rnd else np.nan))
        k = ii+1
        while k < len(b) and b.day.iat[k] == b.day.iat[ii] and b.st_dir.iat[k] == side: k += 1
        busy_until = k
    r = pd.DataFrame(res)
    if r.empty: return None
    r["opt"] = DELTA*r.pts - COST; r["ropt"] = DELTA*r.rnd - COST; r["edge"] = r.opt - r.ropt
    out = {}
    for h, msk in (("H1", r.dt < "2025-12-01"), ("H2", r.dt >= "2025-12-01")):
        x = r[msk]; e = x.edge.dropna()
        out[h] = (len(x), x.opt.mean(), x.ropt.mean(), e.mean()/e.std()*np.sqrt(len(e)) if len(e) > 2 else np.nan, (x.opt > 0).mean())
    return r, out
if __name__ == "__main__":
    rows = []
    for tf in (3, 5, 15):
        for name, kw in (("base", {}), ("ADX>22", {"adx": 22}), ("9:30-14:30", {"window": True}), ("ADX22+window", {"adx": 22, "window": True}),
                         ("no RSI", {"drop": "rsi"}), ("no BB", {"drop": "bb"}), ("break high", {"breakhigh": True})):
            o = run(tf, **kw)
            if o is None: continue
            r, out = o
            s = f"{tf:2d}m {name:13s}"
            for h in ("H1", "H2"):
                n, a, ra, t, w = out[h]; s += f" | {h} n={n:3d} opt={a:5.1f} rnd={ra:5.1f} edge_t={t:5.2f} win={100*w:3.0f}% Rs/lot={a*65:6.0f}"
                rows.append(dict(tf=tf, var=name, half=h, n=n, opt_pts=a, rnd_pts=ra, edge_t=t, win=w))
            print(s, flush=True)
            if tf == 5 and name == "base":
                wins = r.opt[r.opt > 0].mean(); loss = -r.opt[r.opt <= 0].mean()
                print(f"    5m base: win {100*(r.opt>0).mean():.0f}% avg win {wins:.1f} avg loss {loss:.1f} ratio {wins/loss:.2f}")
    pd.DataFrame(rows).to_csv("data/backtests/dd_supercandle.csv", index=False)
