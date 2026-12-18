"""Zerodha 'Winners' interview rules (2013-16), the only champion traders with concrete public rules.
 M Madan K: NIFTY/BANKNIFTY futures, pivot (fractal 2-left/2-right) high/low breakout, 60m trend filter (60m close vs EMA20),
   stop = last confirmed opposite pivot, trailed to each new pivot, no target, no entries after 15:00, max 3 days.
 P Pawan Arora: 60m trend (close vs 34-EMA on 60m); 15m pullback touches 34-EMA and closes back in trend direction ->
   enter next open, SL 30 pts (BNF 70), target 40 pts (BNF 100), intraday exit 15:15, max 2 entries/day.
Spot used as futures proxy. Cost: (a) old 2 pts/RT, (b) 2026 STT 0.05% sell side + 2 pts. Halves; random = same side,
random bar same time-of-day, same exit logic. Rs per 65 qty (NIFTY) / 30 qty (BANKNIFTY)."""
import numpy as np, pandas as pd
from upsurge2_lab import tstat, ema
T = lambda s: pd.Timestamp(s).time(); RNG = np.random.default_rng(11)
def load15(name):
    x = pd.read_csv(f"data/index_intraday/{name}_15m.csv"); x["dt"] = pd.to_datetime(x.datetime.str[:19]); return x.set_index("dt")[["open","high","low","close"]]
def load1m_nifty(tf):
    from nifty_double_resistance_lab import load
    m = load().set_index("dt")[["open","high","low","close"]]
    b = m.resample(f"{tf}min", offset="15min").agg({"open":"first","high":"max","low":"min","close":"last"}).dropna()
    return b[(b.index.time >= T("09:15")) & (b.index.time < T("15:30"))]
def prep(b):
    o,h,l,c = (b[k].values for k in ("open","high","low","close")); tm = np.array(b.index.time); day = b.index.normalize().values
    hr = b.close.resample("60min", offset="15min").last().dropna(); e20 = pd.Series(ema(hr.values, 20), hr.index); e34h = pd.Series(ema(hr.values, 34), hr.index)
    # last COMPLETED hour value known at each bar
    tr20 = np.sign(hr - e20).shift(1).reindex(b.index, method="ffill").fillna(0).values
    tr34 = np.sign(hr - e34h).shift(1).reindex(b.index, method="ffill").fillna(0).values
    ph = np.full(len(b), np.nan); pl = np.full(len(b), np.nan)   # pivot confirmed at bar i (value from bar i-2)
    for i in range(4, len(b)):
        k = i-2
        if h[k] > max(h[k-2:k]) and h[k] >= max(h[k+1:i+1]): ph[i] = h[k]
        if l[k] < min(l[k-2:k]) and l[k] <= min(l[k+1:i+1]): pl[i] = l[k]
    lph = pd.Series(ph).ffill().values; lpl = pd.Series(pl).ffill().values
    return dict(o=o,h=h,l=l,c=c,tm=tm,day=day,dt=b.index,n=len(b),tr20=tr20,tr34=tr34,ph=ph,pl=pl,lph=lph,lpl=lpl,e34=ema(c,34))
def madan_exit(S, j, side, e, stop):
    days = 0; d0 = S["day"][j]
    for k in range(j, S["n"]):
        if S["day"][k] != S["day"][k-1] and k > j: days += 1
        if (side == 1 and S["l"][k] <= stop) or (side == -1 and S["h"][k] >= stop):
            return side*(min(stop, S["o"][k]) if side == 1 else max(stop, S["o"][k])) - side*e if False else side*((min(stop,S["o"][k]) if side==1 else max(stop,S["o"][k])) - e), k
        if days >= 2 and S["tm"][k] >= T("15:15"): return side*(S["c"][k]-e), k
        if side == 1 and not np.isnan(S["pl"][k]): stop = max(stop, S["pl"][k])
        if side == -1 and not np.isnan(S["ph"][k]): stop = min(stop, S["ph"][k])
    return side*(S["c"][-1]-e), S["n"]-1
def madan(S):
    tr = []; i = 5
    while i < S["n"]-1:
        if S["tm"][i] >= T("15:00") or S["tm"][i] < T("09:30"): i += 1; continue
        for side, lvl, stp in ((1, S["lph"][i-1], S["lpl"][i-1]), (-1, S["lpl"][i-1], S["lph"][i-1])):
            if np.isnan(lvl) or np.isnan(stp) or S["tr20"][i] != side: continue
            if (side == 1 and S["h"][i] > lvl and stp < lvl) or (side == -1 and S["l"][i] < lvl and stp > lvl):
                e = max(lvl, S["o"][i]) if side == 1 else min(lvl, S["o"][i])
                if side*(e-stp) <= 0: continue
                p, k = madan_exit(S, i, side, e, stp); tr.append((i, side, e, stp, p, k)); i = k; break
        i += 1
    return tr
def pawan(S, sl, tg):
    tr = []; cnt = {}
    for i in range(40, S["n"]-1):
        if not (T("09:45") <= S["tm"][i] <= T("14:30")) or S["day"][i+1] != S["day"][i]: continue
        side = S["tr34"][i]; e34 = S["e34"][i]
        if side == 0 or cnt.get(S["day"][i], 0) >= 2: continue
        touch = (S["l"][i] <= e34 and S["c"][i] > e34 and S["c"][i] > S["o"][i]) if side == 1 else (S["h"][i] >= e34 and S["c"][i] < e34 and S["c"][i] < S["o"][i])
        if not touch: continue
        j = i+1; e = S["o"][j]; r = None
        for k in range(j, S["n"]):
            if S["day"][k] != S["day"][j] or S["tm"][k] > T("15:15"): r = side*(S["c"][k-1]-e); break
            if (side == 1 and S["l"][k] <= e-sl) or (side == -1 and S["h"][k] >= e+sl): r = -sl; break
            if (side == 1 and S["h"][k] >= e+tg) or (side == -1 and S["l"][k] <= e-tg): r = tg; break
        if r is None: continue
        tr.append((j, int(side), e, None, r, k)); cnt[S["day"][i]] = cnt.get(S["day"][i], 0)+1
    return tr
def rand_madan(S, j, side):
    idx = np.where(S["tm"] == S["tm"][j])[0]; out = []
    for i in RNG.choice(idx, 8):
        stp = S["lpl"][i-1] if side == 1 else S["lph"][i-1]; e = S["o"][i]
        if np.isnan(stp) or side*(e-stp) <= 0: continue
        out.append(madan_exit(S, i, side, e, stp)[0])
    return np.mean(out) if out else np.nan
def report(name, S, tr, split, qty, rnd=None):
    df = pd.DataFrame([dict(dt=S["dt"][j], pts=p, px=e, rnd=(rnd(S, j, s) if rnd else np.nan)) for j, s, e, sl, p, k in tr])
    if df.empty: print(name, "no trades"); return
    df["old"] = qty*(df.pts-2); df["new"] = qty*(df.pts-2-0.0005*df.px)
    out = f"{name:34s}"
    for h, x in ((f"<{split[:7]}", df[df.dt < split]), (f">={split[:7]}", df[df.dt >= split])):
        yrs = max((x.dt.max()-x.dt.min()).days/365, 0.1)
        out += f" | {h} n={len(x):4d} gross {x.pts.mean():+6.1f}pts rnd {x.rnd.mean():+6.1f} Rs/trade old {x.old.mean():+5.0f} 2026 {x.new.mean():+5.0f} (t {tstat(x.new):4.1f}) Rs/yr {x.new.sum()/yrs:+8.0f}"
    print(out, flush=True)
if __name__ == "__main__":
    for nm, b, sp, q, sl, tg in (("NIFTY 15m 2016-24", load15("NIFTY")[:"2024-10-31"], "2020-07-01", 65, 30, 40),
                                 ("BANKNIFTY 15m 2016-24", load15("BANKNIFTY")[:"2024-10-31"], "2020-07-01", 30, 70, 100),
                                 ("NIFTY 10m Dec24-Dec26", load1m_nifty(10), "2025-12-01", 65, 30, 40)):
        S = prep(b)
        report(f"Madan pivot BO {nm}", S, madan(S), sp, q, rand_madan)
        report(f"Pawan 34EMA {nm}", S, pawan(S, sl, tg), sp, q)
