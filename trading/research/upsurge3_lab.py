"""Upsurge Club round 3 (14 Dec 2026) — rules read from the video transcripts.
Stocks: 50 NIFTY stocks, 5m Jun25-Dec26 (halves split 2026-03-01), cash, 0.10% round trip, random baseline = same stock,
same clock time, random day, same side & same SL/TG % (10 draws), t on (trade - random).
 R1 Rajesh Jain "9:30 setup" (nlXGU_7xxjA): first 15m candle open == low (gainer) -> buy on break of its high, SL its low,
    hold to 14:00 (mirror: open == high on a loser -> short).
 R2 Chirag Rathod gap-down (MJfv5glD9gU): gap <= -2%, first HOURLY candle closes back inside the hourly lower BB(20,2)
    AND above VWAP -> buy 10:15 open, SL first-hour low, target hourly upper BB, else 15:10 (mirror for gap-up >= +2%).
 R3 Amarlal Bhatia "Breakfast" 9:20 (-7ty8RhYIWc): at 9:20 strongest sector (avg % vs prev close, N500 industry map) ->
    its strongest stock -> buy on break of the 9:15 candle high before 10:00, SL its low, exit 15:10 (mirror weakest).
 R4 Vijay Thakare Open-High (Ri9evL2l3ng): first 5m candle open == high; later 5m close above 20-EMA AND VWAP (before 13:00)
    -> buy next open, SL = lowest low of the last 6 candles, target = first candle high (mirror Open-Low).
NIFTY (ATM option model 0.5 x pts - 2.3 - 0.03/min theta, x65):
 R5 Rajesh Jain 9:15 "Morning Tea" (GAr-2Cw4LIQ, he says it works less on NIFTY): first 1m candle red -> short 9:16 open,
    exit 9:30 (green -> long).
 R6 Himanshu Arora 9/15 EMA scalp (sEquFUMSXC4) 5m: EMA9 crosses EMA15, enter on break of the cross candle, SL its other
    extreme, 1:2."""
import glob, os, numpy as np, pandas as pd
from upsurge2_lab import stock, rand_base, tstat, ema
RNG = np.random.default_rng(5); T = lambda s: pd.Timestamp(s).time()
def sim_end(S, j, side, e, sl, tg, end="15:10"):
    k = j; endt = T(end)
    while True:
        if (side == 1 and S["l"][k] <= sl) or (side == -1 and S["h"][k] >= sl): px = sl; break
        if tg is not None and ((side == 1 and S["h"][k] >= tg) or (side == -1 and S["l"][k] <= tg)): px = tg; break
        if k+1 >= S["n"] or S["day"][k+1] != S["day"][j] or S["tm"][k] >= endt: px = S["c"][k]; break
        k += 1
    return side*(px/e - 1) - 0.001
def rand_end(S, j, side, slp, tgp, end):
    idx = np.where(S["tm"] == S["tm"][j])[0]; out = []
    for i in RNG.choice(idx, min(10, len(idx)), replace=False):
        e = S["o"][i]; out.append(sim_end(S, i, side, e, e*(1-side*slp), None if tgp is None else e*(1+side*tgp), end))
    return np.mean(out)
def days_of(S): return pd.Series(range(S["n"])).groupby(S["day"]).apply(list)
def R1(S, pc):
    out = []
    for d, idx in days_of(S).items():
        f = [i for i in idx if S["tm"][i] < T("09:30")]; p = pc.get(d)
        if len(f) < 3 or p is None: continue
        o0, hi, lo, cl = S["o"][f[0]], max(S["h"][i] for i in f), min(S["l"][i] for i in f), S["c"][f[-1]]
        side = 1 if (lo >= o0*(1-1e-4) and cl > p) else (-1 if (hi <= o0*(1+1e-4) and cl < p) else 0)
        if not side: continue
        for i in idx:
            if S["tm"][i] < T("09:30") or S["tm"][i] > T("13:55"): continue
            if (side == 1 and S["h"][i] > hi) or (side == -1 and S["l"][i] < lo):
                trig = hi if side == 1 else lo; e = max(trig, S["o"][i]) if side == 1 else min(trig, S["o"][i])
                out.append((i, side, e, lo if side == 1 else hi, None, "14:00")); break
    return out
def hourly_bb(S):
    df = pd.DataFrame({"c": S["c"]}, index=S["dt"]); h = df.c.resample("60min", offset="15min").last().dropna()
    h = h[(h.index.time >= T("09:15")) & (h.index.time < T("15:30"))]
    m, sd = h.rolling(20).mean(), h.rolling(20).std(ddof=0)
    return pd.DataFrame({"c": h, "lb": m-2*sd, "ub": m+2*sd, "mid": m})
def R2(S, pc):
    out = []; H = hourly_bb(S)
    for d, idx in days_of(S).items():
        p = pc.get(d); key = pd.Timestamp(d) + pd.Timedelta(hours=9, minutes=15)
        if p is None or key not in H.index or len(idx) < 20: continue
        gap = S["o"][idx[0]]/p - 1; hr = H.loc[key]; prevlb = H.lb.shift(1).get(key)
        first = [i for i in idx if S["tm"][i] < T("10:15")]; nxt = [i for i in idx if S["tm"][i] >= T("10:15")]
        if not nxt or not np.isfinite(hr.lb): continue
        j = nxt[0]; v = S["vwap"][first[-1]]; lo, hi = min(S["l"][i] for i in first), max(S["h"][i] for i in first)
        if gap <= -0.02 and hr.c > hr.lb and hr.c > v: out.append((j, 1, S["o"][j], lo, hr.ub, "15:10"))
        if gap >= 0.02 and hr.c < hr.ub and hr.c < v: out.append((j, -1, S["o"][j], hi, hr.lb, "15:10"))
    return out
def R4(S, pc):
    out = []; e20 = ema(S["c"], 20)
    for d, idx in days_of(S).items():
        f = idx[0]; side = -1 if S["h"][f] <= S["o"][f]*(1+1e-4) else (1 if S["l"][f] >= S["o"][f]*(1-1e-4) else 0)
        if not side: continue
        # Open-High (bearish first candle) -> look for a BUY back toward the open; Open-Low -> SELL back toward the open
        tgt = S["h"][f] if side == -1 else S["l"][f]; trade_side = -side
        for i in idx[2:]:
            if S["tm"][i] > T("13:00") or i+1 >= S["n"] or S["day"][i+1] != S["day"][i]: break
            ok = (S["c"][i] > e20[i] and S["c"][i] > S["vwap"][i]) if trade_side == 1 else (S["c"][i] < e20[i] and S["c"][i] < S["vwap"][i])
            if ok:
                j = i+1; e = S["o"][j]; sl = min(S["l"][max(f, i-5):i+1]) if trade_side == 1 else max(S["h"][max(f, i-5):i+1])
                if (trade_side == 1 and tgt > e and sl < e) or (trade_side == -1 and tgt < e and sl > e):
                    out.append((j, trade_side, e, sl, tgt, "15:10"))
                break
    return out
def run_stocks():
    ind = pd.read_csv("data/news_agent/ind_nifty500list.csv"); sec = dict(zip(ind.iloc[:, 2], ind.iloc[:, 1])) if "Symbol" not in ind.columns else dict(zip(ind.Symbol, ind.Industry))
    rows = []; S_all = {}
    for f in sorted(glob.glob("data/stock_5m/*.csv")):
        sym = os.path.basename(f)[:-4]; S = stock(sym); S_all[sym] = S
        dc = pd.Series(S["c"]).groupby(S["day"]).last(); pc = dict(zip(dc.index[1:], dc.values[:-1])); S["pc"] = pc
        for name, fn in (("R1 Rajesh Jain 9:30 open=low/high", R1), ("R2 Chirag gap-down/up + hourly BB + VWAP", R2), ("R4 Vijay Open-High + 20EMA + VWAP", R4)):
            for j, side, e, sl, tg, end in fn(S, pc):
                if side*(e - sl) <= e*0.0005: continue
                r = sim_end(S, j, side, e, sl, tg, end); slp = abs(e-sl)/e; tgp = None if tg is None else abs(tg-e)/e
                rows.append(dict(s=name, sym=sym, dt=S["dt"][j], r=r, rnd=rand_end(S, j, side, slp, tgp, end)))
    # R3 breakfast: cross-sectional at 9:20
    snap = {}
    for sym, S in S_all.items():
        for d, idx in days_of(S).items():
            p = S["pc"].get(d)
            if p is None or len(idx) < 3 or S["tm"][idx[0]] != T("09:15"): continue
            snap.setdefault(d, []).append((sym, S["c"][idx[0]]/p - 1, idx))
    for d, lst in snap.items():
        df = pd.DataFrame(lst, columns=["sym", "chg", "idx"]); df["sec"] = df.sym.map(sec).fillna("Other")
        g = df.groupby("sec").chg.mean()
        for side, sname in ((1, g.idxmax()), (-1, g.idxmin())):
            x = df[df.sec == sname]; pick = x.loc[x.chg.idxmax() if side == 1 else x.chg.idxmin()]
            if side*pick.chg <= 0: continue
            S = S_all[pick.sym]; idx = pick.idx; f = idx[0]
            for i in idx[1:]:
                if S["tm"][i] >= T("10:00"): break
                if (side == 1 and S["h"][i] > S["h"][f]) or (side == -1 and S["l"][i] < S["l"][f]):
                    trig = S["h"][f] if side == 1 else S["l"][f]; e = max(trig, S["o"][i]) if side == 1 else min(trig, S["o"][i])
                    sl = S["l"][f] if side == 1 else S["h"][f]
                    if side*(e-sl) <= e*0.0005: break
                    r = sim_end(S, i, side, e, sl, None, "15:10")
                    rows.append(dict(s="R3 Amarlal Breakfast 9:20 sector leader", sym=pick.sym, dt=S["dt"][i], r=r, rnd=rand_end(S, i, side, abs(e-sl)/e, None, "15:10"))); break
    R = pd.DataFrame(rows)
    for s, g in R.groupby("s"):
        out = f"{s:42s}"
        for h, x in (("Jun25-Feb26", g[g.dt < "2026-03-01"]), ("Mar26-Dec26", g[g.dt >= "2026-03-01"])):
            dd = x.assign(d=x.dt.dt.normalize(), e=x.r-x.rnd).groupby("d").e.mean()
            out += f" | {h} n={len(x):5d} avg={100*x.r.mean():6.3f}% rnd={100*x.rnd.mean():6.3f}% t(day)={tstat(dd):5.2f} win={100*(x.r>0).mean():3.0f}%"
        print(out, flush=True)
    R.to_csv("data/backtests/upsurge3_stocks.csv", index=False)
def run_nifty():
    from upsurge_strategies_lab import B, report
    from nifty_double_resistance_lab import load
    m = load().set_index("dt")[["open","high","low","close"]]
    b1, b5 = B(m, 1), B(m, 5)
    tr = []
    for d, idx in b1.days.items():
        if b1.tm[idx[0]] != T("09:15") or len(idx) < 20: continue
        f = idx[0]; side = -1 if b1.c[f] < b1.o[f] else (1 if b1.c[f] > b1.o[f] else 0)
        if side: tr.append((f+1, side, b1.o[f+1], 10**6, 0, "09:29"))   # no stop, exit 9:30
    report("R5 Morning Tea NIFTY 1m 9:16-9:30", b1, tr, "2025-12-01")
    e9, e15 = ema(b5.c, 9), ema(b5.c, 15); tr = []
    for i in range(20, b5.n-1):
        if b5.day[i+1] != b5.day[i] or not (T("09:30") <= b5.tm[i] <= T("14:30")): continue
        if e9[i] > e15[i] and e9[i-1] <= e15[i-1] and b5.h[i+1] > b5.h[i]: r = b5.h[i]-b5.l[i]; tr.append((i+1, 1, b5.h[i], r, 2*r, "15:20"))
        if e9[i] < e15[i] and e9[i-1] >= e15[i-1] and b5.l[i+1] < b5.l[i]: r = b5.h[i]-b5.l[i]; tr.append((i+1, -1, b5.l[i], r, 2*r, "15:20"))
    report("R6 9/15 EMA scalp NIFTY 5m 1:2", b5, tr, "2025-12-01")
if __name__ == "__main__":
    run_stocks(); run_nifty()
