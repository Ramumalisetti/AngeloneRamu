"""Upsurge Club round 2 (Dec 2026). Rules from video descriptions + standard public versions.
A) Stocks intraday, 50 NIFTY stocks 5m Jun25-Dec26 (halves split 2026-03-01), cash, cost 0.10% round trip.
   Mukul Choudhary VWAP+10EMA pullback + engulfing (1:2); Raj Arora 9:15-9:25 range break with Heikin-Ashi (1:2);
   Rashed Kazi first-15m momentum (>=3% first candle, break of its high, trail 9EMA 5m).
   Random baseline: same stock, same clock time, random day, same side & same SL/TG %.
B) NIFTY options model (0.5 delta, 2.3 pt cost, theta 0.03/min): Supertrend+EMA+BB scalping (Rajesh Pandey), 34EMA+Heikin-Ashi (Animesh).
C) Daily N500: Rashed Kazi monthly 9-MA bottom reversal; Chirag RSI-60 momentum. Baseline: random stock-month / stock-day, same hold.
D) Sanjay Kathuria monthly short strangle on 7 large caps with REAL NSE stock option bhavcopy 2019-26."""
import glob, os, numpy as np, pandas as pd
RNG = np.random.default_rng(7); T = lambda s: pd.Timestamp(s).time()
def ema(x, n): return pd.Series(x).ewm(span=n, adjust=False).mean().values
def tstat(e): e = pd.Series(e).dropna(); return e.mean()/e.std()*np.sqrt(len(e)) if len(e) > 2 else np.nan
# ---------------------------------------------------------------- A) stocks intraday
def stock(sym):
    d = pd.read_csv(f"data/stock_5m/{sym}.csv"); d["dt"] = pd.to_datetime(d.datetime.str[:19]); d = d.set_index("dt")
    d = d[(d.index.time >= T("09:15")) & (d.index.time < T("15:30"))]
    o, h, l, c, v = (d[k].values.astype(float) for k in ("open","high","low","close","volume"))
    day = d.index.normalize().values; tm = np.array(d.index.time)
    tp = (h+l+c)/3; g = pd.Series(day)
    vwap = (pd.Series(tp*v).groupby(g).cumsum()/pd.Series(v).groupby(g).cumsum().replace(0, np.nan)).values
    hac = (o+h+l+c)/4; hao = np.empty_like(o); hao[0] = (o[0]+c[0])/2
    for i in range(1, len(o)): hao[i] = (hao[i-1]+hac[i-1])/2
    return dict(dt=d.index, o=o, h=h, l=l, c=c, day=day, tm=tm, vwap=vwap, e10=ema(c, 10), e9=ema(c, 9), hao=hao, hac=hac,
                hah=np.maximum(h, np.maximum(hao, hac)), hal=np.minimum(l, np.minimum(hao, hac)), n=len(o))
def sim(S, j, side, e, sl, tg, trail=False):
    k = j
    while True:
        if (side == 1 and S["l"][k] <= sl) or (side == -1 and S["h"][k] >= sl): px = sl; break
        if tg is not None and ((side == 1 and S["h"][k] >= tg) or (side == -1 and S["l"][k] <= tg)): px = tg; break
        if trail and k > j and ((side == 1 and S["c"][k] < S["e9"][k]) or (side == -1 and S["c"][k] > S["e9"][k])) and k+1 < S["n"] and S["day"][k+1] == S["day"][j]:
            px = S["o"][k+1]; break
        if k+1 >= S["n"] or S["day"][k+1] != S["day"][j] or S["tm"][k] >= T("15:10"): px = S["c"][k]; break
        k += 1
    return side*(px/e - 1) - 0.001
def rand_base(S, j, side, slp, tgp, trail):
    idx = np.where(S["tm"] == S["tm"][j])[0]; out = []
    for i in RNG.choice(idx, min(10, len(idx)), replace=False):
        e = S["o"][i]; out.append(sim(S, i, side, e, e*(1-side*slp), None if tgp is None else e*(1+side*tgp), trail))
    return np.mean(out)
def mukul(S):
    tr = []; last = None
    for i in range(2, S["n"]-1):
        if S["day"][i+1] != S["day"][i] or not (T("09:45") <= S["tm"][i] <= T("14:30")) or last == S["day"][i]: continue
        o, c, h, l, p = S["o"], S["c"], S["h"], S["l"], i-1
        bull = c[p] < o[p] and c[i] > o[i] and c[i] >= o[p] and o[i] <= c[p]
        bear = c[p] > o[p] and c[i] < o[i] and c[i] <= o[p] and o[i] >= c[p]
        if bull and c[i] > S["vwap"][i] and S["e10"][i] > S["vwap"][i] and min(l[p], l[i]) <= S["e10"][i]:
            sl = min(l[p], l[i]); tr.append((i+1, 1, sl, 2)); last = S["day"][i]
        elif bear and c[i] < S["vwap"][i] and S["e10"][i] < S["vwap"][i] and max(h[p], h[i]) >= S["e10"][i]:
            sl = max(h[p], h[i]); tr.append((i+1, -1, sl, 2)); last = S["day"][i]
    return tr
def raj(S):
    tr = []; days = pd.Series(range(S["n"])).groupby(S["day"]).apply(list)
    for d, idx in days.items():
        rng = [i for i in idx if S["tm"][i] < T("09:25")]
        if len(rng) < 2: continue
        H, L = max(S["h"][i] for i in rng), min(S["l"][i] for i in rng)
        for i in idx:
            if S["tm"][i] < T("09:25") or S["tm"][i] > T("11:30") or i+1 >= S["n"] or S["day"][i+1] != d: continue
            green_nowick = S["hac"][i] > S["hao"][i] and S["hal"][i] >= min(S["hao"][i], S["hac"][i]) - 1e-9
            red_nowick = S["hac"][i] < S["hao"][i] and S["hah"][i] <= max(S["hao"][i], S["hac"][i]) + 1e-9
            if S["c"][i] > H and green_nowick: tr.append((i+1, 1, L, 2)); break
            if S["c"][i] < L and red_nowick: tr.append((i+1, -1, H, 2)); break
    return tr
def kazi(S, prevclose):
    tr = []; days = pd.Series(range(S["n"])).groupby(S["day"]).apply(list)
    for d, idx in days.items():
        f = [i for i in idx if S["tm"][i] < T("09:30")]; pc = prevclose.get(d)
        if len(f) < 3 or pc is None: continue
        hi, lo, cl = max(S["h"][i] for i in f), min(S["l"][i] for i in f), S["c"][f[-1]]
        for side, ok in ((1, cl/pc - 1 >= 0.03), (-1, cl/pc - 1 <= -0.03)):
            if not ok: continue
            for i in idx:
                if S["tm"][i] < T("09:30") or S["tm"][i] > T("09:44"): continue
                if (side == 1 and S["h"][i] > hi) or (side == -1 and S["l"][i] < lo):
                    tr.append((i, side, lo if side == 1 else hi, None, hi if side == 1 else lo)); break
    return tr
def run_stocks():
    rows = []
    for f in sorted(glob.glob("data/stock_5m/*.csv")):
        sym = os.path.basename(f)[:-4]; S = stock(sym)
        dc = pd.Series(S["c"]).groupby(S["day"]).last(); prevclose = dict(zip(dc.index[1:], dc.values[:-1]))
        for name, trades in (("Mukul VWAP+10EMA engulf 1:2", mukul(S)), ("Raj Arora 9:25 range+HA 1:2", raj(S))):
            for j, side, sl, rr in trades:
                e = S["o"][j]; risk = side*(e - sl)
                if risk <= e*0.001: continue
                r = sim(S, j, side, e, sl, e + side*rr*risk)
                rows.append(dict(s=name, sym=sym, dt=S["dt"][j], r=r, rnd=rand_base(S, j, side, risk/e, rr*risk/e, False)))
        for j, side, sl, _, trig in kazi(S, prevclose):
            e = max(trig, S["o"][j]) if side == 1 else min(trig, S["o"][j]); risk = side*(e - sl)
            if risk <= 0: continue
            r = sim(S, j, side, e, sl, None, trail=True)
            rows.append(dict(s="Rashed Kazi first-15m >=3% + 9EMA trail", sym=sym, dt=S["dt"][j], r=r, rnd=rand_base(S, j, side, risk/e, None, True)))
    R = pd.DataFrame(rows)
    for s, g in R.groupby("s"):
        out = f"{s:42s}"
        for h, x in (("Jun25-Feb26", g[g.dt < "2026-03-01"]), ("Mar26-Dec26", g[g.dt >= "2026-03-01"])):
            out += f" | {h} n={len(x):5d} avg={100*x.r.mean():6.3f}% rnd={100*x.rnd.mean():6.3f}% t={tstat(x.r-x.rnd):5.2f} win={100*(x.r>0).mean():3.0f}%"
        print(out, flush=True)
    R.to_csv("data/backtests/upsurge2_stocks.csv", index=False)
# ---------------------------------------------------------------- B) NIFTY
def run_nifty():
    from trading.research.upsurge_strategies_lab import B, report, DELTA
    from trading.research.nifty_double_resistance_lab import load
    m = load().set_index("dt")[["open","high","low","close"]]
    x = pd.read_csv("data/index_intraday/NIFTY_15m.csv"); x["dt"] = pd.to_datetime(x.datetime.str[:19]); x15 = x[x.dt < "2024-11-01"].set_index("dt")[["open","high","low","close"]]
    def st_dir(b, n=10, mult=3):
        h, l, c = (pd.Series(v) for v in (b.h, b.l, b.c)); pc = c.shift()
        atr = pd.concat([h-l, (h-pc).abs(), (l-pc).abs()], axis=1).max(axis=1).ewm(alpha=1/n, adjust=False).mean().values
        hl2 = (b.h+b.l)/2; up, dn = hl2-mult*atr, hl2+mult*atr; d = np.ones(b.n); fu, fd = up.copy(), dn.copy()
        for i in range(1, b.n):
            fu[i] = max(up[i], fu[i-1]) if b.c[i-1] > fu[i-1] else up[i]; fd[i] = min(dn[i], fd[i-1]) if b.c[i-1] < fd[i-1] else dn[i]
            d[i] = 1 if b.c[i] > fd[i-1] else (-1 if b.c[i] < fu[i-1] else d[i-1])
        return d, atr
    def scalp(b):   # ST up + close>EMA20 + close crosses above BB mid -> CE ; SL 1 ATR, target 1.5 ATR (scalp)
        d, atr = st_dir(b); e20 = ema(b.c, 20); mid = pd.Series(b.c).rolling(20).mean().values; tr = []; last = -5
        for i in range(25, b.n-1):
            if b.day[i+1] != b.day[i] or not (T("09:30") <= b.tm[i] <= T("14:45")) or i - last < 3: continue
            if d[i] == 1 and b.c[i] > e20[i] and b.c[i] > mid[i] and b.c[i-1] <= mid[i-1]: tr.append((i+1, 1, b.o[i+1], atr[i], 1.5*atr[i], "15:20")); last = i
            if d[i] == -1 and b.c[i] < e20[i] and b.c[i] < mid[i] and b.c[i-1] >= mid[i-1]: tr.append((i+1, -1, b.o[i+1], atr[i], 1.5*atr[i], "15:20")); last = i
        return tr
    def ha34(b):    # Heikin-Ashi close crosses EMA34 with HA colour confirmation; SL signal HA low/high, target 1:2
        hac = (b.o+b.h+b.l+b.c)/4; hao = np.empty(b.n); hao[0] = b.o[0]
        for i in range(1, b.n): hao[i] = (hao[i-1]+hac[i-1])/2
        e = ema(b.c, 34); tr = []
        for i in range(35, b.n-1):
            if b.day[i+1] != b.day[i] or not (T("09:30") <= b.tm[i] <= T("14:45")): continue
            if hac[i] > e[i] and hac[i-1] <= e[i-1] and hac[i] > hao[i]: r = b.o[i+1]-min(b.l[i], hao[i]); tr.append((i+1, 1, b.o[i+1], r, 2*r, "15:20"))
            if hac[i] < e[i] and hac[i-1] >= e[i-1] and hac[i] < hao[i]: r = max(b.h[i], hao[i])-b.o[i+1]; tr.append((i+1, -1, b.o[i+1], r, 2*r, "15:20"))
        return tr
    b3, b5, o15 = B(m, 3), B(m, 5), B(x15, 15)
    report("ST+EMA+BB scalp 3m", b3, scalp(b3), "2025-12-01"); report("ST+EMA+BB scalp 5m", b5, scalp(b5), "2025-12-01")
    report("ST+EMA+BB 15m 2016-24", o15, scalp(o15), "2020-07-01")
    report("34EMA+Heikin-Ashi 5m 1:2", b5, ha34(b5), "2025-12-01"); report("34EMA+HA 15m 2016-24 1:2", o15, ha34(o15), "2020-07-01")
# ---------------------------------------------------------------- C) daily N500
def run_daily():
    rows_k, rows_c = [], []; allm = []
    files = sorted(glob.glob("data/stock_daily_n500/*.csv"))
    for f in files:
        d = pd.read_csv(f); d["dt"] = pd.to_datetime(d.datetime.str[:10]); d = d.set_index("dt"); c = d.close
        if len(d) < 800: continue
        mo = d.resample("ME").agg({"open":"first","close":"last","high":"max"}).dropna(); ma9 = mo.close.rolling(9).mean()
        hi36 = mo.high.rolling(36, min_periods=24).max(); above = mo.close > ma9
        mret = mo.open.shift(-1)  # buy next month open
        for i in range(36, len(mo)-1):
            if above.iloc[i] and not above.iloc[i-12:i].any() and mo.close.iloc[i] <= 0.5*hi36.iloc[i]:
                e = mo.open.iloc[i+1]; k = i+1
                while k < len(mo)-1 and mo.close.iloc[k] >= ma9.iloc[k] and k-i < 36: k += 1
                rows_k.append(dict(dt=mo.index[i], sym=f, r=mo.open.iloc[k+1]/e-1-0.006 if k+1 < len(mo) else mo.close.iloc[k]/e-1-0.006, hold=k+1-(i+1)))
        allm.append(mo.open)
        # Chirag RSI-60 momentum
        dlt = c.diff(); rs = dlt.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()/(-dlt.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
        rsi = (100-100/(1+rs)).values; sma50 = c.rolling(50).mean().values; o = d.open.values; cv = c.values; i = 60
        while i < len(d)-2:
            if rsi[i] > 60 and rsi[i-1] <= 60 and cv[i] > sma50[i]:
                k = i+1
                while k < len(d)-1 and rsi[k] >= 40 and k-i < 60: k += 1
                rows_c.append(dict(dt=d.index[i], r=o[min(k+1, len(d)-1)]/o[i+1]-1-0.006, hold=k-i,
                                   rnd=np.mean([o[min(q+k-i+1, len(d)-1)]/o[q+1]-1-0.006 for q in RNG.integers(60, len(d)-2, 5)]))); i = k
            i += 1
    P = pd.concat(allm, axis=1)
    K = pd.DataFrame(rows_k)
    if len(K):
        K["rnd"] = [np.nanmean([ (P.iloc[min(q+h, len(P)-1)]/P.iloc[q]-1).sample(1, random_state=int(q)).iloc[0]-0.006 for q in RNG.integers(36, len(P)-2, 5)]) for h in K.hold]
    for nm, X in (("Rashed Kazi monthly 9MA bottom reversal", K), ("Chirag RSI-60 momentum (daily)", pd.DataFrame(rows_c))):
        out = f"{nm:42s}"
        for h, x in (("2016-20", X[X.dt < "2021-01-01"]), ("2021-26", X[X.dt >= "2021-01-01"])):
            out += f" | {h} n={len(x):5d} avg={100*x.r.mean():6.2f}% rnd={100*x.rnd.mean():6.2f}% t={tstat(x.r-x.rnd):5.2f} win={100*(x.r>0).mean():3.0f}% hold={x.hold.mean():.0f}"
        print(out, flush=True)
# ---------------------------------------------------------------- D) Sanjay Kathuria strangles
def run_strangle():
    syms = ["TCS","RELIANCE","HINDUNILVR","ULTRACEMCO","ITC","ASIANPAINT","GRASIM"]
    O = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("data/nse_optstk/optstk_*.csv"))]); O = O[O.symbol.isin(syms)]
    O["px"] = np.where(O.contracts > 0, O.close, O.settle)
    out = []
    for w in (0.05, 0.08):
        for sym, g in O.groupby("symbol"):
            exps = sorted(g.expiry.unique()); dates = sorted(g.date.unique())
            for pe, ex in zip(exps[:-1], exps[1:]):
                ent = [d for d in dates if d > pe][:1]
                if not ent: continue
                x = g[(g.date == ent[0]) & (g.expiry == ex)]
                if x.empty: continue
                F = x.fut_close.iloc[0]; ce = x[(x.opt == "CE") & (x.strike >= F*(1+w))].sort_values("strike").head(1); pe_ = x[(x.opt == "PE") & (x.strike <= F*(1-w))].sort_values("strike").tail(1)
                last = g[(g.expiry == ex) & (g.date <= ex)]
                if ce.empty or pe_.empty or last.empty: continue
                S = last[last.date == last.date.max()].fut_close.iloc[0]; K1, K2 = ce.strike.iloc[0], pe_.strike.iloc[0]
                credit = ce.px.iloc[0] + pe_.px.iloc[0]; pay = max(S-K1, 0) + max(K2-S, 0)
                cost = 0.004*credit*2 + 0.002*F*0 + 0.0005*F  # spread/slippage ~0.4% x2 legs of credit + 0.05% of notional (brokerage, STT on exercise)
                out.append(dict(w=w, sym=sym, dt=ent[0], pnl_pct=100*(credit - pay - cost)/F, credit_pct=100*credit/F, loss=pay > credit))
    R = pd.DataFrame(out)
    for w, g in R.groupby("w"):
        s = f"Sanjay strangle +-{int(100*w)}% (7 large caps)"
        for h, x in (("2019-22", g[g.dt < "2023-01-01"]), ("2023-26", g[g.dt >= "2023-01-01"])):
            s += f" | {h} n={len(x)} avg/month={x.pnl_pct.mean():.2f}% of notional (~{5*x.pnl_pct.mean():.1f}% on 20% margin) win={100*(x.pnl_pct>0).mean():.0f}% worst={x.pnl_pct.min():.1f}% t={tstat(x.pnl_pct):.2f}"
        print(s, flush=True)
    R.to_csv("data/backtests/upsurge2_strangle.csv", index=False)
if __name__ == "__main__":
    run_strangle(); run_daily(); run_stocks(); run_nifty()
