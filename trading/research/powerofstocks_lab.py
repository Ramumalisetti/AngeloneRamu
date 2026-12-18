"""Power of Stocks (Subasish Pani) setups other than the plain 5 EMA (already rejected, ema5_pos/upsurge labs).
Rules: public summaries (TradingView scripts, @niki_poojary thread of his videos) + the common public version where the
video rules were not written down. Same protocol as upsurge labs.
 P1 Inside Candle 15m, top-10 NIFTY stocks: baby candle inside mother; trade break of baby high/low (09:45-14:30), SL = baby
    other side, target 1:2 else 15:10 (no pyramiding). Cost 0.10%. Also on NIFTY 15m (option model).
 P2 IB (initial balance = 09:15-10:15 high/low): first 15m close beyond IB -> enter next open, SL = IB mid, target 1:2 / 15:15.
 P3 Traffic Light: two consecutive opposite-colour 5m candles; break of their combined high/low before the next pair forms,
    SL = other side of the pair, 1:2, 09:30-14:30, one trade at a time.
 P4 "4-5 single-coloured daily candles -> reversal": NIFTY daily 2010-26, after N>=4 same-colour candles, next-day and next
    3-day return in the opposite direction vs all days."""
import glob, os, numpy as np, pandas as pd
from upsurge_strategies_lab import B, report
from upsurge2_lab import stock, tstat
from upsurge3_lab import sim_end, rand_end, days_of
T = lambda s: pd.Timestamp(s).time()
TOP10 = ["RELIANCE","HDFCBANK","ICICIBANK","INFY","TCS","BHARTIARTL","LT","ITC","SBIN","AXISBANK"]
def resample_S(S, tf):
    df = pd.DataFrame({"open": S["o"], "high": S["h"], "low": S["l"], "close": S["c"]}, index=S["dt"])
    b = df.resample(f"{tf}min", offset="15min" if tf in (15, 30, 60) else None).agg({"open":"first","high":"max","low":"min","close":"last"}).dropna()
    b = b[(b.index.time >= T("09:15")) & (b.index.time < T("15:30"))]
    return dict(dt=b.index, o=b.open.values, h=b.high.values, l=b.low.values, c=b.close.values, day=b.index.normalize().values, tm=np.array(b.index.time), n=len(b))
def inside(S, idx_ok=lambda t: T("09:45") <= t <= T("14:30")):
    out = []; i = 2
    while i < S["n"]-1:
        m, bb = i-2, i-1
        if S["day"][m] == S["day"][i] and S["h"][bb] < S["h"][m] and S["l"][bb] > S["l"][m] and idx_ok(S["tm"][i]):
            r = S["h"][bb]-S["l"][bb]
            if S["h"][i] > S["h"][bb] and not S["l"][i] < S["l"][bb]:
                e = max(S["h"][bb], S["o"][i]); out.append((i, 1, e, S["l"][bb], e+2*r)); i += 3; continue
            if S["l"][i] < S["l"][bb] and not S["h"][i] > S["h"][bb]:
                e = min(S["l"][bb], S["o"][i]); out.append((i, -1, e, S["h"][bb], e-2*r)); i += 3; continue
        i += 1
    return out
def ib(S, end="15:15"):
    out = []
    for d, idx in days_of(S).items():
        f = [i for i in idx if S["tm"][i] < T("10:15")]
        if len(f) < 2: continue
        H, L = max(S["h"][i] for i in f), min(S["l"][i] for i in f); mid = (H+L)/2
        for i in idx:
            if S["tm"][i] < T("10:15") or S["tm"][i] > T("14:30") or i+1 >= S["n"] or S["day"][i+1] != d: continue
            if S["c"][i] > H: e = S["o"][i+1]; r = e-mid; out.append((i+1, 1, e, mid, e+2*r)); break
            if S["c"][i] < L: e = S["o"][i+1]; r = mid-e; out.append((i+1, -1, e, mid, e-2*r)); break
    return out
def traffic(S):
    out = []; i = 2; busy = -1
    while i < S["n"]-1:
        a, b = i-2, i-1
        if S["day"][a] == S["day"][i] and T("09:30") <= S["tm"][i] <= T("14:30") and i > busy:
            ga, gb = S["c"][a] > S["o"][a], S["c"][b] > S["o"][b]
            if ga != gb and S["c"][a] != S["o"][a] and S["c"][b] != S["o"][b]:
                H, L = max(S["h"][a], S["h"][b]), min(S["l"][a], S["l"][b])
                if S["h"][i] > H and not S["l"][i] < L: e = max(H, S["o"][i]); out.append((i, 1, e, L, e+2*(e-L))); busy = i+6
                elif S["l"][i] < L and not S["h"][i] > H: e = min(L, S["o"][i]); out.append((i, -1, e, H, e-2*(H-e))); busy = i+6
        i += 1
    return out
def stocks():
    rows = []
    for sym in TOP10:
        S5 = stock(sym); S15 = resample_S(S5, 15)
        for name, S, tr, end in (("P1 Inside candle 15m top-10 stocks", S15, inside(S15), "15:10"), ("P2 IB first-hour breakout stocks", S15, ib(S15), "15:10"),
                                 ("P3 Traffic light 5m top-10 stocks", S5, traffic(S5), "15:10")):
            for j, side, e, sl, tg in tr:
                if side*(e-sl) <= e*0.0005: continue
                r = sim_end(S, j, side, e, sl, tg, end); rows.append(dict(s=name, dt=S["dt"][j], r=r, rnd=rand_end(S, j, side, abs(e-sl)/e, abs(tg-e)/e, end)))
    R = pd.DataFrame(rows)
    for s, g in R.groupby("s"):
        out = f"{s:38s}"
        for h, x in (("Jun25-Feb26", g[g.dt < "2026-03-01"]), ("Mar26-Dec26", g[g.dt >= "2026-03-01"])):
            dd = x.assign(d=x.dt.dt.normalize(), e=x.r-x.rnd).groupby("d").e.mean()
            out += f" | {h} n={len(x):4d} avg={100*x.r.mean():6.3f}% rnd={100*x.rnd.mean():6.3f}% t(day)={tstat(dd):5.2f} win={100*(x.r>0).mean():3.0f}%"
        print(out, flush=True)
def nifty():
    from nifty_double_resistance_lab import load
    m = load().set_index("dt")[["open","high","low","close"]]
    x = pd.read_csv("data/index_intraday/NIFTY_15m.csv"); x["dt"] = pd.to_datetime(x.datetime.str[:19]); x15 = x[x.dt < "2024-11-01"].set_index("dt")[["open","high","low","close"]]
    def conv(b, tr, end): return [(j, s, e, abs(e-sl), abs(tg-e), end) for j, s, e, sl, tg in tr]
    def asS(b): return dict(dt=b.dt, o=b.o, h=b.h, l=b.l, c=b.c, day=b.day, tm=b.tm, n=b.n)
    b5, b15, o15 = B(m, 5), B(m, 15), B(x15, 15)
    report("P1 Inside candle NIFTY 15m", b15, conv(b15, inside(asS(b15)), "15:20"), "2025-12-01")
    report("P1 Inside candle NIFTY 15m 16-24", o15, conv(o15, inside(asS(o15)), "15:20"), "2020-07-01")
    report("P2 IB breakout NIFTY 15m", b15, conv(b15, ib(asS(b15)), "15:15"), "2025-12-01")
    report("P2 IB breakout NIFTY 15m 16-24", o15, conv(o15, ib(asS(o15)), "15:15"), "2020-07-01")
    report("P3 Traffic light NIFTY 5m", b5, conv(b5, traffic(asS(b5)), "15:20"), "2025-12-01")
def daily():
    f = sorted(glob.glob("data/index_daily/NIFTY*"))[0]; d = pd.read_csv(f); d["dt"] = pd.to_datetime(d[d.columns[0]].astype(str).str[:10]); d = d.set_index("dt")
    c, o = d.close, d.open; col = np.sign(c - o); run = col.groupby((col != col.shift()).cumsum()).cumcount()+1
    r1 = c.shift(-1)/c - 1; r3 = c.shift(-3)/c - 1
    for N in (4, 5):
        sig = (run >= N) & (col != 0)
        for h, msk in (("2010-17", d.index < "2018-01-01"), ("2018-26", d.index >= "2018-01-01")):
            s = sig & msk; opp1 = (-col*r1)[s]; opp3 = (-col*r3)[s]
            print(f"P4 NIFTY {N}+ same-colour days {h}: n={s.sum():3d} next-day opposite-move {100*opp1.mean():+.3f}% (all days |avg| {100*r1[msk].mean():+.3f}%) t={tstat(opp1):.2f} | 3-day {100*opp3.mean():+.3f}% t={tstat(opp3):.2f} reversal-rate {100*(opp1>0).mean():.0f}%")
if __name__ == "__main__":
    daily(); stocks(); nifty()
