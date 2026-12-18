"""HOLD with Priyank (Priyank Sharma, SEBI RA INH000017268) setups, rules from his transcripts (14 Dec 2026).
 C1 Candle Range Strategy (1Y0j0-khWJ4 "09:15 entry & 10:15 exit"): range = first 15m candle high/low. On 5m:
    FAKEOUT (his preferred): a 5m candle closes beyond the range, and within the next 2 candles a candle closes back past
    the breakout candle's opposite extreme -> trade back into the range at next open; SL = extreme since breakout;
    target 1:1 (T1) / opposite range side (T2). BREAKOUT: 2 consecutive 5m closes beyond the range -> trade with it,
    SL = first breakout candle's other extreme, 1:1. Setup must appear by 10:15; exit 10:15 (title) and variant 15:15.
 C2 Triple EMA swing (RZwJhb4wnLc) daily: EMA30>50>100 aligned (fresh: aligned now, not aligned 20 days ago), price
    pulls back to touch EMA30 -> buy next open, SL close below EMA100, target 1:2 on (entry-EMA100) risk, max 60 days.
    N500 daily 2015-26, cost 0.3%, random = same stock random day same SL/TG %."""
import glob, os, numpy as np, pandas as pd
from upsurge2_lab import stock, tstat, ema
from upsurge3_lab import sim_end, rand_end, days_of
T = lambda s: pd.Timestamp(s).time()
def crt(S, mode, last="10:15"):
    out = []
    for d, idx in days_of(S).items():
        f = [i for i in idx if S["tm"][i] < T("09:30")]; rest = [i for i in idx if S["tm"][i] >= T("09:30")]
        if len(f) < 3 or len(rest) < 6: continue
        H, L = max(S["h"][i] for i in f), min(S["l"][i] for i in f)
        for k, i in enumerate(rest[:-1]):
            if S["tm"][i] >= T(last): break
            up, dn = S["c"][i] > H, S["c"][i] < L
            if not (up or dn): continue
            side = 1 if up else -1
            if mode == "breakout":
                j = rest[k+1]
                if (side == 1 and S["c"][j] > H) or (side == -1 and S["c"][j] < L):
                    if k+2 < len(rest):
                        e = S["o"][rest[k+2]]; sl = S["l"][i] if side == 1 else S["h"][i]
                        if side*(e-sl) > 0: out.append((rest[k+2], side, e, sl, e+side*(e-sl), None))
                break
            else:  # fakeout
                ext = S["h"][i] if side == 1 else S["l"][i]; done = False
                for m in rest[k+1:k+3]:
                    ext = max(ext, S["h"][m]) if side == 1 else min(ext, S["l"][m])
                    if (side == 1 and S["c"][m] < S["l"][i]) or (side == -1 and S["c"][m] > S["h"][i]):
                        n = rest.index(m)+1
                        if n < len(rest):
                            e = S["o"][rest[n]]; r = abs(ext-e)
                            if r > 0 and -side*(e-ext) > 0:
                                out.append((rest[n], -side, e, ext, e-side*r, L if side == 1 else H))
                        done = True; break
                break
    return out
def stocks():
    rows = []
    for f in sorted(glob.glob("data/stock_5m/*.csv")):
        S = stock(os.path.basename(f)[:-4])
        for mode in ("fakeout", "breakout"):
            for j, side, e, sl, t1, t2 in crt(S, mode):
                for end in ("10:15", "15:10"):
                    for tn, tg in (("1:1", t1), ("range", t2)):
                        if tg is None or side*(tg-e) <= 0: continue
                        r = sim_end(S, j, side, e, sl, tg, end)
                        rows.append(dict(s=f"C1 CRT {mode} tgt {tn} exit {end}", dt=S["dt"][j], r=r, rnd=rand_end(S, j, side, abs(e-sl)/e, abs(tg-e)/e, end)))
    R = pd.DataFrame(rows)
    for s, g in R.groupby("s"):
        out = f"{s:36s}"
        for h, x in (("Jun25-Feb26", g[g.dt < "2026-03-01"]), ("Mar26-Dec26", g[g.dt >= "2026-03-01"])):
            dd = x.assign(d=x.dt.dt.normalize(), e=x.r-x.rnd).groupby("d").e.mean()
            out += f" | {h} n={len(x):4d} avg={100*x.r.mean():6.3f}% rnd={100*x.rnd.mean():6.3f}% t={tstat(dd):5.2f} win={100*(x.r>0).mean():3.0f}%"
        print(out, flush=True)
def nifty():
    from upsurge_strategies_lab import B, report
    from nifty_double_resistance_lab import load
    m = load().set_index("dt")[["open","high","low","close"]]; b5 = B(m, 5)
    S = dict(dt=b5.dt, o=b5.o, h=b5.h, l=b5.l, c=b5.c, day=b5.day, tm=b5.tm, n=b5.n)
    for mode in ("fakeout", "breakout"):
        tr = crt(S, mode)
        for end in ("10:15", "15:20"):
            report(f"C1 NIFTY CRT {mode} 1:1 exit {end}", b5, [(j, s, e, abs(e-sl), abs(t1-e), end) for j, s, e, sl, t1, t2 in tr], "2025-12-01")
            if mode == "fakeout":
                report(f"C1 NIFTY CRT {mode} tgt range exit {end}", b5, [(j, s, e, abs(e-sl), abs(t2-e), end) for j, s, e, sl, t1, t2 in tr if s*(t2-e) > 0], "2025-12-01")
def triple(cost=0.003, rng=np.random.default_rng(3)):
    rows = []
    for f in glob.glob("data/stock_daily_n500/*.csv"):
        d = pd.read_csv(f); d.columns = [c.lower() for c in d.columns]
        dc = [c for c in d.columns if "date" in c or c == "dt" or "time" in c][0]; d["dt"] = pd.to_datetime(d[dc].astype(str).str[:10]); d = d.sort_values("dt").reset_index(drop=True)
        if len(d) < 300: continue
        o, h, l, c = d.open.values, d.high.values, d.low.values, d.close.values
        e30, e50, e100 = ema(c, 30), ema(c, 50), ema(c, 100); al = (e30 > e50) & (e50 > e100)
        def sim(j, sl_ema, tgp):
            e = o[j]; tg = e*(1+tgp)
            for k in range(j, min(j+60, len(c))):
                if h[k] >= tg: return tgp - cost
                if k > j and c[k] < e100[k]: return (o[k+1] if k+1 < len(c) else c[k])/e - 1 - cost
            return c[min(j+59, len(c)-1)]/e - 1 - cost
        busy = 0
        for i in range(120, len(c)-2):
            if i < busy or not al[i] or al[i-20] or l[i] > e30[i] or c[i] < e50[i]: continue
            j = i+1; risk = (o[j]-e100[i])/o[j]
            if risk <= 0.005: continue
            r = sim(j, None, 2*risk); rnd = np.mean([sim(x, None, 2*risk) for x in rng.integers(120, len(c)-61, 5)])
            rows.append(dict(dt=d.dt[j], r=r, rnd=rnd)); busy = j+20
    R = pd.DataFrame(rows)
    for h, x in (("2015-20", R[R.dt < "2021-01-01"]), ("2021-26", R[R.dt >= "2021-01-01"])):
        print(f"C2 Triple EMA 30/50/100 daily {h}: n={len(x)} avg={100*x.r.mean():.2f}% random={100*x.rnd.mean():.2f}% t(vs rnd)={tstat(x.r-x.rnd):.2f} win={100*(x.r>0).mean():.0f}%", flush=True)
if __name__ == "__main__":
    nifty(); stocks(); triple()
