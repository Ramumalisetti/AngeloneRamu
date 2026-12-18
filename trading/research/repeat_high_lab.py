"""'Glenmark / Navin / SAI Life / Cyient' type: stocks that keep making 52-week highs.
Signal: today a 52w-high close AND >= K such closes in last 20 sessions (persistent leader). Buy next open,
exit next open after close < 50-DMA or 120 sessions; 0.3% round trip. One open trade per stock at a time.
Baseline A: same entry day, random N500 stock, same holding days (20 draws). Baseline B: same day, random stock
that is ALSO above its 200-DMA (trend state). Halves 2016-20 / 2021-26. Robustness: listed by 2015 + liquid >= 25cr."""
import numpy as np, pandas as pd
from trading.execution.model_portfolio import Market, N500_DIR
m = Market(N500_DIR); rng = np.random.default_rng(5)
C = pd.DataFrame({s: d["close"] for s, d in m.stocks.items()}); O = pd.DataFrame({s: d["open"] for s, d in m.stocks.items()})
H = pd.DataFrame({s: d["high"] for s, d in m.stocks.items()}); V = pd.DataFrame({s: d["volume"] for s, d in m.stocks.items()})
idx = C.index; sma50 = C.rolling(50).mean(); sma200 = C.rolling(200).mean()
nh = C > H.rolling(252).max().shift(1); cnt20 = nh.rolling(20).sum()
tv = (C*V).rolling(50).mean()/1e7; old = C.loc[:"2015-01-31"].notna().any()
mom = C.shift(21)/C.shift(252) - 1; mrank = mom.rank(axis=1, ascending=False)
def hold_ret(s, i):
    """enter open i+1; exit next open after first close<50DMA (from i+1) or 120 sessions"""
    if i+1 >= len(idx) or np.isnan(O[s].iat[i+1]): return None
    e = O[s].iat[i+1]; c = C[s].values; ma = sma50[s].values
    for k in range(i+1, min(i+121, len(idx)-1)):
        if c[k] < ma[k] or k == i+120:
            x = O[s].iat[k+1]; return (x/e - 1 - 0.003, k-i) if not np.isnan(x) else None
    return None
def run(K, filt=None):
    sig = nh & (cnt20 >= K)
    if filt == "old_liq": sig &= (tv >= 25) & old.reindex(sig.columns).values
    rows = []; busy = {}
    for i in range(260, len(idx)-2):
        day = idx[i]
        for s in sig.columns[sig.iloc[i].values]:
            if busy.get(s, -1) >= i: continue
            r = hold_ret(s, i)
            if r is None: continue
            ret, n = r; busy[s] = i+n
            pool = C.columns[C.iloc[i].notna().values]; trend = pool[(C.iloc[i][pool] > sma200.iloc[i][pool]).values]
            def rnd(p):
                out = []
                for q in rng.choice(p, 20):
                    e = O[q].iat[i+1] if i+1 < len(idx) else np.nan; x = O[q].iat[min(i+1+n, len(idx)-1)]
                    if not (np.isnan(e) or np.isnan(x)): out.append(x/e - 1 - 0.003)
                return np.mean(out) if out else np.nan
            rows.append(dict(day=day, sym=s, ret=ret, n=n, rA=rnd(pool), rB=rnd(trend), mrank=mrank[s].iat[i]))
    return pd.DataFrame(rows)
if __name__ == "__main__":
    for s in ("GLENMARK", "NAVINFLUOR", "SAILIFE", "CYIENT"):
        r = mrank[s].dropna().iloc[-1] if s in mrank else None
        me = mrank[s].groupby(mrank.index.to_period("M")).last().iloc[-6:]
        print(f"{s:11s} momentum rank month-ends: {dict((str(k), None if pd.isna(v) else int(v)) for k, v in me.items())}")
    out = []
    for K, filt in ((1, None), (3, None), (5, None), (3, "old_liq"), (5, "old_liq")):
        t = run(K, filt); t["eA"] = t.ret - t.rA; t["eB"] = t.ret - t.rB
        t["m"] = t.day.dt.to_period("M")
        for h, msk in (("2016-20", t.day < "2021-01-01"), ("2021-26", t.day >= "2021-01-01")):
            x = t[msk]; g = x.groupby("m")[["eA", "eB"]].mean()
            tA = g.eA.mean()/g.eA.std()*np.sqrt(len(g)); tB = g.eB.mean()/g.eB.std()*np.sqrt(len(g))
            print(f"K>={K} {filt or 'all':7s} {h}: n={len(x):5d} avg={100*x.ret.mean():5.2f}% hold={x.n.mean():4.0f}d win={100*(x.ret>0).mean():3.0f}% "
                  f"| vs random {100*x.eA.mean():+5.2f}% (t {tA:4.1f}) | vs trend-random {100*x.eB.mean():+5.2f}% (t {tB:4.1f}) | in MOM30 {100*(x.mrank<=30).mean():.0f}%", flush=True)
            out.append(dict(K=K, filt=filt, half=h, n=len(x), avg=x.ret.mean(), eA=x.eA.mean(), tA=tA, eB=x.eB.mean(), tB=tB))
        yr = t.groupby(t.day.dt.year).eB.mean().mul(100).round(1).to_dict(); print("   by year vs trend-random:", yr)
    pd.DataFrame(out).to_csv("data/backtests/repeat_high.csv", index=False)
