"""Sector rotation on Nifty 500 (industry = NSE list 'Industry', today's membership -> survivorship caveat).
1) Sector momentum: each month-end rank industries by equal-weight 6m (and 3m) return; next-month return of
   top-3 vs bottom-3 vs all industries. Monthly t-stat. Halves 2016-20 / 2021-26.
2) Portfolio: hold equal-weight all stocks of the top-3 industries (monthly, 0.3% on turnover) vs EW all, MOM30.
3) Footprints x sector: Portfolio B 'first 52w cross + accumulation cluster' trades split by whether the stock's
   industry was top-5 by 6m return at the signal month-end; 50-DMA exit returns.
4) Today: industry leaderboard and recent footprints (52w highs, accumulation clusters, last 20 sessions)."""
import numpy as np, pandas as pd
from trading.execution.model_portfolio import Market, N500_DIR
m = Market(N500_DIR)
ind = pd.read_csv("data/news_agent/ind_nifty500list.csv").set_index("Symbol")["Industry"]
C = pd.DataFrame({s: d["close"] for s, d in m.stocks.items()}); O = pd.DataFrame({s: d["open"] for s, d in m.stocks.items()})
sec = ind.reindex(C.columns).fillna("Other")
me = C.groupby(C.index.to_period("M")).tail(1).index
Cm = C.loc[me]; r1 = Cm.pct_change().shift(-1)            # next-month stock return (close to close)
def sec_ret(lb):
    rr = Cm / Cm.shift(lb) - 1
    return rr.T.groupby(sec).mean().T                      # equal-weight industry return
nxt = r1.T.groupby(sec).mean().T
cnt = Cm.notna().T.groupby(sec).sum().T
def half(ix): return np.where(ix < pd.Timestamp("2021-01-01"), "2016-20", "2021-26")
print("=== 1) Sector momentum: next-month industry return by rank (industries with >=5 stocks)")
for lb in (3, 6, 12):
    sr = sec_ret(lb).where(cnt >= 5); rk = sr.rank(axis=1, ascending=False)
    top = nxt.where(rk <= 3).mean(axis=1); bot = nxt.where(rk >= rk.max(axis=1).values[:, None] - 2).mean(axis=1); allm = nxt.where(cnt >= 5).mean(axis=1)
    df = pd.DataFrame({"top": top - allm, "bot": bot - allm}).dropna(); df = df[df.index >= "2016-01-01"]
    for h, g in df.groupby(half(df.index)):
        print(f"  lookback {lb:2d}m {h}: top3 vs all {100*g.top.mean():+.2f}%/mo (t {g.top.mean()/g.top.std()*np.sqrt(len(g)):.1f}) | bottom3 vs all {100*g.bot.mean():+.2f}%/mo (t {g.bot.mean()/g.bot.std()*np.sqrt(len(g)):.1f}) | n={len(g)}")
print("\n=== 2) Portfolio: EW stocks of top-3 industries (6m) monthly, vs EW all and MOM30")
sr = sec_ret(6).where(cnt >= 5); rk = sr.rank(axis=1, ascending=False)
mom = (C.shift(21) / C.shift(252) - 1).loc[me]; mr = mom.rank(axis=1, ascending=False)
def port(w):
    w = w.div(w.sum(axis=1), axis=0).fillna(0); turn = w.diff().abs().sum(axis=1).fillna(1)
    ret = (w * r1.fillna(0)).sum(axis=1) - 0.003 * turn / 2 * 2 * 0.5 * 2   # 0.3% round trip on turnover
    return ret
w_sec = pd.DataFrame(0.0, index=me, columns=C.columns)
for d in me:
    top = rk.loc[d][rk.loc[d] <= 3].index
    w_sec.loc[d] = (sec.isin(top) & Cm.loc[d].notna()).astype(float).values
w_all = Cm.notna().astype(float); w_mom = (mr <= 30).astype(float)
w_comb = ((mr <= 60) & w_sec.astype(bool)).astype(float)
res = pd.DataFrame({"TOP3 SECTORS": port(w_sec), "EW ALL": port(w_all), "MOM30": port(w_mom), "MOM60 in top sectors": port(w_comb)})
res = res[(res.index >= "2016-01-01")].iloc[:-1]
for h, g in res.groupby(half(res.index)):
    cagr = (1 + g).prod() ** (12 / len(g)) - 1; dd = ((1 + g).cumprod() / (1 + g).cumprod().cummax() - 1).min()
    print(f"  {h}: " + " | ".join(f"{c} {100*cagr[c]:.1f}% (DD {100*dd[c]:.0f}%)" for c in g.columns))
yr = res.groupby(res.index.year).apply(lambda g: (1 + g).prod() - 1).mul(100).round(0); print(yr.to_string())
print("\n=== 3) Portfolio B footprint signals: leading vs lagging industry")
rows = []
for s, d in m.stocks.items():
    for day in d.index[d["f52_sig"]]:
        i = d.index.get_loc(day)
        if i + 2 >= len(d) or day < pd.Timestamp("2016-01-01"): continue
        e = d["open"].iat[i+1]; ex = None
        for k in range(i+1, min(i+121, len(d)-1)):
            if d["close"].iat[k] < d["sma50"].iat[k] or k == i+120: ex = d["open"].iat[k+1]; break
        if ex is None: continue
        pm = me[me <= day]
        if not len(pm): continue
        r = rk.loc[pm[-1]].get(sec[s], np.nan)
        rows.append(dict(day=day, sym=s, sec=sec[s], ret=ex/e - 1 - 0.003, srank=r))
t = pd.DataFrame(rows); t["lead"] = np.where(t.srank <= 5, "top-5 industry", np.where(t.srank > 10, "bottom industries", "middle"))
print(t.groupby([half(pd.DatetimeIndex(t.day)), "lead"]).ret.agg(["count", "mean", lambda x: (x > 0).mean()]).rename(columns={"<lambda_0>": "win"}).round(3).to_string())
print("\n=== 4) TODAY: industry leaderboard (EW return, stocks>=5) and footprints last 20 sessions")
last = C.index[-1]; L = pd.DataFrame({"n": C.iloc[-1].notna().groupby(sec).sum()})
for lb, nm in ((21, "1m"), (63, "3m"), (126, "6m")): L[nm] = (100 * (C.iloc[-1] / C.iloc[-1-lb] - 1)).groupby(sec).mean().round(1)
nh = (C > pd.DataFrame({s: d["high"] for s, d in m.stocks.items()}).rolling(252).max().shift(1)).iloc[-20:].any()
clu = pd.DataFrame({s: d["clu_sig"] for s, d in m.stocks.items()}).iloc[-20:].any()
L["52wHigh stocks (20d)"] = nh.groupby(sec).sum(); L["acc-cluster stocks (20d)"] = clu.groupby(sec).sum()
L = L[L.n >= 5].sort_values("6m", ascending=False); print(L.to_string())
top = L.index[:3]
print("\nTop-3 industries now:", list(top))
for g in top:
    names = [s for s in C.columns if sec[s] == g and (nh.get(s, False) or clu.get(s, False))]
    print(f"  {g}: footprints in {names}")
