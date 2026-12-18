"""NIFTY weekly calendar (sell near-week ATM, buy next-week same strike) with 'Edge %' filter,
on REAL NSE bhavcopy daily closes (data/nse_optidx). Hold to near expiry (settle near leg at intrinsic,
next leg at its close that day). Optional stop: loss >= 50% of debit at a daily close.
Edge = (Near/Next)/sqrt(nearDTE/nextDTE) - 1 (calendar days). Lot 65."""
import glob, numpy as np, pandas as pd
d = pd.concat(pd.read_csv(p) for p in glob.glob("data/nse_optidx/nifty_*.csv"))
d["date"] = pd.to_datetime(d.date); d["expiry"] = pd.to_datetime(d.expiry)
vix = pd.read_csv("data/index_daily/INDIAVIX_1D.csv"); vix["date"] = pd.to_datetime(vix.datetime.str[:10]); vix = vix.set_index("date").close
px = d.set_index(["date", "expiry", "strike", "type"]).close
und = d.groupby("date").und.first()
dates = sorted(d.date.unique()); LOT = 65
rows = []
for t in dates:
    ex = sorted(d.loc[d.date == t, "expiry"].unique())
    if len(ex) < 2: continue
    ne, nx = ex
    ndte, xdte = (ne - t).days, (nx - t).days
    if ndte < 1: continue
    s = und[t]; k = round(s / 50) * 50
    for typ in ("CE", "PE"):
        try: a, b = px[(t, ne, k, typ)], px[(t, nx, k, typ)]
        except KeyError: continue
        if a <= 0.5 or b <= a: continue
        edge = (a / b) / np.sqrt(ndte / xdte) - 1
        # path to near expiry
        path = [x for x in dates if t < x <= ne]
        if not path or path[-1] != ne: continue
        debit = b - a; stop_pnl = None
        for x in path:
            try:
                nb = px[(x, nx, k, typ)]
                na = max(0, (und[x] - k) if typ == "CE" else (k - und[x])) if x == ne else px[(x, ne, k, typ)]
            except KeyError: continue
            pnl = (nb - na) - debit
            if stop_pnl is None and x != ne and pnl <= -0.5 * debit: stop_pnl = pnl
        rows.append(dict(date=t, typ=typ, ndte=ndte, edge=edge, debit=debit, pnl=pnl,
                         pnl_stop=stop_pnl if stop_pnl is not None else pnl, vix=vix.get(t, np.nan),
                         move=abs(und[ne] / s - 1) * 100))
r = pd.DataFrame(rows)
r.to_csv("data/backtests/calendar_edge_trades.csv", index=False)
def rep(x, lab):
    if len(x) < 5: print(f"{lab:38s} n={len(x)}"); return
    for c, cost in (("pnl", 0), ("pnl", 4), ("pnl_stop", 4)):
        v = x[c] - cost
        print(f"{lab:38s} {c:8s} cost{cost} n={len(v):4d} avg={v.mean():6.1f}pt Rs{v.mean()*LOT:7.0f}/lot win={100*(v>0).mean():3.0f}% t={v.mean()/v.std()*np.sqrt(len(v)):5.2f}", end="")
        print(" | H1 %.1f H2 %.1f" % (v[x.date < "2025-12-01"].mean(), v[x.date >= "2025-12-01"].mean()))
# one entry per week: the day right after previous expiry (max near DTE), CE+PE averaged as straddle-calendar? keep both
wk = r[r.groupby(r.date.map(lambda z: z))["ndte"].transform("max") == r.ndte]
first = r.loc[r.groupby([r.ndte.ne(0), r.date.dt.isocalendar().week.astype(str) + r.date.dt.year.astype(str), "typ"]).ndte.idxmax()]
for name, x in (("ALL entries", r), ("weekly first entry", first)):
    print("====", name)
    rep(x, "all")
    rep(x[x.edge > 0.10], "edge>+10%")
    rep(x[(x.edge > 0.10) & (x.vix < 20)], "edge>+10% & VIX<20")
    rep(x[x.edge.abs() <= 0.10], "|edge|<=10% (skip zone)")
    rep(x[x.edge < -0.10], "edge<-10% (calendar side)")
    x = x.assign(q=pd.qcut(x.edge, 5, labels=False, duplicates="drop"))
    print(x.groupby("q").agg(edge_lo=("edge", "min"), edge_hi=("edge", "max"), n=("pnl", "size"), pnl=("pnl", "mean")).round(3).to_string())
# reverse calendar = negative of calendar pnl (buy near, sell next)
rv = first[first.edge < -0.10]; print("REVERSE calendar edge<-10%: n", len(rv), "avg gross", round(-rv.pnl.mean(), 1), "pts, net(4pt)", round(-rv.pnl.mean() - 4, 1))
print("edge distribution weekly-first:", first.edge.describe().round(3).to_dict())
