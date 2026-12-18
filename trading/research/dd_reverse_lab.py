"""DD super-candle REVERSED (user request 14 Dec 2026). Same signals/exits as dd_supercandle_lab.run(base).
A) buy the opposite option (PE when DD says CE): 0.65*(-pts) - 2.5 - theta(0.03/min)
B) SELL the option DD would buy (naked, same exit): -0.65*pts - 2.5 + theta(0.03/min); random = same on random-day trades."""
import numpy as np, pandas as pd
import trading.research.dd_supercandle_lab as L
HOLD = {}
def trade(b, i, side):
    day = b.day.iat[i]; j = i+1
    if j >= len(b) or b.day.iat[j] != day: return None
    e = b.open.iat[j]; k = j; t0 = b.dt.iat[j]
    while k+1 < len(b) and b.day.iat[k+1] == day and b.dt.iat[k].time() < pd.Timestamp("15:20").time():
        if b.st_dir.iat[k] != side: HOLD[b.dt.iat[i]] = (b.dt.iat[k+1]-t0).seconds/60; return side*(b.open.iat[k+1]-e)
        k += 1
    HOLD[b.dt.iat[i]] = (b.dt.iat[k]-t0).seconds/60 + 15; return side*(b.close.iat[k]-e)
L.trade = trade
def show(name, r, split):
    r["hold"] = r.dt.map(HOLD).fillna(30)
    r["A"] = 65*(-0.65*r.pts - 2.5 - 0.03*r.hold); r["B"] = 65*(-0.65*r.pts - 2.5 + 0.03*r.hold)
    r["Bр"] = 65*(-0.65*r.rnd - 2.5 + 0.03*r.hold); r["DD"] = 65*(0.65*r.pts - 2.5 - 0.03*r.hold)
    for h, x in ((f"<{split[:7]}", r[r.dt < split]), (f">={split[:7]}", r[r.dt >= split])):
        e = (x.B - x["Bр"]).dropna(); t = e.mean()/e.std()*np.sqrt(len(e))
        print(f"{name:22s} {h:10s} n={len(x):4d} | DD buy Rs/lot {x.DD.mean():6.0f} | A reverse-buy {x.A.mean():6.0f} | B sell DD option {x.B.mean():6.0f} (random-sell {x['Bр'].mean():5.0f}, t={t:5.2f}) win {100*(x.B>0).mean():.0f}% worst {x.B.min():.0f} | hold {x.hold.mean():.0f}m", flush=True)
r, _ = L.run(5); show("5m Dec24-Dec26", r, "2025-12-01")
x = pd.read_csv("data/index_intraday/NIFTY_15m.csv"); x["dt"] = pd.to_datetime(x.datetime.str[:19])
L.m = x[x.dt < "2024-11-01"].set_index("dt")[["open","high","low","close"]]
r, _ = L.run(15); show("15m 2016-24", r, "2020-07-01")
