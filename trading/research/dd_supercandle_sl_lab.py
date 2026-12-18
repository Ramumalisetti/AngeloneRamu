"""DD super-candle (5m, and 15m 2016-24) with stop-loss / target variants. Intrabar stop/target checked on bar high/low
(stop first if both hit = conservative). Option P&L = 0.65 x spot - 2.5 pt - theta (0.03 pt per minute held, estimate)."""
import numpy as np, pandas as pd
import trading.research.dd_supercandle_lab as L
THETA = 0.03
def make_trade(sl, tg, trail):
    def trade(b, i, side):
        day = b.day.iat[i]; j = i+1
        if j >= len(b) or b.day.iat[j] != day: return None
        e = b.open.iat[j]; k = j; best = e
        while True:
            hi, lo = b.high.iat[k], b.low.iat[k]
            stop = (best - sl if side == 1 else best + sl) if (sl and trail) else ((e - sl if side == 1 else e + sl) if sl else None)
            if stop is not None and ((side == 1 and lo <= stop) or (side == -1 and hi >= stop)):
                px = stop; break
            if tg and ((side == 1 and hi >= e + tg) or (side == -1 and lo <= e - tg)):
                px = e + side*tg; break
            best = max(best, hi) if side == 1 else min(best, lo)
            last = k+1 >= len(b) or b.day.iat[k+1] != day or b.dt.iat[k].time() >= pd.Timestamp("15:20").time()
            if b.st_dir.iat[k] != side and not last: px = b.open.iat[k+1]; k += 1; break
            if last: px = b.close.iat[k]; break
            k += 1
        mins = (b.dt.iat[k] - b.dt.iat[j]).total_seconds()/60 + 5
        return side*(px - e) - THETA*mins/L.DELTA   # theta converted to spot-pt equivalent
    return trade
VARS = [("ST exit only", 0, 0, False), ("SL 30", 30, 0, False), ("SL 50", 50, 0, False), ("SL 80", 80, 0, False),
        ("SL 50 + T100", 50, 100, False), ("SL 30 + T60", 30, 60, False), ("SL 50 + T150", 50, 150, False),
        ("trail 50", 50, 0, True), ("trail 80", 80, 0, True)]
def go(tf, label):
    orig = L.trade
    for name, sl, tg, tr in VARS:
        L.trade = make_trade(sl, tg, tr)
        r, out = L.run(tf, window=True)
        s = f"{label} {name:13s}"
        for h in out: n, a, ra, t, w = out[h]; s += f" | {h} n={n} Rs/lot={a*65:6.0f} rnd={ra*65:6.0f} t={t:5.2f} win={100*w:.0f}%"
        print(s, flush=True)
    L.trade = orig
go(5, "5m 1m-data")
x = pd.read_csv("data/index_intraday/NIFTY_15m.csv"); x["dt"] = pd.to_datetime(x.datetime.str[:19]); x = x[x.dt < "2024-11-01"]
L.m = x.set_index("dt")[["open","high","low","close"]]
_split = "2020-07-01"
import types
orig_run = L.run
def run2(tf, **kw):
    r, _ = orig_run(tf, **kw); out = {}
    for h, msk in (("16-20", r.dt < _split), ("20-24", r.dt >= _split)):
        z = r[msk]; e = z.edge.dropna(); out[h] = (len(z), z.opt.mean(), z.ropt.mean(), e.mean()/e.std()*np.sqrt(len(e)), (z.opt > 0).mean())
    return r, out
L.run = run2
go(15, "15m 2016-24")
