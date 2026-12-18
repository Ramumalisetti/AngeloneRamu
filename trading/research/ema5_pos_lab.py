"""(A) Power of Stocks 5-EMA (Subasish Pani, standard public rules) on NIFTY:
  SELL (5m): alert candle entirely ABOVE 5-EMA (low > ema5); short when a later candle breaks alert low (alert updates
  while candles stay fully above); SL = alert high; target = 1:3 (also test 1:2, 1:1).
  BUY (15m): alert candle entirely BELOW 5-EMA (high < ema5); buy on break of alert high; SL alert low; target 1:3.
(B) 9/21-EMA pullback (generic): ema9>ema21, candle low touches ema9-ema21 zone and closes above ema21 -> buy on break of
  its high, SL = its low, target 1:2 (mirror for shorts). 15m.
Fills: stop-entry at max(trigger, bar open); intrabar SL first if both hit; exit 15:20. Option = 0.5 x spot - 2.3 pt - theta
0.03 pt/min. Random: same side, same clock time, random day, same SL/target distances."""
import numpy as np, pandas as pd
from trading.research.nifty_double_resistance_lab import load
from trading.research.ema921_lab import bars
DELTA, COST, THETA = 0.5, 2.3, 0.03
def sim(b, j, side, trig, sl_d, tg_d):
    """enter at bar j via stop trigger; returns (spot pts, minutes)"""
    o, h, l, c, day, tm = b.open.values, b.high.values, b.low.values, b.close.values, b.day.values, b.dt.dt.time.values
    e = max(trig, o[j]) if side == 1 else min(trig, o[j]); sl = e - side*sl_d; tg = e + side*tg_d; k = j
    while True:
        if (side == 1 and l[k] <= sl) or (side == -1 and h[k] >= sl): px = sl; break
        if (side == 1 and h[k] >= tg) or (side == -1 and l[k] <= tg): px = tg; break
        if k+1 >= len(b) or day[k+1] != day[j] or tm[k] >= pd.Timestamp("15:20").time(): px = c[k]; break
        k += 1
    mins = (k - j + 1) * (b.dt.iat[1] - b.dt.iat[0]).total_seconds()/60
    return side*(px - e), mins
def pos5(b, side, rr):
    e5 = b.close.ewm(span=5, adjust=False).mean().values
    o, h, l, day, tm = b.open.values, b.high.values, b.low.values, b.day.values, b.dt.dt.time.values
    out = []; alert = None; i = 0
    while i < len(b) - 1:
        if day[i] != day[max(i-1, 0)]: alert = None
        if alert is not None and day[i] == day[alert] and pd.Timestamp("09:20").time() <= tm[i] <= pd.Timestamp("14:45").time():
            trig = l[alert] if side == -1 else h[alert]
            if (side == -1 and l[i] < trig) or (side == 1 and h[i] > trig):
                risk = abs(h[alert] - l[alert])
                if risk > 3:
                    pts, mins = sim(b, i, side, trig, risk, rr*risk); out.append((i, side, pts, mins, risk))
                    k = i
                    while k+1 < len(b) and day[k+1] == day[i] and not (side == -1 and l[k] <= trig - risk*rr or side == 1 and h[k] >= trig + rr*risk): k += 1
                alert = None
        if (side == -1 and l[i] > e5[i]) or (side == 1 and h[i] < e5[i]): alert = i
        i += 1
    return out
def pull921(b, rr):
    e9 = b.close.ewm(span=9, adjust=False).mean().values; e21 = b.close.ewm(span=21, adjust=False).mean().values
    o, h, l, c, day, tm = b.open.values, b.high.values, b.low.values, b.close.values, b.day.values, b.dt.dt.time.values
    out = []; i = 1
    while i < len(b) - 2:
        if day[i+1] == day[i] and pd.Timestamp("09:30").time() <= tm[i] <= pd.Timestamp("14:30").time():
            if e9[i] > e21[i] and l[i] <= e9[i] and c[i] > e21[i] and h[i+1] > h[i]:
                r = h[i]-l[i]
                if r > 3: pts, mins = sim(b, i+1, 1, h[i], r, rr*r); out.append((i+1, 1, pts, mins, r)); i += 4; continue
            if e9[i] < e21[i] and h[i] >= e9[i] and c[i] < e21[i] and l[i+1] < l[i]:
                r = h[i]-l[i]
                if r > 3: pts, mins = sim(b, i+1, -1, l[i], r, rr*r); out.append((i+1, -1, pts, mins, r)); i += 4; continue
        i += 1
    return out
def evaluate(b, trades, rr, lab, split, rng=np.random.default_rng(4)):
    tm = b.dt.dt.time.values; days = {d: np.flatnonzero(b.day.values == d) for d in np.unique(b.day.values)}; dl = list(days)
    rows = []
    for j, side, pts, mins, risk in trades:
        rr_ = []
        for _ in range(10):
            idx = days[dl[rng.integers(len(dl))]]; hh = idx[tm[idx] == tm[j]]
            if len(hh): p, mn = sim(b, hh[0], side, b.open.iat[hh[0]], risk, rr*risk); rr_.append(DELTA*p - COST - THETA*mn)
        rows.append(dict(dt=b.dt.iat[j], opt=DELTA*pts - COST - THETA*mins, rnd=np.mean(rr_), win=pts > 0))
    r = pd.DataFrame(rows)
    if r.empty: print(lab, "no trades"); return
    s = f"{lab:30s}"
    for h, msk in ((f"<{split}", r.dt < split), (f">={split}", r.dt >= split)):
        x = r[msk]; e = (x.opt - x.rnd).dropna()
        s += f" | {h} n={len(x):4d} Rs/lot={65*x.opt.mean():5.0f} rnd={65*x.rnd.mean():5.0f} t={e.mean()/e.std()*np.sqrt(len(e)):5.2f} win={100*x.win.mean():3.0f}%"
    print(s, flush=True)
m = load().set_index("dt")[["open","high","low","close"]]
x = pd.read_csv("data/index_intraday/NIFTY_15m.csv"); x["dt"] = pd.to_datetime(x.datetime.str[:19]); x15 = x[x.dt < "2024-11-01"].set_index("dt")[["open","high","low","close"]]
b5, b15, o15 = bars(m, 5), bars(m, 15), bars(x15, 15)
for rr in (1, 2, 3):
    evaluate(b5, pos5(b5, -1, rr), rr, f"5EMA SELL 5m 1:{rr}", "2025-12-01")
    evaluate(b15, pos5(b15, 1, rr), rr, f"5EMA BUY 15m 1:{rr}", "2025-12-01")
    evaluate(o15, pos5(o15, 1, rr), rr, f"5EMA BUY 15m 2016-24 1:{rr}", "2020-07-01")
for rr in (1, 2):
    evaluate(b15, pull921(b15, rr), rr, f"9/21 pullback 15m 1:{rr}", "2025-12-01")
    evaluate(b5, pull921(b5, rr), rr, f"9/21 pullback 5m 1:{rr}", "2025-12-01")
    evaluate(o15, pull921(o15, rr), rr, f"9/21 pullback 15m 16-24 1:{rr}", "2020-07-01")
