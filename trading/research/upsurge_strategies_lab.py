"""Upsurge Club YouTube strategies (Dec 2026), rules taken from video descriptions + standard public versions.
NIFTY index signals -> ATM option P&L = 0.5 x spot pts - 2.3 pt cost - theta 0.03 pt/min (estimate). Stop-entry fills at
max(trigger, bar open); SL checked before target inside a bar; exit at 15:20 (or rule time). Random baseline: same side,
same clock time, random day, same SL/target distances (10 draws). Halves: 1m data Dec24-Nov25 / Dec25-Dec26; NIFTY 15m
2016-20 / 2020-24 for 15m+/30m rules. Stocks (Mukul VWAP+10EMA engulfing): 50 stocks 5m Jun25-Dec26, 0.05% cost."""
import numpy as np, pandas as pd
from trading.research.nifty_double_resistance_lab import load
DELTA, COST, THETA = 0.5, 2.3, 0.03
T = lambda s: pd.Timestamp(s).time()
class B:
    def __init__(s, df, tf):
        b = df.resample(f"{tf}min", label="left", closed="left", offset="15min" if tf==30 else None).agg({"open":"first","high":"max","low":"min","close":"last"}).dropna()
        b = b[(b.index.time >= T("09:15")) & (b.index.time < T("15:30"))]
        s.dt = b.index; s.o, s.h, s.l, s.c = (b[k].values for k in ("open","high","low","close"))
        s.day = b.index.normalize().values; s.tm = np.array(b.index.time); s.tf = tf; s.n = len(b)
        s.mins = np.array([t.hour*60+t.minute for t in s.tm])
        s.days = {}; 
        for i, d in enumerate(s.day): s.days.setdefault(d, []).append(i)
        s.dl = list(s.days)
def ema(x, n): return pd.Series(x).ewm(span=n, adjust=False).mean().values
def sim(b, j, side, trig, sl_d, tg_d, end="15:20", stop_px=None):
    e = max(trig, b.o[j]) if side == 1 else min(trig, b.o[j])
    sl = stop_px if stop_px is not None else e - side*sl_d; tg = e + side*tg_d if tg_d else None; k = j; endm = T(end)
    while True:
        if (side == 1 and b.l[k] <= sl) or (side == -1 and b.h[k] >= sl): px = sl; break
        if tg is not None and ((side == 1 and b.h[k] >= tg) or (side == -1 and b.l[k] <= tg)): px = tg; break
        if k+1 >= b.n or b.day[k+1] != b.day[j] or b.tm[k] >= endm: px = b.c[k]; break
        k += 1
    return side*(px - e), (k-j+1)*b.tf, abs(e - sl)
RNG = np.random.default_rng(11)
def rand(b, j, side, sl_d, tg_d, end):
    out = []
    for _ in range(10):
        idx = b.days[b.dl[RNG.integers(len(b.dl))]]; hh = [i for i in idx if b.tm[i] == b.tm[j]]
        if hh: p, mn, _ = sim(b, hh[0], side, b.o[hh[0]], sl_d, tg_d, end); out.append(DELTA*p - COST - THETA*mn)
    return np.mean(out) if out else np.nan
RES = []
def report(name, b, trades, split):
    """trades: list of (j, side, trig, sl_d, tg_d, end)"""
    rows = []
    for j, side, trig, sl_d, tg_d, end in trades:
        if sl_d <= 2: continue
        p, mn, _ = sim(b, j, side, trig, sl_d, tg_d, end)
        rows.append(dict(dt=b.dt[j], opt=DELTA*p - COST - THETA*mn, rnd=rand(b, j, side, sl_d, tg_d, end), win=p > 0))
    r = pd.DataFrame(rows)
    if r.empty: print(f"{name:34s} no trades"); return
    s = f"{name:34s}"
    for h, msk in ((f"<{split[:7]}", r.dt < split), (f">={split[:7]}", r.dt >= split)):
        x = r[msk]; e = (x.opt - x.rnd).dropna(); t = e.mean()/e.std()*np.sqrt(len(e)) if len(e) > 2 else np.nan
        s += f" | {h} n={len(x):4d} Rs/lot={65*x.opt.mean():5.0f} rnd={65*x.rnd.mean():5.0f} t={t:5.2f} win={100*x.win.mean():3.0f}%"
        RES.append(dict(strategy=name, half=h, n=len(x), rs_lot=65*x.opt.mean(), rnd=65*x.rnd.mean(), t=t, win=x.win.mean()))
    print(s, flush=True)
# ---------------- strategies (return trade lists) ----------------
def red_bar_916(b1):          # 1m: first red candle from 9:16 on; CE on break of its high, PE on break of its low; exit 9:30
    tr = []
    for d, idx in b1.days.items():
        red = [i for i in idx if T("09:16") <= b1.tm[i] <= T("09:25") and b1.c[i] < b1.o[i]]
        if not red: continue
        r = red[0]
        for i in idx:
            if i <= r or b1.tm[i] > T("09:29"): continue
            if b1.h[i] > b1.h[r]: tr.append((i, 1, b1.h[r], b1.h[r]-b1.l[r], 0, "09:30")); break
            if b1.l[i] < b1.l[r]: tr.append((i, -1, b1.l[r], b1.h[r]-b1.l[r], 0, "09:30")); break
    return tr
def pos_5ema(b, side, rr):    # Power of Stocks: alert candle fully above (sell) / below (buy) 5 EMA, trade break, SL alert extreme
    e5 = ema(b.c, 5); tr = []; alert = None
    for i in range(1, b.n):
        if b.day[i] != b.day[i-1]: alert = None
        if alert is not None and T("09:20") <= b.tm[i] <= T("14:45"):
            trig = b.l[alert] if side == -1 else b.h[alert]
            if (side == -1 and b.l[i] < trig) or (side == 1 and b.h[i] > trig):
                risk = b.h[alert] - b.l[alert]; tr.append((i, side, trig, risk, rr*risk, "15:20")); alert = None; continue
        if (side == -1 and b.l[i] > e5[i]) or (side == 1 and b.h[i] < e5[i]): alert = i
    return tr
def pull_921(b, rr):
    e9, e21 = ema(b.c, 9), ema(b.c, 21); tr = []; i = 1
    while i < b.n-1:
        if b.day[i+1] == b.day[i] and T("09:30") <= b.tm[i] <= T("14:30"):
            r = b.h[i]-b.l[i]
            if e9[i] > e21[i] and b.l[i] <= e9[i] and b.c[i] > e21[i] and b.h[i+1] > b.h[i]: tr.append((i+1, 1, b.h[i], r, rr*r, "15:20")); i += 4; continue
            if e9[i] < e21[i] and b.h[i] >= e9[i] and b.c[i] < e21[i] and b.l[i+1] < b.l[i]: tr.append((i+1, -1, b.l[i], r, rr*r, "15:20")); i += 4; continue
        i += 1
    return tr
def bow_arrow(b):             # 5m: mother, inside bar, 3rd candle pokes outside inside-bar range and closes back in -> trade the other way
    tr = []
    for i in range(2, b.n-1):
        m, ib, t3 = i-2, i-1, i
        if not (b.day[m] == b.day[t3] == b.day[i+1] and T("09:30") <= b.tm[t3] <= T("14:45")): continue
        if not (b.h[ib] < b.h[m] and b.l[ib] > b.l[m]): continue
        inside = b.l[ib] <= b.c[t3] <= b.h[ib]
        if inside and b.l[t3] < b.l[ib] and b.h[i+1] > b.h[t3]:
            r = b.h[t3]-b.l[t3]; tr.append((i+1, 1, b.h[t3], r, 3*r, "15:20"))
        elif inside and b.h[t3] > b.h[ib] and b.l[i+1] < b.l[t3]:
            r = b.h[t3]-b.l[t3]; tr.append((i+1, -1, b.l[t3], r, 3*r, "15:20"))
    return tr
def adx_dmi(b, rr=2):         # Sahil: ADX(14)>25 trending, +DI>-DI -> CE on break of signal candle high, SL = 1.5 ATR
    h, l, c = (pd.Series(x) for x in (b.h, b.l, b.c)); pc = c.shift()
    tr_ = pd.concat([h-l, (h-pc).abs(), (l-pc).abs()], axis=1).max(axis=1); atr = tr_.ewm(alpha=1/14, adjust=False).mean()
    up, dn = h.diff(), -l.diff(); pdm = up.where((up > dn) & (up > 0), 0); ndm = dn.where((dn > up) & (dn > 0), 0)
    pdi = 100*pdm.ewm(alpha=1/14, adjust=False).mean()/atr; ndi = 100*ndm.ewm(alpha=1/14, adjust=False).mean()/atr
    adx = (100*(pdi-ndi).abs()/(pdi+ndi)).ewm(alpha=1/14, adjust=False).mean()
    pdi, ndi, adx, atr = pdi.values, ndi.values, adx.values, atr.values; tr = []; last = -10
    for i in range(30, b.n-1):
        if b.day[i+1] != b.day[i] or not (T("09:30") <= b.tm[i] <= T("14:30")) or i - last < 4: continue
        crossed_up = pdi[i] > ndi[i] and pdi[i-1] <= ndi[i-1]; crossed_dn = ndi[i] > pdi[i] and ndi[i-1] <= pdi[i-1]
        if adx[i] > 25 and crossed_up and b.h[i+1] > b.h[i]: tr.append((i+1, 1, b.h[i], 1.5*atr[i], rr*1.5*atr[i], "15:20")); last = i
        if adx[i] > 25 and crossed_dn and b.l[i+1] < b.l[i]: tr.append((i+1, -1, b.l[i], 1.5*atr[i], rr*1.5*atr[i], "15:20")); last = i
    return tr
def orb_fakeout(b5):          # Akhil: 9:15-9:30 range; a 5m candle closes outside, a later candle closes back inside -> fade, SL beyond fake extreme, 1:2
    tr = []
    for d, idx in b5.days.items():
        rng_ = [i for i in idx if b5.tm[i] < T("09:30")]
        if len(rng_) < 3: continue
        H, L = max(b5.h[i] for i in rng_), min(b5.l[i] for i in rng_); state = 0; ext = None
        for i in idx:
            if b5.tm[i] < T("09:30") or b5.tm[i] > T("13:00"): continue
            if state == 0 and b5.c[i] > H: state, ext = 1, b5.h[i]
            elif state == 0 and b5.c[i] < L: state, ext = -1, b5.l[i]
            elif state == 1:
                ext = max(ext, b5.h[i])
                if b5.c[i] < H and i+1 < b5.n and b5.day[i+1] == d: r = ext - b5.c[i]; tr.append((i+1, -1, b5.o[i+1], r, 2*r, "15:20")); break
            elif state == -1:
                ext = min(ext, b5.l[i])
                if b5.c[i] > L and i+1 < b5.n and b5.day[i+1] == d: r = b5.c[i] - ext; tr.append((i+1, 1, b5.o[i+1], r, 2*r, "15:20")); break
    return tr
def orb_925(b3):              # Neha/Raj: 9:15-9:25 body range; first 3m close beyond -> enter next bar, SL other side of range, 1:2
    tr = []
    for d, idx in b3.days.items():
        rng_ = [i for i in idx if b3.tm[i] < T("09:25")]
        if len(rng_) < 3: continue
        H = max(max(b3.o[i], b3.c[i]) for i in rng_); L = min(min(b3.o[i], b3.c[i]) for i in rng_)
        for i in idx:
            if b3.tm[i] < T("09:25") or b3.tm[i] > T("11:00") or i+1 >= b3.n or b3.day[i+1] != d: continue
            if b3.c[i] > H: r = b3.c[i] - L; tr.append((i+1, 1, b3.o[i+1], r, 2*r, "15:20")); break
            if b3.c[i] < L: r = H - b3.c[i]; tr.append((i+1, -1, b3.o[i+1], r, 2*r, "15:20")); break
    return tr
def pm_115(b30, end):         # Rajesh Jain: 30m 13:15 candle; break of its high -> long, low -> short; SL other side; exit 15:20 or BTST
    tr = []
    for d, idx in b30.days.items():
        k = [i for i in idx if b30.tm[i] == T("13:15")]
        if not k: continue
        k = k[0]
        for i in idx:
            if i <= k: continue
            if b30.h[i] > b30.h[k]: tr.append((i, 1, b30.h[k], b30.h[k]-b30.l[k], 0, end)); break
            if b30.l[i] < b30.l[k]: tr.append((i, -1, b30.l[k], b30.h[k]-b30.l[k], 0, end)); break
    return tr
def btst_115(b30):            # same signal, hold to next day's open (no stop overnight beyond candle extreme intraday)
    rows = []
    for j, side, trig, sl_d, _, _ in pm_115(b30, "15:20"):
        p, mn, _ = sim(b30, j, side, trig, sl_d, 0, "15:20")
        nxt = [i for i in range(j, min(j+30, b30.n)) if b30.day[i] != b30.day[j]]
        stopped = (side == 1 and min(b30.l[j:nxt[0]]) <= trig - sl_d) or (side == -1 and max(b30.h[j:nxt[0]]) >= trig + sl_d) if nxt else True
        if nxt and not stopped:
            e = max(trig, b30.o[j]) if side == 1 else min(trig, b30.o[j]); p = side*(b30.o[nxt[0]] - e)
        rows.append(dict(dt=b30.dt[j], opt=DELTA*p - COST - (THETA*mn if stopped else 0.03*375*0.5)))
    return pd.DataFrame(rows)
if __name__ == "__main__":
    m = load().set_index("dt")[["open","high","low","close"]]
    x = pd.read_csv("data/index_intraday/NIFTY_15m.csv"); x["dt"] = pd.to_datetime(x.datetime.str[:19]); x15 = x[x.dt < "2024-11-01"].set_index("dt")[["open","high","low","close"]]
    S1, S2 = "2025-12-01", "2020-07-01"
    b1, b3, b5, b15, b30 = B(m, 1), B(m, 3), B(m, 5), B(m, 15), B(m, 30); o15, o30 = B(x15, 15), B(x15, 30)
    report("9:16 Red Bar (1m, exit 9:30)", b1, red_bar_916(b1), S1)
    for rr in (1, 3):
        report(f"5EMA sell 5m 1:{rr}", b5, pos_5ema(b5, -1, rr), S1)
        report(f"5EMA buy 15m 1:{rr}", b15, pos_5ema(b15, 1, rr), S1)
        report(f"5EMA buy 15m 2016-24 1:{rr}", o15, pos_5ema(o15, 1, rr), S2)
    report("9/21 pullback 15m 1:2", b15, pull_921(b15, 2), S1)
    report("9/21 pullback 15m 2016-24 1:2", o15, pull_921(o15, 2), S2)
    report("Bow & Arrow 5m 1:3", b5, bow_arrow(b5), S1)
    report("ADX/DMI/ATR 15m 1:2", b15, adx_dmi(b15), S1)
    report("ADX/DMI/ATR 15m 2016-24 1:2", o15, adx_dmi(o15), S2)
    report("ADX/DMI/ATR 5m 1:2", b5, adx_dmi(b5), S1)
    report("ORB fakeout 9:15-9:30 (5m)", b5, orb_fakeout(b5), S1)
    report("ORB 9:25 breakout (3m)", b3, orb_925(b3), S1)
    report("1:15 PM 30m break, exit 15:20", b30, pm_115(b30, "15:20"), S1)
    report("1:15 PM 30m break 2016-24", o30, pm_115(o30, "15:20"), S2)
    for nm, bb, sp in (("1:15 PM BTST (1m data)", b30, S1), ("1:15 PM BTST 2016-24", o30, S2)):
        r = btst_115(bb)
        print(f"{nm:34s} | " + " | ".join(f"n={len(g)} Rs/lot={65*g.opt.mean():5.0f} win={100*(g.opt>0).mean():.0f}%" for _, g in r.groupby(r.dt >= sp)))
    pd.DataFrame(RES).to_csv("data/backtests/upsurge_strategies.csv", index=False)
