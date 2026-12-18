"""Classic trading-BOOK rules on NIFTY / BANKNIFTY / MCX daily (+ NIFTY 1m for Crabel), fixed book parameters.

Already tested in this repo (skipped, see validated-strategies.md): Turtle / Donchian 20/55 on MCX
(commodity_broad_lab, gold_swing_lab, "55-day Donchian (IS)" rejected), RSI-2 on NIFTY (NIFTY RSI-2 pullback,
failed 2010-19) and RSI-2 MR on MCX. NIFTY Connors RSI2 therefore skipped; BANKNIFTY RSI2 is run.

Tested here:
 1 Crabel NR7 / NR4 + next-day opening-range breakout (stretch = 10d avg of the smaller of open-low / high-open),
   buy stop open+stretch / sell stop open-stretch, exit at close. Legs evaluated separately (long / short), so
   no same-day ordering ambiguity on daily bars. NIFTY/BANKNIFTY daily 2010+, NIFTY 1m Dec24-Dec26.
 2 Williams volatility breakout: stop at open +/- 0.6 x prior-day range, exit at the close (and next open).
 3 Connors RSI(2)<5, close>SMA200, buy next open, exit next open after close > SMA5 (BANKNIFTY).
 4 Raschke Holy Grail: ADX14>30 rising, pullback touches EMA20, stop-entry beyond the pullback bar,
   stop = pullback bar extreme, target = 20-bar swing extreme, max 20 bars. NIFTY, BANKNIFTY, 8 MCX daily.
Fills: stop entries at the stop price (open if it gaps through) only if the bar trades through it; stops
before targets on the same bar. Cost: index 0.03%, MCX 0.06% round trip. Baseline: same side, same holding
length (bars), random entry days (20 draws), same entry/exit kind (open->close or open->open).
edge = mean(trade net - mean of its 20 random net); t = paired t over trades.
PASS: edge>0 and t>=2 and net>0 in both halves (n>=20 per half).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "backtests" / "book_strategies_index.csv"
MCX = ["GOLDM", "SILVERM", "CRUDEOIL", "NATURALGAS", "COPPER", "ZINC", "ALUMINIUM", "LEAD"]
rng = np.random.default_rng(7)
NDRAW = 20


class D:
    def __init__(self, df):
        self.date = pd.to_datetime(df["date"]).to_numpy("datetime64[D]")
        self.o, self.h, self.l, self.c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        self.n = len(df)


def load_index(sym):
    d = pd.read_csv(ROOT / "data" / "index_daily" / f"{sym}_1D.csv")
    d["date"] = pd.to_datetime(d["datetime"].str[:10])
    return D(d.drop_duplicates("date").sort_values("date").reset_index(drop=True))


def load_mcx(sym):
    d = pd.read_csv(ROOT / "data" / "mcx_history" / f"{sym}_ONE_DAY.csv")
    d["date"] = pd.to_datetime(d["datetime"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
    return D(d.drop_duplicates("date").sort_values("date").reset_index(drop=True))


def wilder(x, n):
    out = np.full(len(x), np.nan)
    s = pd.Series(x)
    first = s.first_valid_index()
    if first is None or first + n > len(x):
        return out
    out[first + n - 1] = s.iloc[first:first + n].mean()
    for i in range(first + n, len(x)):
        out[i] = (out[i - 1] * (n - 1) + x[i]) / n
    return out


def rsi(c, n):
    ch = np.diff(c, prepend=np.nan)
    up = np.where(ch > 0, ch, 0.0); dn = np.where(ch < 0, -ch, 0.0)
    up[0] = dn[0] = np.nan
    au, ad = wilder(up, n), wilder(dn, n)
    return 100 - 100 / (1 + au / np.where(ad == 0, np.nan, ad))


def adx_di(d, n=14):
    pc = np.roll(d.c, 1)
    tr = np.maximum(d.h - d.l, np.maximum(abs(d.h - pc), abs(d.l - pc)))
    up = d.h - np.roll(d.h, 1); dn = np.roll(d.l, 1) - d.l
    pdm = np.where((up > dn) & (up > 0), up, 0.0); mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr[0] = pdm[0] = mdm[0] = np.nan
    atr = wilder(tr, n)
    pdi = 100 * wilder(pdm, n) / atr; mdi = 100 * wilder(mdm, n) / atr
    dx = 100 * abs(pdi - mdi) / (pdi + mdi)
    return wilder(dx, n), pdi, mdi


# trade: (e, x, ek, xk, side, entry_px, exit_px)
def eval_trades(trades, d, cost, halves):
    """halves: list of (label, mask fn on date)."""
    out = {}
    if not trades:
        return out
    e = np.array([t[0] for t in trades]); x = np.array([t[1] for t in trades])
    ek = [t[2] for t in trades]; xk = [t[3] for t in trades]
    side = np.array([t[4] for t in trades]); ep = np.array([t[5] for t in trades]); xp = np.array([t[6] for t in trades])
    r = side * (xp / ep - 1) - cost
    rb = np.zeros((len(trades), NDRAW))
    for i in range(len(trades)):
        hold = x[i] - e[i]
        hi = d.n - 1 - hold
        if hi < 1:
            rb[i] = np.nan
            continue
        es = rng.integers(0, hi + 1, NDRAW)
        a = d.o[es]
        b = (d.c if xk[i] == "close" else d.o)[es + hold]
        rb[i] = side[i] * (b / a - 1) - cost
    diff = r - np.nanmean(rb, axis=1)
    dates = d.date[e]
    for lab, fn in halves:
        m = fn(dates)
        k = int(m.sum())
        if k < 2:
            out[lab] = dict(n=k, win=np.nan, net=np.nan, edge=np.nan, t=np.nan)
            continue
        dd = diff[m]
        out[lab] = dict(n=k, win=float((r[m] > 0).mean() * 100), net=float(r[m].mean() * 100),
                        edge=float(dd.mean() * 100), t=float(dd.mean() / (dd.std(ddof=1) / np.sqrt(k) + 1e-12)))
    return out


def idx_halves():
    return [("H1", lambda dt: dt <= np.datetime64("2017-12-31")),
            ("H2", lambda dt: dt > np.datetime64("2017-12-31"))]


def mcx_halves():
    return [("H1", lambda dt: dt <= np.datetime64("2020-12-31")),
            ("H2", lambda dt: dt > np.datetime64("2020-12-31"))]


def m1_halves():
    return [("H1", lambda dt: dt < np.datetime64("2025-12-01")),
            ("H2", lambda dt: dt >= np.datetime64("2025-12-01"))]


def stop_entry(side, level, d, i):
    """Return fill price on bar i for a stop at `level`, or None."""
    if side == 1:
        if d.h[i] < level: return None
        return max(level, d.o[i])
    if d.l[i] > level: return None
    return min(level, d.o[i])


# ---------------- strategies -> trades ----------------
def crabel(d, nr):
    rg = d.h - d.l
    st = np.minimum(d.o - d.l, d.h - d.o)
    stretch = pd.Series(st).rolling(10).mean().to_numpy()
    rmin = pd.Series(rg).rolling(nr).min().to_numpy()
    tr = {1: [], -1: []}
    for t in range(10, d.n - 1):
        if rg[t] > rmin[t] or np.isnan(stretch[t]):
            continue
        i = t + 1
        for s in (1, -1):
            f = stop_entry(s, d.o[i] + s * stretch[t], d, i)
            if f is not None:
                tr[s].append((i, i, "open", "close", s, f, d.c[i]))
    return tr


def williams(d, xk):
    tr = {1: [], -1: []}
    rg = d.h - d.l
    for i in range(1, d.n - (1 if xk == "open" else 0)):
        for s in (1, -1):
            f = stop_entry(s, d.o[i] + s * 0.6 * rg[i - 1], d, i)
            if f is None:
                continue
            if xk == "close":
                tr[s].append((i, i, "open", "close", s, f, d.c[i]))
            else:
                tr[s].append((i, i + 1, "open", "open", s, f, d.o[i + 1]))
    return tr


def connors(d):
    r2 = rsi(d.c, 2)
    s200 = pd.Series(d.c).rolling(200).mean().to_numpy(); s5 = pd.Series(d.c).rolling(5).mean().to_numpy()
    tr = []
    t = 200
    while t < d.n - 2:
        if r2[t] < 5 and d.c[t] > s200[t]:
            e = t + 1
            x = None
            for j in range(e, d.n - 1):
                if d.c[j] > s5[j]:
                    x = j + 1; break
            if x is None:
                break
            tr.append((e, x, "open", "open", 1, d.o[e], d.o[x]))
            t = x
        else:
            t += 1
    return tr


def holy_grail(d, lag=1):
    adx, pdi, mdi = adx_di(d)
    ema20 = pd.Series(d.c).ewm(span=20, adjust=False).mean().to_numpy()
    tr = {1: [], -1: []}
    busy = {1: -1, -1: -1}
    for t in range(40, d.n - 2):
        if not (adx[t] > 30 and (lag == 0 or adx[t] > adx[t - lag])):
            continue
        for s in (1, -1):
            if t <= busy[s]:
                continue
            if s == 1 and not (pdi[t] > mdi[t] and d.l[t] <= ema20[t]): continue
            if s == -1 and not (mdi[t] > pdi[t] and d.h[t] >= ema20[t]): continue
            i = t + 1
            level = d.h[t] if s == 1 else d.l[t]
            f = stop_entry(s, level, d, i)
            if f is None:
                continue
            stop = d.l[t] if s == 1 else d.h[t]
            target = d.h[t - 19:t + 1].max() if s == 1 else d.l[t - 19:t + 1].min()
            if (target - f) * s <= 0 or (f - stop) * s <= 0:
                continue
            xpx, xi = None, None
            for j in range(i, min(i + 20, d.n)):
                if j > i or True:
                    if (s == 1 and d.l[j] <= stop) or (s == -1 and d.h[j] >= stop):
                        xpx, xi = (min(stop, d.o[j]) if s == 1 else max(stop, d.o[j])) if j > i else stop, j; break
                    if (s == 1 and d.h[j] >= target) or (s == -1 and d.l[j] <= target):
                        xpx, xi = (max(target, d.o[j]) if s == 1 else min(target, d.o[j])) if j > i else target, j
                        break
            if xi is None:
                xi = min(i + 19, d.n - 1); xpx = d.c[xi]
            # exit price is a mix of stop/target/close; baseline compares to open->close of same length
            tr[s].append((i, xi, "open", "close", s, f, xpx))
            busy[s] = xi
    return tr


# ---------------- 1m Crabel ----------------
def crabel_1m(nr):
    m = pd.read_csv(ROOT / "data" / "index_1m" / "NIFTY_1m.csv")
    m["ts"] = pd.to_datetime(m["datetime"].str[:19]); m["date"] = m["ts"].dt.normalize()
    g = m.groupby("date")
    full = g["ts"].max().dt.time >= pd.Timestamp("15:20").time()
    days = full[full].index
    m = m[m["date"].isin(days)]
    dl = m.groupby("date").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last")).reset_index()
    d = D(dl)
    rg = d.h - d.l
    stretch = pd.Series(np.minimum(d.o - d.l, d.h - d.o)).rolling(10).mean().to_numpy()
    rmin = pd.Series(rg).rolling(nr).min().to_numpy()
    bars = {k: v for k, v in m.groupby("date")}
    tr = {1: [], -1: []}
    for t in range(10, d.n - 1):
        if rg[t] > rmin[t] or np.isnan(stretch[t]):
            continue
        i = t + 1
        b = bars[pd.Timestamp(d.date[i])]
        bo, bh, bl = b["open"].to_numpy(), b["high"].to_numpy(), b["low"].to_numpy()
        for s in (1, -1):
            lvl = bo[0] + s * stretch[t]
            hit = np.where(bh >= lvl)[0] if s == 1 else np.where(bl <= lvl)[0]
            if len(hit):
                k = hit[0]
                f = max(lvl, bo[k]) if s == 1 else min(lvl, bo[k])
                tr[s].append((i, i, "open", "close", s, f, d.c[i]))
    return d, tr


def main():
    rows = []

    def add(strat, mkt, var, side, trades, d, cost, halves):
        res = eval_trades(trades, d, cost, halves)
        ok = len(res) == len(halves)
        row = dict(strategy=strat, market=mkt, variant=var, side=side)
        for lab, r in res.items():
            for k, v in r.items():
                row[f"{lab}_{k}"] = v
        ok = ok and all(r["n"] >= 20 and r["edge"] > 0 and r["t"] >= 2 and r["net"] > 0 for r in res.values())
        row["result"] = "PASS" if ok else "FAIL"
        rows.append(row)

    for sym in ("NIFTY", "BANKNIFTY"):
        d = load_index(sym); H = idx_halves()
        for nr in (7, 4):
            for s, t in crabel(d, nr).items():
                add("Crabel_NR%d_ORB" % nr, sym, "daily", "long" if s == 1 else "short", t, d, 0.0003, H)
        for xk in ("close", "open"):
            for s, t in williams(d, xk).items():
                add("Williams_0.6_vbo", sym, "exit_" + xk, "long" if s == 1 else "short", t, d, 0.0003, H)
        if sym == "BANKNIFTY":
            add("Connors_RSI2", sym, "RSI2<5,>SMA200,exit>SMA5", "long", connors(d), d, 0.0003, H)
        for lag in (1, 5, 0):
            for s, t in holy_grail(d, lag).items():
                add("HolyGrail", sym, "daily_ADXrise%dbar" % lag, "long" if s == 1 else "short", t, d, 0.0003, H)
    # NIFTY 1m Crabel
    for nr in (7, 4):
        d1, tr = crabel_1m(nr)
        for s, t in tr.items():
            add("Crabel_NR%d_ORB" % nr, "NIFTY", "1m_2024-26", "long" if s == 1 else "short", t, d1, 0.0003, m1_halves())
    # MCX Holy Grail pooled (Williams/Crabel not requested for MCX)
    for lag in (1, 5, 0):
      pooled = {1: [], -1: []}
      for sym in MCX:
        d = load_mcx(sym); H = mcx_halves()
        for s, t in holy_grail(d, lag).items():
            pooled[s].append((sym, t, d))
      for s in (1, -1):
        agg = {}
        for sym, t, d in pooled[s]:
            if not t: continue
            H = mcx_halves()
            e = np.array([x[0] for x in t])
            # recompute diffs per trade
            side = s
            ep = np.array([x[5] for x in t]); xp = np.array([x[6] for x in t]); x_ = np.array([x[1] for x in t])
            r = side * (xp / ep - 1) - 0.0006
            diffs = []
            for i in range(len(t)):
                hold = x_[i] - e[i]
                es = rng.integers(0, d.n - hold, NDRAW)
                rb = side * (d.c[es + hold] / d.o[es] - 1) - 0.0006
                diffs.append(r[i] - rb.mean())
            diffs = np.array(diffs)
            for lab, fn in H:
                m = fn(d.date[e])
                a = agg.setdefault(lab, dict(r=[], dd=[]))
                a["r"] += list(r[m]); a["dd"] += list(diffs[m])
        row = dict(strategy="HolyGrail", market="MCX_pooled8", variant="daily_ADXrise%dbar" % lag, side="long" if s == 1 else "short")
        ok = True
        for lab, a in agg.items():
            r_, dd = np.array(a["r"]), np.array(a["dd"]); k = len(r_)
            tt = dd.mean() / (dd.std(ddof=1) / np.sqrt(k) + 1e-12)
            row.update({f"{lab}_n": k, f"{lab}_win": (r_ > 0).mean() * 100, f"{lab}_net": r_.mean() * 100,
                        f"{lab}_edge": dd.mean() * 100, f"{lab}_t": tt})
            ok = ok and k >= 20 and dd.mean() > 0 and tt >= 2 and r_.mean() > 0
        row["result"] = "PASS" if ok and len(agg) == 2 else "FAIL"
        rows.append(row)

    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
    cols = ["strategy", "market", "variant", "side"]
    hs = sorted({c.rsplit("_", 1)[0] for c in df.columns if c.endswith("_edge")})
    for h in hs:
        pass
    short = df[cols].copy()
    for h in hs:
        tag = h[:2]
        short[tag + "_n"] = df[f"{h}_n"]
        short[tag + "_win"] = df[f"{h}_win"].round(0)
        short[tag + "_net%"] = df[f"{h}_net"].round(3)
        short[tag + "_edge%"] = df[f"{h}_edge"].round(3)
        short[tag + "_t"] = df[f"{h}_t"].round(2)
    short["res"] = df["result"]
    print(short.to_string(index=False))


if __name__ == "__main__":
    main()
