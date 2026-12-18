"""Classic trading-BOOK stock strategies on the Nifty 500 — strict validation, published parameters, no tuning.

Strategies (signals on closed bars, fills at next open, 0.30% round trip):
  MINERVINI  Trend Template (C > SMA50 > SMA150 > SMA200, SMA200 > its value 21 sessions ago, C >= 1.30 x 52w low,
             C >= 0.75 x 52w high, RS rank >= 70th pct [IBD-style 0.4*3m + 0.2*6m + 0.2*9m + 0.2*12m]) + VCP-style
             entry: close breaks above the base high, base = highest high of the last 30 sessions set 16-30 sessions ago
             (3-6 week base), base depth <= 35%, volume > 1.5 x 50-day avg. Stop 7.5% below entry, target +20%,
             exit next open after a close below SMA50.
  WEINSTEIN  Weekly Stage-2 breakout: weekly close > 10-week resistance and > 30-week SMA, 30w SMA rising this week,
             30w SMA flat in the prior 10 weeks (|change| < 5% = Stage-1 base), weekly volume >= 2 x prior 10-week avg
             (Weinstein's "at least twice"). Buy next week's first open; sell next week's open after a weekly close
             below the 30w SMA.
  ONEIL      CAN SLIM price/volume proxy: close above the 52w high where that high was set >= 35 sessions ago
             (7+ week base), base depth 12-33%, volume >= 1.4 x 50-day avg, NIFTY > its 50-DMA. Stop 7%, target +20%,
             max hold 250 sessions (safety cap, not in the book).
  RSI2       Connors: C > SMA200 and RSI(2) < 5 (Wilder), buy next open, sell next open after a close > SMA5.
  CLENOW     Stocks on the Move: weekly; score = annualised exp. regression slope (90d) x R^2; eligible if C > SMA100
             and no |gap| > 15% in 90d; hold while in top 20% of the universe; new buys only when NIFTY > 200-DMA;
             ATR(20) risk-parity weight 0.10% of equity per ATR, filled down the ranking until 100% invested.
             (Simplification: weights reset weekly instead of bi-weekly.)

Validation: per-trade random baseline = same holding period from random stock-days in the same month (20 draws);
edge t is clustered by entry month (overlapping trades are not independent). Portfolio view: 10 equal slots
for the trade rules, vs equal-weight N500 and MOM 12-1 top 30 (monthly). Halves 2015-20 / 2021-26 by entry date
(data starts Jan 2015, so 252-day rules first fire in 2016).
BIAS: universe = TODAY's Nifty 500 list -> survivorship-inflated for every rule, including the benchmarks.

Run:  python trading/research/book_strategies_stocks_lab.py
Out:  data/backtests/book_strategies_stocks.csv
"""
from __future__ import annotations

import contextlib
import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.research.efi_obv_vp_strategy import load_stock  # noqa: E402

COST = 0.003
HALF = pd.Timestamp("2020-12-31")
N_RAND = 20
SLOTS = 10
OUT = PROJECT_ROOT / "data" / "backtests" / "book_strategies_stocks.csv"
rng = np.random.default_rng(42)


# ───────────────────────────── data ─────────────────────────────
def load_panels():
    frames = {}
    for p in sorted((PROJECT_ROOT / "data" / "stock_daily_n500").glob("*.csv")):
        with contextlib.redirect_stdout(io.StringIO()):
            d = load_stock(p)
        d = d.drop_duplicates("date").set_index("date")
        if ((d["open"] / d["close"].shift() - 1).abs() > 0.30).any():
            continue                                    # unadjusted corporate action left -> skip
        frames[p.stem] = d
    nf = pd.read_csv(PROJECT_ROOT / "data" / "index_daily" / "NIFTY_1D.csv")
    nf["date"] = pd.to_datetime(nf["datetime"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
    nifty = nf.drop_duplicates("date").set_index("date")["close"]
    cal = nifty.index[nifty.index >= "2015-01-01"]
    P = {}
    for f in ("open", "high", "low", "close", "volume"):
        df = pd.DataFrame({k: v[f] for k, v in frames.items()}).reindex(cal)
        if f != "volume":   # forward-fill internal holes only (inside each stock's life)
            df = df.ffill().where(df.bfill().notna())
        P[f] = df
    return P, nifty, cal


def rsi_wilder(c: pd.DataFrame, n: int) -> pd.DataFrame:
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


# ───────────────────────────── simulator ─────────────────────────────
def simulate(P, entry, exit_sig, stop=None, tgt=None, max_hold=10_000, rank=None, name=""):
    """Daily, one position per stock. Entry next open after signal; stop/target intraday (stop first if both);
    exit_sig at close -> next open. Returns trade DataFrame with master-calendar indices."""
    O, H, L, C = (P[k].values for k in ("open", "high", "low", "close"))
    E, X = entry.values, exit_sig.values
    R = rank.values if rank is not None else np.zeros_like(O)
    T = O.shape[0]
    rows = []
    for s in range(O.shape[1]):
        o, h, l, c = O[:, s], H[:, s], L[:, s], C[:, s]
        valid = np.flatnonzero(np.isfinite(c))
        if len(valid) == 0:
            continue
        last = valid[-1]
        sigs = np.flatnonzero(E[:, s])
        busy_until = -1
        for i in sigs:
            if i <= busy_until or i + 1 > last or not np.isfinite(o[i + 1]):
                continue
            ei = i + 1
            px = o[ei]
            sp = px * (1 - stop) if stop else -np.inf
            tp = px * (1 + tgt) if tgt else np.inf
            xi, xp, why = None, None, ""
            for j in range(ei, last + 1):
                if l[j] <= sp:
                    xi, xp, why = j, min(o[j], sp) if j > ei else sp, "stop"; break
                if h[j] >= tp:
                    xi, xp, why = j, max(o[j], tp) if j > ei else tp, "target"; break
                if j < last and (X[j, s] or j - ei + 1 >= max_hold):
                    xi, xp, why = j + 1, o[j + 1], "exit"; break
            if xi is None:
                xi, xp, why = last, c[last], "open/end"
            rows.append((s, i, ei, xi, px, xp, why, R[i, s]))
            busy_until = xi - 1 if why == "exit" else xi
    t = pd.DataFrame(rows, columns=["s", "sig_i", "entry_i", "exit_i", "entry_px", "exit_px", "why", "rank"])
    t["gross"] = t.exit_px / t.entry_px - 1
    t["net"] = t.gross - COST
    t["hold"] = (t.exit_i - t.entry_i).clip(lower=1)
    return t


def simulate_weinstein(P, cal):
    wk = cal.to_period("W-FRI")
    g = lambda df, how: getattr(df.groupby(wk), how)()
    Ow, Hw, Lw, Cw, Vw = g(P["open"], "first"), g(P["high"], "max"), g(P["low"], "min"), g(P["close"], "last"), g(P["volume"], "sum")
    Vw = Vw.where(Cw.notna())
    first_day = pd.Series(np.arange(len(cal)), index=cal).groupby(wk).first().values   # master idx of week's 1st day
    ma = Cw.rolling(30).mean()
    res = Hw.shift(1).rolling(10).max()
    sig = ((Cw > res) & (Cw > ma) & (ma > ma.shift(1)) & ((ma.shift(1) / ma.shift(11) - 1).abs() < 0.05)
           & (Vw >= 2 * Vw.shift(1).rolling(10).mean()) & (Cw.shift(1) <= res))
    ex = Cw < ma
    O = P["open"].values
    Cd = P["close"].values
    rows = []
    W = len(Cw)
    for s in range(Cw.shape[1]):
        sv, xv, cw = sig.values[:, s], ex.values[:, s], Cw.values[:, s]
        busy = -1
        for w in np.flatnonzero(sv):
            if w <= busy or w + 1 >= W:
                continue
            ei = first_day[w + 1]
            if not np.isfinite(O[ei, s]):
                continue
            xi = None
            for k in range(w + 1, W):
                if not np.isfinite(cw[k]):
                    break
                if xv[k] and k + 1 < W and np.isfinite(O[first_day[k + 1], s]):
                    xi, xp, why, busy = first_day[k + 1], O[first_day[k + 1], s], "exit", k
                    break
            if xi is None:
                lastd = np.flatnonzero(np.isfinite(Cd[:, s]))[-1]
                xi, xp, why, busy = lastd, Cd[lastd, s], "open/end", W
            rows.append((s, ei - 1, ei, xi, O[ei, s], xp, why, 0.0))
    t = pd.DataFrame(rows, columns=["s", "sig_i", "entry_i", "exit_i", "entry_px", "exit_px", "why", "rank"])
    t["gross"] = t.exit_px / t.entry_px - 1
    t["net"] = t.gross - COST
    t["hold"] = (t.exit_i - t.entry_i).clip(lower=1)
    return t


# ───────────────────────────── random baseline ─────────────────────────────
def random_baseline(t, O, cal, cond=None):
    """cond (T x N bool, optional): random stock-day must satisfy cond on the day BEFORE entry (the signal day)."""
    T, N = O.shape
    month = cal.to_period("M")
    month_idx = {m: np.flatnonzero(month == m) for m in month.unique()}
    out = np.full((len(t), N_RAND), np.nan)
    for k, (ei, h) in enumerate(zip(t.entry_i.values, t.hold.values)):
        days = month_idx[month[ei]]
        days = days[(days + h < T) & (days >= 1)]
        if len(days) == 0:
            continue
        got = []
        for _ in range(60):
            d = rng.choice(days, 3 * N_RAND)
            s = rng.integers(0, N, 3 * N_RAND)
            r = O[d + h, s] / O[d, s] - 1
            if cond is not None:
                r = np.where(cond[d - 1, s], r, np.nan)
            got.extend(r[np.isfinite(r)].tolist())
            if len(got) >= N_RAND:
                break
        out[k, : min(N_RAND, len(got))] = got[:N_RAND]
    return out - COST


def tstat(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else np.nan


# ───────────────────────────── portfolios ─────────────────────────────
def slot_portfolio(t, C, cal):
    """10 equal slots, first-come by entry day (ties: higher rank). Fixed 10% weight, 0.15% cost each side."""
    T = len(cal)
    tt = t.sort_values(["entry_i", "rank"], ascending=[True, False])
    open_exits, taken = [], []
    for r in tt.itertuples():
        open_exits = [x for x in open_exits if x > r.entry_i]
        if len(open_exits) < SLOTS:
            open_exits.append(r.exit_i)
            taken.append(r.Index)
    ret = np.zeros(T)
    inv = np.zeros(T)
    for r in t.loc[taken].itertuples():
        c = C[:, r.s]
        if r.exit_i == r.entry_i:
            ret[r.entry_i] += (r.exit_px / r.entry_px - 1 - COST) / SLOTS
            continue
        seg = np.empty(r.exit_i - r.entry_i + 1)
        seg[0] = c[r.entry_i] / r.entry_px - 1
        seg[1:-1] = c[r.entry_i + 1: r.exit_i] / c[r.entry_i: r.exit_i - 1] - 1
        seg[-1] = r.exit_px / c[r.exit_i - 1] - 1
        seg = np.nan_to_num(seg)
        seg[0] -= COST / 2
        seg[-1] -= COST / 2
        ret[r.entry_i: r.exit_i + 1] += seg / SLOTS
        inv[r.entry_i: r.exit_i] += 1 / SLOTS
    return pd.Series(ret, index=cal), pd.Series(inv, index=cal), len(taken)


def perf(daily: pd.Series):
    if len(daily) < 20:
        return np.nan, np.nan
    eq = (1 + daily).cumprod()
    yrs = (daily.index[-1] - daily.index[0]).days / 365.25
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    dd = (eq / eq.cummax() - 1).min()
    return cagr * 100, dd * 100


def momentum_book(P, cal):
    """MOM 12-1 top 30, month-end rank, first-open -> next first-open (as factor_rotation_lab). Also EW all."""
    O, C = P["open"], P["close"]
    per = cal.to_period("M")
    month_end = pd.Series(cal, index=cal).groupby(per).last()
    fo = O.groupby(per).first()
    members, mom, ew = {}, {}, {}
    held = pd.Index([])
    for me in month_end.values:
        me = pd.Timestamp(me)
        p0, p1 = me.to_period("M") + 1, me.to_period("M") + 2
        c = C.loc[:me]
        if len(c) < 260:
            continue
        ok = (c.notna().sum() >= 260) & (c.iloc[-1] > 20)
        m121 = c.iloc[-22] / c.iloc[-253] - 1
        univ = ok & m121.notna()
        pk = m121[univ].nlargest(30).index
        members[me.to_period("M")] = set(pk)
        if p1 in fo.index:
            nxt = fo.loc[p1] / fo.loc[p0] - 1
            turn = (len(pk.difference(held)) + len(held.difference(pk))) / 60
            mom[p0] = nxt[pk].mean() - turn * COST
            ew[p0] = nxt[univ[univ].index].mean()
            held = pk
    return members, pd.Series(mom), pd.Series(ew)


def clenow(P, nifty, cal):
    O, H, L, C = P["open"], P["high"], P["low"], P["close"]
    n = 90
    y = np.log(C)
    j = pd.Series(np.arange(len(cal), dtype=float), index=cal)
    Sy = y.rolling(n).sum()
    Sjy = y.mul(j, axis=0).rolling(n).sum()
    start = (j - n + 1)
    Sxy = Sjy.sub(Sy.mul(start, axis=0))               # sum x*y with x = 0..n-1
    xm = (n - 1) / 2
    varx = (n * n - 1) / 12                             # population var of 0..n-1
    cov = Sxy / n - xm * Sy / n
    slope = cov / varx
    vary = y.rolling(n).var(ddof=0)
    r2 = (cov ** 2) / (varx * vary)
    score = (np.exp(slope) ** 250 - 1) * r2
    sma100 = C.rolling(100).mean()
    gap = (O / C.shift() - 1).abs().rolling(n).max()
    tr = pd.concat([H - L, (H - C.shift()).abs(), (L - C.shift()).abs()]).groupby(level=0).max().reindex(cal)
    atr = tr.rolling(20).mean()
    ok = (C > sma100) & (gap <= 0.15) & score.notna() & atr.notna()
    nma = nifty.rolling(200).mean().reindex(cal)
    idx_on = (nifty.reindex(cal) > nma)
    wk = cal.to_period("W-FRI")
    week_last = pd.Series(np.arange(len(cal)), index=cal).groupby(wk).last().values
    week_first = pd.Series(np.arange(len(cal)), index=cal).groupby(wk).first().values
    Ov = O.values
    w = pd.Series(dtype=float)
    rets, dates, holds, names_log = [], [], [], []
    for k in range(len(week_last) - 2):
        t = week_last[k]
        if t < 260:
            continue
        sc = score.iloc[t].where(ok.iloc[t])
        nvalid = score.iloc[t].notna().sum()
        top = sc.dropna().nlargest(max(1, int(0.2 * nvalid)))
        keep = [s for s in w.index if s in top.index]
        new_w = {}
        px = C.iloc[t]
        for s in keep:
            new_w[s] = 0.001 / (atr.iloc[t][s] / px[s])
        if idx_on.iloc[t]:
            for s in top.index:
                if s in new_w:
                    continue
                ws = 0.001 / (atr.iloc[t][s] / px[s])
                if sum(new_w.values()) + ws > 1:
                    break
                new_w[s] = ws
        tot = sum(new_w.values())
        if tot > 1:                                       # held names re-sized above 100% -> scale
            new_w = {s: v / tot for s, v in new_w.items()}
        nw = pd.Series(new_w, dtype=float)
        turn = nw.sub(w, fill_value=0).abs().sum()
        d0, d1 = week_first[k + 1], week_first[k + 2]
        cols = [P["open"].columns.get_loc(s) for s in nw.index]
        r = Ov[d1, cols] / Ov[d0, cols] - 1 if len(cols) else np.array([])
        rets.append(float(np.nansum(nw.values * np.nan_to_num(r))) - turn * COST / 2)
        dates.append(cal[d0])
        holds.append(len(nw))
        names_log.append(set(nw.index))
        w = nw
    return pd.Series(rets, index=pd.DatetimeIndex(dates)), holds, names_log


# ───────────────────────────── reporting ─────────────────────────────
def summarize(name, t, rnd, cal, members, port_daily, inv, mom_m, ew_m, n_taken, rnd_c=None, cond_name=""):
    rows = []
    diff_c = t.net.values - np.nanmean(rnd_c, axis=1) if rnd_c is not None else None
    ed = cal[t.entry_i.values]
    sigm = cal[t.sig_i.values].to_period("M")
    in_mom = np.array([P_NAMES[s] in members.get(m - 1, set()) for s, m in zip(t.s.values, sigm)])
    diff = t.net.values - np.nanmean(rnd, axis=1)
    port_m = (1 + port_daily).groupby(port_daily.index.to_period("M")).prod() - 1
    port_m.index = port_m.index.to_timestamp()
    for half, m in (("2015-20", ed <= HALF), ("2021-26", ed > HALF)):
        if m.sum() < 5:
            rows.append({"strategy": name, "half": half, "n": int(m.sum())}); continue
        x, d, rr = t.net.values[m], diff[m], rnd[m]
        months = pd.Series(d).groupby(sigm[m]).mean()
        draw_means = np.nanmean(rr, axis=0)
        nm = m & ~in_mom
        pd_ = port_daily[(port_daily.index <= HALF) if half == "2015-20" else (port_daily.index > HALF)]
        pd_ = pd_[pd_.index >= "2016-01-01"] if half == "2015-20" else pd_
        cagr, mdd = perf(pd_)
        mh = mom_m[(mom_m.index <= HALF) if half == "2015-20" else (mom_m.index > HALF)]
        eh = ew_m[(ew_m.index <= HALF) if half == "2015-20" else (ew_m.index > HALF)]
        eh = eh[eh.index >= "2016-01-01"] if half == "2015-20" else eh
        both = pd.concat([port_m, mh], axis=1, join="inner").dropna()
        rows.append({
            "strategy": name, "half": half, "n": int(m.sum()), "trades_per_yr": round(m.sum() / (6 if half == "2021-26" else 5), 1),
            "avg_net_%": round(x.mean() * 100, 2), "win_%": round((x > 0).mean() * 100, 1),
            "PF": round(x[x > 0].sum() / -x[x < 0].sum(), 2) if (x < 0).any() else np.nan,
            "avg_hold_d": round(t.hold.values[m].mean(), 1),
            "rand_avg_%": round(np.nanmean(rr) * 100, 2), "edge_%": round(np.nanmean(d) * 100, 2),
            "t_naive": round(tstat(d), 2), "t_month_clustered": round(tstat(months.values), 2),
            "beats_draws_of_20": int((x.mean() > draw_means).sum()),
            "cond_baseline": cond_name,
            "edge_vs_cond_%": round(np.nanmean(diff_c[m]) * 100, 2),
            "t_vs_cond_clustered": round(tstat(pd.Series(diff_c[m]).groupby(sigm[m]).mean().values), 2),
            "pct_in_MOM30": round(in_mom[m].mean() * 100, 1),
            "edge_exMOM_%": round(np.nanmean(diff[nm]) * 100, 2) if nm.sum() > 5 else np.nan,
            "t_exMOM_clustered": round(tstat(pd.Series(diff[nm]).groupby(sigm[nm]).mean().values), 2) if nm.sum() > 5 else np.nan,
            "port_CAGR_%": round(cagr, 1), "port_maxDD_%": round(mdd, 1),
            "port_avg_invested_%": round(inv[pd_.index].mean() * 100, 0),
            "EW_N500_CAGR_%": round(((1 + eh).prod() ** (12 / len(eh)) - 1) * 100, 1),
            "MOM30_CAGR_%": round(((1 + mh).prod() ** (12 / len(mh)) - 1) * 100, 1),
            "corr_monthly_vs_MOM30": round(both.corr().iloc[0, 1], 2) if len(both) > 10 else np.nan,
        })
    return rows


def verdict(rows):
    h = [r for r in rows if "edge_%" in r]
    if len(h) < 2:
        return "FAIL (too few trades)"
    ok = all(r["edge_%"] > 0 and r["t_month_clustered"] >= 2 and r["avg_net_%"] > 0 for r in h)
    adds = all(np.isfinite(r.get("edge_exMOM_%", np.nan)) and r["edge_exMOM_%"] > 0 for r in h)
    if ok and adds:
        return "PASS"
    if ok:
        return "FAIL (edge only via MOM overlap)"
    return "FAIL"


def main():
    t0 = time.time()
    global P_NAMES
    P, nifty, cal = load_panels()
    P_NAMES = list(P["close"].columns)
    print(f"loaded {len(P_NAMES)} stocks x {len(cal)} days in {time.time()-t0:.0f}s")
    O, H, L, C, V = (P[k] for k in ("open", "high", "low", "close", "volume"))
    Ov, Cv = O.values, C.values
    sma = {n: C.rolling(n).mean() for n in (5, 50, 150, 200)}
    lo52, hi52 = L.rolling(252).min(), H.rolling(252).max()
    rs_raw = 0.4 * C.pct_change(63, fill_method=None) + 0.2 * C.pct_change(126, fill_method=None) \
        + 0.2 * C.pct_change(189, fill_method=None) + 0.2 * C.pct_change(252, fill_method=None)
    rs = rs_raw.rank(axis=1, pct=True)
    vol50 = V.rolling(50).mean().shift(1)
    nf = nifty.reindex(cal)
    mkt_up = (nf > nf.rolling(50).mean())

    members, mom_m, ew_m = momentum_book(P, cal)
    mom_m.index = mom_m.index.to_timestamp()
    ew_m.index = ew_m.index.to_timestamp()
    print(f"momentum book done {time.time()-t0:.0f}s")

    strategies, conds = {}, {}
    up200 = (C > sma[200]).values
    # 1 Minervini
    tt = ((C > sma[50]) & (sma[50] > sma[150]) & (sma[150] > sma[200]) & (sma[200] > sma[200].shift(21))
          & (C >= 1.30 * lo52) & (C >= 0.75 * hi52) & (rs >= 0.70))
    A = H.shift(16).rolling(15).max()       # high of sessions t-30..t-16
    B = H.shift(1).rolling(15).max()        # high of sessions t-15..t-1
    base_low = L.shift(1).rolling(30).min()
    mv_sig = tt & (A >= B) & (C > A) & (C.shift(1) <= A) & (base_low >= 0.65 * A) & (V > 1.5 * vol50)
    strategies["MINERVINI TT+VCP"] = simulate(P, mv_sig, C < sma[50], stop=0.075, tgt=0.20, rank=rs)
    conds["MINERVINI TT+VCP"] = ("random day passing Trend Template", tt.values)
    # 3 O'Neil
    h252 = H.shift(1).rolling(252).max()
    recent = H.shift(1).rolling(35).max()
    cand = (C > h252) & (recent < h252) & (V >= 1.4 * vol50) & mkt_up.values[:, None]
    Hv, Lv = H.values, L.values
    cm = cand.values.copy()
    for i, s in zip(*np.nonzero(cm)):
        w = Hv[i - 252:i, s]
        jj = int(np.nanargmax(w)) + i - 252
        depth = 1 - np.nanmin(Lv[jj:i, s]) / Hv[jj, s]
        cm[i, s] = 0.12 <= depth <= 0.33
    on_sig = pd.DataFrame(cm, index=cal, columns=C.columns)
    strategies["ONEIL cup-breakout"] = simulate(P, on_sig, pd.DataFrame(False, index=cal, columns=C.columns),
                                                stop=0.07, tgt=0.20, max_hold=250, rank=rs)
    # 4 Connors RSI2
    r2 = rsi_wilder(C, 2)
    strategies["CONNORS RSI2"] = simulate(P, (C > sma[200]) & (r2 < 5), C > sma[5], rank=-r2)
    conds["CONNORS RSI2"] = ("random day C>SMA200", up200)
    conds["ONEIL cup-breakout"] = ("random day C>SMA200 & NIFTY>50DMA", up200 & mkt_up.values[:, None])
    conds["WEINSTEIN stage2 wk"] = ("random day C>SMA200", up200)
    # 2 Weinstein
    strategies["WEINSTEIN stage2 wk"] = simulate_weinstein(P, cal)
    print(f"trade sims done {time.time()-t0:.0f}s")

    all_rows, trade_frames = [], []
    for name, t in strategies.items():
        t = t[cal[t.entry_i.values] >= "2015-06-01"].reset_index(drop=True)
        rnd = random_baseline(t, Ov, cal)
        rnd_c = random_baseline(t, Ov, cal, conds[name][1])
        pdaily, inv, ntk = slot_portfolio(t, Cv, cal)
        rows = summarize(name, t, rnd, cal, members, pdaily, inv, mom_m, ew_m, ntk, rnd_c, conds[name][0])
        yr = pd.DataFrame({"y": cal[t.entry_i.values].year, "net": t.net.values * 100,
                           "edge": (t.net.values - np.nanmean(rnd, axis=1)) * 100,
                           "edge_cond": (t.net.values - np.nanmean(rnd_c, axis=1)) * 100})
        print(name, "by year (avg net / edge vs random / edge vs conditional random, %):")
        print(yr.groupby("y").agg(n=("net", "size"), net=("net", "mean"), edge=("edge", "mean"),
                                  edge_cond=("edge_cond", "mean")).round(2).T.to_string())
        v = verdict(rows)
        for r in rows:
            r["verdict"] = v
        all_rows += rows
        print(f"{name}: {len(t)} trades, {v}  ({time.time()-t0:.0f}s)")

    # 5 Clenow (portfolio-level)
    cw, holds, names_log = clenow(P, nifty, cal)
    cm_ = (1 + cw).groupby(cw.index.to_period("M")).prod() - 1
    cm_.index = cm_.index.to_timestamp()
    # random same-count portfolios (weekly, equal weight, 20 draws)
    wk = cal.to_period("W-FRI")
    wf = pd.Series(np.arange(len(cal)), index=cal).groupby(wk).first().values
    pos = {d: k for k, d in enumerate(cal[wf])}
    rand_w = np.zeros((len(cw), N_RAND))
    for q, (d, nh) in enumerate(zip(cw.index, holds)):
        k = pos[d]
        if nh == 0 or k + 1 >= len(wf):
            continue
        r = Ov[wf[k + 1]] / Ov[wf[k]] - 1
        av = np.flatnonzero(np.isfinite(r))
        for z in range(N_RAND):
            rand_w[q, z] = r[rng.choice(av, min(nh, len(av)), replace=False)].mean() - COST * 0.25
    for half, m in (("2015-20", cw.index <= HALF), ("2021-26", cw.index > HALF)):
        x = cw[m]
        cagr, mdd = perf(x)
        rmon = pd.DataFrame(rand_w[m], index=x.index)
        rmon = (1 + rmon).groupby(rmon.index.to_period("M")).prod() - 1
        rmon.index = rmon.index.to_timestamp()
        xm = cm_[(cm_.index <= HALF) if half == "2015-20" else (cm_.index > HALF)]
        ex_rand = xm - rmon.mean(axis=1).reindex(xm.index)
        mh = mom_m.reindex(xm.index)
        eh = ew_m.reindex(xm.index)
        rc = [((1 + rmon[z]).prod() ** (12 / len(rmon)) - 1) * 100 for z in range(N_RAND)]
        # overlap with MOM30: average share of Clenow names that are in MOM top 30
        ov = []
        for d, nm in zip(cw.index[m], np.array(names_log, dtype=object)[m]):
            mem = members.get(d.to_period("M") - 1, set())
            if nm:
                ov.append(len(nm & mem) / len(nm))
        both = pd.concat([xm, mh], axis=1).dropna()
        all_rows.append({
            "strategy": "CLENOW stocks-on-move", "half": half, "n": int(m.sum()), "trades_per_yr": np.nan,
            "avg_net_%": round(xm.mean() * 100, 2), "avg_hold_d": np.nan,
            "rand_avg_%": round(rmon.mean(axis=1).mean() * 100, 2),
            "edge_%": round(ex_rand.mean() * 100, 2), "t_naive": round(tstat(ex_rand.values), 2),
            "t_month_clustered": round(tstat(ex_rand.values), 2),
            "beats_draws_of_20": int((cagr > np.array(rc)).sum()),
            "pct_in_MOM30": round(np.mean(ov) * 100, 1),
            "edge_exMOM_%": round((xm - mh).mean() * 100, 2), "t_exMOM_clustered": round(tstat((xm - mh).values), 2),
            "port_CAGR_%": round(cagr, 1), "port_maxDD_%": round(mdd, 1), "port_avg_invested_%": np.nan,
            "EW_N500_CAGR_%": round(((1 + eh).prod() ** (12 / len(eh)) - 1) * 100, 1),
            "MOM30_CAGR_%": round(((1 + mh).prod() ** (12 / len(mh)) - 1) * 100, 1),
            "corr_monthly_vs_MOM30": round(both.corr().iloc[0, 1], 2),
            "avg_names": round(np.mean(np.array(holds)[m]), 1),
        })
    cl = [r for r in all_rows if r["strategy"].startswith("CLENOW")]
    ok = all(r["edge_%"] > 0 and r["t_month_clustered"] >= 2 and r["avg_net_%"] > 0 for r in cl)
    adds = all(r["edge_exMOM_%"] > 0 for r in cl)
    for r in cl:
        r["verdict"] = "PASS" if ok and adds else ("FAIL (no edge over MOM30)" if ok else "FAIL")

    out = pd.DataFrame(all_rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(out.drop(columns=[c for c in ("avg_names",) if c in out]).to_string(index=False))
    print(f"\nsaved {OUT}  ({time.time()-t0:.0f}s)")
    print("NOTE: today's Nifty 500 list -> survivorship bias inflates all absolute returns (incl. EW and MOM).")


if __name__ == "__main__":
    main()
