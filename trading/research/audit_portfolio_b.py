"""Independent audit / stress test of Portfolio B (model_portfolio.py --variant B).

Re-implements the live engine's portfolio logic in a fast array form (same rule, same sizing: 1% risk,
max 10% per stock, max 10 stocks, 3% dust floor, sector cap only for mapped names, 50-DMA / stop / 120
session exits decided on the close and filled at the next open, 0.15% per side), checks it against the
engine's own replay ledger (data/backtests/pb_vs_mom/pb_replay), then varies entry price, costs,
parameters, time windows, universe, removes best trades, and compares with random entries.

Usage: python trading/research/audit_portfolio_b.py      (~3-5 min)
Output: data/backtests/audit_portfolio_b.csv
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import trading.research.efi_obv_vp_strategy as st
from trading.research.indicators import atr_wilder

N500 = ROOT / "data" / "stock_daily_n500"
OUT = ROOT / "data" / "backtests" / "audit_portfolio_b.csv"
LEDGER = ROOT / "data" / "backtests" / "pb_vs_mom" / "pb_replay" / "ledger.csv"
CAP = 300_000.0
M_START, M_END = "2016-02-01", "2026-11-30"

# copied from model_portfolio.py (importing it pulls in daily_signals and the NIFTY loader)
SECTOR = {}
for sec, names in {
    "Banks/Fin": ["AXISBANK", "HDFCBANK", "ICICIBANK", "KOTAKBANK", "SBIN", "BAJFINANCE", "BAJAJFINSV",
                  "SHRIRAMFIN", "JIOFIN", "HDFCLIFE", "SBILIFE"],
    "IT": ["TCS", "INFY", "HCLTECH", "TECHM", "WIPRO"],
    "Pharma/Health": ["SUNPHARMA", "CIPLA", "DRREDDY", "APOLLOHOSP", "MAXHEALTH"],
    "Auto": ["MARUTI", "M&M", "TMPV", "BAJAJ-AUTO", "EICHERMOT"],
    "Consumer": ["ITC", "HINDUNILVR", "NESTLEIND", "TATACONSUM", "ASIANPAINT", "TITAN", "TRENT", "ETERNAL", "INDIGO"],
    "Metals/Energy": ["TATASTEEL", "JSWSTEEL", "HINDALCO", "COALINDIA", "ONGC", "NTPC", "POWERGRID", "RELIANCE"],
    "Infra/Other": ["ADANIENT", "ADANIPORTS", "LT", "BEL", "ULTRACEMCO", "GRASIM", "BHARTIARTL"],
}.items():
    for n in names:
        SECTOR[n] = sec

BASE = dict(volx=2.0, up=0.01, clv=0.75, cw=10, hi_lb=252, quiet=120, rec=10, sma=50, atrm=0.5, maxhold=120)


# ─────────────────────────────── data ───────────────────────────────

def load():
    raw = {}
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        for f in sorted(N500.glob("*.csv")):
            try:
                d = st.load_stock(f)
            except Exception:
                continue
            if len(d) >= 300:
                raw[f.stem] = d
    syms = list(raw)
    cal = pd.DatetimeIndex(sorted(set().union(*[set(d["date"]) for d in raw.values()])))
    pos = {s: cal.get_indexer(raw[s]["date"]) for s in syms}
    return raw, syms, cal, pos


def panel(raw, syms, cal, pos, fn):
    T, N = len(cal), len(syms)
    out = {}
    for j, s in enumerate(syms):
        cols = fn(raw[s])
        for k, v in cols.items():
            if k not in out:
                out[k] = np.full((T, N), np.nan if v.dtype != bool else 0, dtype=float)
            out[k][pos[s], j] = np.asarray(v, dtype=float)
    return out


def sig_fn(P):
    def f(d):
        c, h, l, v = d["close"], d["high"], d["low"], d["volume"].astype(float)
        vol50 = v.rolling(50).mean()
        sma50 = c.rolling(50).mean()
        clv = ((c - l) / (h - l).replace(0, np.nan)).fillna(0.5)
        acc = (v >= P["volx"] * vol50) & (c / c.shift(1) - 1 >= P["up"]) & (clv >= P["clv"])
        cn = acc.astype(int).rolling(P["cw"]).sum()
        clu = (cn >= 2) & (cn.shift(1) < 2) & acc & (c > sma50)
        hh = h.rolling(P["hi_lb"]).max().shift(1)
        nh = (c > hh).astype(float)
        first = (nh == 1) & (nh.shift(1).rolling(P["quiet"]).max() == 0) & hh.notna()
        sig = first & clu.astype(int).rolling(P["rec"], min_periods=1).max().astype(bool)
        atr = atr_wilder(h, l, c, 14)
        return {"sig": sig.values, "stop": (l.rolling(3).min() - P["atrm"] * atr).values,
                "volx": (v / vol50).values, "smax": c.rolling(P["sma"]).mean().values}
    return f


def base_fn(d):
    c, v = d["close"], d["volume"].astype(float)
    return {"O": d["open"].values, "C": c.values, "turn50": (c * v).rolling(50).mean().values}


# ─────────────────────────────── simulator (mirrors model_portfolio.process_day, variant B) ───────────────────────────────

def simulate(B, S, syms, P, mode="close", cost=0.0015, slip=0.0, allow=None, exclude=frozenset()):
    O, C = B["O"], B["C"]
    sig, stopA, volx, smax = S["sig"], S["stop"], S["volx"], S["smax"]
    T, N = C.shape
    sect = [SECTOR.get(s) for s in syms]
    cash, nid = CAP, 0
    posn, pend_buy, pend_sell = [], [], set()
    eqs, trades = np.zeros(T), []
    for t in range(T):
        # 1) fills at today's open
        if pend_sell:
            keep = []
            for p in posn:
                if p["id"] in pend_sell and not np.isnan(O[t, p["j"]]):
                    px = O[t, p["j"]] * (1 - cost)
                    cash += p["qty"] * px
                    trades.append((p["j"], p["sig_t"], p["t"], t, p["px"], px, p["qty"] * (px - p["px"]), p["reason"]))
                    pend_sell.discard(p["id"])
                else:
                    keep.append(p)
            posn = keep
        if pend_buy:
            still = []
            for o in pend_buy:
                j = o["j"]
                if np.isnan(O[t, j]):
                    still.append(o); continue
                px = O[t, j] * (1 + slip) * (1 + cost)
                qty = min(o["qty"], math.floor(cash / px))
                if qty <= 0:
                    continue
                cash -= qty * px; nid += 1
                posn.append(dict(id=nid, j=j, qty=qty, px=px, t=t, sig_t=o["sig_t"], stop=o["stop"], last=O[t, j], reason=None))
            pend_buy = still
        # 2) mark to market
        eq = cash
        for p in posn:
            c = C[t, p["j"]]
            if not np.isnan(c):
                p["last"] = c
            eq += p["qty"] * p["last"]
        eqs[t] = eq
        # 3) exits on today's close
        for p in posn:
            if p["id"] in pend_sell:
                continue
            c = C[t, p["j"]]
            if np.isnan(c):
                continue
            held = t - p["t"]
            r = ("stop" if c < p["stop"] else "sma" if held > 0 and c < smax[t, p["j"]]
                 else "time" if held >= P["maxhold"] else None)
            if r:
                p["reason"] = r; pend_sell.add(p["id"])
        # 4) entries on today's close
        row = sig[t] > 0
        if allow is not None:
            row &= allow[t]
        cj = np.where(row)[0]
        if len(cj) == 0:
            continue
        held_j = {p["j"] for p in posn} | {o["j"] for o in pend_buy}
        cands = sorted((-volx[t, j], j) for j in cj if j not in held_j and (j, t) not in exclude)
        open_cnt = len(posn) + len(pend_buy)
        sc = {}
        for p in posn:
            k = sect[p["j"]] or f"?{p['j']}"
            sc[k] = sc.get(k, 0) + 1
        exposure = sum(p["qty"] * p["last"] for p in posn)
        committed = sum(o["qty"] * o["est"] for o in pend_buy)
        for _, j in cands:
            if open_cnt >= 10:
                break
            close, stop = C[t, j], stopA[t, j]
            sec = sect[j]
            if (sec is not None and sc.get(sec, 0) >= 3) or close <= stop or np.isnan(stop):
                continue
            sec = sec or f"?{j}"
            qty = math.floor(min(0.01 * eq / (close - stop), 0.10 * eq / close))
            room = eq - exposure - committed
            qty = min(qty, math.floor(max(room, 0) / close))
            if qty < 1 or qty * close < 0.03 * eq:
                continue
            if mode == "close":
                px = close * (1 + cost)
                qty = min(qty, math.floor(cash / px))
                if qty < 1:
                    continue
                cash -= qty * px; nid += 1
                posn.append(dict(id=nid, j=j, qty=qty, px=px, t=t, sig_t=t, stop=stop, last=close, reason=None))
                exposure += qty * close
            else:
                pend_buy.append(dict(j=j, qty=qty, stop=stop, est=close, sig_t=t))
                committed += qty * close
            open_cnt += 1
            sc[sec] = sc.get(sec, 0) + 1
    tr = pd.DataFrame(trades, columns=["j", "sig_t", "t_in", "t_out", "px_in", "px_out", "pnl", "reason"])
    tr["ret"] = tr["px_out"] / tr["px_in"] - 1
    tr["sym"] = [syms[j] for j in tr["j"]]
    return eqs, tr


# ─────────────────────────────── metrics ───────────────────────────────

def monthly(eqs, cal):
    e = pd.Series(eqs, index=cal)
    me = e.resample("ME").last()
    r = me.pct_change()
    r.index = r.index.to_period("M").to_timestamp()
    return r[(r.index >= M_START) & (r.index <= M_END)]


def pstats(r):
    r = r.dropna()
    if len(r) == 0:
        return np.nan, np.nan, np.nan
    eq = (1 + r).cumprod()
    cagr = (eq.iat[-1] ** (12 / len(r)) - 1) * 100
    dd = (eq / eq.cummax() - 1).min() * 100
    sh = r.mean() / r.std() * np.sqrt(12) if r.std() > 0 else 0
    return round(cagr, 1), round(dd, 1), round(sh, 2)


def summarize(section, variant, eqs, tr, cal, note=""):
    r = monthly(eqs, cal)
    a = pstats(r[r.index <= "2020-12-31"]); b = pstats(r[r.index > "2020-12-31"]); f = pstats(r)
    trc = tr[cal[tr["t_in"]] <= M_END] if len(tr) else tr
    return dict(section=section, variant=variant, cagr_1620=a[0], cagr_2126=b[0], cagr_all=f[0],
                dd_1620=a[1], dd_2126=b[1], sharpe_all=f[2], trades=len(trc),
                win_pct=round((trc["ret"] > 0).mean() * 100, 1) if len(trc) else np.nan,
                avg_trade_pct=round(trc["ret"].mean() * 100, 2) if len(trc) else np.nan, note=note)


def main():
    t0 = time.time()
    raw, syms, cal, pos = load()
    print(f"loaded {len(syms)} stocks, {len(cal)} sessions {cal[0].date()}..{cal[-1].date()}  ({time.time() - t0:.0f}s)")
    B = panel(raw, syms, cal, pos, base_fn)
    cache = {}

    def S_of(P):
        key = tuple(sorted((k, v) for k, v in P.items() if k != "maxhold"))
        if key not in cache:
            cache[key] = panel(raw, syms, cal, pos, sig_fn(P))
        return cache[key]

    rows = []
    S0 = S_of(BASE)
    eq0, tr0 = simulate(B, S0, syms, BASE)
    rows.append(summarize("2 reproduce", "base: close entry, 0.30% RT (my re-implementation)", eq0, tr0, cal))
    # compare with engine ledger
    if LEDGER.exists():
        L = pd.read_csv(LEDGER)
        mine = set(zip(tr0["sym"], cal[tr0["t_in"]].strftime("%Y-%m-%d")))
        eng = set(zip(L["symbol"], L["entry_date"]))
        both = len(mine & eng)
        note = f"engine ledger {len(L)} closed trades; mine {len(tr0)}; same (sym,entry date) {both}"
        print(note)
        rows[-1]["note"] = note
    print(rows[-1])

    # 3a entry point
    for lab, mode, slip in (("next-day open", "open", 0.0), ("next-day open + 0.2% slippage", "open", 0.002)):
        e, t = simulate(B, S0, syms, BASE, mode=mode, slip=slip)
        rows.append(summarize("3a entry", lab, e, t, cal))
    # gap after signal
    sj = np.where(S0["sig"] > 0)
    tt, jj = sj
    ok = tt + 1 < len(cal)
    g = B["O"][tt[ok] + 1, jj[ok]] / B["C"][tt[ok], jj[ok]] - 1
    gp = pd.Series(g, index=cal[tt[ok]]).dropna()
    rows.append(dict(section="3a entry", variant="next-open gap after ALL raw signals",
                     note=f"mean {gp.mean() * 100:.2f}% / median {gp.median() * 100:.2f}%, 2016-20 {gp[gp.index <= '2020-12-31'].mean() * 100:.2f}% "
                          f"2021-26 {gp[gp.index > '2020-12-31'].mean() * 100:.2f}%, n={len(gp)}"))
    # 3b costs
    for rt in (0.003, 0.005, 0.008):
        e, t = simulate(B, S0, syms, BASE, cost=rt / 2)
        rows.append(summarize("3b cost", f"close entry, {rt * 100:.1f}% round trip", e, t, cal))
        e, t = simulate(B, S0, syms, BASE, mode="open", slip=0.002, cost=rt / 2)
        rows.append(summarize("3b cost", f"open+0.2% entry, {rt * 100:.1f}% round trip", e, t, cal))
    # 3c parameters +/-20%
    for k, v in BASE.items():
        for f in (0.8, 1.2):
            nv = v * f
            if isinstance(v, int):
                nv = int(round(nv))
            P = dict(BASE, **{k: nv})
            e, t = simulate(B, S_of(P), syms, P)
            rows.append(summarize("3c params", f"{k} {v} -> {nv}", e, t, cal))
        print(f"  params {k} done ({time.time() - t0:.0f}s)")
    # 3d time
    r0 = monthly(eq0, cal)
    yr = r0.groupby(r0.index.year).apply(lambda x: (1 + x).prod() - 1)
    for y, v in yr.items():
        rows.append(dict(section="3d year", variant=str(y), cagr_all=round(v * 100, 1),
                         trades=int((cal[tr0["t_in"]].year == y).sum()),
                         avg_trade_pct=round(tr0.loc[cal[tr0["t_in"]].year == y, "ret"].mean() * 100, 2)))
    for a, b in (("2015", "2017"), ("2018", "2020"), ("2021", "2023"), ("2024", "2026")):
        x = r0[(r0.index >= f"{a}-01-01") & (r0.index <= f"{b}-12-31")]
        c, d, s = pstats(x)
        rows.append(dict(section="3d window", variant=f"{a}-{b}", cagr_all=c, dd_1620=d, sharpe_all=s,
                         note="2015 has no trades (52w + 120-session warm-up); window starts Feb 2016" if a == "2015" else ""))
    roll = (1 + r0).rolling(24).apply(np.prod, raw=True) ** 0.5 - 1
    roll = roll.dropna()
    rows.append(dict(section="3d rolling 2y", variant="24-month CAGR distribution",
                     note=f"min {roll.min() * 100:.1f}% (ending {roll.idxmin():%b %Y}), 25th {roll.quantile(.25) * 100:.1f}%, "
                          f"median {roll.median() * 100:.1f}%, max {roll.max() * 100:.1f}%, % windows < 0: {(roll < 0).mean() * 100:.0f}%, "
                          f"% windows < 8%: {(roll < 0.08).mean() * 100:.0f}%"))
    # 3e universe
    first = np.array([raw[s]["date"].iat[0] <= pd.Timestamp("2015-01-31") for s in syms])
    allow_old = np.broadcast_to(first, B["C"].shape)
    e, t = simulate(B, S0, syms, BASE, allow=allow_old)
    rows.append(summarize("3e universe", f"only {first.sum()} stocks with data from Jan 2015", e, t, cal))
    allow_liq = np.nan_to_num(B["turn50"]) >= 25e7
    e, t = simulate(B, S0, syms, BASE, allow=allow_liq)
    rows.append(summarize("3e universe", "only signal-day 50d avg turnover >= Rs 25 cr", e, t, cal))
    e, t = simulate(B, S0, syms, BASE, allow=allow_old & allow_liq)
    rows.append(summarize("3e universe", "old listings AND >= Rs 25 cr", e, t, cal))
    e, t = simulate(B, S0, syms, BASE, mode="open", slip=0.002, cost=0.0025, allow=allow_old & allow_liq)
    rows.append(summarize("3e universe", "old+liquid, open+0.2%, 0.5% RT (pessimistic combo)", e, t, cal))
    late_pnl = tr0.loc[~first[tr0["j"]], "pnl"].sum()
    rows.append(dict(section="3e universe", variant="P&L share from stocks listed after Jan 2015 (base run)",
                     note=f"{late_pnl / tr0['pnl'].sum() * 100:.0f}% of closed-trade P&L, {(~first[tr0['j']]).sum()} of {len(tr0)} trades"))
    # 3f survivorship proxy
    best = tr0.loc[tr0.groupby("j")["ret"].idxmax()]
    e, t = simulate(B, S0, syms, BASE, exclude=frozenset(zip(best["j"], best["sig_t"])))
    rows.append(summarize("3f drop winners", f"each stock's best trade removed ({len(best)} signals blocked)", e, t, cal))
    top10 = tr0.nlargest(10, "pnl")
    e, t = simulate(B, S0, syms, BASE, exclude=frozenset(zip(top10["j"], top10["sig_t"])))
    rows.append(summarize("3f drop winners", "top 10 winners (Rs P&L) removed", e, t, cal,
                          note=f"top 10 = {top10['pnl'].sum() / tr0['pnl'].sum() * 100:.0f}% of closed P&L: "
                               + ", ".join(f"{a} {c:+.0%}" for a, c in zip(top10["sym"], top10["ret"]))))
    top20 = tr0.nlargest(20, "pnl")
    e, t = simulate(B, S0, syms, BASE, exclude=frozenset(zip(top20["j"], top20["sig_t"])))
    rows.append(summarize("3f drop winners", "top 20 winners removed", e, t, cal))
    # 3g random baseline (trade level, same holding periods, same close-in / open-out convention, same cost)
    rng = np.random.default_rng(7)
    O, C = B["O"], B["C"]
    T = len(cal)
    tin, tout = tr0["t_in"].values, tr0["t_out"].values
    real = tr0["ret"].values
    halves = cal[tin] <= "2020-12-31"
    t_lo, t_hi = cal.get_indexer([pd.Timestamp("2016-01-01")], method="bfill")[0], cal.get_indexer([pd.Timestamp(M_END)], method="ffill")[0]
    res = {"same_date": [], "random_date": []}
    for mode in res:
        for _ in range(100):
            out = np.empty(len(tin))
            for k in range(len(tin)):
                h = tout[k] - tin[k]
                for _try in range(200):
                    a = tin[k] if mode == "same_date" else rng.integers(t_lo, min(t_hi, T - 1 - h))
                    j = rng.integers(0, C.shape[1])
                    ci, oo = C[a, j], O[a + h, j]
                    if not (np.isnan(ci) or np.isnan(oo)):
                        out[k] = oo * (1 - 0.0015) / (ci * (1 + 0.0015)) - 1
                        break
                else:
                    out[k] = np.nan
            res[mode].append((np.nanmean(out), np.nanmean(out[halves]), np.nanmean(out[~halves])))
        arr = np.array(res[mode])
        for i, lab in enumerate(("all", "2016-20", "2021-26")):
            rv = real.mean() if i == 0 else real[halves].mean() if i == 1 else real[~halves].mean()
            pct = (arr[:, i] < rv).mean() * 100
            rows.append(dict(section="3g random", variant=f"{mode} random stock, same hold, {lab}",
                             avg_trade_pct=round(rv * 100, 2),
                             note=f"real beats {pct:.0f}% of 100 draws; random mean {arr[:, i].mean() * 100:.2f}%, "
                                  f"95th {np.percentile(arr[:, i], 95) * 100:.2f}%"))
    # 3g-bis: random stock on the SAME signal day with the SAME exit rules (stop / 50-DMA / 120 sessions)
    stopA, smax = S0["stop"], S0["smax"]
    draws = []
    for _ in range(100):
        out = np.full(len(tr0), np.nan)
        for k, ts in enumerate(tr0["sig_t"].values):
            for _try in range(200):
                j = rng.integers(0, C.shape[1])
                ci, sp = C[ts, j], stopA[ts, j]
                if np.isnan(ci) or np.isnan(sp) or ci <= sp:
                    continue
                s, px_out = ts + 1, np.nan
                while s < T - 1:
                    c = C[s, j]
                    if not np.isnan(c):
                        hd = s - ts
                        if c < sp or c < smax[s, j] or hd >= BASE["maxhold"]:
                            px_out = O[s + 1, j] if not np.isnan(O[s + 1, j]) else c
                            break
                    s += 1
                if not np.isnan(px_out):
                    out[k] = px_out * (1 - 0.0015) / (ci * (1 + 0.0015)) - 1
                break
        draws.append((np.nanmean(out), np.nanmean(out[halves]), np.nanmean(out[~halves])))
    arr = np.array(draws)
    for i, lab in enumerate(("all", "2016-20", "2021-26")):
        rv = real.mean() if i == 0 else real[halves].mean() if i == 1 else real[~halves].mean()
        rows.append(dict(section="3g random", variant=f"same-day random stock, SAME exit rules, {lab}",
                         avg_trade_pct=round(rv * 100, 2),
                         note=f"real beats {(arr[:, i] < rv).mean() * 100:.0f}% of 100 draws; random mean {arr[:, i].mean() * 100:.2f}%, "
                              f"95th {np.percentile(arr[:, i], 95) * 100:.2f}%"))
    # integrity: big unadjusted gaps inside holds
    bad = []
    for _, x in tr0.iterrows():
        seg = C[x["t_in"]:x["t_out"] + 1, x["j"]]
        o = O[x["t_in"] + 1:x["t_out"] + 1, x["j"]]
        g = o / seg[:-1] - 1
        if np.nanmin(g, initial=0) < -0.25 or np.nanmax(g, initial=0) > 0.3:
            bad.append(f"{x['sym']} {cal[x['t_in']].date()}")
    rows.append(dict(section="1 integrity", variant="trades with an overnight gap < -25% or > +30% while held",
                     note=f"{len(bad)}: " + "; ".join(bad[:10])))
    # exit-reason mix and hold
    rows.append(dict(section="1 integrity", variant="exit reasons (base)",
                     note=", ".join(f"{k} {v}" for k, v in tr0["reason"].value_counts().items())
                          + f"; median hold {np.median(tout - tin):.0f} sessions"))
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 140); pd.set_option("display.max_rows", 200)
    print(df.to_string(index=False))
    print(f"\nsaved {OUT}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
