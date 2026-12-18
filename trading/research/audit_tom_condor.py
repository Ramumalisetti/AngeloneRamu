"""Independent audit / stress test of (A) NIFTY Turn-of-Month + Aroon 25 and (B) weekly iron condor (2x-credit stop).

A. TOM: window shift +/-1 day, entry at close / 15:15 / next open, costs x2, year-by-year; Aroon: n and level +/-20%,
   cost x2, execution-timing variants.
B. Condor: rebuild the weekly condor with REAL NSE bhavcopy closes (data/nse_optidx, Nov 2024-Dec 2026) and compare
   with the Black-Scholes(VIX) model on the SAME weeks/strikes; stop at 2x credit checked at daily close; cost 0-3 pts/leg.

Usage: python trading/research/audit_tom_condor.py     (about 1-2 min)
Outputs: data/backtests/audit_tom_condor.csv (summary) and audit_tom_condor_weeks.csv (per-week condor detail)
"""
from __future__ import annotations

import glob
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import trading.research.nifty_swing_strategies as ns
import trading.research.nifty_ai_lab as lab
from trading.research.option_selling_lab import bs

LOT = 65
OUT = ROOT / "data" / "backtests"
ROWS = []          # summary rows


def add(section, name, **kw):
    ROWS.append({"section": section, "name": name, **kw})


def dd_of(x):
    eq = np.cumsum(x)
    return float((np.maximum.accumulate(np.maximum(eq, 0)) - eq).max()) if len(eq) else 0.0


# ───────────────────────────── A. Turn of month ─────────────────────────────
def load_1515():
    f = ROOT / "data" / "index_1m" / "NIFTY_1m.csv"
    m = pd.read_csv(f, parse_dates=["datetime"])
    m = m[m["datetime"].dt.strftime("%H:%M") == "15:15"]
    return pd.Series(m["open"].values, index=m["datetime"].dt.tz_localize(None).dt.normalize())


def tom_trades(df, B=3, A=3, d_s=0, d_e=0, entry="open", exit_="open", cost=0.0005, p1515=None):
    o, c = df["open"].values, df["close"].values
    ym = df["date"].dt.to_period("M")
    last_idx = df.groupby(ym).cumcount(ascending=False).eq(0)
    Ls = np.where(last_idx.values)[0][:-1]       # month-last session; drop the (incomplete) current month
    bb = df["before_break"].values
    out = []
    for L in Ls:
        s, e = L - (B - 1) + d_s, L + A + d_e
        if s < 2 or e + 1 >= len(df) or bb[s - 1:e + 1].any():
            continue
        if entry == "open": px_in = o[s]
        elif entry == "prev_close": px_in = c[s - 1]
        elif entry == "p1515":
            dt = df["date"].iat[s - 1]
            if p1515 is None or dt not in p1515.index: continue
            px_in = float(p1515[dt])
        elif entry == "next_open": px_in = o[s + 1]
        px_out = o[e + 1] if exit_ == "open" else c[e]
        r = px_out / px_in - 1 - cost
        out.append({"entry": df["date"].iat[s], "ret": r, "rs": r * px_in * LOT})
    return pd.DataFrame(out)


def tom_summary(name, t, section="TOM"):
    if t.empty: return
    y = t["entry"].dt.year
    for lbl, a, b in (("2010-19", 2010, 2019), ("2020-26", 2020, 2026), ("2024-26", 2024, 2026), ("all", 2010, 2026)):
        x = t[(y >= a) & (y <= b)]
        if x.empty: continue
        yrs = (x["entry"].max() - x["entry"].min()).days / 365.25 + 1 / 12
        add(section, name, period=lbl, n=len(x), win=round((x["rs"] > 0).mean() * 100, 1), avg_pct=round(x["ret"].mean() * 100, 3),
            rs_yr=int(x["rs"].sum() / yrs), worst=int(x["rs"].min()), dd=int(dd_of(x["rs"].values)))


def run_tom(df):
    print("\n=== A1. TURN OF MONTH ===")
    p1515 = load_1515()
    variants = {
        "base open->open (3 before, 3 after)": dict(),
        "shift window 1 day EARLIER": dict(d_s=-1, d_e=-1),
        "shift window 1 day LATER": dict(d_s=1, d_e=1),
        "start 1 day earlier only": dict(d_s=-1),
        "start 1 day later only": dict(d_s=1),
        "end 1 day earlier only": dict(d_e=-1),
        "end 1 day later only": dict(d_e=1),
        "entry prev CLOSE (15:30 proxy)": dict(entry="prev_close"),
        "entry prev 15:15 bar (2025-26 only)": dict(entry="p1515", p1515=p1515),
        "entry NEXT open (miss by 1 day)": dict(entry="next_open"),
        "exit at close of last day": dict(exit_="close"),
        "costs x2 (0.10% r/t)": dict(cost=0.001),
        "costs x4 (0.20% r/t)": dict(cost=0.002),
    }
    res = {}
    for k, kw in variants.items():
        t = tom_trades(df, **kw)
        res[k] = t
        tom_summary(k, t)
    t0 = tom_trades(df); t1 = tom_trades(df, entry="p1515", p1515=p1515); tc = tom_trades(df, entry="prev_close")
    keep = t1["entry"]
    for nm, t in (("open", t0), ("p1515", t1), ("prev_close", tc)):
        x = t[t["entry"].isin(keep)]
        add("TOM", f"SAME-MONTHS {nm}", period="2024-12..2026", n=len(x), win=round((x['rs'] > 0).mean() * 100, 1),
            avg_pct=round(x["ret"].mean() * 100, 3), rs_yr=int(x["rs"].sum() / 2.0), worst=int(x["rs"].min()), dd=int(dd_of(x["rs"].values)))
    yy = {}
    for k in ("base open->open (3 before, 3 after)", "entry prev CLOSE (15:30 proxy)", "costs x2 (0.10% r/t)", "entry NEXT open (miss by 1 day)"):
        t = res[k]; yy[k[:22]] = t.groupby(t["entry"].dt.year)["rs"].sum().round(0)
    yt = pd.DataFrame(yy).fillna(0).astype(int)
    print(yt.to_string())
    for yr, row in yt.iterrows():
        for k, v in row.items(): add("TOM_year", k, period=int(yr), rs_yr=int(v))
    ind = lab.add_trend_indicators(ns.add_indicators(df)).reset_index(drop=True)
    tr, d = ns.backtest(ind, ns.STRATEGIES["S8 Turn-of-Month"], "TOM")
    e = pd.DataFrame([t.__dict__ for t in tr])
    mine = tom_trades(df); mine = mine[mine["entry"] >= e["entry_date"].min()]
    add("TOM", "ENGINE vs mine", period="all", n=len(e), avg_pct=round(e["ret_pct"].mean(), 3), rs_yr=int(e["rs_per_lot"].sum() / 16.0),
        note=f"mine n={len(mine)} avg={mine['ret'].mean()*100:.3f}%")
    ret = df["close"].pct_change()
    add("TOM", "unconditional buy&hold avg daily %", period="all", avg_pct=round(ret.mean() * 100, 4))
    return res


def run_aroon(df):
    print("\n=== A2. AROON ===")
    base_cost = ns.COST_ROUND_TRIP
    cache = {}
    for n_ in (20, 25, 30):
        ind = lab.add_trend_indicators(ns.add_indicators(df), n_aroon=n_).reset_index(drop=True)
        cache[n_] = ind
        for lvl in (56, 70, 84):
            for cm in (1, 2):
                ns.COST_ROUND_TRIP = base_cost * cm
                tr, d = ns.backtest(ind, lab.make_aroon(lvl), "aroon")
                if not tr: continue
                t = pd.DataFrame([x.__dict__ for x in tr])
                y = t["entry_date"].dt.year
                for lbl, a, b in (("2010-19", 2010, 2019), ("2020-26", 2020, 2026), ("2024-26", 2024, 2026)):
                    x = t[(y >= a) & (y <= b)]
                    if x.empty: continue
                    yrs = {"2010-19": 9.2, "2020-26": 7.0, "2024-26": 3.0}[lbl]
                    r = x["ret_pct"]
                    pf = r[r > 0].sum() / -r[r <= 0].sum() if (r <= 0).any() else np.inf
                    add("AROON", f"n={n_} lvl={lvl} cost x{cm}", period=lbl, n=len(x), win=round((r > 0).mean() * 100, 1),
                        avg_pct=round(r.mean(), 2), pf=round(pf, 2), rs_yr=int(x["rs_per_lot"].sum() / yrs),
                        worst=int(x["rs_per_lot"].min()), dd=int(dd_of(x["rs_per_lot"].values)))
    ns.COST_ROUND_TRIP = base_cost
    ind = cache[25]
    tr, _ = ns.backtest(ind, lab.make_aroon(70), "aroon")
    t = pd.DataFrame([x.__dict__ for x in tr])
    o, c = ind["open"].values, ind["close"].values
    pos = {d: i for i, d in enumerate(ind["date"])}
    var = {"base next-open": [], "signal-day close (15:15 fill)": [], "delayed 1 day (next-next open)": []}
    for x in t.itertuples():
        i, j = pos[x.entry_date], pos[x.exit_date]
        if x.exit_reason == "Open at end" or j + 1 >= len(ind): continue
        for k, (pi, po) in {"base next-open": (o[i], o[j]), "signal-day close (15:15 fill)": (c[i - 1], c[j - 1]),
                            "delayed 1 day (next-next open)": (o[i + 1], o[j + 1])}.items():
            r = po / pi - 1 - ns.COST_ROUND_TRIP
            var[k].append({"entry": x.entry_date, "ret": r, "rs": r * pi * LOT})
    for k, v in var.items():
        tv = pd.DataFrame(v); y = tv["entry"].dt.year
        for lbl, a, b, yrs in (("2010-19", 2010, 2019, 9.2), ("2020-26", 2020, 2026, 7.0), ("2024-26", 2024, 2026, 3.0)):
            x = tv[(y >= a) & (y <= b)]
            add("AROON_exec", k, period=lbl, n=len(x), win=round((x["rs"] > 0).mean() * 100, 1), avg_pct=round(x["ret"].mean() * 100, 2),
                rs_yr=int(x["rs"].sum() / yrs), worst=int(x["rs"].min()))
    yy = t.groupby(t["entry_date"].dt.year).agg(n=("rs_per_lot", "size"), rs=("rs_per_lot", "sum"))
    print(yy.round(0).astype(int).T.to_string())
    for yr, r in yy.iterrows(): add("AROON_year", "base n=25 lvl=70", period=int(yr), n=int(r["n"]), rs_yr=int(r["rs"]))
    return t


# ───────────────────────────── B. Condor ─────────────────────────────
STEP = 50
OI_MIN = 20000   # flag: any leg with OI below this = thin / stale-price risk
FEES = 100.0     # Rs per condor round trip (brokerage + STT/charges, rough)


def load_opts():
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / "data" / "nse_optidx" / "nifty_*.csv")))])
    d = d[d["close"].notna()]
    return {k: g.set_index(["type", "strike"])[["close", "oi"]] for k, g in d.groupby(["date", "expiry"])}


def combo(legs, getp):
    sc, sp, lc, lp = legs
    v = [getp("CE", sc), getp("PE", sp), getp("CE", lc), getp("PE", lp)]
    if any(x is None or (isinstance(x, float) and np.isnan(x)) for x in v): return np.nan
    return v[0] + v[1] - v[2] - v[3]


def run_condor(df):
    print("\n=== B. CONDOR real vs model ===")
    opts = load_opts()
    nif = df.set_index("date")
    dates = list(nif.index)
    dpos = {d: i for i, d in enumerate(dates)}
    exps = sorted({k[1] for k in opts})
    last_data = max(k[0] for k in opts)
    weeks = []
    for a, b in zip(exps[:-1], exps[1:]):
        if b > last_data or (a, b) not in opts: continue
        P, N = pd.Timestamp(a), pd.Timestamp(b)
        if P not in dpos or N not in dpos: continue
        i0, i1 = dpos[P], dpos[N]
        days = i1 - i0
        s = float(nif["close"].iat[i0]); vol = float(nif["vix"].iat[i0]) / 100
        t = days / 252
        em = s * vol * math.sqrt(t)
        sc, sp = math.ceil((s + em) / STEP) * STEP, math.floor((s - em) / STEP) * STEP
        lc, lp = math.ceil((s + 2 * em) / STEP) * STEP, math.floor((s - 2 * em) / STEP) * STEP
        legs = (float(sc), float(sp), float(lc), float(lp))
        chain0 = opts[(a, b)]
        def px0(typ, k, ch=chain0):
            return float(ch.at[(typ, k), "close"]) if (typ, k) in ch.index else None
        credit_r = combo(legs, px0)
        oi = [chain0.at[(ty, k), "oi"] if (ty, k) in chain0.index else 0 for ty, k in (("CE", sc), ("PE", sp), ("CE", lc), ("PE", lp))]
        sT = float(nif["close"].iat[i1])
        final = max(0.0, sT - sc) + max(0.0, sp - sT) - max(0.0, sT - lc) - max(0.0, lp - sT)
        last_real = {}
        for (ty, k) in (("CE", sc), ("PE", sp), ("CE", lc), ("PE", lp)):
            if px0(ty, k) is not None: last_real[(ty, k)] = px0(ty, k)
        path = []
        for i in range(i0 + 1, i1):
            d = dates[i]; ch = opts.get((d.strftime("%Y-%m-%d"), b))
            def pxd(typ, k, ch=ch):
                if ch is not None and (typ, k) in ch.index:
                    last_real[(typ, k)] = float(ch.at[(typ, k), "close"])
                return last_real.get((typ, k))
            cr = combo(legs, pxd)
            sd, vd = float(nif["close"].iat[i]), float(nif["vix"].iat[i]) / 100
            tr_ = (i1 - i) / 252
            cm = (bs(sd, sc, tr_, vd, True) + bs(sd, sp, tr_, vd, False) - bs(sd, lc, tr_, vd, True) - bs(sd, lp, tr_, vd, False))
            path.append((d, cr, cm))
        credit_m = bs(s, sc, t, vol, True) + bs(s, sp, t, vol, False) - bs(s, lc, t, vol, True) - bs(s, lp, t, vol, False)
        weeks.append(dict(entry=P, expiry=N, days=days, spot=s, vix=vol * 100, sc=sc, sp=sp, lc=lc, lp=lp,
                          credit_real=credit_r, credit_model=credit_m, final=final, sT=sT, move_pct=(sT / s - 1) * 100,
                          min_oi=min(oi), thin=(min(oi) < OI_MIN), path=path,
                          p_sc=px0("CE", sc), p_sp=px0("PE", sp), p_lc=px0("CE", lc), p_lp=px0("PE", lp),
                          m_sc=bs(s, sc, t, vol, True), m_sp=bs(s, sp, t, vol, False)))
    W = pd.DataFrame(weeks)
    W["missing"] = W["credit_real"].isna()
    print(f"weeks {len(W)}, missing real legs {int(W['missing'].sum())}, thin-OI weeks {int(W['thin'].sum())}")

    def pnl(w, which, stop_x, c):
        credit = w["credit_real"] if which == "real" else w["credit_model"]
        if credit is None or np.isnan(credit): return np.nan, False
        for (d, cr, cm) in w["path"]:
            cost = cr if which == "real" else cm
            if cost is None or np.isnan(cost): continue
            if stop_x and (cost - credit) >= stop_x * credit:
                return (credit - cost - 8 * c) * LOT - FEES, True       # 4 legs in + 4 legs out
        return (credit - w["final"] - 4 * c) * LOT - FEES, False          # settled: no exit slippage

    def summ(name, which, stop_x, c, sel):
        x = W[sel]
        v = [pnl(w, which, stop_x, c) for _, w in x.iterrows()]
        p = np.array([a for a, _ in v], dtype=float); st = np.array([b for _, b in v])
        yrs = (x["expiry"].max() - x["entry"].min()).days / 365.25
        cr = x["credit_real"] if which == "real" else x["credit_model"]
        add("CONDOR", name, period="Nov24-Dec26", n=len(p), win=round((p > 0).mean() * 100, 1), avg_credit_pts=round(float(cr.mean()), 2),
            rs_yr=int(p.sum() / yrs), worst=int(p.min()), dd=int(dd_of(p)), stops=int(st.sum()), avg_rs_wk=int(p.mean()))

    sel_ok = ~W["missing"]
    for c in (0, 1, 2, 3):
        for stop_x, lbl in ((None, "hold"), (2.0, "stop2x")):
            summ(f"REAL  {lbl} cost {c}pt/leg", "real", stop_x, c, sel_ok)
            summ(f"MODEL {lbl} cost {c}pt/leg", "model", stop_x, c, sel_ok)
    ok_liq = sel_ok & ~W["thin"]
    for stop_x, lbl in ((None, "hold"), (2.0, "stop2x")):
        summ(f"REAL  {lbl} cost 2pt/leg | liquid only", "real", stop_x, 2, ok_liq)
        summ(f"MODEL {lbl} cost 2pt/leg | liquid only", "model", stop_x, 2, ok_liq)
    for sx in (1.0, 3.0):
        summ(f"REAL  stop{sx}x cost 2pt/leg", "real", sx, 2, sel_ok)
    for col, which, sx in (("pnl_real_hold_c2", "real", None), ("pnl_real_stop_c2", "real", 2.0),
                           ("pnl_model_hold_c2", "model", None), ("pnl_model_stop_c2", "model", 2.0)):
        W[col] = [pnl(w, which, sx, 2)[0] for _, w in W.iterrows()]
    W["real_stopped"] = [pnl(w, "real", 2.0, 2)[1] for _, w in W.iterrows()]
    W["model_stopped"] = [pnl(w, "model", 2.0, 2)[1] for _, w in W.iterrows()]
    x = W[sel_ok]
    add("CONDOR", "credit ratio real/model (mean of weekly)", period="Nov24-Dec26", avg_credit_pts=round(float((x["credit_real"] / x["credit_model"]).mean()), 3),
        note=f"corr(weekly pnl real,model hold c2)={x['pnl_real_hold_c2'].corr(x['pnl_model_hold_c2']):.2f}")
    add("CONDOR", "short-leg mean price real vs model", period="Nov24-Dec26",
        note=f"CE real {x['p_sc'].mean():.1f} model {x['m_sc'].mean():.1f} | PE real {x['p_sp'].mean():.1f} model {x['m_sp'].mean():.1f}")
    add("CONDOR", "realized vs VIX-implied weekly move", period="Nov24-Dec26",
        note=f"mean |move| {W['move_pct'].abs().mean():.2f}% vs implied {(W['vix']/100*np.sqrt(W['days']/252)*100).mean():.2f}%")
    W.drop(columns=["path"]).to_csv(OUT / "audit_tom_condor_weeks.csv", index=False)
    print("\nworst 6 real-hold weeks:")
    print(W.sort_values("pnl_real_hold_c2").head(6)[["entry", "expiry", "spot", "vix", "move_pct", "credit_real", "credit_model",
                                                    "pnl_real_hold_c2", "pnl_real_stop_c2", "pnl_model_hold_c2", "min_oi"]].round(1).to_string())
    print("thin weeks:")
    print(W[W["thin"]][["entry", "min_oi", "credit_real"]].round(1).to_string())
    return W


def main():
    df = ns.load_data().reset_index(drop=True)
    run_tom(df)
    run_aroon(df)
    run_condor(df)
    S = pd.DataFrame(ROWS)
    OUT.mkdir(parents=True, exist_ok=True)
    S.to_csv(OUT / "audit_tom_condor.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 70, "display.max_rows", 500)
    for sec in ("TOM", "AROON_exec", "CONDOR"):
        print(f"\n--- {sec} ---")
        print(S[S["section"] == sec].dropna(axis=1, how="all").drop(columns="section").to_string(index=False))
    a = S[(S["section"] == "AROON") & (S["period"].isin(["2020-26", "2024-26"]))].dropna(axis=1, how="all")
    print("\n--- AROON grid ---"); print(a.drop(columns="section").to_string(index=False))


if __name__ == "__main__":
    main()
