"""Independent audit / stress test of the MOM 12-1 top-30 Nifty 500 monthly portfolio.

Own vectorised engine (decide on close of day t, fill at open of t+1, hold open->open), costs on true
drifted-weight turnover. Panels: 'lab' = factor_rotation_lab.load_panel (drops any stock with a >30% gap
in its WHOLE history), 'live' = load_stock split-adjusted + rolling 260d gap filter (as the live code).
Usage: python trading/research/audit_momentum.py     -> data/backtests/audit_momentum.csv
"""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from trading.research import factor_rotation_lab as lab          # noqa: E402
from trading.research.efi_obv_vp_strategy import load_stock       # noqa: E402

ROWS = []


def panel_live():
    op, cl, tv = {}, {}, {}
    for p in sorted((ROOT / "data" / "stock_daily_n500").glob("*.csv")):
        with contextlib.redirect_stdout(io.StringIO()):
            d = load_stock(p)
        d = d.drop_duplicates("date").set_index("date")
        op[p.stem], cl[p.stem] = d["open"], d["close"]
        tv[p.stem] = (d["close"] * d["volume"]).rolling(60, min_periods=40).median() / 1e7
    return pd.DataFrame(op), pd.DataFrame(cl), pd.DataFrame(tv)


class Data:
    def __init__(self, mode):
        O, C, TV = lab.load_panel() if mode == "lab" else panel_live()
        self.mode = mode
        self.O, self.C, self.TV = O, C, TV
        self.Of, self.Cf = O.ffill(), C.ffill()
        self.hist = C.notna().cumsum()
        gap = (O / C.shift(1) - 1).abs() > 0.30
        self.gap260 = gap.astype(float).rolling(260, min_periods=1).max() > 0
        self.vol = self.Cf.pct_change(fill_method=None).rolling(250, min_periods=200).std()
        self.first = C.apply(lambda s: s.first_valid_index())
        self.pre2015 = (self.first <= pd.Timestamp("2015-01-15"))
        self.tvrank = TV.rank(axis=1, ascending=False)
        n = pd.read_csv(ROOT / "data" / "index_daily" / "NIFTY_1D.csv")
        n["date"] = pd.to_datetime(n["datetime"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
        self.nifty = n.drop_duplicates("date").set_index("date")["open"]
        self.idx = C.index

    def schedule(self, reb):
        s = pd.Series(range(len(self.idx)), index=self.idx)
        per = s.groupby(self.idx.to_period("M"))
        if reb == "ME":
            dec = per.last()
        else:
            dec = per.apply(lambda x: x.iloc[reb - 1] if len(x) >= reb else np.nan).dropna()
        dec = dec.astype(int).values
        # drop the incomplete current month (last decision must be followed by a later fill)
        return dec[dec + 1 < len(self.idx) - 1]


def run(D, L=252, skip=21, N=30, w="eq", reb="ME", cost=0.003, slip=0.0, slip_sell=False,
        min_tv=0.0, pre2015=False, topk=None, gapmode=None, rand=0, seed=1):
    gapmode = gapmode or ("lab" if D.mode == "lab" else "roll")
    dec = D.schedule(reb)
    fills = dec + 1
    Cf, Of = D.Cf.values, D.Of.values
    mom = (D.Cf.shift(skip) / D.Cf.shift(L) - 1).values
    ok = (D.hist.values >= 260) & (Cf > 20) & D.C.notna().values & np.isfinite(mom)
    if min_tv:
        ok &= (D.TV.values >= min_tv)
    if pre2015:
        ok &= D.pre2015.values[None, :]
    if topk:
        ok &= (D.tvrank.values <= topk)
    if gapmode == "roll":
        ok &= ~D.gap260.values
    vol = D.vol.values
    rng = np.random.default_rng(seed)
    cside = cost / 2
    eq, prev_w, prev_idx = 1.0, None, None
    prs, ew, rnd, dates, turns, curve = [], [], [], [], [], []
    for k in range(len(fills) - 1):
        d, f0, f1 = dec[k], fills[k], fills[k + 1]
        elig = np.where(ok[d])[0]
        if len(elig) < N:
            continue
        top = elig[np.argsort(-mom[d, elig])[:N]]
        if w == "eq":
            wt = np.full(N, 1.0 / N)
        else:
            iv = 1.0 / vol[d, top]
            iv = np.where(np.isfinite(iv), iv, np.nanmedian(iv))
            wt = iv / iv.sum()
        r = Of[f1, top] / Of[f0, top] - 1
        r = np.where(np.isfinite(r), r, 0.0)
        # turnover vs drifted previous weights
        newv = np.zeros(Cf.shape[1]); newv[top] = wt
        if prev_w is None:
            dw = newv.copy()
        else:
            dw = newv - prev_w
        buy, sell = np.clip(dw, 0, None).sum(), np.clip(-dw, 0, None).sum()
        c = cside * (buy + sell) + slip * buy + (slip * sell if slip_sell else 0.0)
        g = float((wt * r).sum())
        # daily curve for drawdown
        seg = Cf[f0:f1, :][:, top] / Of[f0, top]
        seg = np.where(np.isfinite(seg), seg, 1.0)
        daily = eq * (1 - c) * (seg @ wt)
        curve.append(pd.Series(daily, index=D.idx[f0:f1]))
        eq = eq * (1 - c) * (1 + g)
        prs.append((1 - c) * (1 + g) - 1)
        dates.append(D.idx[f0])
        turns.append((buy + sell) / 2)
        pw = np.zeros(Cf.shape[1]); pw[top] = wt * (1 + r) / (1 + g)
        prev_w = pw
        e = elig
        re_ = Of[f1, e] / Of[f0, e] - 1
        ew.append(np.nanmean(re_))
        if rand:
            picks = [rng.choice(e, N, replace=False) for _ in range(rand)]
            rnd.append([np.nanmean(Of[f1, p] / Of[f0, p] - 1) - cost for p in picks])
    R = pd.Series(prs, index=dates)
    out = {"R": R, "EW": pd.Series(ew, index=dates), "curve": pd.concat(curve), "turn": np.mean(turns[1:]),
           "fills": fills}
    nf = D.nifty.reindex(D.idx).ffill()
    nv = nf.values
    out["NIFTY"] = pd.Series([nv[fills[i + 1]] / nv[fills[i]] - 1 for i in range(len(fills) - 1)],
                             index=[D.idx[f] for f in fills[:-1]]).reindex(R.index)
    if rand:
        out["RND"] = np.array(rnd)
    return out


def stats(r: pd.Series, curve=None):
    r = r.dropna()
    if len(r) < 6:
        return {}
    days = (r.index[-1] - r.index[0]).days + 30
    eq = (1 + r).cumprod()
    cagr = (eq.iat[-1] ** (365.25 / days) - 1) * 100
    if curve is not None:
        c = curve[(curve.index >= r.index[0]) & (curve.index <= r.index[-1] + pd.Timedelta(days=31))]
        dd = (c / c.cummax() - 1).min() * 100
    else:
        dd = (eq / eq.cummax() - 1).min() * 100
    return {"CAGR": round(cagr, 1), "Sharpe": round(r.mean() / r.std() * np.sqrt(12), 2),
            "MaxDD": round(dd, 1), "WorstMonth": round(r.min() * 100, 1), "n": len(r)}


def add(section, name, res, key="R", periods=True):
    r = res[key]
    spans = [("ALL", r.index >= r.index[0])]
    if periods:
        spans += [("2016-20", r.index <= "2020-12-31"), ("2021-26", r.index > "2020-12-31")]
    for lab_, m in spans:
        s = stats(r[m], res["curve"] if key == "R" else None)
        if s:
            ROWS.append({"section": section, "name": name, "period": lab_, **s,
                         "turn_oneway": round(res["turn"], 2)})


def show(section, name, res):
    add(section, name, res)
    a = [x for x in ROWS if x["section"] == section and x["name"] == name]
    print(f"{section:10s} {name:34s} " + " | ".join(
        f"{x['period']} {x['CAGR']:5.1f}% S{x['Sharpe']:.2f} DD{x['MaxDD']:6.1f}" for x in a))


def main():
    pd.set_option("display.width", 220)
    DL, DV = Data("lab"), Data("live")
    print("lab panel stocks:", DL.C.shape[1], " live panel stocks:", DV.C.shape[1])
    ROWS.append({"section": "meta", "name": f"stocks lab={DL.C.shape[1]} live={DV.C.shape[1]} first_rebalance={DV.idx[DV.schedule('ME')[0]+1].date()}"})

    # 2. reproduce -------------------------------------------------------------------------
    base = run(DL, rand=200)
    show("repro", "lab panel MOM12-1 top30", base)
    show("repro", "lab panel liquid>=25cr", run(DL, min_tv=25))
    show("repro", "EW all (lab panel)", {"R": base["EW"], "curve": base["curve"], "turn": 0})
    ref = pd.read_csv(ROOT / "data/backtests/indicator_sweep/factor_rotation_top30.csv", index_col=0, parse_dates=True)["MOM 12-1"]
    j = pd.concat([ref, base["R"]], axis=1, keys=["lab", "mine"]).dropna()
    ROWS.append({"section": "repro", "name": f"corr monthly lab csv vs my engine {j.corr().iat[0,1]:.3f}; mean diff/mo {(j.lab-j.mine).mean()*100:.2f}%"})
    print("repro corr with lab csv", round(j.corr().iat[0, 1], 3), "mean diff %/mo", round((j.lab - j.mine).mean() * 100, 2))
    rc = [((1 + base["RND"][:, j_]).prod() ** (12 / len(base["RND"])) - 1) * 100 for j_ in range(200)]
    mc = stats(base["R"])["CAGR"]
    print(f"random-30 CAGR mean {np.mean(rc):.1f} p95 {np.percentile(rc,95):.1f} max {max(rc):.1f} vs MOM {mc}")
    ROWS.append({"section": "repro", "name": f"random30 (same universe,full cost) mean/p95/max CAGR {np.mean(rc):.1f}/{np.percentile(rc,95):.1f}/{max(rc):.1f}"})

    # code-audit quantification: panels
    show("panel", "live panel (split-adj, rolling gap) top30", run(DV))
    show("panel", "live panel liquid>=25cr", run(DV, min_tv=25))
    show("panel", "live panel, no gap filter", run(DV, gapmode="none"))
    show("panel", "lab panel, ROLLING gap filter instead", run(DL, gapmode="roll"))

    # a. lookback / skip ------------------------------------------------------------------
    for m_, L in (("3m", 63), ("6m", 126), ("9m", 189), ("12m", 252)):
        for sk in (21, 0):
            show("lookback", f"{m_} skip={'1m' if sk else '0'} (live panel liquid)", run(DV, L=L, skip=sk, min_tv=25))
            show("lookback", f"{m_} skip={'1m' if sk else '0'} (live panel all)", run(DV, L=L, skip=sk))

    # b. N and weights --------------------------------------------------------------------
    for n in (10, 20, 30, 50):
        for wt in ("eq", "ivol"):
            show("topN", f"top{n} {wt} liquid", run(DV, N=n, w=wt, min_tv=25))
            show("topN", f"top{n} {wt} all", run(DV, N=n, w=wt))

    # c. rebalance day --------------------------------------------------------------------
    for reb in ("ME", 5, 10, 15):
        show("rebday", f"reb={reb} liquid", run(DV, reb=reb, min_tv=25))
        show("rebday", f"reb={reb} all", run(DV, reb=reb))
    for off in range(1, 21, 3):
        show("rebday_scan", f"reb=trading day {off} liquid", run(DV, reb=off, min_tv=25))

    # d. costs / slippage -----------------------------------------------------------------
    for c in (0.003, 0.006, 0.010):
        show("cost", f"cost {c*100:.1f}% rt liquid", run(DV, cost=c, min_tv=25))
        show("cost", f"cost {c*100:.1f}% rt all", run(DV, cost=c))
    show("slip", "0.3% rt + 0.3% buy slippage liquid", run(DV, min_tv=25, slip=0.003))
    show("slip", "0.3% rt + 0.3% BOTH sides slippage liquid", run(DV, min_tv=25, slip=0.003, slip_sell=True))
    show("slip", "0.6% rt + 0.3% both sides liquid", run(DV, cost=0.006, min_tv=25, slip=0.003, slip_sell=True))

    # f. universe -------------------------------------------------------------------------
    show("universe", "liquid>=25cr", run(DV, min_tv=25))
    show("universe", "liquid>=50cr", run(DV, min_tv=50))
    show("universe", "listed before 2015", run(DV, pre2015=True))
    show("universe", "listed before 2015 & liquid", run(DV, pre2015=True, min_tv=25))
    for k in (100, 200, 300):
        show("universe", f"top{k} by traded value at the time (size proxy)", run(DV, topk=k))
    show("universe", "top200 by value & liquid", run(DV, topk=200, min_tv=25))

    # e. slices ---------------------------------------------------------------------------
    for nm, res in (("all", run(DV)), ("liquid", run(DV, min_tv=25)), ("top200", run(DV, topk=200))):
        for key, tag in (("R", f"MOM {nm}"), ("EW", f"EW {nm}"), ("NIFTY", "NIFTY")):
            if key != "R" and nm != "all" and key == "NIFTY":
                pass
            r = res[key]
            for a, b in (("2016", "2017"), ("2018", "2020"), ("2021", "2023"), ("2024", "2026")):
                x = r[(r.index >= f"{a}-01-01") & (r.index <= f"{b}-12-31")]
                s = stats(x)
                if s:
                    ROWS.append({"section": "slice", "name": tag, "period": f"{a}-{b[2:]}", **s})
        r, e, nn = res["R"], res["EW"], res["NIFTY"]
        yr = pd.DataFrame({f"MOM {nm}": r, f"EW {nm}": e, "NIFTY": nn}).groupby(r.index.year).apply(lambda x: ((1 + x).prod() - 1) * 100).round(1)
        print(f"\nCalendar year % ({nm}) (2016 starts Feb, 2026 ends Dec 1)\n", yr.to_string())
        for y, row in yr.iterrows():
            ROWS.append({"section": "year", "name": f"MOM {nm}", "period": str(y), "CAGR": row[f"MOM {nm}"]})
            ROWS.append({"section": "year", "name": f"EW {nm}", "period": str(y), "CAGR": row[f"EW {nm}"]})
            ROWS.append({"section": "year", "name": f"NIFTY ({nm})", "period": str(y), "CAGR": row["NIFTY"]})

    # g. published-index comparison windows (backtest side) --------------------------------------
    res = run(DV, topk=200, min_tv=25)
    r = res["R"]
    for lab_, a, b in (("2021 calendar", "2021-01-01", "2021-12-31"), ("2025 calendar", "2025-01-01", "2025-12-31"),
                       ("last 3y", "2023-12-01", "2026-12-31"), ("last 5y", "2021-12-01", "2026-12-31"), ("last 1y", "2025-12-01", "2026-12-31")):
        for nm, rr in (("MOM top30 of top200-by-value", r), ("MOM top30 liquid", run(DV, min_tv=25)["R"]), ("MOM top30 all", run(DV)["R"])):
            x = rr[(rr.index >= a) & (rr.index <= b)]
            if len(x):
                days = (x.index[-1] - x.index[0]).days + 30
                tot = (1 + x).prod() - 1
                v = tot * 100 if "calendar" in lab_ else ((1 + tot) ** (365.25 / days) - 1) * 100
                ROWS.append({"section": "vs_index", "name": f"{nm} {lab_}", "CAGR": round(v, 1)})
                print(f"vs_index {nm:32s} {lab_:14s} {v:6.1f}%")

    # data sanity: month-end definition used by live code (bdate) vs real last session
    s = pd.Series(DV.idx, index=DV.idx).groupby(DV.idx.to_period("M")).last()
    bad = [d for p, d in s.items() if (pd.bdate_range(d + pd.Timedelta(days=1), periods=1)[0].month == d.month) and p < pd.Period("2026-12")]
    ROWS.append({"section": "live_bug", "name": f"months where live is_month_end() misses real last session: {len(bad)} {[str(x.date()) for x in bad]}"})
    print("is_month_end misses:", len(bad), [str(x.date()) for x in bad])

    pd.DataFrame(ROWS).to_csv(ROOT / "data" / "backtests" / "audit_momentum.csv", index=False)


if __name__ == "__main__":
    main()
