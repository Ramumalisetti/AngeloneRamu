"""Stress test of the 'narrow CPR breakout' result (youtube_nifty_ideas_lab.py idea #2).

Angles: 1 width thresholds, 2 side/first-trade, 3 exits, 4 other markets/periods, 5 daily-bar proxy 2010-2026,
6 time-of-day / weekday / month, 7 multiple testing + random-day-subset placebo.
Engine re-uses bars()/sim() from the original lab (signal on closed 5m bar, fill next fine-bar open, stop checked
on fine bars after fill, stop wins ties). Baseline = same side/S/T/clock time on a random other day, 20 draws.
Usage: python trading/research/cpr_stress_lab.py   -> data/backtests/cpr_stress.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "trading" / "research"))
import youtube_nifty_ideas_lab as Y   # noqa: E402
from youtube_nifty_ideas_lab import bars, sim, build_days, prior_levels, EXIT_CLOSE  # noqa: E402

DELTA, COST, DRAWS = 0.5, 2.3, 20
SPLIT = pd.Timestamp("2025-12-01")
RES = []        # long-format results


def load_tf(path, minbars):
    d = pd.read_csv(path)
    d["dt"] = pd.to_datetime(d.datetime.str[:19])
    d = d[(d.dt.dt.hour * 60 + d.dt.dt.minute >= 555) & (d.dt.dt.hour * 60 + d.dt.dt.minute <= 929)]
    d["day"] = d.dt.dt.normalize()
    days = {}
    for day, g in d.groupby("day"):
        if len(g) < minbars or g.dt.iloc[0].strftime("%H:%M") != "09:15":
            continue
        m = (g.dt.dt.hour * 60 + g.dt.dt.minute).to_numpy()
        days[day] = dict(m=m, o=g.open.to_numpy(float), h=g.high.to_numpy(float), l=g.low.to_numpy(float),
                         c=g.close.to_numpy(float), dt=g.dt.to_numpy())
    return days


def make_trades(days, pls, tf, rr=2.0, stop="opp", maxw=1.0, seed=5):
    """All CPR breakout trades (both sides) with width < maxw (fraction). rr None -> no target."""
    rng = np.random.default_rng(seed)
    keys = sorted(days)
    rows = []
    for day in keys:
        if day not in pls:
            continue
        D = days[day]
        H, L, C = pls[day]
        pp = (H + L + C) / 3
        bc = (H + L) / 2
        tc = 2 * pp - bc
        hi, lo = max(tc, bc), min(tc, bc)
        w = (hi - lo) / pp
        if w >= maxw:
            continue
        B = bars(D, tf)
        got = set()
        order = 0
        for k in range(len(B["c"])):
            if B["t0"][k] + tf > 14 * 60 + 30:
                break
            sg = 1 if B["c"][k] > hi else (-1 if B["c"][k] < lo else 0)
            if sg == 0 or sg in got:
                continue
            got.add(sg)
            i0 = B["last"][k] + 1
            if i0 >= len(D["m"]):
                continue
            ent = D["o"][i0]
            if stop == "opp":
                S = (ent - lo) if sg == 1 else (hi - ent)
            else:  # PP
                S = (ent - pp) if sg == 1 else (pp - ent)
            if S <= 0:
                continue
            T = rr * S if rr else 1e9
            r = sim(D, i0, sg, S, T, EXIT_CLOSE)
            if r is None:
                continue
            mm = D["m"][i0]
            bl = []
            for _ in range(DRAWS):
                od = keys[rng.integers(len(keys))]
                while od == day:
                    od = keys[rng.integers(len(keys))]
                OD = days[od]
                ii = int(np.searchsorted(OD["m"], mm))
                if ii >= len(OD["m"]) or OD["m"][ii] != mm:
                    continue
                rb = sim(OD, ii, sg, S, T, EXIT_CLOSE)
                if rb:
                    bl.append(rb[0])
            rows.append(dict(day=day, side=sg, order=order, width=w * 100, entry=ent, mm=mm, S=S, reason=r[2],
                             pnl_spot=r[0], base_spot=np.mean(bl) if bl else np.nan))
            order += 1
    t = pd.DataFrame(rows)
    return t


def add_opt(t, scaled):
    cost = COST * t.entry / 24500 if scaled else COST
    t["opt"] = t.pnl_spot * DELTA - cost
    t["edge"] = (t.pnl_spot - t.base_spot) * DELTA
    return t


def st(g):
    e = g.edge.dropna()
    if len(e) < 3 or e.std() == 0:
        return dict(n=len(g), win=np.nan, spot=np.nan, opt=np.nan, edge=np.nan, t=np.nan, t_day=np.nan, pct_spot=np.nan)
    t = e.mean() / (e.std(ddof=1) / np.sqrt(len(e)))
    ed = g.dropna(subset=["edge"]).groupby("day").edge.mean()
    td = ed.mean() / (ed.std(ddof=1) / np.sqrt(len(ed))) if len(ed) > 2 and ed.std() > 0 else np.nan
    return dict(n=len(g), win=100 * (g.opt > 0).mean(), spot=g.pnl_spot.mean(), opt=g.opt.mean(), edge=e.mean(),
                t=t, t_day=td, pct_spot=100 * (g.pnl_spot / g.entry).mean())


def rec(angle, label, g):
    s = st(g)
    s.update(angle=angle, label=label)
    RES.append(s)
    print(f"  [{angle}] {label:46s} n={s['n']:4d} win={s['win']:5.1f}% spot={s['spot']:+7.2f} opt={s['opt']:+6.2f} "
          f"edge={s['edge']:+6.2f} t={s['t']:+5.2f} t_day={s['t_day']:+5.2f}")


def halves(angle, label, g):
    rec(angle, label + " ALL", g)
    for h, q in (("IS", g[g.day < SPLIT]), ("OOS", g[g.day >= SPLIT])):
        if len(q) > 2:
            rec(angle, label + " " + h, q)


def main():
    days = build_days()
    pls = prior_levels(days)
    print("NIFTY 1m days:", len(days), min(days).date(), max(days).date())

    # ---------------- base trades (original rules, all widths) + other exits
    base = add_opt(make_trades(days, pls, 5, 2.0, "opp"), False)
    # reproduction
    print("\n== REPRODUCTION (narrow <0.2%, 2R, both sides)")
    nar = base[base.width < 0.2]
    halves("repro", "narrow<0.2 2R", nar)
    halves("repro", "all days 2R", base)

    print("\n== 1. WIDTH THRESHOLDS (cumulative, 2R, both sides)")
    for thr in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
        g = base[base.width < thr]
        halves("1 thr", f"width<{thr:.2f}", g)
    print("-- width bins (non-overlapping)")
    edges = [0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.6, 1.0, 10]
    for a, b in zip(edges[:-1], edges[1:]):
        rec("1 bin", f"width [{a:.2f},{b:.2f})", base[(base.width >= a) & (base.width < b)])
    ok = base.dropna(subset=["edge"])
    rho, p = sps.spearmanr(ok.width, ok.edge)
    print(f"  Spearman(width, edge) all trades: rho={rho:+.3f} p={p:.3f}")
    RES.append(dict(angle="1 corr", label="spearman width vs edge (trade level)", n=len(ok), t=rho, edge=p))
    for h, q in (("IS", ok[ok.day < SPLIT]), ("OOS", ok[ok.day >= SPLIT])):
        r2, p2 = sps.spearmanr(q.width, q.edge)
        print(f"    {h}: rho={r2:+.3f} p={p2:.3f}")
        RES.append(dict(angle="1 corr", label=f"spearman width vs edge {h}", n=len(q), t=r2, edge=p2))
    rho, p = sps.spearmanr(base.width, base.opt)
    print(f"  Spearman(width, option pnl): rho={rho:+.3f} p={p:.3f}")

    print("\n== 2. SIDE / FIRST TRADE (narrow<0.2, 2R)")
    for nm, g in (("both sides", nar), ("long only", nar[nar.side == 1]), ("short only", nar[nar.side == -1]),
                  ("first trade/day only", nar[nar.order == 0]), ("second trade only", nar[nar.order == 1])):
        halves("2 side", nm, g)
    for nm, g in (("ALL days long", base[base.side == 1]), ("ALL days short", base[base.side == -1])):
        halves("2 side", nm, g)

    print("\n== 3. EXITS (narrow<0.2, both sides)")
    exits = {"1R": (1.0, "opp"), "2R (orig)": (2.0, "opp"), "3R": (3.0, "opp"), "close-only (stop, no tgt)": (None, "opp"),
             "stop=PP, 2R": (2.0, "pp"), "stop=PP, 1R": (1.0, "pp")}
    for nm, (rr, sm) in exits.items():
        t = base if (rr == 2.0 and sm == "opp") else add_opt(make_trades(days, pls, 5, rr, sm, maxw=0.004, seed=5), False)
        halves("3 exit", nm, t[t.width < 0.2])

    # ---------------- 4 other markets
    print("\n== 4. OTHER MARKETS / PERIODS (narrow<0.2 and all, 2R; fill at next FINE bar open, scaled cost)")
    sets = [("NIFTY 5m Aug-Oct 2024", ROOT / "data/aug_oct_intraday/NIFTY_aug_oct_5m.csv", 5, 70),
            ("BANKNIFTY 5m Aug-Oct 2024", ROOT / "data/aug_oct_intraday/BANKNIFTY_aug_oct_5m.csv", 5, 70),
            ("BANKNIFTY 5m Mar-Nov 2026", ROOT / "data/2026_mar_nov_intraday/BANKNIFTY_5m.csv", 5, 70)]
    for nm, path, tf, mb in sets:
        dd = load_tf(path, mb)
        pl = prior_levels(dd)
        t = add_opt(make_trades(dd, pl, tf, 2.0, "opp"), True)
        print(f" {nm}: {len(dd)} days {min(dd).date()}..{max(dd).date()}")
        rec("4 mkt", nm + " narrow<0.2", t[t.width < 0.2])
        rec("4 mkt", nm + " narrow<0.3", t[t.width < 0.3])
        rec("4 mkt", nm + " all days", t)
    # BANKNIFTY + NIFTY out-of-original pooled (5m)
    # NIFTY 15m 2016 .. 2024-11 (signal on 15m closes, fill next 15m open; coarse but long history)
    d15 = load_tf(ROOT / "data/index_intraday/NIFTY_15m.csv", 22)
    d15 = {k: v for k, v in d15.items() if k < pd.Timestamp("2024-12-01")}
    pl15 = prior_levels(d15)
    t15 = add_opt(make_trades(d15, pl15, 15, 2.0, "opp", seed=7), True)
    print(f" NIFTY 15m: {len(d15)} days {min(d15).date()}..{max(d15).date()}")
    for thr in (0.1, 0.2, 0.3):
        rec("4 n15", f"NIFTY 15m 2016-24 narrow<{thr}", t15[t15.width < thr])
    rec("4 n15", "NIFTY 15m 2016-24 all days", t15)
    t15["yr"] = t15.day.dt.year
    for y, g in t15[t15.width < 0.2].groupby("yr"):
        rec("4 n15yr", f"NIFTY 15m narrow<0.2 {y}", g)
    bn15 = load_tf(ROOT / "data/index_intraday/BANKNIFTY_15m.csv", 22)
    bn15 = {k: v for k, v in bn15.items() if k < pd.Timestamp("2026-03-01")}
    plb = prior_levels(bn15)
    tb = add_opt(make_trades(bn15, plb, 15, 2.0, "opp", seed=9), True)
    print(f" BANKNIFTY 15m: {len(bn15)} days {min(bn15).date()}..{max(bn15).date()}")
    for thr in (0.1, 0.2, 0.3):
        rec("4 b15", f"BANKNIFTY 15m 2016-26 narrow<{thr}", tb[tb.width < thr])
    rec("4 b15", "BANKNIFTY 15m all days", tb)

    # ---------------- 5 daily proxy
    print("\n== 5. DAILY PROXY NIFTY 2010-2026: does narrow CPR -> trending/larger day?")
    dd = pd.read_csv(ROOT / "data/index_daily/NIFTY_1D.csv")
    dd["date"] = pd.to_datetime(dd.datetime.str[:10])
    dd = dd.sort_values("date").reset_index(drop=True)
    pH, pL, pC = dd.high.shift(), dd.low.shift(), dd.close.shift()
    pp = (pH + pL + pC) / 3
    bc = (pH + pL) / 2
    tc = 2 * pp - bc
    hi, lo = np.maximum(tc, bc), np.minimum(tc, bc)
    dd["width"] = (hi - lo) / pp * 100
    dd["range"] = (dd.high - dd.low) / dd.open * 100
    dd["move"] = (dd.close - dd.open).abs() / dd.open * 100
    dd["trend"] = (dd.close - dd.open).abs() / (dd.high - dd.low).replace(0, np.nan)
    dd["beyond"] = ((dd.close > hi) | (dd.close < lo)).astype(float)
    dd["range_rel"] = dd.range / dd.range.shift().rolling(20).mean()          # vs trailing vol (no look-ahead)
    dd["move_rel"] = dd.move / dd.range.shift().rolling(20).mean()
    dd["prior_rng"] = (pH - pL) / pC * 100
    dd = dd.dropna(subset=["width", "range_rel"]).copy()
    dd["era"] = np.where(dd.date < "2018-01-01", "2010-17", np.where(dd.date < "2025-01-01", "2018-24", "2025-26"))
    print(f"  days={len(dd)}  width pct: 10%={dd.width.quantile(.1):.3f} 25%={dd.width.quantile(.25):.3f} "
          f"50%={dd.width.quantile(.5):.3f}")
    print(f"  corr(width, prior-day range%) = {dd.width.corr(dd.prior_rng):+.2f} (is narrow CPR just a calm prior day?)")
    mets = ["range", "move", "trend", "range_rel", "move_rel", "beyond"]

    def drow(label, g, ref):
        parts = []
        for m in mets:
            x, y = g[m].dropna(), ref[m].dropna()
            p = sps.mannwhitneyu(x, y).pvalue if len(x) > 5 else np.nan
            parts.append(f"{m}={x.mean():.3f}(p={p:.2f})")
            RES.append(dict(angle="5 daily", label=f"{label} {m}", n=len(x), spot=x.mean(), opt=y.mean(), t=p))
        print(f"  {label:34s} n={len(g):4d} " + " ".join(parts))

    for era in ("ALL", "2010-17", "2018-24", "2025-26"):
        s = dd if era == "ALL" else dd[dd.era == era]
        drow(f"{era} narrow<0.2 vs rest", s[s.width < 0.2], s[s.width >= 0.2])
    print("  (spot col = narrow mean, opt col = wide mean in CSV; t col = Mann-Whitney p)")
    for a, b in zip([0, .1, .2, .3, .5, 1.0], [.1, .2, .3, .5, 1.0, 99]):
        g = dd[(dd.width >= a) & (dd.width < b)]
        print(f"  width [{a:.1f},{b:.1f}) n={len(g):4d} range={g.range.mean():.2f}% move={g.move.mean():.2f}% "
              f"trend={g.trend.mean():.3f} range_rel={g.range_rel.mean():.2f} move_rel={g.move_rel.mean():.2f} "
              f"beyond={g.beyond.mean():.2f}")
    for m in ("range_rel", "move_rel", "trend"):
        r_, p_ = sps.spearmanr(dd.width, dd[m])
        print(f"  Spearman(width, {m}) = {r_:+.3f} p={p_:.3f}")
        RES.append(dict(angle="5 daily corr", label=f"spearman width vs {m}", n=len(dd), t=r_, edge=p_))

    # ---------------- 6 time of day / weekday / month
    print("\n== 6. STABILITY (narrow<0.2, 2R)")
    n2 = nar.copy()
    hr = n2.mm // 60
    n2["tod"] = np.where(n2.mm < 600, "09:20-10:00", np.where(n2.mm < 660, "10-11", np.where(n2.mm < 720, "11-12",
                         np.where(n2.mm < 780, "12-13", "13-14:30"))))
    for k, g in n2.groupby("tod"):
        rec("6 tod", "entry " + k, g)
    n2["dow"] = n2.day.dt.day_name()
    for k in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday"):
        rec("6 dow", k, n2[n2.dow == k])
    n2["ym"] = n2.day.dt.to_period("M")
    mo = n2.groupby("ym").opt.agg(["sum", "mean", "count"])
    mo_all = base.assign(ym=base.day.dt.to_period("M")).groupby("ym").opt.agg(["sum", "mean", "count"])
    pos = (mo["sum"] > 0).sum()
    posm = (mo["mean"] > 0).sum()
    print(f"  narrow months with sum opt>0: {pos}/{len(mo)}; all-days months with sum>0: "
          f"{(mo_all['sum'] > 0).sum()}/{len(mo_all)}")
    print(mo.round(1).T.to_string())
    for k, r in mo.iterrows():
        RES.append(dict(angle="6 month", label=str(k), n=int(r["count"]), opt=r["mean"], spot=r["sum"]))
    RES.append(dict(angle="6 month", label="months positive (narrow)", n=len(mo), opt=pos))
    # concentration: how much of total from top 3 trades / months
    srt = n2.opt.sort_values(ascending=False)
    print(f"  narrow total opt={n2.opt.sum():.0f} pts; top5 trades={srt.head(5).sum():.0f}; "
          f"excluding top5 mean opt={srt.iloc[5:].mean():+.2f}; median trade={n2.opt.median():+.2f}")
    RES.append(dict(angle="6 conc", label="narrow mean opt ex top5 trades", n=len(srt) - 5, opt=srt.iloc[5:].mean()))
    RES.append(dict(angle="6 conc", label="narrow median trade opt", n=len(srt), opt=n2.opt.median()))

    # ---------------- 7 multiple testing + placebo
    print("\n== 7. MULTIPLE TESTING / PLACEBO")
    t_obs = 2.04
    p1 = 2 * sps.norm.sf(t_obs)
    for k in (7, 10, 14, 30, 60):
        print(f"  t=2.04 two-sided p={p1:.3f}; Bonferroni with k={k} tests -> p_adj={min(1, p1 * k):.2f}")
        RES.append(dict(angle="7 bonf", label=f"t=2.04 p={p1:.3f} adj k={k}", n=k, t=min(1, p1 * k)))
    print("  Sweep count: lab = 7 variants x 2 halves (14 half-tests); this script adds ~35+ more cuts.")
    rng = np.random.default_rng(123)
    ok = base.dropna(subset=["edge"])
    dayidx = {d: g.edge.to_numpy() for d, g in ok.groupby("day")}
    nd_keys = list(dayidx)
    nar_days = set(ok[ok.width < 0.2].day)
    obs_mean = ok[ok.width < 0.2].edge.mean()
    obs_mean_is = ok[(ok.width < 0.2) & (ok.day < SPLIT)].edge.mean()
    obs_mean_oos = ok[(ok.width < 0.2) & (ok.day >= SPLIT)].edge.mean()
    k = len(nar_days)
    cnt, cnt_both = 0, 0
    draws = 3000
    daysarr = np.array(nd_keys)
    for _ in range(draws):
        pick = rng.choice(len(daysarr), size=k, replace=False)
        sel = daysarr[pick]
        arr = np.concatenate([dayidx[d] for d in sel])
        cnt += arr.mean() >= obs_mean
        isi = np.concatenate([dayidx[d] for d in sel if d < SPLIT] or [np.array([0.0])])
        oosi = np.concatenate([dayidx[d] for d in sel if d >= SPLIT] or [np.array([0.0])])
        cnt_both += (isi.mean() >= obs_mean_is) and (oosi.mean() >= obs_mean_oos)
    print(f"  placebo: random {k}-day subsets (of {len(daysarr)} days) beat narrow mean edge {obs_mean:+.2f} in "
          f"{100 * cnt / draws:.1f}% of {draws} draws; beat BOTH IS & OOS means in {100 * cnt_both / draws:.1f}%")
    RES.append(dict(angle="7 placebo", label="P(random day-subset >= narrow mean edge)", n=draws, t=cnt / draws))
    RES.append(dict(angle="7 placebo", label="P(random subset >= narrow in both IS and OOS)", n=draws, t=cnt_both / draws))
    # selection-corrected: best of 6 thresholds
    best = []
    for _ in range(2000):
        ts = []
        for thr in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
            kk = int((ok.drop_duplicates("day").width < thr).sum())
            sel = daysarr[rng.choice(len(daysarr), size=kk, replace=False)]
            a = np.concatenate([dayidx[d] for d in sel])
            ts.append(a.mean() / (a.std(ddof=1) / np.sqrt(len(a))))
        best.append(max(ts))
    pb = float(np.mean(np.array(best) >= 2.04))
    print(f"  P(max t over 6 random thresholds >= 2.04) = {pb:.3f}")
    RES.append(dict(angle="7 placebo", label="P(max t of 6 random-threshold sets >= 2.04)", n=2000, t=pb))

    out = ROOT / "data" / "backtests" / "cpr_stress.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(RES)[["angle", "label", "n", "win", "spot", "opt", "edge", "t", "t_day", "pct_spot"]].to_csv(out, index=False)
    print("saved", out)


if __name__ == "__main__":
    main()
