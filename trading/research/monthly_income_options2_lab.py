"""YouTube "monthly income" NIFTY option structures, part 2, on REAL monthly option prices.

Same data, entry, strike rule, costs, money scaling and split as monthly_income_options_lab.py (imported, not edited):
  entry at the CLOSE of the first trading day after the previous monthly expiry, in the next monthly expiry;
  strike = traded strike nearest the target (must be within 1% of spot of the target, else month skipped);
  costs per contract per side SLIP pts, Rs 20 per leg per side, STT 0.1% of premium on sold legs at entry;
  settlement at expiry = intrinsic from the NIFTY close; Rs per lot of 65 in today's terms; split 2012-19 | 2020-26.
Exits (daily close): hold | stop2x (loss >= 2R) | tp50 (profit >= 0.5R, plus stop2x).
  R = net credit for credit trades (identical to lab 1). For debit / near-zero-premium trades (butterfly, ratio,
  calendar) R = max(|net premium|, 0.25% of spot) -- documented extension; the lab-1 rule is undefined for debits.

Structures (qty: + bought, - sold; distances as fraction of spot):
  IFLY w      short ATM CE+PE, long CE +w, PE -w                    (w = 2/3/5%)
  PRATIO a/b  long 1 PE -a, short 2 PE -b                           (1/3, 2/4, 0/2) -- unlimited downside below
  JADE p/c/l  short PE -p, short CE +c, long CE +l                  (3/2/4, 4/3/5)
  BWB a/b/c   long 1 PE -a, short 2 PE -b, long 1 PE -c             (1/3/6, 2/4/7)
  DCAL d      sell near-month CE +d / PE -d, buy next-month same strikes, exit all at near expiry close (1/2/3%)

    python trading/research/monthly_income_options2_lab.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import monthly_income_options_lab as L1  # noqa: E402

ROOT = L1.ROOT
OUT = ROOT / "data" / "backtests" / "monthly_income2"
LOT, TODAY_SPOT, SLIP, SPLIT = L1.LOT, L1.TODAY_SPOT, L1.SLIP, L1.SPLIT
R_FLOOR = 0.0025


def specs():
    s = []
    for w in (0.02, 0.03, 0.05):
        s.append(("IFLY", f"IFLY w{int(w*100)}", [("CE", 0, -1), ("PE", 0, -1), ("CE", w, 1), ("PE", -w, 1)]))
    for a, b in ((0.01, 0.03), (0.02, 0.04), (0.0, 0.02)):
        s.append(("PRATIO", f"PRATIO {int(a*100)}/{int(b*100)}", [("PE", -a, 1), ("PE", -b, -2)]))
    for p, c, l in ((0.03, 0.02, 0.04), (0.04, 0.03, 0.05)):
        s.append(("JADE", f"JADE {int(p*100)}/{int(c*100)}/{int(l*100)}", [("PE", -p, -1), ("CE", c, -1), ("CE", l, 1)]))
    for a, b, c in ((0.01, 0.03, 0.06), (0.02, 0.04, 0.07)):
        s.append(("BWB", f"BWB {a*100:.0f}/{b*100:.0f}/{c*100:.0f}",
                  [("PE", -a, 1), ("PE", -b, -2), ("PE", -c, 1)]))
    for d in (0.01, 0.02, 0.03):
        # (type, dist, qty, which expiry: 0 = near, 1 = next)
        s.append(("DCAL", f"DCAL {int(d*100)}%", [("CE", d, -1, 0), ("PE", -d, -1, 0), ("CE", d, 1, 1), ("PE", -d, 1, 1)]))
    return s


def prep(o, spot):
    o = o[o["date"].isin(spot.index)]
    days = sorted(o["date"].unique())
    px, chain = {}, {}
    for (dt, ex), g in o.groupby(["date", "expiry"]):
        px[(dt, ex)] = dict(zip(zip(g["type"], g["strike"]), g["close"]))
        t = g[(g["contracts"] > 0) & (g["close"] > 0)]
        chain[(dt, ex)] = {typ: t[t["type"] == typ][["strike", "close"]].to_numpy() for typ in ("CE", "PE")}
    exp_by_day = o.groupby("date")["expiry"].apply(lambda x: sorted(x.unique())).to_dict()
    return dict(days=days, px=px, chain=chain, exp_by_day=exp_by_day, expiries=sorted(o["expiry"].unique()))


def intrinsic(typ, k, S):
    return max(0.0, S - k) if typ == "CE" else max(0.0, k - S)


def run(P, spot, legspec, exit_rule, slip=SLIP):
    days, px, chain = P["days"], P["px"], P["chain"]
    trades = []
    for e_prev, e_next in zip(P["expiries"][:-1], P["expiries"][1:]):
        after = [x for x in days if x > e_prev]
        if not after or after[0] > e_next:
            continue
        d0 = after[0]
        S = float(spot[d0])
        exs = [e for e in P["exp_by_day"][d0] if e >= e_next]
        legs, ok = [], True
        for ls in legspec:
            typ, dist, qty = ls[:3]
            which = ls[3] if len(ls) > 3 else 0
            if which >= len(exs):
                ok = False; break
            ex = exs[which]
            target = S * (1 + dist)
            if which == 1:   # calendar far leg: same strike as the matching near leg
                k = next(l["strike"] for l in legs if l["type"] == typ and l["which"] == 0)
                p = px.get((d0, ex), {}).get((typ, k))
                ch = chain.get((d0, ex), {}).get(typ)
                if p is None or p <= 0 or ch is None or k not in set(ch[:, 0]):
                    ok = False; break
                legs.append(dict(type=typ, strike=k, qty=qty, which=1, expiry=ex, entry=float(p)))
                continue
            ch = chain.get((d0, ex), {}).get(typ)
            if ch is None or len(ch) == 0:
                ok = False; break
            i = int(np.abs(ch[:, 0] - target).argmin())
            if abs(ch[i, 0] - target) > 0.01 * S:
                ok = False; break
            legs.append(dict(type=typ, strike=float(ch[i, 0]), qty=qty, which=0, expiry=ex, entry=float(ch[i, 1])))
        if not ok:
            continue
        if len({(l["type"], l["strike"], l["which"]) for l in legs}) < len(legs):
            continue
        credit = -sum(l["qty"] * l["entry"] for l in legs)        # + = received, - = paid
        R = credit if credit > 0 else max(abs(credit), R_FLOOR * S)
        path = [x for x in days if d0 < x <= e_next]
        exit_day, reason = None, "expiry"
        for x in path:
            if x == e_next:
                break
            try:
                cur = sum(l["qty"] * px[(x, l["expiry"])][(l["type"], l["strike"])] for l in legs)  # value held
            except KeyError:
                continue
            pnl = credit + cur
            if exit_rule in ("stop2x", "tp50") and pnl <= -2 * R:
                exit_day, reason = x, "stop 2x"; break
            if exit_rule == "tp50" and pnl >= 0.5 * R:
                exit_day, reason = x, "target 50%"; break
        if exit_day is not None:
            for l in legs:
                l["exit"] = float(px[(exit_day, l["expiry"])][(l["type"], l["strike"])])
            closed = [True] * len(legs)
        else:
            exit_day = e_next
            Se = spot.get(e_next, np.nan)
            if np.isnan(Se):
                continue
            closed = []
            miss = False
            for l in legs:
                if l["expiry"] == e_next:
                    l["exit"] = intrinsic(l["type"], l["strike"], Se)
                    closed.append(l["exit"] > 0)
                else:                                              # far calendar leg sold at that close
                    p = px.get((e_next, l["expiry"]), {}).get((l["type"], l["strike"]))
                    if p is None or p <= 0:
                        miss = True; break
                    l["exit"] = float(p)
                    closed.append(True)
            if miss:
                continue
        gross = credit + sum(l["qty"] * l["exit"] for l in legs)
        contract_sides = sum(abs(l["qty"]) for l in legs) + sum(abs(l["qty"]) for l, c in zip(legs, closed) if c)
        order_sides = len(legs) + sum(closed)
        net_pts = gross - slip * contract_sides
        stt_rs = 0.001 * LOT * sum(-l["qty"] * l["entry"] for l in legs if l["qty"] < 0)
        brok_rs = 20 * order_sides
        scale = TODAY_SPOT / S
        trades.append(dict(entry_date=d0, expiry=e_next, spot=S, spot_exit=spot.get(exit_day, np.nan),
                           move_pct=round(100 * (spot.get(exit_day, S) / S - 1), 2), exit_date=exit_day, reason=reason,
                           legs=" ".join(f"{l['qty']:+d}{l['type']}{int(l['strike'])}{'N' if l['which'] else ''}"
                                         f"@{l['entry']:.2f}->{l['exit']:.2f}" for l in legs),
                           credit=round(credit, 2), gross_pts=round(gross, 2), net_pts=round(net_pts, 2),
                           rs_today=round(net_pts * scale * LOT - (stt_rs + brok_rs) * scale)))
    return pd.DataFrame(trades)


def stats(t):
    if len(t) == 0:
        return dict(months=0)
    r = t["rs_today"]
    yr = t.groupby(t["entry_date"].str[:4])["rs_today"].sum()
    m, s = r.mean(), r.std()
    yrs = max((pd.Timestamp(t["expiry"].iloc[-1]) - pd.Timestamp(t["entry_date"].iloc[0])).days / 365.25, 0.5)
    return dict(months=len(t), win_pct=round(100 * (r > 0).mean()), avg=round(m), rs_per_yr=round(r.sum() / yrs),
                t=round(m / s * np.sqrt(len(r)), 2) if s > 0 else np.nan, worst=round(r.min()),
                worst_year=round(yr.min()), worst_year_id=yr.idxmin())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    o, spot = L1.load()
    P = prep(o, spot)
    rows, all_t = [], []
    for fam, name, ls in specs():
        for ex in ("hold", "stop2x", "tp50"):
            t = run(P, spot, ls, ex)
            if t.empty:
                continue
            a, b = t[t["entry_date"] < SPLIT], t[t["entry_date"] >= SPLIT]
            sa, sb, sf = stats(a), stats(b), stats(t)
            rows.append(dict(family=fam, strategy=f"{name} {ex}", **{f"IS_{k}": v for k, v in sa.items()},
                             **{f"OOS_{k}": v for k, v in sb.items()},
                             ALL_avg=sf["avg"], ALL_pos_pct=sf["win_pct"], ALL_worst=sf["worst"],
                             both_pos=bool(sa.get("avg", -1) > 0 and sb.get("avg", -1) > 0)))
            all_t.append(t.assign(strategy=f"{name} {ex}"))
            print(f"{name:14s} {ex:6s} IS {sa['months']:3d} avg {sa['avg']:7d} t {sa['t']:5.2f} | "
                  f"OOS {sb['months']:3d} avg {sb['avg']:7d} t {sb['t']:5.2f} worst {sf['worst']}", flush=True)
    res = pd.DataFrame(rows)
    fam_pos = res.groupby("family")["both_pos"].mean()
    res["family_both_pos_share"] = res["family"].map(fam_pos).round(2)
    res["PASS"] = res["both_pos"] & (res["OOS_t"] >= 2) & (res["family_both_pos_share"] > 0.5)
    res.to_csv(OUT / "summary.csv", index=False)
    pd.concat(all_t).to_csv(OUT / "trades.csv", index=False)
    # slippage sensitivity (hold) at 0.5 and 2 pts
    sens = []
    for fam, name, ls in specs():
        for slip in (0.5, 2.0):
            t = run(P, spot, ls, "hold", slip)
            a, b = t[t["entry_date"] < SPLIT], t[t["entry_date"] >= SPLIT]
            sens.append(dict(strategy=f"{name} hold", slip=slip, IS_avg=stats(a).get("avg"), OOS_avg=stats(b).get("avg")))
    pd.DataFrame(sens).to_csv(OUT / "slippage.csv", index=False)
    print(res[res["PASS"]][["strategy", "IS_avg", "OOS_avg", "OOS_t"]])


if __name__ == "__main__":
    main()
