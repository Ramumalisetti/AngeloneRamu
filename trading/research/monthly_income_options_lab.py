"""YouTube-style "monthly income" NIFTY option-selling strategies on REAL monthly option prices.

Data: data/nse_optidx_monthly (NSE bhavcopy daily closes, 2 nearest monthly expiries; download_nifty_monthly_options.py)
      data/index_daily/NIFTY_1D.csv (settlement at expiry = intrinsic value from the NIFTY close).

Every month: enter at the CLOSE of the first trading day after the previous monthly expiry, in the next monthly
expiry (~4-5 weeks out). Strikes = listed strike nearest to the target distance that traded that day.
Structures (short = sold, long = bought):
  STRANGLE d%   short CE at spot*(1+d), short PE at spot*(1-d)
  STRADDLE      short ATM CE + ATM PE
  CONDOR d%     STRANGLE d% + long CE/PE a further 3% out (defined risk)
  BULLPUT d%    short PE at spot*(1-d), long PE 3% lower
Exits (checked on each daily close; exit at that close):
  hold   - to expiry
  stop2x - close all legs when the position's loss reaches 2x the credit
  tp50   - take profit at 50% of the credit, plus stop2x
Costs per leg per side: SLIP points of slippage + Rs 20 brokerage; STT 0.1% of premium on the sell side.
Money is shown per 1 lot of 65 in TODAY's terms: points / spot at entry x 25,900 x 65, so 2012 and 2026 compare.
Split: 2012-2019 (in-sample) vs 2020-2026 (out-of-sample).

    python trading/research/monthly_income_options_lab.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OPT = ROOT / "data" / "nse_optidx_monthly"
OUT = ROOT / "data" / "backtests" / "monthly_income"
LOT, TODAY_SPOT = 65, 25900.0
SLIP = 1.0
WING = 0.03
SPLIT = "2020-01-01"


def load():
    o = pd.concat([pd.read_csv(p) for p in sorted(OPT.glob("nifty_m_*.csv"))], ignore_index=True)
    o = o.drop_duplicates(["date", "expiry", "strike", "type"])
    n = pd.read_csv(ROOT / "data" / "index_daily" / "NIFTY_1D.csv")
    n["date"] = n["datetime"].str[:10]
    spot = n.set_index("date")["close"]
    return o, spot


def legs_for(kind, d, S):
    if kind == "STRADDLE":
        return [("CE", S, -1), ("PE", S, -1)]
    if kind == "STRANGLE":
        return [("CE", S * (1 + d), -1), ("PE", S * (1 - d), -1)]
    if kind == "CONDOR":
        return [("CE", S * (1 + d), -1), ("PE", S * (1 - d), -1),
                ("CE", S * (1 + d + WING), +1), ("PE", S * (1 - d - WING), +1)]
    if kind == "BULLPUT":
        return [("PE", S * (1 - d), -1), ("PE", S * (1 - d - WING), +1)]
    raise ValueError(kind)


def run(o, spot, kind, d, exit_rule, slip=SLIP):
    o = o[o["date"].isin(spot.index)]
    days = sorted(o["date"].unique())
    by_day = {k: g for k, g in o.groupby("date")}
    expiries = sorted(o["expiry"].unique())
    trades = []
    for e_prev, e_next in zip(expiries[:-1], expiries[1:]):
        after = [x for x in days if x > e_prev]
        if not after or after[0] > e_next:
            continue
        d0 = after[0]
        S = spot[d0]
        g = by_day[d0]
        g = g[(g["expiry"] == e_next) & (g["contracts"] > 0) & (g["close"] > 0)]
        legs = []
        for typ, target, side in legs_for(kind, d, S):
            c = g[g["type"] == typ]
            if c.empty:
                break
            row = c.iloc[(c["strike"] - target).abs().argsort().iloc[0]]
            if abs(row["strike"] - target) > 0.01 * S:       # no traded strike near the target
                break
            legs.append(dict(type=typ, strike=float(row["strike"]), side=side, entry=float(row["close"])))
        else:
            if len({(l["type"], l["strike"]) for l in legs}) < len(legs):
                continue                                       # wing collapsed onto the short strike
            credit = -sum(l["side"] * l["entry"] for l in legs)
            if credit <= 0:
                continue
            path = [x for x in days if d0 < x <= e_next]
            exit_day, reason, val = None, "expiry", None
            for x in path:
                if x == e_next:
                    break
                gx = by_day[x]
                gx = gx[gx["expiry"] == e_next].set_index(["type", "strike"])["close"]
                try:
                    cur = sum(l["side"] * gx[(l["type"], l["strike"])] for l in legs)   # value to close (+ = we pay)
                except KeyError:
                    continue
                # P&L in points = credit received - cost to close = credit + sum(side * price)
                pnl_pts = credit + cur
                if exit_rule in ("stop2x", "tp50") and pnl_pts <= -2 * credit:
                    exit_day, reason, val = x, "stop 2x", cur; break
                if exit_rule == "tp50" and pnl_pts >= 0.5 * credit:
                    exit_day, reason, val = x, "target 50%", cur; break
            if exit_day is None:
                exit_day = e_next
                Se = spot.get(e_next, np.nan)
                if np.isnan(Se):
                    continue
                val = sum(l["side"] * max(0.0, (Se - l["strike"]) if l["type"] == "CE" else (l["strike"] - Se)) for l in legs)
                for l in legs:
                    l["exit"] = max(0.0, (Se - l["strike"]) if l["type"] == "CE" else (l["strike"] - Se))
                legs_closed = False
            else:
                legs_closed = True
            gross = credit + val
            # entry: every leg; exit: every leg if closed early, else only legs that settle in the money
            n_sides = len(legs) * 2 if legs_closed else len(legs) + sum(1 for l in legs if l.get("exit", 0) > 0)
            cost_pts = slip * n_sides
            stt_rs = 0.001 * LOT * sum(l["entry"] for l in legs if l["side"] < 0)
            brok_rs = 20 * n_sides
            net_pts = gross - cost_pts
            scale = TODAY_SPOT / S * LOT
            trades.append(dict(entry_date=d0, expiry=e_next, spot=S, spot_exit=spot.get(exit_day, np.nan),
                               move_pct=round(100 * (spot.get(exit_day, S) / S - 1), 2), exit_date=exit_day, reason=reason,
                               strikes="/".join(f"{l['type']}{int(l['strike'])}{'S' if l['side'] < 0 else 'L'}" for l in legs),
                               credit=round(credit, 2), gross_pts=round(gross, 2), net_pts=round(net_pts, 2),
                               rs_today=round(net_pts * scale - (stt_rs + brok_rs) * TODAY_SPOT / S), ))
    return pd.DataFrame(trades)


def summ(t):
    if t is None or len(t) == 0:
        return {}
    r = t["rs_today"]
    yrs = max((pd.Timestamp(t["expiry"].iloc[-1]) - pd.Timestamp(t["entry_date"].iloc[0])).days / 365.25, 0.5)
    eq = r.cumsum()
    m, s = r.mean(), r.std()
    return dict(months=len(t), win_pct=round(100 * (r > 0).mean()), rs_per_yr=round(r.sum() / yrs),
                avg=round(m), worst=round(r.min()), max_dd=round((eq - eq.cummax().clip(lower=0)).min()),
                t=round(m / s * np.sqrt(len(r)), 2) if s > 0 else np.nan,
                avg_credit_pct=round(100 * (t["credit"] / t["spot"]).mean(), 2))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    o, spot = load()
    print("option days:", o["date"].nunique(), o["date"].min(), "->", o["date"].max())
    grid = [("STRADDLE", 0.0)] + [(k, d) for k in ("STRANGLE", "CONDOR", "BULLPUT") for d in (0.03, 0.05, 0.07)]
    rows, all_trades = [], {}
    for kind, d in grid:
        for ex in ("hold", "stop2x", "tp50"):
            t = run(o, spot, kind, d, ex)
            if t.empty:
                continue
            name = f"{kind} {int(d * 100)}% {ex}" if kind != "STRADDLE" else f"STRADDLE ATM {ex}"
            all_trades[name] = t
            a, b = t[t["entry_date"] < SPLIT], t[t["entry_date"] >= SPLIT]
            rows.append(dict(strategy=name, **{f"IS_{k}": v for k, v in summ(a).items()},
                             **{f"OOS_{k}": v for k, v in summ(b).items()}))
            print(name, summ(a).get("rs_per_yr"), summ(b).get("rs_per_yr"), flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "summary.csv", index=False)
    pd.concat([t.assign(strategy=k) for k, t in all_trades.items()]).to_csv(OUT / "trades.csv", index=False)
    # slippage sensitivity for every structure at 0.5 and 2 pts/leg/side
    sens = []
    for kind, d in grid:
        for slip in (0.5, 2.0):
            t = run(o, spot, kind, d, "stop2x", slip)
            if t.empty:
                continue
            a, b = t[t["entry_date"] < SPLIT], t[t["entry_date"] >= SPLIT]
            sens.append(dict(strategy=f"{kind} {int(d * 100)}% stop2x", slip=slip,
                             IS_rs_per_yr=summ(a).get("rs_per_yr"), OOS_rs_per_yr=summ(b).get("rs_per_yr")))
    pd.DataFrame(sens).to_csv(OUT / "slippage.csv", index=False)
    # benchmark: NIFTY buy & hold over the same months, per 1 lot notional in today's terms
    first = min(t["entry_date"].min() for t in all_trades.values())
    s = spot[spot.index >= first]
    bench = {}
    for lab, part in (("IS", s[s.index < SPLIT]), ("OOS", s[s.index >= SPLIT])):
        yrs = (pd.Timestamp(part.index[-1]) - pd.Timestamp(part.index[0])).days / 365.25
        bench[lab] = dict(cagr_pct=round(100 * ((part.iloc[-1] / part.iloc[0]) ** (1 / yrs) - 1), 1))
    (OUT / "benchmark.json").write_text(json.dumps(bench, indent=1))
    print(json.dumps(bench))


if __name__ == "__main__":
    main()
