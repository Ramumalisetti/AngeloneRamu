"""Monthly SHORT STRANGLE on Nifty 50 stocks, strikes at support / resistance (8 Dec 2026). MODELLED.

No stock-option price history exists here, so premiums are Black-Scholes with IV = 20-day realized vol x IVK
(IVK 1.0 / 1.2 / 1.4: stock IV usually sits a bit above realized; the result depends on this, so all three are shown).
Every 20 sessions per stock (non-overlapping), sell PE + CE expiring 20 sessions later, settle at intrinsic.
Strikes:
  SUPPORT  PE at the 20-day (or 60-day) LOW, CE at the 20-day (60-day) HIGH  (only if both are >= 2% away)
  SIGMA    PE/CE at spot -/+ k*sigma*sqrt(T), k = 1.0, 1.5
  SHUFFLE  the SUPPORT trades' distances (in sigma units) randomly re-assigned across trades, 200x
           -> does putting the strike AT a support beat the same distance at a random place?
Cost per leg: max(5% of premium, 0.05% of spot) (bid-ask + charges). P&L in % of spot per strangle.
Rs per lot shown for a Rs 6 lakh lot; margin for a naked stock strangle ~ 25% of notional.
Split 2015-20 / 2021-26.

    python -m trading.research.stock_strangle_lab
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
H = 20
R = 0.065
LOT_RS = 600_000
RNG = np.random.default_rng(21)


def bs(s, k, t, v, call):
    if v <= 0 or t <= 0:
        return max(0.0, (s - k) if call else (k - s))
    d1 = (math.log(s / k) + (R + v * v / 2) * t) / (v * math.sqrt(t)); d2 = d1 - v * math.sqrt(t)
    return s * norm.cdf(d1) - k * math.exp(-R * t) * norm.cdf(d2) if call else k * math.exp(-R * t) * norm.cdf(-d2) - s * norm.cdf(-d1)


def leg(s0, sT, k, t, v, call):
    pr = bs(s0, k, t, v, call)
    pay = max(0.0, (sT - k) if call else (k - sT))
    return pr - pay - max(0.05 * pr, 0.0005 * s0)


def main():
    syms = sorted(p.stem for p in (ROOT / "data" / "stock_5m").glob("*.csv"))
    rows = []
    for s in syms:
        f = ROOT / "data" / "stock_daily_n500" / f"{s}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f); d.columns = ["dt", "o", "h", "l", "c", "v"][: len(d.columns)]
        d["date"] = pd.to_datetime(d.dt.astype(str).str[:10]); d = d.drop_duplicates("date").reset_index(drop=True)
        c, h, l = d.c.to_numpy(), d.h.to_numpy(), d.l.to_numpy()
        lr = np.log(c[1:] / c[:-1])
        for i in range(70, len(d) - H, H):
            if abs(c[i + H] / c[i] - 1) > 0.6:                 # split / bonus artefact
                continue
            rv = lr[i - 20:i].std() * math.sqrt(252)
            if not 0 < rv < 1.5:
                continue
            s0, sT, t = c[i], c[i + H], H / 252
            sd = s0 * rv * math.sqrt(t)
            base = {"date": d.date.iat[i], "sym": s}
            for ivk in (1.0, 1.2, 1.4):
                v = rv * ivk
                for k in (1.0, 1.5):
                    p = leg(s0, sT, s0 - k * sd, t, v, False) + leg(s0, sT, s0 + k * sd, t, v, True)
                    rows.append({**base, "rule": f"SIGMA {k}", "ivk": ivk, "pnl": p / s0 * 100})
                for w in (20, 60):
                    sup, res = l[i - w + 1:i + 1].min(), h[i - w + 1:i + 1].max()
                    if sup > s0 * 0.98 or res < s0 * 1.02:
                        continue
                    p = leg(s0, sT, sup, t, v, False) + leg(s0, sT, res, t, v, True)
                    rows.append({**base, "rule": f"SUPPORT {w}d", "ivk": ivk, "pnl": p / s0 * 100,
                                 "dp": (s0 - sup) / sd, "dc": (res - s0) / sd, "s0": s0, "sT": sT, "sd": sd, "v": v})
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    out = []
    for (rule, ivk), x in t.groupby(["rule", "ivk"]):
        r = {"rule": rule, "IV=RVx": ivk}
        for per, a, b in (("15-20", "2015", "2020-12-31"), ("21-26", "2021", "2026-12-31")):
            y = x[(x.date >= a) & (x.date <= b)]
            # per-month portfolio: average across the stocks traded that month -> worst month
            m = y.groupby(y.date.dt.to_period("M")).pnl.mean()
            r.update({f"{per} n": len(y), f"{per} avg%": round(y.pnl.mean(), 3), f"{per} win%": round(100 * (y.pnl > 0).mean()),
                      f"{per} worst%": round(y.pnl.min(), 1), f"{per} Rs/lot": int(y.pnl.mean() / 100 * LOT_RS),
                      f"{per} ret on margin %/yr": round(y.pnl.mean() / 25 * 100 * 252 / H, 1), f"{per} worst month%": round(m.min(), 2)})
        if rule.startswith("SUPPORT"):
            sims = []
            for _ in range(200):
                perm = RNG.permutation(len(x))
                dp, dc = x.dp.to_numpy()[perm], x.dc.to_numpy()[perm]
                pp = [leg(s0, sT, max(s0 - a_ * sd, 0.05 * s0), H / 252, v, False) + leg(s0, sT, s0 + b_ * sd, H / 252, v, True)
                      for s0, sT, sd, v, a_, b_ in zip(x.s0, x.sT, x.sd, x.v, dp, dc)]
                sims.append(np.mean(np.array(pp) / x.s0.to_numpy() * 100))
            r["support beats shuffled %"] = round(100 * (np.array(sims) < x.pnl.mean()).mean())
        out.append(r)
    o = pd.DataFrame(out)
    o.to_csv(ROOT / "data" / "backtests" / "stock_strangle_summary.csv", index=False)
    print(o.to_string(index=False))


if __name__ == "__main__":
    main()
