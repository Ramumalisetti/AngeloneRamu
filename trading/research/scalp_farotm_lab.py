"""Three user questions, 8 Dec 2026.
A) Nifty 50 stocks, 5m (Jun 2025 - Dec 2026): first 5m close above the 2-day high (09:20-14:30) -> buy ATM option at next
   bar open; sell at +5 option points (= stock +10 Rs at delta 0.5). Exit 15:15 if not hit. Stops: none / -5 opt pts.
   Option pts = 0.5 * stock move; cost 1.2 opt pts (spread + charges + intraday theta). Same-bar target+stop -> stop first.
   Baseline: random entry bar/day per stock, same exits, 100 reps.
B) NIFTY 1m (Dec 2024 - Dec 2026): cross of 2-day high (long) / 2-day low (short), target 30 index pts, stop 30 / none,
   exit 15:15, cost 2.5 pts. Random baseline.
C) Far-OTM weekly NIFTY selling (modelled, BS on VIX, 2010-26): naked strangle at +-k sigma, and with wings 1 sigma further.
   Cost per short leg max(2% prem, 1 pt), per long leg max(2% prem, 0.5 pt).
"""
import sys, math
sys.path.insert(0, r"C:\Work\Developments\AngeloneBacktest")
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(r"C:\Work\Developments\AngeloneBacktest")
rng = np.random.default_rng(3)


def load(f):
    d = pd.read_csv(f)
    d["dt"] = pd.to_datetime(d["datetime"].str[:19])
    d["day"] = d.dt.dt.date
    d["hm"] = d.dt.dt.strftime("%H:%M")
    return d[(d.hm >= "09:15") & (d.hm <= "15:25")].reset_index(drop=True)


def exit_path(h, l, c, hm, e_px, tgt, stp, side):
    """bars of the day from the entry bar on. returns pnl in underlying pts."""
    n = len(h)
    for j in range(n):
        if hm[j] > "15:15":
            return side * (c[j - 1] - e_px) if j else 0.0
        hit_s = stp is not None and ((l[j] <= e_px - stp) if side > 0 else (h[j] >= e_px + stp))
        hit_t = (h[j] >= e_px + tgt) if side > 0 else (l[j] <= e_px - tgt)
        if hit_s:
            return -stp
        if hit_t:
            return tgt
    return side * (c[-1] - e_px)


def breakout_trades(d, tgt, stp, side):
    days = sorted(d.day.unique())
    g = {k: v for k, v in d.groupby("day")}
    hi = {k: v.high.max() for k, v in g.items()}; lo = {k: v.low.min() for k, v in g.items()}
    out = []
    for i in range(2, len(days)):
        x = g[days[i]]
        lvl = max(hi[days[i - 1]], hi[days[i - 2]]) if side > 0 else min(lo[days[i - 1]], lo[days[i - 2]])
        cl, hm = x.close.to_numpy(), x.hm.to_numpy()
        ok = (hm >= "09:20") & (hm <= "14:30") & ((cl > lvl) if side > 0 else (cl < lvl))
        # first CROSS: previous bar was not beyond the level (gap-open above counts only after a dip back)
        prev = np.r_[True, (cl[:-1] > lvl) if side > 0 else (cl[:-1] < lvl)]
        idx = np.where(ok & ~prev)[0]
        if not len(idx) or idx[0] + 1 >= len(x):
            continue
        e = idx[0] + 1
        o, h, l = x.open.to_numpy(), x.high.to_numpy(), x.low.to_numpy()
        out.append((days[i], exit_path(h[e:], l[e:], cl[e:], hm[e:], o[e], tgt, stp, side)))
    return out


def random_trades(d, n, tgt, stp, side):
    days = list(d.groupby("day"))
    res = []
    for _ in range(n):
        _, x = days[rng.integers(2, len(days))]
        hm = x.hm.to_numpy(); cand = np.where((hm >= "09:25") & (hm <= "14:35"))[0]
        if not len(cand):
            continue
        e = cand[rng.integers(len(cand))]
        o, h, l, c = (x[k].to_numpy() for k in ("open", "high", "low", "close"))
        res.append(exit_path(h[e:], l[e:], c[e:], hm[e:], o[e], tgt, stp, side))
    return res


def part_a():
    print("=== A) Nifty 50 stocks: 2-day-high cross, buy ATM option, target +5 option pts ===")
    files = sorted((ROOT / "data" / "stock_5m").glob("*.csv"))
    data = {f.stem: load(f) for f in files}
    for stp in (None, 10.0):
        real, rand_by_stock = [], {}
        for s, d in data.items():
            tr = breakout_trades(d, 10.0, stp, 1)
            real += [(s, dd, p) for dd, p in tr]
            rand_by_stock[s] = (d, len(tr))
        t = pd.DataFrame(real, columns=["sym", "day", "pts"])
        t["opt"] = 0.5 * t.pts - 1.2
        sims = []
        for _ in range(100):
            r = []
            for s, (d, n) in rand_by_stock.items():
                r += random_trades(d, n, 10.0, stp, 1)
            sims.append(np.mean(0.5 * np.array(r) - 1.2))
        sims = np.array(sims)
        t["half"] = np.where(pd.to_datetime(t.day) < pd.Timestamp("2026-03-01"), "Jun25-Feb26", "Mar26-Dec26")
        lab = "no stop (exit 15:15)" if stp is None else "stop -5 opt pts"
        print(f"\n-- {lab}: trades {len(t)}, avg {t.opt.mean():+.2f} opt pts, target hit {100*(t.pts>=10).mean():.0f}%, "
              f"win {100*(t.opt>0).mean():.0f}%, worst {t.opt.min():+.1f}, random avg {sims.mean():+.2f} "
              f"(beats random {100*(sims < t.opt.mean()).mean():.0f}%)")
        for h, x in t.groupby("half"):
            print(f"   {h}: n {len(x)} avg {x.opt.mean():+.2f} win {100*(x.opt>0).mean():.0f}%")


def part_b():
    print("\n=== B) NIFTY 1m: 2-day high/low cross, 30-pt target ===")
    d = load(ROOT / "data" / "index_1m" / "NIFTY_1m.csv")
    for side in (1, -1):
        for stp in (None, 30.0):
            tr = breakout_trades(d, 30.0, stp, side)
            r = np.array([p for _, p in tr]) - 2.5
            sims = np.array([np.mean(np.array(random_trades(d, len(tr), 30.0, stp, side)) - 2.5) for _ in range(200)])
            days = pd.to_datetime([x for x, _ in tr]); h1 = days < pd.Timestamp("2025-12-01")
            print(f"{'LONG ' if side>0 else 'SHORT'} {'no stop' if stp is None else 'stop 30':8s} n {len(r)} avg {r.mean():+.1f} pts "
                  f"(Rs {r.mean()*65:+,.0f}/lot) 30-hit {100*(r>=27.5).mean():.0f}% win {100*(r>0).mean():.0f}% "
                  f"| H1 {r[h1].mean():+.1f} H2 {r[~h1].mean():+.1f} | random {sims.mean():+.1f} beats {100*(sims<r.mean()).mean():.0f}%")


def part_c():
    import trading.research.option_selling_lab as L
    print("\n=== C) Far-OTM weekly NIFTY selling (modelled), per lot ===")
    df = L.ns.add_indicators(L.ns.load_data()).reset_index(drop=True)
    rows = []; h = 5; t = h / 252; i = 200
    while i + h < len(df):
        if df["before_break"].iloc[i:i + h].any():
            i += h; continue
        s0 = df.close.iat[i]; sT = df.close.iat[i + h]; vol = df.vix.iat[i] / 100; em = s0 * vol * math.sqrt(t)
        for k in (1.0, 1.5, 2.0, 2.5, 3.0):
            for wings in (False, True):
                legs = [(s0 + k * em, 1, -1), (s0 - k * em, 0, -1)]
                if wings:
                    legs += [(s0 + (k + 1) * em, 1, 1), (s0 - (k + 1) * em, 0, 1)]
                p = 0; cost = 0; cr = 0
                for kk, call, q in legs:
                    pr = L.bs(s0, kk, t, vol, call); pay = max(0, (sT - kk) if call else (kk - sT))
                    p += -q * (pr - pay); cr += -q * pr
                    cost += max(0.02 * pr, 1.0 if q < 0 else 0.5)
                rows.append({"date": df.date.iat[i], "k": k, "wings": wings, "rs": (p - cost) * L.LOT, "credit": cr})
        i += h
    t = pd.DataFrame(rows)
    for per, a, b in (("2010-19", "2010", "2019-12-31"), ("2020-26", "2020", "2026-12-31")):
        print(f"-- {per}")
        for (k, w), x in t[(t.date >= a) & (t.date <= b)].groupby(["k", "wings"]):
            eq = x.rs.cumsum(); dd = (eq.cummax().clip(lower=0) - eq).max(); yrs = (x.date.max() - x.date.min()).days / 365.25
            print(f"  sell +-{k:.1f} sigma {'+ wings' if w else 'NAKED  '} credit {x.credit.mean():5.1f} pts | Rs/yr {x.rs.sum()/yrs:8,.0f} "
                  f"win {100*(x.rs>0).mean():3.0f}% avg win {x.rs[x.rs>0].mean():6,.0f} worst {x.rs.min():9,.0f} maxDD {dd:9,.0f}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        {"a": part_a, "b": part_b, "c": part_c}[p]()
