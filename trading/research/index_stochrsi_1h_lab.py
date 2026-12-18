"""Q2 from ramarao-persona (16 Dec 2026): the MCX GOLD 1h Stoch RSI rule on NIFTY / BANKNIFTY, 2016-24.

1h bars from 15m (09:15-anchored: 09:15, 10:15, ... 14:15, 15:15 partial dropped). Stoch RSI(14,14,3).
Long when %K crosses ABOVE 70, short when it crosses BELOW 30 (signal at the 1h close, fill next bar open).
Exit 4 hours later or at 15:15 the same day (intraday; no overnight). Also a version that holds overnight (4 bars).
Costs per trade: futures 0.05% STT on the sell side + slippage 2 pts NIFTY / 5 pts BANKNIFTY.
Option version: ATM option P&L = 0.5 x index pts - 2.3 - 0.03 x minutes held (option pts).
Rs/lot: NIFTY 65, BANKNIFTY 30. Baseline: same side, same entry hour, 30 random other days, same exit rule.
Halves: 2016-01 .. 2020-06 | 2020-07 .. 2024.

    python -m trading.research.index_stochrsi_1h_lab
"""
from pathlib import Path

import numpy as np
import pandas as pd

from trading.oiwall.signals import stoch_rsi, stochrsi_cross

ROOT = Path(__file__).resolve().parents[2]
rng = np.random.default_rng(23)
SPEC = {"NIFTY": (65, 2.0), "BANKNIFTY": (30, 5.0)}


def load(name):
    d = pd.read_csv(ROOT / f"data/index_intraday/{name}_15m.csv")
    d["dt"] = pd.to_datetime(d[d.columns[0]], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    d = d.set_index("dt").sort_index()
    d = d[(d.index.time >= pd.Timestamp("09:15").time()) & (d.index.time < pd.Timestamp("15:30").time())]
    h = d.resample("60min", offset="15min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    h = h[h.index.time <= pd.Timestamp("14:15").time()]       # drop the 15:15 stub
    return h.reset_index()


def exit_idx(h, k, hold, overnight):
    day = h["dt"].iat[k].normalize()
    j = k + hold
    if overnight:
        return min(j, len(h) - 1), "open"
    last_same = k
    while last_same + 1 < len(h) and h["dt"].iat[last_same + 1].normalize() == day and last_same + 1 < j:
        last_same += 1
    if last_same + 1 < len(h) and h["dt"].iat[last_same + 1].normalize() == day and last_same + 1 == j:
        return j, "open"
    return last_same, "close"                                   # 15:15 = close of the 14:15 bar


def trade(h, k, s, hold, overnight):
    e = h["open"].iat[k]
    j, how = exit_idx(h, k, hold, overnight)
    x = h["open"].iat[j] if how == "open" else h["close"].iat[j]
    end = h["dt"].iat[j] if how == "open" else h["dt"].iat[j] + pd.Timedelta(minutes=60)
    mins = (end - h["dt"].iat[k]).total_seconds() / 60
    return s * (x - e), e, mins


def tst(x):
    x = np.asarray(x, float)
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 else np.nan


def run(name):
    lot, slip = SPEC[name]
    h = load(name)
    K, _ = stoch_rsi(h["close"])
    sig = stochrsi_cross(K).values
    hrs = h["dt"].dt.hour.values
    days = h["dt"].dt.normalize().values
    rows = []
    for overnight in (False, True):
        for i in np.flatnonzero(sig):
            k = i + 1
            if k + 4 >= len(h):
                continue
            s = sig[i]
            pts, e, mins = trade(h, k, s, 4, overnight)
            cost = 0.0005 * e + slip
            cand = np.flatnonzero((hrs == hrs[k]) & (days != days[k]))
            cand = cand[cand + 4 < len(h)]
            pk = rng.choice(cand, size=min(30, len(cand)), replace=False)
            rp = [trade(h, int(c), s, 4, overnight) for c in pk]
            rows.append({"inst": name, "overnight": overnight, "dt": h["dt"].iat[i], "side": s,
                         "fut_pts": pts - cost, "rand_pts": np.mean([p - (0.0005 * ee + slip) for p, ee, _ in rp]),
                         "opt_pts": 0.5 * pts - 2.3 - 0.03 * mins,
                         "rand_opt": np.mean([0.5 * p - 2.3 - 0.03 * m for p, _, m in rp]), "lot": lot})
    return pd.DataFrame(rows)


def main():
    t = pd.concat([run("NIFTY"), run("BANKNIFTY")])
    t.to_csv(ROOT / "data/backtests/index_stochrsi_1h_trades.csv", index=False)
    out = []
    for (inst, ov), g in t.groupby(["inst", "overnight"]):
        for lab, x in (("2016-20H1", g[g.dt < "2020-07-01"]), ("2020H2-24", g[g.dt >= "2020-07-01"])):
            for side_lab, y in (("both", x), ("long", x[x.side > 0]), ("short", x[x.side < 0])):
                lot = y["lot"].iat[0] if len(y) else 0
                out.append({"inst": inst, "hold": "4h+overnight" if ov else "4h/15:15", "period": lab, "side": side_lab,
                            "n": len(y), "win%": round(100 * (y.fut_pts > 0).mean()),
                            "fut_rs_lot": round(y.fut_pts.mean() * lot), "rand_rs_lot": round(y.rand_pts.mean() * lot),
                            "t_vs_rand": round(tst(y.fut_pts - y.rand_pts), 2),
                            "opt_rs_lot": round(y.opt_pts.mean() * lot), "opt_t_vs_rand": round(tst(y.opt_pts - y.rand_opt), 2)})
    d = pd.DataFrame(out)
    d.to_csv(ROOT / "data/backtests/index_stochrsi_1h.csv", index=False)
    pd.set_option("display.width", 200)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
