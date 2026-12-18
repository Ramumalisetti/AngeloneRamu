"""User trade (11 Dec 2026): Bollinger bands squeeze on NIFTY 5m -> BUY 26100 CE + 25700 PE (ATM +-200 strangle)
at 13:49, sold both at 14:08 after an upside breakout: +13.6 pts (+Rs 884/lot).

Test: NIFTY 1m (Dec 2024-Dec 2026) -> 5m BB(20, 2). Squeeze = bandwidth is the lowest of the last LOOK 5m bars.
Entry: next 1m open after the squeeze bar closes (09:45-14:30), one position at a time.
Strangle = CE at ATM+200, PE at ATM-200, nearest weekly expiry, Black-Scholes, IV = India VIX at that minute
(mode vix) or VIX x the expiry-day multiplier fitted to real quotes (mode cal). Cost 2.5 pts per round trip.
Exits: 5m close outside a band (breakout) | breakout then +1 more bar | 20 / 40 / 60 min | +20% / -15% on premium
| 15:15. Max hold to 15:15 always.
Baseline: same exit from a random minute on a random day (same clock time), 20 draws.

    python -m trading.research.squeeze_strangle_lab
"""
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from trading.research.nifty_option_signals_lab import load, expiry_map, bs, iv_mult

COST, OFF = 2.5, 200
LOOK = int(os.getenv("LOOK", 50))
SPLIT = pd.Timestamp("2025-12-01")
rng = np.random.default_rng(13)


def prem(D, i, Kc, Kp, exp, mode):
    exp_ts = np.datetime64(datetime.combine(exp, datetime.min.time()) + timedelta(hours=15, minutes=30))
    secs = float((exp_ts - D["ts"][i]).astype("timedelta64[s]").astype(float))
    T = max(secs, 60.0) / (365 * 86400)
    sig = D["vix"][i] / 100 * float(iv_mult(np.array([secs / 3600]), mode)[0])
    s = D["c"][i]
    return float(bs(s, Kc, T, sig, "CE") + bs(s, Kp, T, sig, "PE"))


def bands(D):
    """5m BB arrays mapped to 1m index: for each 1m bar, (is_5m_close, close, upper, lower, width_is_min)."""
    m = D["m"]
    df = pd.DataFrame({"c": D["c"], "b": (m - 555) // 5})
    c5 = df.groupby("b").c.last()
    last_idx = df.groupby("b").apply(lambda g: g.index[-1], include_groups=False)
    return c5, last_idx


def run_trade(D, i, exp, mode, exit_, bb):
    """Enter at 1m bar i (price at its close as proxy for next-open). Returns pts net."""
    s0 = D["o"][i]
    atm = round(s0 / 50) * 50
    Kc, Kp = atm + OFF, atm - OFF
    p0 = prem(D, i, Kc, Kp, exp, mode)
    n = len(D["c"])
    end = min(n - 1, int(np.searchsorted(D["m"], 915)))
    is5, up, lo = bb
    armed_at = None
    for j in range(i, end + 1):
        if exit_ in (20, 40, 60) and j - i + 1 >= exit_:
            return prem(D, j, Kc, Kp, exp, mode) - p0 - COST
        if exit_ == "tp20sl15":
            p = prem(D, j, Kc, Kp, exp, mode)
            if p >= 1.2 * p0 or p <= 0.85 * p0:
                return p - p0 - COST
        if exit_ in ("break", "break+1") and is5[j] and not np.isnan(up[j]):
            out = D["c"][j] > up[j] or D["c"][j] < lo[j]
            if armed_at is not None and j > armed_at:
                return prem(D, j, Kc, Kp, exp, mode) - p0 - COST
            if out:
                if exit_ == "break":
                    return prem(D, j, Kc, Kp, exp, mode) - p0 - COST
                armed_at = j
    return prem(D, end, Kc, Kp, exp, mode) - p0 - COST


def main():
    days = load()
    keys = sorted(days)
    exp = expiry_map(keys)
    # 5m BB across days (continuous), mapped back to 1m
    allc, owner = [], []
    for k in keys:
        D = days[k]
        b = (D["m"] - 555) // 5
        for bb_ in np.unique(b):
            idx = np.flatnonzero(b == bb_)
            allc.append(D["c"][idx[-1]]); owner.append((k, idx[-1]))
    s = pd.Series(allc)
    mid, sd = s.rolling(20).mean(), s.rolling(20).std()
    up, lo = mid + 2 * sd, mid - 2 * sd
    bw = (up - lo) / mid
    sq = (bw <= bw.rolling(LOOK).min()) & bw.notna()
    BB = {k: (np.zeros(len(days[k]["c"]), bool), np.full(len(days[k]["c"]), np.nan), np.full(len(days[k]["c"]), np.nan),
              np.zeros(len(days[k]["c"]), bool)) for k in keys}
    for n_, (k, j) in enumerate(owner):
        BB[k][0][j] = True; BB[k][1][j] = up.iat[n_]; BB[k][2][j] = lo.iat[n_]; BB[k][3][j] = bool(sq.iat[n_])
    sigs = []
    for k in keys:
        D = days[k]; busy = -1
        for j in np.flatnonzero(BB[k][3]):
            if 585 <= D["m"][j] <= 870 and j + 1 < len(D["c"]) and j + 1 > busy:
                sigs.append((k, j + 1)); busy = j + 60
    print(f"squeeze entries: {len(sigs)} over {len(keys)} days (LOOK={LOOK})")
    rows = []
    for mode in ("vix", "cal"):
        for ex in ("break", "break+1", 20, 40, 60, "tp20sl15", "eod"):
            for k, i in sigs:
                bb = BB[k][:3]
                r = run_trade(days[k], i, exp[k], mode, ex, bb)
                base = []
                for _ in range(10):
                    kk = keys[rng.integers(len(keys))]
                    ii = int(np.searchsorted(days[kk]["m"], days[k]["m"][i]))
                    if ii < len(days[kk]["c"]) - 2:
                        base.append(run_trade(days[kk], ii, exp[kk], mode, ex, BB[kk][:3]))
                rows.append(dict(mode=mode, exit=str(ex), per="IS" if pd.Timestamp(k) < SPLIT else "OOS",
                                 r=r, base=np.mean(base)))
    t = pd.DataFrame(rows)

    def agg(g):
        e = g.r - g.base
        return pd.Series(dict(n=len(g), avg_pts=round(g.r.mean(), 2), rs_lot=round(g.r.mean() * 65),
                              win=round(100 * (g.r > 0).mean()), base_pts=round(g.base.mean(), 2),
                              edge=round(e.mean(), 2), t=round(e.mean() / (e.std(ddof=1) / np.sqrt(len(e))), 2)))
    pd.set_option("display.width", 200)
    print(t.groupby(["mode", "exit", "per"]).apply(agg, include_groups=False).to_string())
    t.to_csv("data/backtests/squeeze_strangle.csv", index=False)


if __name__ == "__main__":
    main()
