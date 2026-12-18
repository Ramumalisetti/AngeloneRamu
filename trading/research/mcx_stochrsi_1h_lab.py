"""User idea (16 Dec 2026): MCX 1-hour Stochastic RSI crossing 70 / 30.

Stoch RSI = stochastic(14) of RSI(14), %K = SMA3, %D = SMA3 of %K (TradingView defaults).
Two readings of "cross 70 above / cross 30 below":
  MOM : long when %K crosses ABOVE 70, short when %K crosses BELOW 30   (momentum)
  REV : short when %K crosses BELOW 70 (from above), long when %K crosses ABOVE 30 (from below)   (reversal)
Signal at the 1h close, fill at the next bar's open. Exits:
  H4  : fixed 4-hour hold (exit at the open 4 bars later)  -> random baseline: same side, same clock hour, random day
  REV : hold until the opposite signal (stop-and-reverse), costs per switch
Costs 0.04% of price per round trip. Data: 15m continuous CRUDEOILM / GOLDM Sep 2025 - Dec 2026 -> 1h bars.
Halves split at the median signal date.

    python -m trading.research.mcx_stochrsi_1h_lab
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
COST = 0.0004
rng = np.random.default_rng(3)


def load(name):
    d = pd.read_csv(ROOT / f"data/mcx_history/{name}_FIFTEEN_MINUTE.csv")
    d["dt"] = pd.to_datetime(d["datetime"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    d = d.drop_duplicates("dt").set_index("dt").sort_index()
    h = d.resample("60min", offset="0min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    return h.reset_index()


def stochrsi(c, n=14, k=3, d=3):
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rsi = 100 - 100 / (1 + up / dn)
    lo, hi = rsi.rolling(n).min(), rsi.rolling(n).max()
    st = 100 * (rsi - lo) / (hi - lo)
    K = st.rolling(k).mean()
    return K, K.rolling(d).mean()


def signals(h, mode):
    K = h["K"]
    up70 = (K > 70) & (K.shift() <= 70)
    dn30 = (K < 30) & (K.shift() >= 30)
    dn70 = (K < 70) & (K.shift() >= 70)
    up30 = (K > 30) & (K.shift() <= 30)
    s = pd.Series(0, index=h.index)
    if mode == "MOM":
        s[up70] = 1; s[dn30] = -1
    else:
        s[up30] = 1; s[dn70] = -1
    return s


def tst(x):
    x = np.asarray(x, float)
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 else np.nan


def run(name, pv):
    h = load(name)
    h["K"], h["D"] = stochrsi(h["close"])
    o, hr = h["open"].values, h["dt"].dt.hour.values
    out = []
    for mode in ("MOM", "REV"):
        s = signals(h, mode).values
        idx = np.flatnonzero(s != 0)
        # H4 fixed hold
        rows = []
        for i in idx:
            if i + 5 >= len(h):
                continue
            e, x = o[i + 1], o[i + 5]
            r = s[i] * (x / e - 1) - COST
            cand = np.flatnonzero(hr == hr[i + 1]); cand = cand[(cand + 4 < len(h)) & (abs(cand - i) > 24)]
            pk = rng.choice(cand, size=min(30, len(cand)), replace=False)
            rr = np.mean(s[i] * (o[pk + 4] / o[pk] - 1) - COST)
            rows.append((h["dt"].iat[i], r, rr, r * e * pv))
        t = pd.DataFrame(rows, columns=["dt", "r", "rand", "rs"])
        mid = t["dt"].iloc[len(t) // 2]
        for lab, g in (("ALL", t), ("half1", t[t.dt < mid]), ("half2", t[t.dt >= mid])):
            out.append({"inst": name, "mode": mode, "exit": "4h hold", "set": lab, "n": len(g),
                        "win%": round(100 * (g.r > 0).mean()), "avg%": round(100 * g.r.mean(), 3),
                        "rand%": round(100 * g.rand.mean(), 3), "t_vs_rand": round(tst(g.r - g.rand), 2),
                        "rs_lot": round(g.rs.mean())})
        # stop-and-reverse
        pos, entry, rows = 0, 0.0, []
        for i in idx:
            if i + 1 >= len(h) or s[i] == pos:
                continue
            px = o[i + 1]
            if pos != 0:
                r = pos * (px / entry - 1) - COST
                rows.append((h["dt"].iat[i], r, r * entry * pv))
            pos, entry = s[i], px
        t = pd.DataFrame(rows, columns=["dt", "r", "rs"])
        mid = t["dt"].iloc[len(t) // 2]
        for lab, g in (("ALL", t), ("half1", t[t.dt < mid]), ("half2", t[t.dt >= mid])):
            out.append({"inst": name, "mode": mode, "exit": "reverse", "set": lab, "n": len(g),
                        "win%": round(100 * (g.r > 0).mean()), "avg%": round(100 * g.r.mean(), 3),
                        "rand%": np.nan, "t_vs_rand": round(tst(g.r), 2), "rs_lot": round(g.rs.mean())})
    return out


def main():
    rows = run("CRUDEOILM", 100) + run("GOLDM", 100)    # Rs per point of the BIG contract (CRUDEOIL / GOLD)
    d = pd.DataFrame(rows)
    d.to_csv(ROOT / "data/backtests/mcx_stochrsi_1h.csv", index=False)
    pd.set_option("display.width", 200)
    print(d.to_string(index=False))
    print("\nrs_lot = rupees per trade for 1 lot of CRUDEOIL (Rs100/pt) or GOLD (Rs100/pt); minis are 1/10th."
          "\nreverse rows: t_vs_rand column = plain t-stat of returns (no random baseline).")


if __name__ == "__main__":
    main()
