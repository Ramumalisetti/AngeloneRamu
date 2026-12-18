"""Long straddle on Nifty 50 stock BREAKOUTS — REAL NSE option closing prices (bhavcopy), 2019-2026.

Idea tested: when a Nifty 50 stock breaks out, buy the ATM call + ATM put (long straddle) and profit from
the big move in either direction.

Breakouts (signal on day t's close; the straddle is bought at day t's option close = '15:15 buy'):
  DON20_VOL   close > previous 20-day high AND volume >= 1.5x its 20-day average
  HIGH52      close > previous 252-day high (52-week high breakout)
  RANGE_BRK   10-day range <= 6% (tight base) then close above it
Straddle: strike nearest the near-month future; expiry = nearest with >= 10 calendar days left (else next).
Both legs must have traded (contracts > 0) at entry. Option price = close if traded that day, else settle.
Exits: hold 3 / 5 / 10 sessions (or the day before expiry), or TGT: +30% target / -25% stop checked on closes
(max 10 sessions). Costs: 3% of premium round trip (stock options bid-ask is wide) + Rs 0 for brokerage
already inside that. Compared with RANDOM days on the same stocks (same construction, 20 seeds) and
split 2019-22 / 2023-26. Also shown: simply BUYING the stock on the same breakout (0.3% cost).

Usage:
  python trading/research/breakout_straddle_lab.py
"""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import trading.research.efi_obv_vp_strategy as st  # noqa: E402

SPLIT = pd.Timestamp("2022-12-31")
COST = 0.03
EXITS = ["H1", "H3", "H5", "H10", "TGT"]


def load_options() -> dict:
    parts = [pd.read_csv(p) for p in sorted((PROJECT_ROOT / "data" / "nse_optstk").glob("optstk_*.csv"))]
    o = pd.concat(parts, ignore_index=True)
    o["date"] = pd.to_datetime(o["date"])
    o["expiry"] = pd.to_datetime(o["expiry"])
    o["px"] = np.where(o["contracts"] > 0, o["close"], o["settle"])
    o = o.drop_duplicates(["date", "symbol", "expiry", "strike", "opt"])
    return {s: g.set_index(["date", "expiry", "strike", "opt"]).sort_index() for s, g in o.groupby("symbol")}


def signals(d: pd.DataFrame) -> dict:
    c, h, l, v = d["close"], d["high"], d["low"], d["volume"]
    hi20 = h.rolling(20).max().shift(1)
    hi252 = h.rolling(252).max().shift(1)
    rng10_hi, rng10_lo = h.rolling(10).max().shift(1), l.rolling(10).min().shift(1)
    return {
        "DON20_VOL": ((c > hi20) & (v >= 1.5 * v.rolling(20).mean().shift(1))).values,
        "HIGH52": ((c > hi252) & (c.shift(1) <= hi252.shift(1))).values,
        "RANGE_BRK": ((rng10_hi / rng10_lo - 1 <= 0.06) & (c > rng10_hi)).values,
    }


def straddle_trade(opt: pd.DataFrame, dates: np.ndarray, i: int) -> dict | None:
    """Buy ATM straddle at dates[i] close; return % result for each exit rule."""
    t0 = dates[i]
    try:
        day = opt.loc[t0]
    except KeyError:
        return None
    fut = day["fut_close"].iat[0]
    exps = sorted(e for e in day.index.get_level_values("expiry").unique() if (e - t0).days >= 10)
    if not exps:
        return None
    ex = exps[0]
    sub = day.loc[ex]
    strikes = sub.index.get_level_values("strike").unique()
    k = strikes[np.argmin(np.abs(strikes - fut))]
    try:
        ce, pe = sub.loc[(k, "CE")], sub.loc[(k, "PE")]
    except KeyError:
        return None
    if ce["contracts"] <= 0 or pe["contracts"] <= 0:
        return None
    entry = ce["px"] + pe["px"]
    if entry <= 0:
        return None
    path = []
    for j in range(i + 1, min(i + 11, len(dates))):
        t = dates[j]
        if t >= ex:
            break
        try:
            v = opt.loc[(t, ex, k, "CE"), "px"] + opt.loc[(t, ex, k, "PE"), "px"]
        except KeyError:
            continue
        path.append((j - i, v))
    if not path:
        return None
    out = {"date": t0, "prem_pct": entry / fut * 100}
    for h in (1, 3, 5, 10):
        pts = [v for n, v in path if n <= h] or [path[0][1]]
        out[f"H{h}"] = (pts[-1] / entry - 1 - COST) * 100
    tg = path[-1][1]
    for n, v in path:
        r = v / entry - 1
        if r >= 0.30 or r <= -0.25:
            tg = v
            break
    out["TGT"] = (tg / entry - 1 - COST) * 100
    return out


def stock_ret(d: pd.DataFrame, i: int, h: int = 10) -> float:
    c = d["close"].values
    return (c[min(i + h, len(c) - 1)] / c[i] - 1 - 0.003) * 100


def main():
    pd.set_option("display.width", 230)
    opts = load_options()
    first_opt = min(g.index.get_level_values("date").min() for g in opts.values())
    T, R = [], []
    rng = np.random.default_rng(7)
    for f in sorted(st.DATA_DIR.glob("*.csv")):
        if f.stem not in opts:
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            d = st.load_stock(f)
        d = d[d["date"] >= first_opt - pd.Timedelta(days=400)].reset_index(drop=True)
        dates = d["date"].values.astype("datetime64[ns]")
        dates = pd.DatetimeIndex(dates)
        opt = opts[f.stem]
        valid = np.where(dates >= first_opt)[0]
        valid = valid[valid < len(d) - 3]
        for name, sig in signals(d).items():
            idx = [i for i in valid if sig[i]]
            for i in idx:
                r = straddle_trade(opt, dates, i)
                if r:
                    T.append(dict(r, sym=f.stem, sig=name, stock10=stock_ret(d, i)))
            for s in range(20):
                for i in rng.choice(valid, size=min(len(idx), len(valid)), replace=False):
                    r = straddle_trade(opt, dates, i)
                    if r:
                        R.append(dict(r, sym=f.stem, sig=name, seed=s))
        print(f"  {f.stem}: {sum(1 for t in T if t['sym'] == f.stem)} straddles", flush=True)
    T, R = pd.DataFrame(T), pd.DataFrame(R)
    T.to_csv(PROJECT_ROOT / "data" / "backtests" / "breakout_straddle_trades.csv", index=False)
    rows = []
    for per, m in (("2019-22", lambda x: x["date"] <= SPLIT), ("2023-26", lambda x: x["date"] > SPLIT)):
        for sg in ["DON20_VOL", "HIGH52", "RANGE_BRK"]:
            t, r = T[(T["sig"] == sg) & m(T)], R[(R["sig"] == sg) & m(R)]
            if t.empty:
                continue
            row = {"Period": per, "Breakout": sg, "Trades": len(t), "Premium % of stock": round(t["prem_pct"].mean(), 1)}
            for e in EXITS:
                seeds = r.groupby("seed")[e].mean()
                row[f"{e} avg%"] = round(t[e].mean(), 1)
                row[f"{e} win%"] = round((t[e] > 0).mean() * 100)
                row[f"{e} rand mean/best"] = f"{seeds.mean():.1f}/{seeds.max():.1f}"
            row["Buy stock 10d avg%"] = round(t["stock10"].mean(), 2)
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(PROJECT_ROOT / "data" / "backtests" / "breakout_straddle.csv", index=False)
    print(out.T.to_string())


if __name__ == "__main__":
    main()
