"""Can we catch 1% intraday moves in Nifty 50 stocks? Opening-range breakout + "stocks in play".

Data: 5-minute bars (data/stock_5m, from download_stock_intraday.py).

Signal (per stock per day, first breakout only):
  Opening range (OR) = 09:15-09:29 high/low.
  LONG  : first 5-min bar between 09:30 and 11:00 that CLOSES above OR high  -> enter next bar open
  SHORT : first such bar that CLOSES below OR low                          -> enter next bar open

Universes:
  ALL           every stock
  IN PLAY       OR volume >= 2x its average OR volume of the prior 14 sessions
  TOP-5 RVOL    the 5 stocks with the highest OR relative volume that day

Exits (stop checked before target inside a bar; flat at 15:15 open at the latest):
  E1  target +1%,  stop -0.5%
  E2  target +1%,  stop = other side of the opening range
  E3  hold to 15:15, stop = 10% of the 14-day ATR  (published "stocks in play" ORB design)

Costs: 0.10% round trip + 0.02% slippage per side.

Direction test: every signal trade is paired with a coin-flip-direction trade entered on the SAME bar
with the SAME exits. If the breakout carries information about direction, the signal must beat the
coin flip; if it only finds volatility, the two will be similar.

Split: first 60% of sessions vs last 40%. Nothing is tuned.

Usage:
  python trading/research/intraday_1pct_lab.py
"""

from __future__ import annotations

import sys
from datetime import time as dtime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA = PROJECT_ROOT / "data" / "stock_5m"
OUT_DIR = PROJECT_ROOT / "data" / "backtests" / "intraday_1pct"
COST, SLIP = 0.0010, 0.0002


def load(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    d["datetime"] = pd.to_datetime(d["datetime"])
    if d["datetime"].dt.tz is not None:
        d["datetime"] = d["datetime"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    d = d.sort_values("datetime").drop_duplicates("datetime")
    d["date"] = d["datetime"].dt.date
    d["t"] = d["datetime"].dt.time
    return d[(d["t"] >= dtime(9, 15)) & (d["t"] <= dtime(15, 25))].reset_index(drop=True)


def simulate(o, h, l, t, e, side, stop, target, eod=dtime(15, 15)):
    """Walk bars from entry index e. Returns (exit_price, reason). Stop before target in the same bar."""
    for j in range(e, len(o)):
        if t[j] >= eod:
            return o[j], "EOD"
        # entry is at bar e's open, so all of bar e (and later bars) is after entry
        if side == 1:
            if o[j] <= stop:
                return o[j], "Stop"
            if l[j] <= stop:
                return stop, "Stop"
            if target is not None and h[j] >= target:
                return max(o[j], target), "Target"
        else:
            if o[j] >= stop:
                return o[j], "Stop"
            if h[j] >= stop:
                return stop, "Stop"
            if target is not None and l[j] <= target:
                return min(o[j], target), "Target"
    return o[-1] if len(o) else np.nan, "Last bar"


def run():
    rng = np.random.default_rng(11)
    days_all, rows = [], []
    for f in sorted(DATA.glob("*.csv")):
        d = load(f)
        if d.empty:
            continue
        # daily stats for ATR and OR relative volume (prior sessions only)
        g = d.groupby("date")
        daily = pd.DataFrame({"high": g["high"].max(), "low": g["low"].min(), "close": g["close"].last()})
        tr = pd.concat([daily["high"] - daily["low"], (daily["high"] - daily["close"].shift()).abs(),
                        (daily["low"] - daily["close"].shift()).abs()], axis=1).max(axis=1)
        atr_prev = tr.rolling(14).mean().shift(1)
        orv = d[d["t"] < dtime(9, 30)].groupby("date")["volume"].sum()
        rvol = orv / orv.rolling(14).mean().shift(1)
        for date, x in g:
            x = x.reset_index(drop=True)
            orb = x[x["t"] < dtime(9, 30)]
            if len(orb) < 3 or pd.isna(rvol.get(date)) or pd.isna(atr_prev.get(date)):
                continue
            orh, orl = orb["high"].max(), orb["low"].min()
            o, h, l, c, t = (x[k].values for k in ("open", "high", "low", "close", "t"))
            sig_i, side = None, 0
            for i in range(len(x) - 1):
                if t[i] < dtime(9, 30):
                    continue
                if t[i] > dtime(11, 0):
                    break
                if c[i] > orh:
                    sig_i, side = i, 1; break
                if c[i] < orl:
                    sig_i, side = i, -1; break
            days_all.append({"sym": f.stem, "date": date, "rvol": rvol[date]})
            if sig_i is None:
                continue
            e = sig_i + 1
            coin = 1 if rng.random() < 0.5 else -1
            for label, sd in (("signal", side), ("coin", coin)):
                ep = o[e] * (1 + sd * SLIP)
                atr = atr_prev[date]
                exits = {
                    "E1 +1% / -0.5%": (ep * (1 - sd * 0.005), ep * (1 + sd * 0.01)),
                    "E2 +1% / OR other side": ((orl if sd == 1 else orh), ep * (1 + sd * 0.01)),
                    "E3 hold to 15:15 / 10% ATR stop": (ep - sd * 0.10 * atr, None),
                }
                for ename, (stop, target) in exits.items():
                    if sd * (ep - stop) <= 0:          # stop already beyond entry
                        continue
                    xp, why = simulate(o, h, l, t, e, sd, stop, target)
                    ret = sd * (xp * (1 - sd * SLIP) / ep - 1) - COST
                    rows.append({"sym": f.stem, "date": date, "rvol": rvol[date], "side": sd, "who": label,
                                 "exit": ename, "ret": ret, "reason": why, "entry_time": str(t[e])})
    return pd.DataFrame(rows), pd.DataFrame(days_all)


def stats(x: pd.DataFrame) -> dict:
    if x.empty:
        return {"Trades": 0}
    r = x["ret"]
    pf = r[r > 0].sum() / -r[r <= 0].sum() if (r <= 0).any() else np.inf
    return {"Trades": len(r), "Win%": round((r > 0).mean() * 100, 1), "Avg%": round(r.mean() * 100, 3),
            "PF": round(pf, 2), "Hit +1%": round((x["reason"] == "Target").mean() * 100, 1)}


def main():
    tr, days = run()
    if tr.empty:
        sys.exit("no trades — is data/stock_5m populated?")
    sessions = sorted(tr["date"].unique())
    cut = sessions[int(len(sessions) * 0.6)]
    tr["period"] = np.where(tr["date"] < cut, "first 60%", "last 40%")
    # top-5 relative volume per day among stocks that had a signal
    sig_days = tr[tr["who"] == "signal"][["sym", "date", "rvol"]].drop_duplicates()
    top5 = sig_days.sort_values(["date", "rvol"], ascending=[True, False]).groupby("date").head(5)
    top5_keys = set(zip(top5["sym"], top5["date"]))
    tr["top5"] = [k in top5_keys for k in zip(tr["sym"], tr["date"])]

    out = []
    for uni, mask in (("ALL", pd.Series(True, index=tr.index)), ("IN PLAY (rvol>=2)", tr["rvol"] >= 2),
                      ("TOP-5 RVOL", tr["top5"])):
        for ex in tr["exit"].unique():
            for per in ("first 60%", "last 40%"):
                base = tr[mask & (tr["exit"] == ex) & (tr["period"] == per)]
                s, cf = stats(base[base["who"] == "signal"]), stats(base[base["who"] == "coin"])
                out.append({"Universe": uni, "Exit": ex, "Period": per, **{f"SIG {k}": v for k, v in s.items()},
                            "COIN Avg%": cf.get("Avg%"), "Edge vs coin %": round(s.get("Avg%", 0) - cf.get("Avg%", 0), 3)})
    res = pd.DataFrame(out)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT_DIR / "summary.csv", index=False)
    tr.to_csv(OUT_DIR / "trades.csv", index=False)
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    print(f"Sessions: {len(sessions)} ({sessions[0]} .. {sessions[-1]}), split at {cut}; "
          f"stock-days {len(days):,}; breakout signals {int((tr['who']=='signal').sum()/3):,}")
    print(res.to_string(index=False))

    # Longs vs shorts, in-play E3
    x = tr[(tr["who"] == "signal") & (tr["rvol"] >= 2) & (tr["exit"].str.startswith("E3"))]
    print("\nIN PLAY, E3 — long vs short:")
    print(x.groupby(["period", "side"])["ret"].agg(["count", "mean"]).assign(mean=lambda z: (z["mean"] * 100).round(3)).to_string())


if __name__ == "__main__":
    main()
