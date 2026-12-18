"""MCX commodities by TIME OF DAY — when do they move, and does any time-window rule pay?

Data: Angel One 15-minute front-month futures, Sep 2025 - Dec 2026 (only ~15 months exist; bars with
zero volume are dropped). Commodities: CRUDEOILM, GOLDM, SILVERM, NATURALGAS, COPPER.

Part 1 — hour profile (IST): average absolute 1-hour move %, share of the day's volume, and how often
the day's HIGH or LOW is made in that hour.
Part 2 — time-window rules, one trade per day, exit 23:15 (or stop), cost 0.04% round trip:
  ORB_9_10      break of the 09:00-10:00 range (first 15m close outside), stop = other side of the range
  EU_BRK_17     after 17:00, break of the 09:00-17:00 range, stop = range mid
  US_HOUR_DIR   take the direction of the 18:00-19:00 hour at 19:00 (US open), no stop
  US_HOUR_FADE  the opposite of US_HOUR_DIR
  RANDOM        random side at 17:00 (20 seeds, mean / best)
Split: Sep 2025-Apr 2026 / May-Dec 2026.

Usage:
  python trading/research/mcx_time_of_day_lab.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SYMS = ["CRUDEOILM", "GOLDM", "SILVERM", "NATURALGAS", "COPPER"]
COST = 0.0004
SPLIT = pd.Timestamp("2026-04-30")


def load(sym):
    d = pd.read_csv(PROJECT_ROOT / "data" / "mcx_history" / f"{sym}_FIFTEEN_MINUTE.csv")
    d["datetime"] = pd.to_datetime(d["datetime"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    d = d[d["volume"] > 0].copy()
    d["date"] = d["datetime"].dt.normalize()
    d["hour"] = d["datetime"].dt.hour
    d["tm"] = d["datetime"].dt.strftime("%H:%M")
    n = d.groupby("date")["close"].transform("size")
    return d[n >= 40]


def hour_profile(d):
    g = d.groupby(["date", "hour"]).agg(o=("open", "first"), c=("close", "last"), h=("high", "max"),
                                         l=("low", "min"), v=("volume", "sum")).reset_index()
    g["absmove"] = (g["c"] / g["o"] - 1).abs() * 100
    g["vshare"] = g["v"] / g.groupby("date")["v"].transform("sum") * 100
    dh, dl = g.groupby("date")["h"].transform("max"), g.groupby("date")["l"].transform("min")
    g["ext"] = ((g["h"] == dh) | (g["l"] == dl)) * 100 / 2
    return g.groupby("hour").agg(abs_move=("absmove", "mean"), vol_share=("vshare", "mean"),
                                 high_or_low_here=("ext", "mean")).round(2)


def run_trade(bars, i0, side, stop):
    """Enter at close of bar i0, exit 23:15 bar close or stop (checked on bar high/low)."""
    ep = bars["close"].iat[i0]
    for j in range(i0 + 1, len(bars)):
        if stop is not None:
            if side > 0 and bars["low"].iat[j] <= stop:
                return side * (stop / ep - 1) - COST
            if side < 0 and bars["high"].iat[j] >= stop:
                return side * (stop / ep - 1) - COST
        if bars["tm"].iat[j] >= "23:15":
            return side * (bars["close"].iat[j] / ep - 1) - COST
    return side * (bars["close"].iat[-1] / ep - 1) - COST


def rules(d, rng):
    out = []
    for day, b in d.groupby("date"):
        b = b.reset_index(drop=True)
        rec = {"date": day}
        m = b["tm"] < "10:00"
        if m.sum() >= 3:
            hi, lo = b.loc[m, "high"].max(), b.loc[m, "low"].min()
            for i in range(m.sum(), len(b)):
                c = b["close"].iat[i]
                if c > hi or c < lo:
                    s = 1 if c > hi else -1
                    rec["ORB_9_10"] = run_trade(b, i, s, lo if s > 0 else hi)
                    break
        m = b["tm"] < "17:00"
        if m.sum() >= 20:
            hi, lo = b.loc[m, "high"].max(), b.loc[m, "low"].min()
            for i in range(m.sum(), len(b)):
                c = b["close"].iat[i]
                if b["tm"].iat[i] >= "22:30":
                    break
                if c > hi or c < lo:
                    s = 1 if c > hi else -1
                    rec["EU_BRK_17"] = run_trade(b, i, s, (hi + lo) / 2)
                    break
        i18 = b.index[b["tm"] == "18:00"]
        i19 = b.index[b["tm"] == "18:45"]
        if len(i18) and len(i19):
            s = 1 if b["close"].iat[i19[0]] > b["open"].iat[i18[0]] else -1
            rec["US_HOUR_DIR"] = run_trade(b, i19[0], s, None)
            rec["US_HOUR_FADE"] = run_trade(b, i19[0], -s, None)
        i17 = b.index[b["tm"] == "17:00"]
        if len(i17):
            rec["RANDOM"] = [run_trade(b, i17[0], rng.choice([-1, 1]), None) for _ in range(20)]
        out.append(rec)
    return pd.DataFrame(out)


def main():
    pd.set_option("display.width", 220)
    rng = np.random.default_rng(3)
    rows = []
    for sym in SYMS:
        d = load(sym)
        print(f"\n{sym}: hour profile (IST), {d['date'].nunique()} sessions")
        print(hour_profile(d).T.to_string())
        T = rules(d, rng)
        for per, m in (("Sep25-Apr26", T["date"] <= SPLIT), ("May-Dec26", T["date"] > SPLIT)):
            x = T[m]
            row = {"Commodity": sym, "Period": per}
            for r in ["ORB_9_10", "EU_BRK_17", "US_HOUR_DIR", "US_HOUR_FADE"]:
                v = x[r].dropna() * 100 if r in x else pd.Series(dtype=float)
                row[r] = f"{v.mean():+.2f}% n{len(v)} w{(v > 0).mean() * 100:.0f}" if len(v) else "-"
            rnd = np.array([v for v in x["RANDOM"].dropna()]) * 100
            row["RANDOM mean/best"] = f"{rnd.mean():+.2f}/{rnd.mean(axis=0).max():+.2f}" if len(rnd) else "-"
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(PROJECT_ROOT / "data" / "backtests" / "mcx_time_of_day.csv", index=False)
    print("\nTime-window rules: avg % per trade (n trades, w win %), exit 23:15, cost 0.04%")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
