"""Accumulation CLUSTER entries and looser exits — inspired by PNB's 2026 run (98 -> 156).

PNB showed a single early accumulation day (Jul) that the 20-EMA exit abandoned, then a CLUSTER of
accumulation days (4 in 9 sessions, Nov) during the real trend. Hypotheses tested here:
  H1  a cluster of accumulation days is a better entry than a single one
  H2  a looser exit (50-DMA, or 3-ATR chandelier) captures slow trends better than the 20-EMA

Because this idea came from ONE example, the guard rails matter:
  - every entry x exit pair is compared with 20 random-entry seeds using the SAME exit
    (looser exits hold longer, and stocks rose over 2015-2026, so holding longer looks good by itself)
  - split 2015-2020 vs 2021-2026; nothing is tuned
  - return per day held is reported because holding periods differ

Entries (all require close > 50-DMA on the signal day):
  SINGLE      accumulation day (volume >= 2x 50d avg, up >= 1%, close in top 25% of range)
  CLUSTER3/15 the day the count of accumulation days in the last 15 sessions reaches 3
  CLUSTER2/10 the day the count in the last 10 sessions reaches 2
Exits (initial stop = 3-day low - 0.5 ATR for all):
  EMA20       close below 20-EMA (from the day after entry), max 40 sessions   <- current strategy
  DMA50       close below 50-DMA, max 120 sessions
  CHAND3ATR   close below (highest close since entry - 3 ATR), max 120 sessions
Costs 0.30% round trip. Universe: current Nifty 50 (survivorship bias applies to all variants alike).

Usage:
  python trading/research/accumulation_cluster_lab.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import trading.research.efi_obv_vp_strategy as st
import trading.research.institutional_footprint_lab as fp

OUT_DIR = PROJECT_ROOT / "data" / "backtests" / "accumulation_cluster"
COST = 0.003
IS_END = pd.Timestamp("2020-12-31")
EXITS = {"EMA20": 40, "DMA50": 120, "CHAND3ATR": 120}


def entries(d: pd.DataFrame) -> dict:
    acc_raw = (d["volume"] >= 2 * d["vol50"]) & (d["close"] / d["close"].shift(1) - 1 >= 0.01) & (d["clv"] >= 0.75)
    up = d["close"] > d["sma50"]
    c15 = acc_raw.astype(int).rolling(15).sum()
    c10 = acc_raw.astype(int).rolling(10).sum()
    return {
        "SINGLE": (acc_raw & up).values,
        "CLUSTER3/15": ((c15 >= 3) & (c15.shift(1) < 3) & acc_raw & up).values,
        "CLUSTER2/10": ((c10 >= 2) & (c10.shift(1) < 2) & acc_raw & up).values,
    }


def run(sym: str, d: pd.DataFrame, ent: np.ndarray, exit_kind: str, label: str) -> list:
    o, l, c = d["open"].values, d["low"].values, d["close"].values
    ema20, sma50, atr = d["ema20"].values, d["sma50"].values, d["atr"].values
    max_hold = EXITS[exit_kind]
    n, out, i = len(d), [], 200
    while i < n - 1:
        if not ent[i]:
            i += 1
            continue
        e = i + 1
        ep = o[e]
        stop = l[i - 2:i + 1].min() - 0.5 * atr[i]
        if ep <= stop:
            i += 1
            continue
        j, reason, peak = e, "Time", c[e]
        while j < n - 1:
            peak = max(peak, c[j])
            if c[j] < stop:
                reason = "Stop"; break
            if j > e:
                if exit_kind == "EMA20" and c[j] < ema20[j]:
                    reason = "Trail"; break
                if exit_kind == "DMA50" and c[j] < sma50[j]:
                    reason = "Trail"; break
                if exit_kind == "CHAND3ATR" and c[j] < peak - 3 * atr[j]:
                    reason = "Trail"; break
            if j - e >= max_hold:
                break
            j += 1
        x = min(j + 1, n - 1)
        xp = o[x] if x > j else c[j]
        out.append({"symbol": sym, "entry": label, "exit": exit_kind, "entry_date": d["date"].iat[e],
                    "days": max(x - e, 1), "ret_pct": (xp / ep - 1 - COST) * 100, "reason": reason})
        i = x
    return out


def stats(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"Trades": 0}
    r = t["ret_pct"]
    pf = r[r > 0].sum() / -r[r <= 0].sum() if (r <= 0).any() else np.inf
    return {"Trades": len(t), "Win%": round((r > 0).mean() * 100, 1), "Avg%": round(r.mean(), 2),
            "Median%": round(r.median(), 2), "PF": round(pf, 2), "Avg days": round(t["days"].mean(), 1),
            "%/day": round(r.sum() / t["days"].sum(), 3), "Big wins >=15%": int((r >= 15).sum())}


def main():
    stocks = {}
    for f in sorted(st.DATA_DIR.glob("*.csv")):
        d = st.load_stock(f)
        if len(d) > 300:
            stocks[f.stem] = fp.prepare(d)
    print(f"Loaded {len(stocks)} stocks")

    trades = []
    for sym, d in stocks.items():
        ents = entries(d)
        for ex in EXITS:
            for lab, ent in ents.items():
                trades += run(sym, d, ent, ex, lab)
    T = pd.DataFrame(trades)

    # Random baselines per exit: same uptrend condition, ~5% of eligible days, 20 seeds
    base = {ex: [] for ex in EXITS}
    for ex in EXITS:
        for seed in range(20):
            rng = np.random.default_rng(seed)
            rows = []
            for sym, d in stocks.items():
                ent = (d["close"] > d["sma50"]).values & (rng.random(len(d)) < 0.05)
                rows += run(sym, d, ent, ex, "RANDOM")
            base[ex].append(pd.DataFrame(rows))

    out = []
    for per, s, e in (("2015-20", None, IS_END), ("2021-26", IS_END + pd.Timedelta(days=1), None)):
        def cut(x):
            m = pd.Series(True, index=x.index)
            if s is not None:
                m &= x["entry_date"] >= s
            if e is not None:
                m &= x["entry_date"] <= e
            return x[m]
        for ex in EXITS:
            b = [stats(cut(x)) for x in base[ex]]
            bavg = np.array([x["Avg%"] for x in b]); bday = np.array([x["%/day"] for x in b])
            out.append({"Period": per, "Exit": ex, "Entry": "RANDOM (20 seeds, mean)",
                        "Trades": int(np.mean([x["Trades"] for x in b])), "Win%": round(np.mean([x["Win%"] for x in b]), 1),
                        "Avg%": round(bavg.mean(), 2), "PF": round(np.mean([x["PF"] for x in b]), 2),
                        "Avg days": round(np.mean([x["Avg days"] for x in b]), 1), "%/day": round(bday.mean(), 3),
                        "Beats random": f"range avg {bavg.min():.2f}..{bavg.max():.2f}"})
            for lab in ("SINGLE", "CLUSTER3/15", "CLUSTER2/10"):
                x = stats(cut(T[(T["exit"] == ex) & (T["entry"] == lab)]))
                beats = x.get("Avg%", -99) > bavg.max()
                out.append({"Period": per, "Exit": ex, "Entry": lab, **x,
                            "Beats random": "YES (all 20 seeds)" if beats else (
                                "no" if x.get("Avg%", -99) >= bavg.min() else "WORSE")})
    res = pd.DataFrame(out)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT_DIR / "summary.csv", index=False)
    T.to_csv(OUT_DIR / "trades.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(res.to_string(index=False))

    print("\nYearly average % per trade (2015-2026):")
    T["yr"] = pd.to_datetime(T["entry_date"]).dt.year
    piv = T.pivot_table(index=["entry", "exit"], columns="yr", values="ret_pct", aggfunc="mean").round(1)
    print(piv.to_string())


if __name__ == "__main__":
    main()
