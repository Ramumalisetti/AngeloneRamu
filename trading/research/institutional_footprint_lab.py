"""Institutional footprint lab — do "big money" price/volume traces predict returns?

Institutions trade size; size leaves traces in volume and in where the day closes.
Signals tested on Nifty 50 stocks (daily, 2015-2026), all LONG, decided on the close:

  1. Accumulation day      volume >= 2x 50-day avg, up >= 1%, close in top 25% of the range,
                           above 50-DMA  (aggressive buying that held into the close)
  2. Pocket pivot          up day whose volume beats every down-day volume of the prior 10 days,
                           above 10-EMA and 50-DMA  (quiet accumulation inside a base)
  3. Absorption            volume >= 2x avg on a DOWN day that still closes in the upper half,
                           within 3% of a rising 50-DMA  (sellers met by a large buyer)
  4. Volume dry-up pullback within 15 days of an accumulation day, price pulls back to the 20-EMA
                           on volume <= 60% of avg and closes above it  (no institutional selling)
  5. A/D count             accumulation days minus distribution days over 25 sessions crosses +5
                           (IBD-style net institutional demand)

Same exits for every signal so only the ENTRY is compared:
  stop = 3-day low - 0.5 ATR (on close), trail = close below 20-EMA, max 40 sessions,
  all exits at the next open. Costs 0.30% round trip.

Baseline: random entry days in the same uptrend condition (close > 50-DMA), same exits,
20 random seeds -> a signal only matters if it clearly beats that distribution.
Split: 2015-2020 vs 2021-2026.

Usage:
  python trading/research/institutional_footprint_lab.py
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
from trading.research.indicators import atr_wilder

OUT_DIR = PROJECT_ROOT / "data" / "backtests" / "institutional_footprint"
COST = 0.003
IS_END = pd.Timestamp("2020-12-31")
SIGNALS = ["Accumulation day", "Pocket pivot", "Absorption", "Volume dry-up pullback", "A/D count >= +5"]


def prepare(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    c, v, h, l, o = d["close"], d["volume"].astype(float), d["high"], d["low"], d["open"]
    pc = c.shift(1)
    d["ema10"] = c.ewm(span=10, adjust=False).mean()
    d["ema20"] = c.ewm(span=20, adjust=False).mean()
    d["sma50"] = c.rolling(50).mean()
    d["sma200"] = c.rolling(200).mean()
    d["atr"] = atr_wilder(h, l, c, 14)
    d["vol50"] = v.rolling(50).mean()
    rng = (h - l).replace(0, np.nan)
    d["clv"] = ((c - l) / rng).fillna(0.5)
    up = c > pc
    down_vol = v.where(c < pc, 0.0)

    acc = (v >= 2 * d["vol50"]) & (c / pc - 1 >= 0.01) & (d["clv"] >= 0.75) & (c > d["sma50"])
    pocket = up & (v > down_vol.shift(1).rolling(10).max()) & (c > d["ema10"]) & (c > d["sma50"])
    absorb = ((v >= 2 * d["vol50"]) & (c < pc) & (d["clv"] >= 0.5) & ((c / d["sma50"] - 1).abs() <= 0.03)
              & (d["sma50"] > d["sma50"].shift(10)))
    recent_acc = acc.shift(1).rolling(15).max().fillna(0).astype(bool)
    vdu = recent_acc & (l <= d["ema20"] * 1.01) & (c > d["ema20"]) & (v <= 0.6 * d["vol50"]) & (c > d["sma50"])
    acc_day = (c > pc * 1.002) & (v > v.shift(1)) & (v > d["vol50"])
    dist_day = (c < pc * 0.998) & (v > v.shift(1)) & (v > d["vol50"])
    ad = acc_day.astype(int).rolling(25).sum() - dist_day.astype(int).rolling(25).sum()
    ad_sig = (ad >= 5) & (ad.shift(1) < 5) & (c > d["sma50"])

    d["sig_Accumulation day"] = acc
    d["sig_Pocket pivot"] = pocket
    d["sig_Absorption"] = absorb
    d["sig_Volume dry-up pullback"] = vdu
    d["sig_A/D count >= +5"] = ad_sig
    d["uptrend"] = c > d["sma50"]
    return d


def trade_series(sym: str, d: pd.DataFrame, entries: np.ndarray, name: str) -> list:
    o, l, c = d["open"].values, d["low"].values, d["close"].values
    ema20, atr = d["ema20"].values, d["atr"].values
    n, out, i = len(d), [], 200
    while i < n - 1:
        if not entries[i]:
            i += 1
            continue
        e = i + 1
        ep = o[e]
        stop = l[i - 2:i + 1].min() - 0.5 * atr[i]
        if ep <= stop:
            i += 1
            continue
        j, reason = e, "Time"
        while j < n - 1:
            if c[j] < stop:
                reason = "Stop"; break
            if j > e and c[j] < ema20[j]:
                reason = "Trail"; break
            if j - e >= 40:
                break
            j += 1
        else:
            if j - e < 40:
                reason = "Open at end"          # data ran out while the trade was still open
        x = min(j + 1, n - 1)
        xp = o[x] if x > j else c[j]
        out.append({"symbol": sym, "signal": name, "entry_date": d["date"].iat[e], "days": x - e,
                    "ret_pct": (xp / ep - 1 - COST) * 100, "reason": reason})
        i = x
    return out


def stats(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"Trades": 0}
    r = t["ret_pct"]
    pf = r[r > 0].sum() / -r[r <= 0].sum() if (r <= 0).any() else np.inf
    return {"Trades": len(t), "Win%": round((r > 0).mean() * 100, 1), "Avg%": round(r.mean(), 2),
            "PF": round(pf, 2), "Avg days": round(t["days"].mean(), 1),
            "%/day": round(r.sum() / max(t["days"].sum(), 1), 3)}


def main():
    stocks = {}
    for f in sorted(st.DATA_DIR.glob("*.csv")):
        d = st.load_stock(f)
        if len(d) > 300:
            stocks[f.stem] = prepare(d)
    print(f"Loaded {len(stocks)} stocks")

    rows_all = []
    for name in SIGNALS:
        for sym, d in stocks.items():
            rows_all += trade_series(sym, d, d[f"sig_{name}"].values, name)
    sig = pd.DataFrame(rows_all)

    # Random baseline: same uptrend condition, ~5% of eligible days, 20 seeds
    base = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        rows = []
        for sym, d in stocks.items():
            ent = d["uptrend"].values & (rng.random(len(d)) < 0.05)
            rows += trade_series(sym, d, ent, f"random_{seed}")
        base.append(pd.DataFrame(rows))

    out = []
    for lab, s, e in (("2015-20", None, IS_END), ("2021-26", IS_END + pd.Timedelta(days=1), None)):
        def cut(t):
            m = pd.Series(True, index=t.index)
            if s is not None:
                m &= t["entry_date"] >= s
            if e is not None:
                m &= t["entry_date"] <= e
            return t[m]
        b = [stats(cut(x)) for x in base]
        b_avg = np.array([x["Avg%"] for x in b])
        b_pf = np.array([x["PF"] for x in b])
        out.append({"Signal": "RANDOM uptrend entry (20 seeds, mean)", "Period": lab,
                    "Trades": int(np.mean([x["Trades"] for x in b])), "Win%": round(np.mean([x["Win%"] for x in b]), 1),
                    "Avg%": round(b_avg.mean(), 2), "PF": round(b_pf.mean(), 2),
                    "Avg days": round(np.mean([x["Avg days"] for x in b]), 1),
                    "Beats random?": f"range Avg% {b_avg.min():.2f}..{b_avg.max():.2f}"})
        for name in SIGNALS:
            x = stats(cut(sig[sig["signal"] == name]))
            beats = x.get("Avg%", -99) > b_avg.max()
            out.append({"Signal": name, "Period": lab, **x,
                        "Beats random?": "YES (above all 20 seeds)" if beats else (
                            "no (inside random range)" if x.get("Avg%", -99) >= b_avg.min() else "WORSE than random")})
    res = pd.DataFrame(out).sort_values(["Period", "Signal"]).reset_index(drop=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT_DIR / "summary.csv", index=False)
    sig.to_csv(OUT_DIR / "trades.csv", index=False)
    pd.set_option("display.width", 220)
    print(res.to_string(index=False))

    print("\nBy year, average % per trade (signals vs random seed 0):")
    allt = pd.concat([sig, base[0].assign(signal="Random (seed 0)")])
    allt["yr"] = pd.to_datetime(allt["entry_date"]).dt.year
    print(allt.pivot_table(index="signal", columns="yr", values="ret_pct", aggfunc="mean").round(2).to_string())


if __name__ == "__main__":
    main()
