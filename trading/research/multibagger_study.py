"""Multibagger study — what did 2x-10x stocks look like BEFORE their big year, and could we catch them?

Universe: today's Nifty 500 (data/stock_daily_n500, 2015-2026).
!! Survivorship bias is LARGE here: today's Nifty 500 contains many companies that got into the
   index BECAUSE they went up. Base rates of 2x stocks are inflated, especially in early years.
   Compare features RELATIVE to all stock-years in the same universe; do not read absolute odds.

Part 1  Multibaggers per calendar year: close of Y-1 -> close of Y >= 2x (bands 2-3x, 3-5x, 5x+).
Part 2  Features at the START of the year (last session of Y-1) for multibaggers vs all stock-years:
        above 200-DMA, % below 52-week high, 6m / 12m return, relative strength vs NIFTY (6m),
        accumulation days in last 60 sessions, 60-day range (base tightness), volume 50d/200d.
        "Lift" = share among multibaggers / share among all.
Part 3  Could a start-of-year screen pick them? A rule built from the lifts is evaluated on
        2016-2020 and judged on 2021-2026: hit rate (became 2x) and average next-year return vs all.
Part 4  Inside the multibagger years: did the Cluster (2-in-10) + 50-DMA strategy trigger, how early,
        and how much of the year's move did it actually capture?
Part 5  FIRST 52-week-high cross after a base (no new 52w high in the prior 60/120/250 sessions):
        forward 3/6/12-month returns and odds of doubling vs random uptrend days; as a strategy
        (next-open entry, 50-DMA exit) vs 20 random seeds; and how early it fired in multibagger years.

Usage:
  python trading/research/multibagger_study.py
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
import trading.research.accumulation_cluster_lab as cl

DATA = PROJECT_ROOT / "data" / "stock_daily_n500"
OUT_DIR = PROJECT_ROOT / "data" / "backtests" / "multibagger"
pd.set_option("display.width", 240)
pd.set_option("display.max_columns", 30)


def load_all() -> dict:
    out = {}
    for f in sorted(DATA.glob("*.csv")):
        try:
            d = st.load_stock(f)
        except Exception:
            continue
        if len(d) < 260:
            continue
        p = fp.prepare(d)
        p["sma200"] = p["close"].rolling(200).mean()
        out[f.stem] = p
    return out


def nifty_close() -> pd.Series:
    n = pd.read_csv(PROJECT_ROOT / "data" / "index_daily" / "NIFTY_1D.csv")
    n["date"] = pd.to_datetime(n["datetime"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
    return n.set_index("date")["close"]


def year_rows(stocks: dict, nifty: pd.Series) -> pd.DataFrame:
    rows = []
    for sym, d in stocks.items():
        d = d.set_index("date")
        acc = d["sig_Accumulation day"].astype(int)
        for y in range(2016, 2027):
            prev = d[d.index.year == y - 1]
            cur = d[d.index.year == y]
            if len(prev) < 150 or len(cur) < 20:
                continue
            i0 = d.index.get_loc(prev.index[-1])
            if i0 < 260:
                continue
            w = d.iloc[: i0 + 1]
            c0 = w["close"].iat[-1]
            n0 = nifty.asof(prev.index[-1])
            n6 = nifty.asof(w.index[-126]) if len(w) > 126 else np.nan
            ret_y = cur["close"].iat[-1] / c0 - 1
            rows.append({
                "symbol": sym, "year": y, "ret_year": ret_y,
                "max_gain_in_year": cur["high"].max() / c0 - 1,
                "above200": c0 > w["sma200"].iat[-1],
                "above50": c0 > w["sma50"].iat[-1],
                "pct_below_52wh": (c0 / w["high"].tail(252).max() - 1) * 100,
                "ret_6m": (c0 / w["close"].iat[-126] - 1) * 100,
                "ret_12m": (c0 / w["close"].iat[-252] - 1) * 100,
                "rs_6m": ((c0 / w["close"].iat[-126]) / (n0 / n6) - 1) * 100 if n6 == n6 else np.nan,
                "acc_days_60": int(acc.iloc[i0 - 59: i0 + 1].sum()),
                "range_60_pct": (w["high"].tail(60).max() / w["low"].tail(60).min() - 1) * 100,
                "vol_trend": w["volume"].tail(50).mean() / max(w["volume"].tail(200).mean(), 1),
                "price": c0,
            })
    return pd.DataFrame(rows)


def lift_table(Y: pd.DataFrame) -> pd.DataFrame:
    mb = Y["ret_year"] >= 1.0
    conds = {
        "Above 200-DMA": Y["above200"],
        "Within 10% of 52w high": Y["pct_below_52wh"] >= -10,
        "More than 30% below 52w high": Y["pct_below_52wh"] < -30,
        "6m return > 20%": Y["ret_6m"] > 20,
        "6m return < 0%": Y["ret_6m"] < 0,
        "RS vs NIFTY (6m) > +20%": Y["rs_6m"] > 20,
        "12m return > 50%": Y["ret_12m"] > 50,
        ">= 3 accumulation days (60d)": Y["acc_days_60"] >= 3,
        "0 accumulation days (60d)": Y["acc_days_60"] == 0,
        "Tight base: 60d range < 20%": Y["range_60_pct"] < 20,
        "Volume rising (50d > 1.3x 200d)": Y["vol_trend"] > 1.3,
        "Price < Rs 200": Y["price"] < 200,
    }
    rows = []
    for name, c in conds.items():
        a, b = c[mb].mean(), c.mean()
        rows.append({"Feature at start of year": name, "% of multibaggers": round(a * 100, 1),
                     "% of all stock-years": round(b * 100, 1), "Lift": round(a / b, 2) if b > 0 else np.nan,
                     "2x odds if feature": f"{(mb & c).sum() / max(c.sum(), 1) * 100:.1f}%"})
    return pd.DataFrame(rows).sort_values("Lift", ascending=False)


def screen(Y: pd.DataFrame) -> pd.Series:
    """A simple momentum + footprint screen (fixed before the split is judged)."""
    return (Y["above200"] & (Y["pct_below_52wh"] >= -10) & (Y["rs_6m"] > 20) & (Y["acc_days_60"] >= 2))


def capture_analysis(stocks: dict, Y: pd.DataFrame) -> pd.DataFrame:
    rows = []
    mbs = Y[Y["ret_year"] >= 1.0]
    for _, r in mbs.iterrows():
        d = stocks[r["symbol"]]
        ent = cl.entries(d)["CLUSTER2/10"]
        tr = cl.run(r["symbol"], d, ent, "DMA50", "CLU")
        yr = [t for t in tr if pd.Timestamp(t["entry_date"]).year == r["year"]]
        dy = d[d["date"].dt.year == r["year"]]
        first = None
        if yr:
            e0 = pd.Timestamp(yr[0]["entry_date"])
            c_entry = d.loc[d["date"] == e0, "open"].iat[0]
            first = {"first_signal": e0.date(), "gain_already_%": round((c_entry / dy["close"].iat[0] - 1) * 100, 1)}
        captured = sum(t["ret_pct"] for t in yr)
        rows.append({"symbol": r["symbol"], "year": r["year"], "year_ret_%": round(r["ret_year"] * 100, 0),
                     "signals_in_year": len(yr), "strategy_captured_%": round(captured, 1),
                     **(first or {"first_signal": None, "gain_already_%": None})})
    return pd.DataFrame(rows)


def first_52w_cross(d: pd.DataFrame, quiet: int = 120) -> np.ndarray:
    """Close above the prior 52-week high, with NO new 52-week high in the previous `quiet` sessions
    (i.e. the first breakout after a base)."""
    hh = d["high"].rolling(252).max().shift(1)
    new_high = (d["close"] > hh).astype(float)
    prior = new_high.shift(1).rolling(quiet).max()
    return ((new_high == 1) & (prior == 0) & hh.notna()).values


def part5_first_cross(stocks: dict, Y: pd.DataFrame):
    print("\n=== PART 5: FIRST 52-week-high cross after a base (your idea) ===")
    # (a) forward returns from the next open, signal vs random uptrend days
    fwd_rows, rnd_rows = [], []
    rng = np.random.default_rng(3)
    for sym, d in stocks.items():
        o, c = d["open"].values, d["close"].values
        hi = d["high"].values
        up = (d["close"] > d["sma200"]).values
        for quiet in (60, 120, 250):
            sig = first_52w_cross(d, quiet)
            for i in np.where(sig)[0]:
                if i + 1 >= len(d):
                    continue
                e = o[i + 1]
                row = {"quiet": quiet, "symbol": sym, "date": d["date"].iat[i]}
                for h in (63, 126, 252):
                    j = i + 1 + h
                    row[f"ret_{h}"] = (c[j] / e - 1) * 100 if j < len(d) else np.nan
                j = min(i + 1 + 252, len(d))
                row["doubled_12m"] = (hi[i + 1:j].max() / e >= 2) if j - (i + 1) >= 200 else np.nan
                fwd_rows.append(row)
        cand = np.where(up)[0]
        for i in rng.choice(cand, size=min(len(cand), 40), replace=False) if len(cand) else []:
            if i + 1 >= len(d):
                continue
            e = o[i + 1]
            row = {"date": d["date"].iat[i]}
            for h in (63, 126, 252):
                j = i + 1 + h
                row[f"ret_{h}"] = (c[j] / e - 1) * 100 if j < len(d) else np.nan
            j = min(i + 1 + 252, len(d))
            row["doubled_12m"] = (hi[i + 1:j].max() / e >= 2) if j - (i + 1) >= 200 else np.nan
            rnd_rows.append(row)
    F, R = pd.DataFrame(fwd_rows), pd.DataFrame(rnd_rows)
    F.to_csv(OUT_DIR / "first_cross_signals.csv", index=False)

    def fw(x):
        return {"Signals": len(x), "3m avg %": round(x["ret_63"].mean(), 1), "6m avg %": round(x["ret_126"].mean(), 1),
                "12m avg %": round(x["ret_252"].mean(), 1), "12m median %": round(x["ret_252"].median(), 1),
                "Doubled within 12m %": round(pd.to_numeric(x["doubled_12m"], errors="coerce").mean() * 100, 1)}
    rows = []
    for lab, s, e in (("2015-20", "2015-01-01", "2020-12-31"), ("2021-26", "2021-01-01", "2026-12-31")):
        for q in (60, 120, 250):
            x = F[(F["quiet"] == q) & (F["date"] >= s) & (F["date"] <= e)]
            rows.append({"Period": lab, "Signal": f"First 52w-high cross (no new high for {q} days)", **fw(x)})
        x = R[(R["date"] >= s) & (R["date"] <= e)]
        rows.append({"Period": lab, "Signal": "RANDOM day above 200-DMA", **fw(x)})
    print(pd.DataFrame(rows).to_string(index=False))

    # (b) as a strategy: next-open entry, 50-DMA exit, vs 20 random seeds with the same exit
    print("\n  As a strategy (entry next open, exit close < 50-DMA, stop 3-day low - 0.5 ATR, max 120 days):")
    tr = []
    for sym, d in stocks.items():
        tr += cl.run(sym, d, first_52w_cross(d, 120), "DMA50", "FIRST52W")
    T = pd.DataFrame(tr)
    base = []
    for seed in range(20):
        g = np.random.default_rng(seed)
        rows_b = []
        for sym, d in stocks.items():
            ent = (d["close"] > d["sma50"]).values & (g.random(len(d)) < 0.01)
            rows_b += cl.run(sym, d, ent, "DMA50", "RANDOM")
        base.append(pd.DataFrame(rows_b))
    for lab, s, e in (("2015-20", "2015-01-01", "2020-12-31"), ("2021-26", "2021-01-01", "2026-12-31")):
        t = T[(T["entry_date"] >= s) & (T["entry_date"] <= e)]
        bav = [b[(b["entry_date"] >= s) & (b["entry_date"] <= e)]["ret_pct"].mean() for b in base]
        r = t["ret_pct"]
        pf = r[r > 0].sum() / -r[r <= 0].sum()
        print(f"   {lab}: trades {len(t)} | win {(r > 0).mean()*100:.1f}% | avg {r.mean():+.2f}% | median {r.median():+.2f}% "
              f"| PF {pf:.2f} | trades >= +50%: {(r >= 50).sum()} | random avg {np.mean(bav):+.2f}% "
              f"(range {min(bav):+.2f}..{max(bav):+.2f}) -> {'BEATS all seeds' if r.mean() > max(bav) else 'does NOT beat random'}")

    # (c) how many multibaggers had a first cross, and how early
    rows_c = []
    for _, r in Y[Y["ret_year"] >= 1.0].iterrows():
        d = stocks[r["symbol"]]
        sig = first_52w_cross(d, 120)
        yr = d["date"].dt.year
        start_px = d.loc[yr == r["year"] - 1, "close"].iat[-1]
        idx = np.where(sig & ((yr == r["year"]) | ((yr == r["year"] - 1) & (d["date"].dt.month >= 10))).values)[0]
        if len(idx):
            i = idx[0]
            gain_before = (d["open"].iat[min(i + 1, len(d) - 1)] / start_px - 1) * 100
            rows_c.append({"had_signal": True, "gain_before_%": gain_before, "year_ret_%": r["ret_year"] * 100})
        else:
            rows_c.append({"had_signal": False, "gain_before_%": np.nan, "year_ret_%": r["ret_year"] * 100})
    C = pd.DataFrame(rows_c)
    if len(C):
        s = C[C["had_signal"]]
        print(f"\n  Multibagger-years with a first 52w-high cross (Oct of prior year .. that year): "
              f"{C['had_signal'].mean()*100:.0f}% of {len(C)}")
        if len(s):
            print(f"  At the first cross, the stock had already moved a median {s['gain_before_%'].median():.0f}% of its year "
                  f"(year total median {s['year_ret_%'].median():.0f}%) -> the remaining run was still large")


def main():
    stocks = load_all()
    print(f"Loaded {len(stocks)} Nifty 500 stocks from {DATA}")
    nifty = nifty_close()
    Y = year_rows(stocks, nifty)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    Y.to_csv(OUT_DIR / "stock_years.csv", index=False)

    print("\n=== PART 1: multibaggers per year (close Y-1 -> close Y) ===")
    Y["band"] = pd.cut(Y["ret_year"], [1.0, 2.0, 4.0, 1e9], right=False, labels=["2-3x", "3-5x", "5x+"]).astype(str)
    per = Y.groupby("year").agg(stocks=("symbol", "size"), multibaggers=("ret_year", lambda s: int((s >= 1).sum())),
                                median_ret=("ret_year", lambda s: round(s.median() * 100, 1)))
    bands = Y[Y["ret_year"] >= 1].groupby(["year", "band"]).size().unstack(fill_value=0)
    per = per.join(bands.reindex(columns=["2-3x", "3-5x", "5x+"], fill_value=0)).fillna(0)
    print(per.to_string())
    top = Y[Y["ret_year"] >= 1].sort_values("ret_year", ascending=False).head(15)
    print("\nBiggest winners:", ", ".join(f"{r.symbol} {r.year} ({r.ret_year+1:.1f}x)" for r in top.itertuples()))

    print("\n=== PART 2: what they looked like at the START of their big year ===")
    lt = lift_table(Y)
    print(lt.to_string(index=False))
    lt.to_csv(OUT_DIR / "feature_lift.csv", index=False)
    base = (Y["ret_year"] >= 1).mean() * 100
    print(f"Base rate: {base:.1f}% of stock-years doubled (inflated by survivorship)")

    print("\n=== PART 3: start-of-year screen (above 200-DMA, within 10% of 52w high, RS6m > +20%, >= 2 acc days) ===")
    sel = screen(Y)
    for lab, yrs in (("2016-2020", range(2016, 2021)), ("2021-2026", range(2021, 2027))):
        m = Y["year"].isin(list(yrs))
        a, b = Y[m & sel], Y[m]
        print(f"  {lab}: picked {len(a):4d} of {len(b):5d} stock-years | became 2x: {(a['ret_year'] >= 1).mean()*100:5.1f}% "
              f"vs all {(b['ret_year'] >= 1).mean()*100:5.1f}% | avg year return {a['ret_year'].mean()*100:+6.1f}% "
              f"vs all {b['ret_year'].mean()*100:+6.1f}% | median {a['ret_year'].median()*100:+6.1f}% vs {b['ret_year'].median()*100:+6.1f}% "
              f"| lost >20%: {(a['ret_year'] < -0.2).mean()*100:.0f}% vs {(b['ret_year'] < -0.2).mean()*100:.0f}%")

    print("\n=== PART 4: inside multibagger years — did Cluster (2-in-10) + 50-DMA catch them? ===")
    cap = capture_analysis(stocks, Y)
    if cap.empty:
        print("  no multibagger-years in the data")
        part5_first_cross(stocks, Y)
        return
    cap.to_csv(OUT_DIR / "capture.csv", index=False)
    caught = cap["signals_in_year"] > 0
    print(f"  Multibagger-years: {len(cap)} | strategy entered at least once: {caught.mean()*100:.0f}%")
    if caught.any():
        c = cap[caught]
        print(f"  When it entered: median gain already made before first entry {c['gain_already_%'].median():.0f}% "
              f"| median the year delivered {c['year_ret_%'].median():.0f}% | median the strategy captured {c['strategy_captured_%'].median():.1f}%")
        print("  Examples:")
        print(cap.sort_values("year_ret_%", ascending=False).head(12).to_string(index=False))

    part5_first_cross(stocks, Y)


if __name__ == "__main__":
    main()
