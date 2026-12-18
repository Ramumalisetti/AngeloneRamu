"""Can we catch the stocks that move +3% today? (Nifty 50, daily, 2016-2026)

Question: every day a few stocks run +3% from the open. Can they be picked BEFORE the move?

Setup (intraday, long only):
  - Decision at 09:15 using only data known then: yesterday's daily bars + today's opening gap.
  - Buy at today's open (+0.05% slippage), target +3%, stop -1.5%, else exit at close.
    Daily bars don't show whether high or low came first: if both were touched, assume the STOP
    (conservative). Costs 0.10% round trip (intraday brokerage + STT + exchange).
  - Each morning pick the TOP 3 stocks by a score.

Selectors compared:
  - Random 3 stocks (baseline)
  - Rule: yesterday's +3% movers (momentum continuation)
  - Rule: highest ATR% (most volatile)
  - Rule: volume surge + close near high yesterday
  - Rule: gap-up today (opening gap 0.5%-2%)
  - ML: gradient boosting / logistic regression ranking P(high >= open + 3%),
        walk-forward: retrained every January on all prior years (test 2019-2026)

Usage:
  python trading/research/mover_3pct_lab.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import trading.research.efi_obv_vp_strategy as st
from trading.research.indicators import rsi_wilder, atr_wilder

warnings.filterwarnings("ignore")
OUT_DIR = PROJECT_ROOT / "data" / "backtests" / "mover_3pct"
TARGET, STOP, COST, SLIP, TOP_K = 0.03, 0.015, 0.001, 0.0005, 3
FEATS = ["gap", "ret1", "ret5", "ret20", "atr_pct", "range1", "clv1", "vol_ratio1", "nr7", "d_hi20", "d_sma50",
         "rsi14", "up3_yday", "up3_count5", "nifty_ret1", "nifty_gap", "vix", "weekday"]


def build_panel() -> pd.DataFrame:
    nifty = pd.read_csv(PROJECT_ROOT / "data" / "index_daily" / "NIFTY_1D.csv", parse_dates=["datetime"])
    vix = pd.read_csv(PROJECT_ROOT / "data" / "index_daily" / "INDIAVIX_1D.csv", parse_dates=["datetime"])
    for x in (nifty, vix):
        x["date"] = x["datetime"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
    mkt = pd.DataFrame({"date": nifty["date"], "nifty_ret1": nifty["close"].pct_change().shift(1),
                        "nifty_gap": nifty["open"] / nifty["close"].shift(1) - 1})
    mkt = mkt.merge(vix[["date", "close"]].rename(columns={"close": "vix_raw"}), on="date", how="left")
    mkt["vix"] = mkt["vix_raw"].shift(1)          # yesterday's VIX close

    frames = []
    for f in sorted(st.DATA_DIR.glob("*.csv")):
        d = st.load_stock(f)
        if len(d) < 300:
            continue
        c, v = d["close"], d["volume"].astype(float)
        pc = c.shift(1)
        x = pd.DataFrame({"date": d["date"], "sym": f.stem, "open": d["open"], "high": d["high"],
                          "low": d["low"], "close": c})
        # Everything below uses data up to YESTERDAY's close, plus today's open (the gap)
        x["gap"] = d["open"] / pc - 1
        x["ret1"] = c.pct_change().shift(1)
        x["ret5"] = c.pct_change(5).shift(1)
        x["ret20"] = c.pct_change(20).shift(1)
        x["atr_pct"] = (atr_wilder(d["high"], d["low"], c, 14) / c).shift(1)
        rng = d["high"] - d["low"]
        x["range1"] = (rng / c).shift(1)
        x["clv1"] = ((c - d["low"]) / rng.replace(0, np.nan)).shift(1)
        x["vol_ratio1"] = (v / v.rolling(20).mean()).shift(1)
        x["nr7"] = (rng == rng.rolling(7).min()).astype(float).shift(1)
        x["d_hi20"] = (c / d["high"].rolling(20).max() - 1).shift(1)
        x["d_sma50"] = (c / c.rolling(50).mean() - 1).shift(1)
        x["rsi14"] = rsi_wilder(c, 14).shift(1)
        up3 = (c.pct_change() >= 0.03).astype(float)
        x["up3_yday"] = up3.shift(1)
        x["up3_count5"] = up3.rolling(5).sum().shift(1)
        frames.append(x)
    p = pd.concat(frames).merge(mkt[["date", "nifty_ret1", "nifty_gap", "vix"]], on="date", how="left")
    p["weekday"] = p["date"].dt.weekday
    p = p[p["date"] >= "2016-01-01"].dropna(subset=FEATS).reset_index(drop=True)

    # Outcome of the trade (buy at open + slippage)
    entry = p["open"] * (1 + SLIP)
    hi_r, lo_r = p["high"] / entry - 1, p["low"] / entry - 1
    p["ret"] = np.where(lo_r <= -STOP, -STOP, np.where(hi_r >= TARGET, TARGET, p["close"] / entry - 1)) - COST
    p["y"] = (hi_r >= TARGET).astype(int)
    return p


def pick_top(p: pd.DataFrame, score: pd.Series, k: int = TOP_K, mask=None) -> pd.DataFrame:
    q = p.assign(score=score)
    if mask is not None:
        q = q[mask]
    q = q.dropna(subset=["score"])
    return q.sort_values(["date", "score"], ascending=[True, False]).groupby("date").head(k)


def report(name: str, t: pd.DataFrame, rows: list):
    for lab, s, e in (("2019-22", "2019-01-01", "2022-12-31"), ("2023-26", "2023-01-01", "2026-12-31")):
        x = t[(t["date"] >= s) & (t["date"] <= e)]
        if x.empty:
            continue
        r = x["ret"]
        pf = r[r > 0].sum() / -r[r <= 0].sum() if (r <= 0).any() else np.inf
        days = x["date"].nunique()
        rows.append({"Selector": name, "Period": lab, "Trades": len(x), "Trades/day": round(len(x) / days, 1),
                     "Hit +3% %": round(x["y"].mean() * 100, 1), "Win %": round((r > 0).mean() * 100, 1),
                     "Avg %/trade": round(r.mean() * 100, 3), "PF": round(pf, 2),
                     "Rs/yr on 1L/trade": int(r.sum() * 100_000 / max(days / 248, 0.1))})


def main():
    p = build_panel()
    print(f"Panel: {len(p):,} stock-days, {p['sym'].nunique()} stocks, base rate of +3% from open: {p['y'].mean()*100:.1f}%")
    test = p[p["date"] >= "2019-01-01"].copy()
    rows = []

    rng = np.random.default_rng(7)
    report("Random 3 stocks", pick_top(test, pd.Series(rng.random(len(test)), index=test.index)), rows)
    report("Rule: yesterday +3% mover", pick_top(test, test["ret1"], mask=test["up3_yday"] == 1), rows)
    report("Rule: highest ATR%", pick_top(test, test["atr_pct"]), rows)
    report("Rule: volume surge + strong close", pick_top(test, test["vol_ratio1"],
                                                         mask=(test["vol_ratio1"] >= 2) & (test["clv1"] >= 0.8)), rows)
    report("Rule: gap-up 0.5-2%", pick_top(test, test["gap"], mask=test["gap"].between(0.005, 0.02)), rows)

    models = {
        "ML GradBoost top-3": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=250,
                                                                     min_samples_leaf=200, l2_regularization=1.0, random_state=7),
        "ML LogReg top-3": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)),
    }
    scored = {}
    for name, mk in models.items():
        sc = pd.Series(np.nan, index=p.index)
        for yr in range(2019, 2027):
            tr = p[p["date"] < f"{yr}-01-01"]
            te = p["date"].dt.year == yr
            if te.sum() == 0:
                continue
            m = mk().fit(tr[FEATS], tr["y"])
            sc[te] = m.predict_proba(p.loc[te, FEATS])[:, 1]
        scored[name] = sc
        report(name, pick_top(test, sc.loc[test.index]), rows)
        # Only trade when the model is confident: predicted P >= 2x base rate
        conf = sc.loc[test.index] >= 2 * p["y"].mean()
        report(name.replace("top-3", "top-3, P>=2x base"), pick_top(test, sc.loc[test.index], mask=conf), rows)

    res = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT_DIR / "summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(res.to_string(index=False))

    # What predicts a +3% day? (gradient-boosting fit on everything, permutation-free view via LogReg)
    lr = models["ML LogReg top-3"]().fit(p[FEATS], p["y"])
    coef = pd.Series(lr[-1].coef_[0], index=FEATS).sort_values(key=abs, ascending=False).round(3)
    print("\nWhat raises the odds of a +3% day (standardised logistic coefficients):")
    print(coef.head(10).to_string())

    # Precision of the ML's top picks by score bucket
    sc = scored["ML GradBoost top-3"].loc[test.index]
    b = pd.qcut(sc, 10, labels=False, duplicates="drop")
    print("\nGradBoost score decile -> actual +3% hit rate (out-of-sample 2019-26):")
    print((test.groupby(b)["y"].mean() * 100).round(1).to_string())


if __name__ == "__main__":
    main()
