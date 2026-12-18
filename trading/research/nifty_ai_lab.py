"""AI / ML + Trend-Indicator Lab for NIFTY swing and Nifty 50 stock swing.

Part A — Trend indicators (Aroon 25, Vortex 14, DMI/ADX 14):
    standalone NIFTY swing strategies and filters on the proven strategies
    (Turn-of-Month, EMA 20/50). Same selection rules as nifty_swing_strategies.py:
    select on 2010-2019 only, judge on 2020-2026.

Part B1 — ML direction model (walk-forward):
    target = NIFTY up over the next 5 sessions (open t+1 -> open t+6)
    ~25 features known at the close of day t (trend, momentum, volatility, India VIX,
    Aroon/Vortex/ADX, calendar). Models: Logistic Regression, Random Forest, Gradient Boosting.
    Retrained every January on all PRIOR data, with a 5-session purge gap so no future label
    leaks into training. Trades: long while P(up) > 0.55, flat when it drops below 0.50.

Part B2 — ML meta-labeling on stock signals (walk-forward):
    candidate pool = every lower-band touch in an uptrend (Nifty 50 stocks, 2015-2026).
    A model learns which candidates win from ~20 features (incl. NIFTY regime and VIX),
    retrained yearly on trades that CLOSED before the test year. Compared with the hand-made
    EFI + OBV rules on the same years.

Usage:
  python trading/research/nifty_ai_lab.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import trading.research.nifty_swing_strategies as ns
import trading.research.efi_obv_vp_strategy as st

warnings.filterwarnings("ignore")
OUT_DIR = PROJECT_ROOT / "data" / "backtests" / "ai_lab"
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 40)


# ─────────────────────────────── trend indicators ───────────────────────────────

def add_trend_indicators(df: pd.DataFrame, n_aroon: int = 25, n_vtx: int = 14, n_dmi: int = 14) -> pd.DataFrame:
    df = df.copy()
    h, l, c = df["high"], df["low"], df["close"]
    # Aroon
    df["aroon_up"] = h.rolling(n_aroon + 1).apply(lambda x: (n_aroon - (n_aroon - x.argmax())) / n_aroon * 100, raw=True)
    df["aroon_dn"] = l.rolling(n_aroon + 1).apply(lambda x: (n_aroon - (n_aroon - x.argmin())) / n_aroon * 100, raw=True)
    df["aroon_osc"] = df["aroon_up"] - df["aroon_dn"]
    # Vortex
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    vm_p, vm_m = (h - l.shift()).abs(), (l - h.shift()).abs()
    df["vi_p"] = vm_p.rolling(n_vtx).sum() / tr.rolling(n_vtx).sum()
    df["vi_m"] = vm_m.rolling(n_vtx).sum() / tr.rolling(n_vtx).sum()
    # DMI / ADX (Wilder)
    up, dn = h.diff(), -l.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = 1 / n_dmi
    atr = tr.ewm(alpha=a, adjust=False).mean()
    df["di_p"] = 100 * pd.Series(pdm, index=df.index).ewm(alpha=a, adjust=False).mean() / atr
    df["di_m"] = 100 * pd.Series(mdm, index=df.index).ewm(alpha=a, adjust=False).mean() / atr
    dx = 100 * (df["di_p"] - df["di_m"]).abs() / (df["di_p"] + df["di_m"]).replace(0, np.nan)
    df["adx"] = dx.ewm(alpha=a, adjust=False).mean()
    return df


def _cross_up(a: pd.Series, b: pd.Series, i: int) -> bool:
    return a.iat[i] > b.iat[i] and a.iat[i - 1] <= b.iat[i - 1]


def make_aroon(level: float = 70):
    def rule(df, i, pos):
        if pos is None:
            return 1 if _cross_up(df["aroon_up"], df["aroon_dn"], i) and df["aroon_up"].iat[i] >= level else None
        return "exit" if df["aroon_dn"].iat[i] > df["aroon_up"].iat[i] else None
    return rule


def make_vortex():
    def rule(df, i, pos):
        if pos is None:
            return 1 if _cross_up(df["vi_p"], df["vi_m"], i) else None
        return "exit" if df["vi_m"].iat[i] > df["vi_p"].iat[i] else None
    return rule


def make_dmi_adx(adx_min: float = 20):
    def rule(df, i, pos):
        if pos is None:
            return 1 if _cross_up(df["di_p"], df["di_m"], i) and df["adx"].iat[i] >= adx_min else None
        return "exit" if df["di_m"].iat[i] > df["di_p"].iat[i] else None
    return rule


def with_filter(base: Callable, cond: Callable[[pd.DataFrame, int], bool]):
    """Apply an extra condition to a base strategy's ENTRY only."""
    def rule(df, i, pos):
        act = base(df, i, pos)
        if pos is None and act == 1 and not cond(df, i):
            return None
        return act
    return rule


ADX_OK = lambda df, i: df["adx"].iat[i] >= 20
DMI_BULL = lambda df, i: df["di_p"].iat[i] > df["di_m"].iat[i]
VTX_BULL = lambda df, i: df["vi_p"].iat[i] > df["vi_m"].iat[i]
AROON_BULL = lambda df, i: df["aroon_up"].iat[i] > df["aroon_dn"].iat[i]


def part_a(df: pd.DataFrame) -> pd.DataFrame:
    tom, ema = ns.make_s8_turn_of_month(), ns.make_s5_ema_cross()
    cands = {
        "Aroon 25 crossover (Up>=70)": (make_aroon(), [make_aroon(x) for x in (50, 60, 70, 80, 90)]),
        "Vortex 14 crossover": (make_vortex(), [make_vortex()]),
        "DMI cross + ADX>=20": (make_dmi_adx(), [make_dmi_adx(x) for x in (15, 20, 25, 30)]),
        "Turn-of-Month (base)": (tom, [tom]),
        "Turn-of-Month + ADX>=20": (with_filter(tom, ADX_OK), [with_filter(tom, ADX_OK)]),
        "Turn-of-Month + DMI bullish": (with_filter(tom, DMI_BULL), [with_filter(tom, DMI_BULL)]),
        "Turn-of-Month + Vortex bullish": (with_filter(tom, VTX_BULL), [with_filter(tom, VTX_BULL)]),
        "Turn-of-Month + Aroon bullish": (with_filter(tom, AROON_BULL), [with_filter(tom, AROON_BULL)]),
        "EMA 20/50 (base)": (ema, [ema]),
        "EMA 20/50 + ADX>=20": (with_filter(ema, ADX_OK), [with_filter(ema, ADX_OK)]),
        "EMA 20/50 + Vortex bullish": (with_filter(ema, VTX_BULL), [with_filter(ema, VTX_BULL)]),
    }
    rows = []
    for name, (rule, grid) in cands.items():
        tr, d = ns.backtest(df, rule, name)
        isp = ns.split_perf(tr, d, None, ns.IS_END)
        oos = ns.split_perf(tr, d, ns.IS_END + pd.Timedelta(days=1), None)
        robust = np.mean([ns.split_perf(*ns.backtest(df, g, name), None, ns.IS_END).get("PF", 0) > 1 for g in grid])
        sel = (isp.get("PF", 0) >= 1.15 and isp.get("Sharpe", 0) >= 0.30 and isp.get("Trades", 0) >= 30 and robust >= 0.6)
        rows.append({"Strategy": name, "IS Trades": isp.get("Trades", 0), "IS PF": isp.get("PF"), "IS Sharpe": isp.get("Sharpe"),
                     "IS CAGR%": isp.get("CAGR %"), "IS DD%": isp.get("Max DD %"), "Robust%": int(robust * 100),
                     "PASS": "YES" if sel else "-", "OOS Trades": oos.get("Trades", 0), "OOS Win%": oos.get("Win%"),
                     "OOS PF": oos.get("PF"), "OOS CAGR%": oos.get("CAGR %"), "OOS DD%": oos.get("Max DD %"),
                     "OOS Sharpe": oos.get("Sharpe"), "In mkt%": oos.get("In market %")})
    return pd.DataFrame(rows)


# ─────────────────────────────── B1: ML direction model ───────────────────────────────

FEATURES = ["ret1", "ret5", "ret20", "ret60", "d_sma20", "d_sma50", "d_sma200", "rsi14", "rsi2", "atr_pct",
            "bbw_rank", "vix", "vix_chg5", "vix_vs50", "ibs", "aroon_osc", "vtx_diff", "adx", "di_diff",
            "tdom", "dtme", "weekday", "hi52_dist", "lo52_dist", "up_days10"]


def ml_features(df: pd.DataFrame) -> pd.DataFrame:
    from trading.research.indicators import rsi_wilder
    f = pd.DataFrame(index=df.index)
    c = df["close"]
    for k in (1, 5, 20, 60):
        f[f"ret{k}"] = c.pct_change(k)
    for k in (20, 50, 200):
        f[f"d_sma{k}"] = c / df[f"sma{k}"] - 1
    f["rsi14"] = rsi_wilder(c, 14)
    f["rsi2"] = df["rsi2"]
    f["atr_pct"] = df["atr"] / c
    f["bbw_rank"] = df["bbw"].rolling(252, min_periods=60).rank(pct=True)
    f["vix"] = df["vix"]
    f["vix_chg5"] = df["vix"].pct_change(5)
    f["vix_vs50"] = df["vix"] / df["vix_sma50"] - 1
    f["ibs"] = df["ibs"]
    f["aroon_osc"] = df["aroon_osc"]
    f["vtx_diff"] = df["vi_p"] - df["vi_m"]
    f["adx"] = df["adx"]
    f["di_diff"] = df["di_p"] - df["di_m"]
    f["tdom"] = df["trading_day_of_month"]
    f["dtme"] = df["days_to_month_end"]
    f["weekday"] = df["date"].dt.weekday
    f["hi52_dist"] = c / df["high"].rolling(252).max() - 1
    f["lo52_dist"] = c / df["low"].rolling(252).min() - 1
    f["up_days10"] = (c.diff() > 0).rolling(10).sum()
    return f


def models():
    return {
        "LogReg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
        "RandomForest": lambda: RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=50,
                                                       random_state=7, n_jobs=-1),
        "GradBoost": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, max_iter=200,
                                                           min_samples_leaf=80, l2_regularization=1.0, random_state=7),
    }


def part_b1(df: pd.DataFrame):
    X = ml_features(df)
    o = df["open"]
    fwd = o.shift(-6) / o.shift(-1) - 1                       # open t+1 -> open t+6
    y = (fwd > 0).astype(float).where(fwd.notna())
    years = list(range(2015, 2027))
    rows, probs = [], {}
    for mname, mk in models().items():
        p = pd.Series(np.nan, index=df.index)
        aucs = []
        for yr in years:
            test = (df["date"].dt.year == yr)
            first_test = test.idxmax()
            train = (df.index < first_test - 5) & X.notna().all(axis=1) & y.notna() & (df.index >= 252)
            tmask = test & X.notna().all(axis=1)
            if train.sum() < 500 or tmask.sum() == 0:
                continue
            m = mk().fit(X[train], y[train])
            p[tmask] = m.predict_proba(X[tmask])[:, 1]
            ok = tmask & y.notna()
            if ok.sum() > 20 and y[ok].nunique() == 2:
                aucs.append(roc_auc_score(y[ok], p[ok]))
        probs[mname] = p
        df[f"p_{mname}"] = p
        rows.append((mname, np.mean(aucs) if aucs else np.nan))

    # Trade it through the same engine: long while P(up) > 0.55, exit when < 0.50
    def ml_rule(col, enter=0.55, leave=0.50):
        def rule(d, i, pos):
            v = d[col].iat[i]
            if np.isnan(v):
                return "exit" if pos is not None else None
            if pos is None:
                return 1 if v > enter else None
            return "exit" if v < leave else None
        return rule

    res = []
    start = pd.Timestamp("2015-01-01")
    base_rate = y[df["date"] >= start].mean()
    for (mname, auc) in rows:
        tr, d = ns.backtest(df, ml_rule(f"p_{mname}"), mname)
        for lab, s, e in (("2015-19", start, ns.IS_END), ("2020-26", ns.IS_END + pd.Timedelta(days=1), None)):
            pf = ns.split_perf(tr, d, s, e)
            res.append({"Model": mname, "Mean AUC": round(auc, 3), "Period": lab, "Trades": pf.get("Trades"),
                        "Win%": pf.get("Win%"), "PF": pf.get("PF"), "CAGR%": pf.get("CAGR %"),
                        "Max DD%": pf.get("Max DD %"), "Sharpe": pf.get("Sharpe"), "In mkt%": pf.get("In market %")})
    # references over the same windows
    bh = ns.buy_and_hold(df)
    for nm, rule in (("Turn-of-Month (rules)", ns.make_s8_turn_of_month()), ("EMA 20/50 (rules)", ns.make_s5_ema_cross())):
        tr, d = ns.backtest(df, rule, nm)
        for lab, s, e in (("2015-19", start, ns.IS_END), ("2020-26", ns.IS_END + pd.Timedelta(days=1), None)):
            pf = ns.split_perf(tr, d, s, e)
            res.append({"Model": nm, "Mean AUC": None, "Period": lab, "Trades": pf.get("Trades"), "Win%": pf.get("Win%"),
                        "PF": pf.get("PF"), "CAGR%": pf.get("CAGR %"), "Max DD%": pf.get("Max DD %"),
                        "Sharpe": pf.get("Sharpe"), "In mkt%": pf.get("In market %")})
    for lab, s, e in (("2015-19", start, ns.IS_END), ("2020-26", ns.IS_END + pd.Timedelta(days=1), None)):
        res.append({"Model": "Buy & Hold", "Period": lab, **{k: v for k, v in ns.series_stats(bh.loc[s:e]).items()
                                                               if k in ("CAGR %", "Max DD %", "Sharpe")}})
    out = pd.DataFrame(res).rename(columns={"CAGR %": "CAGR%", "Max DD %": "Max DD%"})
    out = out.T.groupby(level=0).first().T[["Model", "Mean AUC", "Period", "Trades", "Win%", "PF", "CAGR%", "Max DD%", "Sharpe", "In mkt%"]]

    # Feature importance (permutation-free: logistic coefficients on the latest fit)
    last = models()["LogReg"]().fit(X[X.notna().all(axis=1) & y.notna() & (df.index >= 252)],
                                    y[X.notna().all(axis=1) & y.notna() & (df.index >= 252)])
    coefs = pd.Series(last[-1].coef_[0], index=FEATURES).sort_values(key=abs, ascending=False).head(8).round(3)
    return out, base_rate, coefs


# ─────────────────────────────── B2: ML meta-labeling on stock signals ───────────────────────────────

def stock_features(d: pd.DataFrame, nifty: pd.DataFrame) -> pd.DataFrame:
    from trading.research.indicators import rsi_wilder
    d = add_trend_indicators(d)
    c = d["close"]
    f = pd.DataFrame({"date": d["date"]})
    f["rsi14"] = rsi_wilder(c, 14)
    f["adx"] = d["adx"]
    f["di_diff"] = d["di_p"] - d["di_m"]
    f["aroon_osc"] = d["aroon_osc"]
    f["vtx_diff"] = d["vi_p"] - d["vi_m"]
    f["efi2_z"] = d["efi2"] / d["efi2"].rolling(100).std()
    f["efi13_z"] = d["efi13"] / d["efi13"].rolling(100).std()
    f["obv_rank"] = d["obv_rank"]
    f["d_sma200"] = c / d["sma200"] - 1
    f["d_sma20"] = c / d["sma20"] - 1
    f["bbw"] = (d["bb_up"] - d["bb_dn"]) / d["sma20"]
    f["atr_pct"] = d["atr"] / c
    f["vol_ratio"] = d["volume"] / d["volume"].rolling(20).mean()
    f["ret5"] = c.pct_change(5)
    f["ret20"] = c.pct_change(20)
    f["bull_close"] = (c > d["open"]).astype(float)
    f = f.merge(nifty, on="date", how="left")
    return f


STOCK_FEATS = ["rsi14", "adx", "di_diff", "aroon_osc", "vtx_diff", "efi2_z", "efi13_z", "obv_rank", "d_sma200",
               "d_sma20", "bbw", "atr_pct", "vol_ratio", "ret5", "ret20", "bull_close",
               "nifty_d200", "nifty_ret20", "vix", "vix_vs50"]


def part_b2(nifty_df: pd.DataFrame):
    nifty = pd.DataFrame({"date": nifty_df["date"], "nifty_d200": nifty_df["close"] / nifty_df["sma200"] - 1,
                          "nifty_ret20": nifty_df["close"].pct_change(20), "vix": nifty_df["vix"],
                          "vix_vs50": nifty_df["vix"] / nifty_df["vix_sma50"] - 1})
    pool_p = st.Params("POOL: Band + Trend", use_vp=False, use_efi=False, use_obv=False)
    hand_p = st.Params("HAND: Band+EFI+OBV+Trend", use_vp=False)
    rows_pool, rows_hand = [], []
    for f in sorted(st.DATA_DIR.glob("*.csv")):
        d = st.load_stock(f)
        if len(d) <= 300:
            continue
        d = st.indicators(d)
        feats = stock_features(d, nifty)
        dates = d["date"].reset_index(drop=True)
        for t in st.run_symbol(f.stem, d, pool_p):
            e = int(dates.searchsorted(t.entry_date))
            row = feats.iloc[e - 1].to_dict()                 # features on the signal day (close before entry)
            row.update(symbol=f.stem, entry_date=t.entry_date, exit_date=t.exit_date, ret_pct=t.ret_pct)
            rows_pool.append(row)
        rows_hand += [dict(symbol=f.stem, entry_date=t.entry_date, ret_pct=t.ret_pct) for t in st.run_symbol(f.stem, d, hand_p)]
    pool = pd.DataFrame(rows_pool).dropna(subset=STOCK_FEATS)
    hand = pd.DataFrame(rows_hand)
    pool["y"] = (pool["ret_pct"] > 0).astype(int)

    def summarize(t):
        r = t["ret_pct"]
        if len(r) == 0:
            return {"Trades": 0}
        pf = r[r > 0].sum() / -r[r <= 0].sum() if (r <= 0).any() else np.inf
        return {"Trades": len(r), "Win%": round((r > 0).mean() * 100, 1), "Avg%": round(r.mean(), 2), "PF": round(pf, 2),
                "Sum%": round(r.sum(), 1)}

    out = []
    test_years = range(2018, 2027)
    for mname, mk in models().items():
        taken = []
        for yr in test_years:
            ys = pd.Timestamp(f"{yr}-01-01")
            train = pool[pool["exit_date"] < ys]                 # only trades already CLOSED before the test year
            test = pool[(pool["entry_date"] >= ys) & (pool["entry_date"] < pd.Timestamp(f"{yr + 1}-01-01"))]
            if len(train) < 200 or test.empty:
                continue
            m = mk().fit(train[STOCK_FEATS], train["y"])
            p = m.predict_proba(test[STOCK_FEATS])[:, 1]
            thr = np.quantile(m.predict_proba(train[STOCK_FEATS])[:, 1], 0.60)   # keep the top 40% by train score
            taken.append(test[p >= thr].assign(p=p[p >= thr]))
        tk = pd.concat(taken) if taken else pd.DataFrame(columns=pool.columns)
        for lab, s, e in (("2018-20", "2018-01-01", "2020-12-31"), ("2021-26", "2021-01-01", "2026-12-31")):
            seg = tk[(tk["entry_date"] >= s) & (tk["entry_date"] <= e)]
            out.append({"Selector": f"ML {mname} (top 40%)", "Period": lab, **summarize(seg)})
    for lab, s, e in (("2018-20", "2018-01-01", "2020-12-31"), ("2021-26", "2021-01-01", "2026-12-31")):
        out.append({"Selector": "All band touches (no filter)", "Period": lab,
                    **summarize(pool[(pool["entry_date"] >= s) & (pool["entry_date"] <= e)])})
        out.append({"Selector": "Hand rules: EFI + OBV", "Period": lab,
                    **summarize(hand[(hand["entry_date"] >= s) & (hand["entry_date"] <= e)])})
    res = pd.DataFrame(out).sort_values(["Period", "Selector"]).reset_index(drop=True)

    gb = models()["GradBoost"]().fit(pool[STOCK_FEATS], pool["y"])
    rf = models()["RandomForest"]().fit(pool[STOCK_FEATS], pool["y"])
    imp = pd.Series(rf.feature_importances_, index=STOCK_FEATS).sort_values(ascending=False).head(8).round(3)
    return res, len(pool), imp


# ─────────────────────────────── main ───────────────────────────────

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = add_trend_indicators(ns.add_indicators(ns.load_data()))

    print("\n" + "=" * 140)
    print("  PART A — AROON / VORTEX / DMI-ADX on NIFTY daily (select on 2010-19, judge on 2020-26)")
    print("=" * 140)
    a = part_a(df)
    print(a.to_string(index=False))
    a.to_csv(OUT_DIR / "part_a_trend_indicators.csv", index=False)

    print("\n" + "=" * 140)
    print("  PART B1 — ML DIRECTION MODEL on NIFTY (walk-forward yearly retrain, 5-day purge, long if P(up 5d) > 0.55)")
    print("=" * 140)
    b1, base_rate, coefs = part_b1(df)
    print(f"  Base rate (share of up 5-day windows, 2015-26): {base_rate:.3f}   AUC 0.50 = coin flip")
    print(b1.to_string(index=False))
    print("  Strongest logistic-regression features (standardised coefficients):", coefs.to_dict())
    b1.to_csv(OUT_DIR / "part_b1_ml_direction.csv", index=False)

    print("\n" + "=" * 140)
    print("  PART B2 — ML META-LABELING on Nifty 50 stock band-touch signals (walk-forward, train only on closed trades)")
    print("=" * 140)
    b2, n_pool, imp = part_b2(df)
    print(f"  Candidate pool: {n_pool} band-touch trades")
    print(b2.to_string(index=False))
    print("  Random-forest feature importance:", imp.to_dict())
    b2.to_csv(OUT_DIR / "part_b2_ml_meta_label.csv", index=False)
    print(f"\n  Files: {OUT_DIR}")


if __name__ == "__main__":
    main()
