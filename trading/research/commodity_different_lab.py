"""Commodities, thought about differently — slow, structural ideas instead of intraday technicals.

Daily MCX front-month 2015-2026 (Angel One continuous series; NATURALGAS has many roll-like jumps and is
excluded from portfolios, crude daily returns capped at +-12%). Split 2015-20 / 2021-26.

 A. Time-series momentum (the classic 'managed futures' trend): every month-end, for each commodity go
    LONG if its past L-month return > 0 else SHORT (or FLAT for long-only); size each to 10% annual vol
    (60-day realised); equal-weight portfolio of GOLDM, SILVERM, CRUDEOIL, COPPER, ZINC, ALUMINIUM, LEAD.
    Lookbacks 1/3/6/12 months. Cost 0.05% x turnover. Baseline: vol-scaled always-long, and 200 random
    monthly sign sequences (95th percentile Sharpe).
 B. Seasonality: average return by calendar month per commodity, 2015-20 vs 2021-26 (does the pattern
    repeat?), plus an out-of-sample rule: in 2021-26 hold each commodity long in months that were positive
    in 2015-20 and short in months that were negative.
 C. Gold/Silver ratio mean reversion: z-score of log(GOLDM/SILVERM) over 120 days; z > 2 -> long silver /
    short gold, z < -2 -> long gold / short silver; exit when z crosses 0. Equal rupee legs.
 D. Overnight vs daytime (15m data, Sep 2025-Dec 2026 only): return from 23:15 close to next 09:15 vs
    09:15 -> 23:15 — is the move made while India sleeps?

Usage:
  python trading/research/commodity_different_lab.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MH = PROJECT_ROOT / "data" / "mcx_history"
PORT = ["GOLDM", "SILVERM", "CRUDEOIL", "COPPER", "ZINC", "ALUMINIUM", "LEAD"]
SPLIT = pd.Timestamp("2020-12-31")
COST = 0.0005


def daily(sym):
    d = pd.read_csv(MH / f"{sym}_ONE_DAY.csv")
    d["date"] = pd.to_datetime(d["datetime"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
    s = d.drop_duplicates("date").set_index("date")["close"]
    return s


def returns_panel():
    R = pd.DataFrame({s: daily(s).pct_change() for s in PORT}).dropna(how="all")
    return R.clip(-0.12, 0.12)


def metrics(r: pd.Series):
    r = r.dropna()
    if r.std() == 0 or len(r) < 50:
        return {"CAGR %": None, "Sharpe": None, "Worst fall %": None}
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    return {"CAGR %": round((eq.iat[-1] ** (1 / yrs) - 1) * 100, 1),
            "Sharpe": round(r.mean() / r.std() * np.sqrt(252), 2),
            "Worst fall %": round((eq / eq.cummax() - 1).min() * 100, 1)}


def tsmom(R, lookback_m, mode, signs=None):
    px = (1 + R.fillna(0)).cumprod()
    month_end = px.groupby(px.index.to_period("M")).tail(1).index
    vol = R.rolling(60).std() * np.sqrt(252)
    w = pd.DataFrame(0.0, index=R.index, columns=R.columns)
    prev = pd.Series(0.0, index=R.columns)
    turnover = pd.Series(0.0, index=R.index)
    for k, me in enumerate(month_end[:-1]):
        nxt = month_end[k + 1]
        if signs is not None:
            sig = signs.iloc[k]
        else:
            i = px.index.get_loc(me)
            j = i - 21 * lookback_m
            if j < 0:
                continue
            sig = np.sign(px.iloc[i] / px.iloc[j] - 1)
        if mode == "long_only":
            sig = sig.clip(lower=0)
        if mode == "always_long":
            sig = pd.Series(1.0, index=R.columns)
        tgt = (sig * (0.10 / vol.loc[me])).clip(-2, 2).fillna(0) / len(R.columns)
        rng = (R.index > me) & (R.index <= nxt)
        w.loc[rng] = tgt.values
        turnover.loc[R.index[rng][0] if rng.any() else me] = (tgt - prev).abs().sum()
        prev = tgt
    return (w * R.fillna(0)).sum(axis=1) - turnover * COST


def part_a(R):
    print("\nA. TIME-SERIES MOMENTUM portfolio (7 commodities, 10% vol per leg, monthly)")
    rows = []
    rng = np.random.default_rng(1)
    n_months = R.index.to_period("M").nunique()
    rand_sharpes = {"2015-20": [], "2021-26": []}
    for _ in range(200):
        signs = pd.DataFrame(rng.choice([-1.0, 1.0], size=(n_months, len(R.columns))), columns=R.columns)
        r = tsmom(R, 1, "long_short", signs)
        for per, m in (("2015-20", r.index <= SPLIT), ("2021-26", r.index > SPLIT)):
            rand_sharpes[per].append(metrics(r[m])["Sharpe"] or 0)
    for name, lb, mode in [("Always long (vol-scaled)", 1, "always_long")] + \
            [(f"TSMOM {lb}m long/short", lb, "long_short") for lb in (1, 3, 6, 12)] + \
            [(f"TSMOM {lb}m long-only", lb, "long_only") for lb in (3, 12)]:
        r = tsmom(R, lb, mode)
        for per, m in (("2015-20", r.index <= SPLIT), ("2021-26", r.index > SPLIT)):
            rows.append({"Strategy": name, "Period": per, **metrics(r[m]),
                         "Random 95th pct Sharpe": round(np.percentile(rand_sharpes[per], 95), 2)})
    print(pd.DataFrame(rows).to_string(index=False))


def part_b(R):
    print("\nB. SEASONALITY — average % return by calendar month")
    out, oos = [], []
    for s in PORT + ["NATURALGAS"]:
        r = daily(s).pct_change().clip(-0.12, 0.12) if s == "NATURALGAS" else R[s]
        mret = (1 + r.dropna()).groupby(r.dropna().index.to_period("M")).prod() - 1
        mret.index = mret.index.to_timestamp()
        a = mret[mret.index <= SPLIT].groupby(mret[mret.index <= SPLIT].index.month).mean() * 100
        b = mret[mret.index > SPLIT].groupby(mret[mret.index > SPLIT].index.month).mean() * 100
        corr = round(a.corr(b), 2)
        sign = np.sign(a)
        rule = mret[mret.index > SPLIT]
        rule_ret = (rule * rule.index.month.map(sign).values).mean() * 100
        out.append({"Commodity": s, "Same-month pattern corr (2015-20 vs 2021-26)": corr,
                    "OOS rule avg %/month 2021-26": round(rule_ret, 2),
                    "Best months 2015-20": ",".join(str(x) for x in a.nlargest(3).index),
                    "Best months 2021-26": ",".join(str(x) for x in b.nlargest(3).index)})
    print(pd.DataFrame(out).to_string(index=False))


def part_c():
    print("\nC. GOLD / SILVER RATIO mean reversion")
    g, s = daily("GOLDM"), daily("SILVERM")
    df = pd.concat([g, s], axis=1, keys=["g", "s"]).dropna()
    lr = np.log(df["g"] / df["s"])
    z = (lr - lr.rolling(120).mean()) / lr.rolling(120).std()
    rg, rs = df["g"].pct_change().clip(-0.12, 0.12), df["s"].pct_change().clip(-0.12, 0.12)
    pos, p = [], 0
    for v in z.values:
        if p == 0 and v > 2:
            p = 1                      # ratio high -> long silver, short gold
        elif p == 0 and v < -2:
            p = -1
        elif p == 1 and v <= 0 or p == -1 and v >= 0:
            p = 0
        pos.append(p)
    pos = pd.Series(pos, index=df.index).shift(1).fillna(0)
    r = pos * (rs - rg) / 2 - pos.diff().abs().fillna(0) * COST
    rows = []
    for per, m in (("2015-20", r.index <= SPLIT), ("2021-26", r.index > SPLIT)):
        x = r[m]
        trades = int((pos[m].diff().abs() > 0).sum() / 2)
        rows.append({"Period": per, **metrics(x), "Days in trade %": round((pos[m] != 0).mean() * 100), "Round trips": trades})
    print(pd.DataFrame(rows).to_string(index=False))


def part_d():
    print("\nD. OVERNIGHT vs DAYTIME (15m, Sep 2025-Dec 2026): total % return earned in each part, and hold-overnight rule")
    rows = []
    for s in ["CRUDEOILM", "GOLDM", "SILVERM", "NATURALGAS", "COPPER"]:
        d = pd.read_csv(MH / f"{s}_FIFTEEN_MINUTE.csv")
        d["dt"] = pd.to_datetime(d["datetime"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
        d = d[d["volume"] > 0]
        d["date"] = d["dt"].dt.normalize()
        d["tm"] = d["dt"].dt.strftime("%H:%M")
        day = d.groupby("date").apply(lambda b: pd.Series({
            "o": b.loc[b["tm"] >= "09:15", "open"].iloc[0] if (b["tm"] >= "09:15").any() else np.nan,
            "c": b.loc[b["tm"] <= "23:15", "close"].iloc[-1]}))
        night = (day["o"] / day["c"].shift(1) - 1).dropna()
        dayr = (day["c"] / day["o"] - 1).dropna()
        rows.append({"Commodity": s, "Overnight total %": round(((1 + night).prod() - 1) * 100, 1),
                     "Daytime total %": round(((1 + dayr).prod() - 1) * 100, 1),
                     "Overnight up-nights %": round((night > 0).mean() * 100),
                     "Hold-overnight after cost %": round(((1 + night - COST).prod() - 1) * 100, 1),
                     "Buy&hold %": round((day["c"].iat[-1] / day["c"].iat[0] - 1) * 100, 1)})
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    pd.set_option("display.width", 230)
    R = returns_panel()
    part_a(R)
    part_b(R)
    part_c()
    part_d()


if __name__ == "__main__":
    main()
