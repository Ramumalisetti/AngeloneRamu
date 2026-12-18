"""EFI + OBV + Volume Profile + Lower Bollinger Band — swing strategy backtest on Nifty 50 stocks.

LONG setup (decided on the daily close, filled at the next open):
  1. Lower band    : low touched/pierced the lower Bollinger Band (20, 2) in the last 3 sessions
  2. Volume Profile: price tested the 120-day Value-Area Low (bottom of the 70% volume zone) and held
  3. EFI trigger   : Elder Force Index (2) crosses back above zero (selling pressure exhausted)
  4. OBV           : On-Balance Volume NOT near its 20-day low while price is (accumulation / divergence)
  5. Trend         : close > 200-day SMA
Exit: close >= upper band (target) | close < stop (3-day low - 0.5 ATR) | 20 sessions -> next open.
Costs: 0.30% round trip (delivery STT 0.1% x2, brokerage, slippage).

Ablation variants show whether each component adds value. Split: IS 2015-2020, OOS 2021-2026.
Universe: current Nifty 50 (survivorship bias: stocks that left the index are missing).

Usage:
  python trading/research/efi_obv_vp_strategy.py
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.research.indicators import atr_wilder

DATA_DIR = PROJECT_ROOT / "data" / "stock_daily"
OUT_DIR = PROJECT_ROOT / "data" / "backtests" / "efi_obv_vp"
COST = 0.003
IS_END = pd.Timestamp("2020-12-31")
SPLIT_RATIOS = [1 / 2, 1 / 3, 1 / 4, 1 / 5, 1 / 10, 2 / 3, 1 / 1.5]


# ─────────────────────────────── data ───────────────────────────────

def load_stock(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, parse_dates=["datetime"])
    d["date"] = d["datetime"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
    d = d[["date", "open", "high", "low", "close", "volume"]].sort_values("date").reset_index(drop=True)
    d["volume"] = d["volume"].astype(float)          # split adjustment divides volume
    # Auto-adjust unadjusted splits/bonuses: overnight gap matching a standard ratio
    r = (d["open"] / d["close"].shift(1)).values
    for i in np.where((r < 0.7) | (r > 1.5))[0]:
        ratio = next((x for x in SPLIT_RATIOS if abs(r[i] / x - 1) < 0.04), None)
        if ratio:
            d.loc[: i - 1, ["open", "high", "low", "close"]] *= ratio
            d.loc[: i - 1, "volume"] /= ratio
            print(f"  adjusted {path.stem} for corporate action on {d['date'][i].date()} (ratio {ratio:.3f})")
    return d


@dataclass(frozen=True)
class Params:
    name: str
    use_vp: bool = True
    use_efi: bool = True
    use_obv: bool = True
    use_trend: bool = True
    vp_window: int = 120
    efi_span: int = 2
    obv_rank_min: float = 0.30
    exit_mode: str = "upper"      # "upper" band or "mid" band
    max_hold: int = 20
    vp_mode: str = "val"          # entry filter when use_vp: "val" (value-area low) or "lvn" (low-volume node)
    lvn_exits: bool = False       # stop just below the nearest LVN, target the next high-volume node above


def indicators(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    c, v = d["close"], d["volume"].astype(float)
    d["sma20"] = c.rolling(20).mean()
    sd = c.rolling(20).std()
    d["bb_up"], d["bb_dn"] = d["sma20"] + 2 * sd, d["sma20"] - 2 * sd
    d["sma200"] = c.rolling(200).mean()
    d["atr"] = atr_wilder(d["high"], d["low"], c, 14)
    raw_force = c.diff() * v
    for span in (2, 13):
        d[f"efi{span}"] = raw_force.ewm(span=span, adjust=False).mean()
    d["obv"] = (np.sign(c.diff()).fillna(0) * v).cumsum()
    lo, hi = d["obv"].rolling(20).min(), d["obv"].rolling(20).max()
    d["obv_rank"] = ((d["obv"] - lo) / (hi - lo).replace(0, np.nan)).fillna(0.5)
    d["touch_dn"] = (d["low"] <= d["bb_dn"]).rolling(3).max().fillna(0).astype(bool)
    return d


def volume_profile(h: np.ndarray, l: np.ndarray, v: np.ndarray, bins: int = 40):
    """Daily volume profile: (bin edges, volume per bin), each bar's volume spread over its range."""
    lo, hi = l.min(), h.max()
    if hi <= lo:
        hi = lo * 1.001
    edges = np.linspace(lo, hi, bins + 1)
    prof = np.zeros(bins)
    for hh, ll, vv in zip(h, l, v):
        a = np.searchsorted(edges, ll, side="right") - 1
        b = np.searchsorted(edges, hh, side="left")
        a, b = max(a, 0), min(max(b, a + 1), bins)
        prof[a:b] += vv / (b - a)
    return edges, prof


def profile_nodes(h, l, v, bins: int = 40):
    """Low-volume nodes (thin areas) and high-volume nodes (thick areas) as price levels."""
    edges, prof = volume_profile(h, l, v, bins)
    centers = (edges[:-1] + edges[1:]) / 2
    sm = np.convolve(prof, np.ones(3) / 3, mode="same")          # light smoothing
    mx = sm.max()
    lvn = [centers[k] for k in range(1, bins - 1) if sm[k] <= sm[k - 1] and sm[k] <= sm[k + 1] and sm[k] <= 0.35 * mx]
    hvn = [centers[k] for k in range(1, bins - 1) if sm[k] >= sm[k - 1] and sm[k] >= sm[k + 1] and sm[k] >= 0.60 * mx]
    return np.array(lvn), np.array(hvn), centers[int(sm.argmax())]


def value_area_low(h: np.ndarray, l: np.ndarray, v: np.ndarray, bins: int = 40, va: float = 0.70) -> float:
    """Value-Area Low of a daily volume profile."""
    edges, prof = volume_profile(h, l, v, bins)
    poc = int(prof.argmax())
    lo_i = hi_i = poc
    total, acc = prof.sum(), prof[poc]
    while acc < va * total and (lo_i > 0 or hi_i < bins - 1):
        up = prof[hi_i + 1] if hi_i < bins - 1 else -1
        dn = prof[lo_i - 1] if lo_i > 0 else -1
        if up >= dn:
            hi_i += 1; acc += up
        else:
            lo_i -= 1; acc += dn
    return edges[lo_i]


# ─────────────────────────────── backtest ───────────────────────────────

@dataclass
class Trade:
    symbol: str
    variant: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry: float
    exit: float
    days: int
    ret_pct: float
    reason: str


def run_symbol(sym: str, d: pd.DataFrame, p: Params) -> List[Trade]:
    o, h, l, c = (d[k].values for k in ("open", "high", "low", "close"))
    v = d["volume"].values.astype(float)
    efi = d[f"efi{p.efi_span}"].values
    trades: List[Trade] = []
    n = len(d)
    i = max(200, p.vp_window)
    while i < n - 1:
        r = d.iloc[i]
        ok = bool(r["touch_dn"]) and c[i] > r["bb_dn"]               # touched band, closed back above it
        if ok and p.use_trend:
            ok = c[i] > r["sma200"]
        if ok and p.use_efi:
            ok = efi[i] > 0 >= efi[i - 1]
        elif ok:
            ok = c[i] > o[i]                                           # plain bullish close as trigger
        if ok and p.use_obv:
            ok = r["obv_rank"] >= p.obv_rank_min
        atr = r["atr"]
        recent_low = l[i - 2:i + 1].min()
        lvn = hvn = None
        if ok and (p.use_vp or p.lvn_exits):
            w = slice(i - p.vp_window, i)                              # profile of the PRIOR window
            lvn, hvn, _ = profile_nodes(h[w], l[w], v[w])
        if ok and p.use_vp and p.vp_mode == "val":
            val = value_area_low(h[w], l[w], v[w])
            ok = recent_low <= val + 0.25 * atr and c[i] >= val - 0.5 * atr
        elif ok and p.use_vp and p.vp_mode == "lvn":
            # dipped into a thin (low-volume) area and closed back above it: rejection at an LVN
            near = lvn[(lvn <= c[i]) & (c[i] - lvn <= 1.5 * atr) & (recent_low <= lvn + 0.25 * atr)]
            ok = len(near) > 0
        if not ok:
            i += 1
            continue

        # Enter next open
        e = i + 1
        ep = o[e]
        stop = recent_low - 0.5 * atr
        fixed_target = None
        if p.lvn_exits:
            below = lvn[(lvn < recent_low) & (ep - lvn <= 2.5 * atr)] if lvn is not None else []
            if len(below):
                stop = below.max() - 0.25 * atr                        # just under the nearest thin area
            above = hvn[hvn > ep + 0.5 * atr] if hvn is not None else []
            if len(above):
                fixed_target = above.min()                             # next high-volume node above
        if ep <= stop:
            i += 1
            continue
        j, reason = e, "Time"
        while j < n:
            target = fixed_target if fixed_target is not None else (
                d["bb_up"].iat[j] if p.exit_mode == "upper" else d["sma20"].iat[j])
            if c[j] < stop:
                reason = "Stop"; break
            if c[j] >= target:
                reason = "Target"; break
            if j - e >= p.max_hold:
                break
            j += 1
        if j >= n:
            j, reason = n - 1, "Open at end"
        x = min(j + 1, n - 1)                                          # act on the close -> next open
        xp = o[x] if x > j else c[j]
        ret = xp / ep - 1 - COST
        trades.append(Trade(sym, p.name, d["date"].iat[e], d["date"].iat[x], round(ep, 2), round(xp, 2),
                            int(x - e), round(ret * 100, 3), reason))
        i = x                                                          # one position per stock
    return trades


def stats(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"Trades": 0}
    r = t["ret_pct"]
    pf = r[r > 0].sum() / -r[r <= 0].sum() if (r <= 0).any() else float("inf")
    return {"Trades": len(t), "Win%": round((r > 0).mean() * 100, 1), "Avg %": round(r.mean(), 2),
            "Median %": round(r.median(), 2), "PF": round(pf, 2), "Avg days": round(t["days"].mean(), 1),
            "Expectancy/day %": round(r.sum() / max(t["days"].sum(), 1), 3)}


def portfolio(trades: pd.DataFrame, slots: int = 10) -> pd.Series:
    """Daily equity of a 10-slot portfolio (10% per trade), signals taken first-come by date."""
    if trades.empty:
        return pd.Series(dtype=float)
    t = trades.sort_values(["entry_date", "symbol"]).reset_index(drop=True)
    dates = pd.date_range(t["entry_date"].min(), t["exit_date"].max(), freq="B")
    open_until: List[pd.Timestamp] = []
    taken = []
    for _, row in t.iterrows():
        open_until = [x for x in open_until if x > row["entry_date"]]
        if len(open_until) < slots:
            open_until.append(row["exit_date"])
            taken.append(row)
    tk = pd.DataFrame(taken)
    # book each trade's return evenly over its holding days (simple, avoids needing daily prices)
    daily = pd.Series(0.0, index=dates)
    for _, row in tk.iterrows():
        span = daily.loc[row["entry_date"]:row["exit_date"]].index
        if len(span):
            daily.loc[span] += (1 + row["ret_pct"] / 100) ** (1 / len(span)) - 1
    return daily / slots


def series_stats(d: pd.Series) -> dict:
    eq = (1 + d).cumprod()
    yrs = max((d.index[-1] - d.index[0]).days / 365.25, 0.1)
    return {"CAGR %": round((eq.iloc[-1] ** (1 / yrs) - 1) * 100, 1),
            "Max DD %": round((eq / eq.cummax() - 1).min() * 100, 1),
            "Sharpe": round(d.mean() / d.std() * np.sqrt(252), 2) if d.std() > 0 else 0.0}


VARIANTS = [
    Params("BASE: Band+EFI+OBV+Trend", use_vp=False),
    Params("BASE + LVN entry", vp_mode="lvn"),
    Params("BASE + LVN stop/HVN target", use_vp=False, lvn_exits=True),
    Params("BASE + LVN entry + LVN exits", vp_mode="lvn", lvn_exits=True),
    Params("BASE + LVN entry, EFI-13", vp_mode="lvn", efi_span=13),
    Params("BASE + LVN entry, VP 60d", vp_mode="lvn", vp_window=60),
    Params("BASE + LVN entry, VP 250d", vp_mode="lvn", vp_window=250),
    Params("FULL: Band+VP+EFI+OBV+Trend"),
    Params("No Volume Profile", use_vp=False),
    Params("No EFI (bullish close trigger)", use_efi=False),
    Params("No OBV", use_obv=False),
    Params("No Trend filter", use_trend=False),
    Params("Band + Trend only", use_vp=False, use_efi=False, use_obv=False),
    Params("FULL, exit at mid band", exit_mode="mid"),
    Params("FULL, EFI-13", efi_span=13),
    Params("FULL, VP 60 days", vp_window=60),
    Params("FULL, VP 250 days", vp_window=250),
]


def main():
    stocks = {}
    for f in sorted(DATA_DIR.glob("*.csv")):
        d = load_stock(f)
        if len(d) > 300:
            stocks[f.stem] = indicators(d)
    print(f"Loaded {len(stocks)} stocks")

    all_tr = []
    for p in VARIANTS:
        for sym, d in stocks.items():
            all_tr += run_symbol(sym, d, p)
        print(f"  ran {p.name}")
    tr = pd.DataFrame([asdict(t) for t in all_tr])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tr.to_csv(OUT_DIR / "trades.csv", index=False)

    # Benchmark: equal-weight buy & hold of the same stocks (daily rebalanced)
    rets = pd.DataFrame({s: d.set_index("date")["close"].pct_change() for s, d in stocks.items()})
    bench = rets.mean(axis=1).fillna(0)

    rows = []
    for p in VARIANTS:
        t = tr[tr["variant"] == p.name]
        ti, to = t[t["entry_date"] <= IS_END], t[t["entry_date"] > IS_END]
        port = portfolio(t)
        pi, po = port.loc[:IS_END], port.loc[IS_END + pd.Timedelta(days=1):]
        rows.append({"Variant": p.name,
                     **{f"IS {k}": v for k, v in stats(ti).items() if k in ("Trades", "Win%", "Avg %", "PF")},
                     **{f"OOS {k}": v for k, v in stats(to).items() if k in ("Trades", "Win%", "Avg %", "PF", "Avg days")},
                     "IS port CAGR%": series_stats(pi)["CAGR %"] if len(pi) else None,
                     "OOS port CAGR%": series_stats(po)["CAGR %"] if len(po) else None,
                     "OOS port DD%": series_stats(po)["Max DD %"] if len(po) else None,
                     "OOS port Sharpe": series_stats(po)["Sharpe"] if len(po) else None})
    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "summary.csv", index=False)

    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 30)
    print("\n" + "=" * 140)
    print("  EFI + OBV + VOLUME PROFILE + LOWER BAND — Nifty 50 stocks, daily, 2015-2026 (costs 0.30% round trip)")
    print("=" * 140)
    print(res.to_string(index=False))
    for lab, s, e in (("IS 2015-20", None, IS_END), ("OOS 2021-26", IS_END + pd.Timedelta(days=1), None)):
        print(f"  Benchmark equal-weight buy&hold {lab}: {series_stats(bench.loc[s:e].iloc[200:] if s is None else bench.loc[s:e])}")

    full = tr[tr["variant"] == VARIANTS[0].name]
    print(f"\n  {VARIANTS[0].name} — exits:", full.groupby("reason")["ret_pct"].agg(["count", "mean"]).round(2).to_dict("index"))
    print(f"  {VARIANTS[0].name} — by year:")
    print(full.groupby(pd.to_datetime(full["entry_date"]).dt.year)["ret_pct"].agg(["count", "mean", "sum"]).round(2).T.to_string())
    print(f"\n  Files: {OUT_DIR}")


if __name__ == "__main__":
    main()
