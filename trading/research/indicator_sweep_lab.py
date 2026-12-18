"""Indicator sweep — every classic indicator NOT yet tested in this repo, through the validation protocol.

Already tested elsewhere (not repeated): Aroon, EMA/SMA crosses, Supertrend, Donchian, RSI-2, Bollinger,
EFI, OBV, Volume Profile, Vortex, DMI/ADX, squeeze, IBS, VWAP, ORB, ICT, candlesticks, pivots, TSMOM.

New here (standard settings + a neighbour grid of 3-5 variants each):
  trend      MACD cross, MACD > 0, Ichimoku (price above cloud + Tenkan > Kijun), Parabolic SAR,
             Keltner breakout, KST, TRIX, ROC > 0, Coppock (daily), Hull MA slope, KAMA, Heikin-Ashi,
             Elder Impulse, Elder Ray
  reversion  Stochastic, Williams %R, CCI, Connors RSI, Ultimate Oscillator, z-score (all only above
             the 200-DMA, long only)
  volume     MFI, Chaikin Money Flow, Chaikin oscillator (stocks only; index candles have no volume)

Rules: signal on the CLOSE, trade at the NEXT OPEN, long only. Costs: index 0.05%, stocks 0.30% round trip.

A. NIFTY index (2010-19 select / 2020-26 judge). Pre-declared pass: in-sample PF >= 1.15, Sharpe >= 0.30,
   >= 30 trades, >= 60% of variants profitable; out-of-sample PF >= 1.15; and the average trade beats the
   95th percentile of 200 random-timing runs (same number of trades, same holding lengths) in BOTH periods.
B. Nifty 500 stocks (2015-20 / 2021-26), pooled trades; max hold 20 sessions (reversion) / 60 (trend).
   Pass: average trade > 0 and above EVERY one of 20 random seeds (same stock, same holding length,
   random start; reversion rules start only on days above the 200-DMA) in BOTH periods, >= 100 trades
   per period, and >= 60% of the indicator's variants passing in-sample.
Survivorship: the stock list is today's Nifty 500 — flatters everything, including the random baseline.

Usage:
  python trading/research/indicator_sweep_lab.py [--part A|B|AB] [--max-stocks N]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT = PROJECT_ROOT / "data" / "backtests" / "indicator_sweep"


# ─────────────────────────────── indicator maths ───────────────────────────────

def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def sma(s, n):
    return s.rolling(n).mean()


def wma(s, n):
    n = max(int(n), 1)
    w = np.arange(1, n + 1, dtype=float)
    return s.rolling(n).apply(lambda x: np.dot(x, w) / w.sum(), raw=True)


def atr(d, n=14):
    pc = d["close"].shift()
    tr = pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def rsi(s, n):
    dlt = s.diff()
    up, dn = dlt.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(), (-dlt.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def psar(h, l, af0=0.02, afmax=0.2):
    h, l = h.to_numpy(float), l.to_numpy(float)
    n = len(h)
    out = np.full(n, np.nan)
    if n < 3:
        return pd.Series(out)
    up, sar, ep, af = True, l[0], h[0], af0
    for i in range(1, n):
        sar = sar + af * (ep - sar)
        if up:
            sar = min(sar, l[i - 1], l[i - 2] if i > 1 else l[i - 1])
            if l[i] < sar:
                up, sar, ep, af = False, ep, l[i], af0
            elif h[i] > ep:
                ep, af = h[i], min(af + af0, afmax)
        else:
            sar = max(sar, h[i - 1], h[i - 2] if i > 1 else h[i - 1])
            if h[i] > sar:
                up, sar, ep, af = True, ep, h[i], af0
            elif l[i] < ep:
                ep, af = l[i], min(af + af0, afmax)
        out[i] = sar
    return pd.Series(out)


def kama(c, n=10, fast=2, slow=30):
    x = c.to_numpy(float)
    er_num = np.abs(x - np.roll(x, n))
    vol = pd.Series(np.abs(np.diff(x, prepend=x[0]))).rolling(n).sum().to_numpy()
    er = np.where(vol > 0, er_num / vol, 0)
    sc = (er * (2 / (fast + 1) - 2 / (slow + 1)) + 2 / (slow + 1)) ** 2
    out = np.full(len(x), np.nan)
    if len(x) <= n:
        return pd.Series(out)
    out[n] = x[n]
    for i in range(n + 1, len(x)):
        out[i] = out[i - 1] + sc[i] * (x[i] - out[i - 1])
    return pd.Series(out)


def heikin(d):
    hc = (d["open"] + d["high"] + d["low"] + d["close"]).to_numpy(float) / 4
    ho = np.empty(len(d))
    ho[0] = (d["open"].iat[0] + d["close"].iat[0]) / 2
    for i in range(1, len(d)):
        ho[i] = (ho[i - 1] + hc[i - 1]) / 2
    return pd.Series(hc), pd.Series(ho)


def connors_rsi(c):
    streak = np.zeros(len(c))
    x = c.to_numpy(float)
    for i in range(1, len(x)):
        streak[i] = (streak[i - 1] + 1 if streak[i - 1] > 0 else 1) if x[i] > x[i - 1] else \
                    (streak[i - 1] - 1 if streak[i - 1] < 0 else -1) if x[i] < x[i - 1] else 0
    r1 = c.pct_change()
    prank = r1.rolling(100).apply(lambda a: (a[:-1] < a[-1]).mean() * 100, raw=True)
    return (rsi(c, 3) + rsi(pd.Series(streak, index=c.index), 2) + prank) / 3


def features(d: pd.DataFrame, has_vol: bool) -> dict:
    d = d.reset_index(drop=True)
    c, h, l = d["close"], d["high"], d["low"]
    f = {"close": c, "sma200": sma(c, 200)}
    for a, b in ((8, 21), (12, 26), (16, 34)):
        m = ema(c, a) - ema(c, b)
        f[f"macd{a}_{b}"], f[f"macdsig{a}_{b}"] = m, ema(m, 9)
    for t, k, s in ((7, 22, 44), (9, 26, 52), (12, 30, 60)):
        ten = (h.rolling(t).max() + l.rolling(t).min()) / 2
        kij = (h.rolling(k).max() + l.rolling(k).min()) / 2
        sa = ((ten + kij) / 2).shift(k)
        sb = ((h.rolling(s).max() + l.rolling(s).min()) / 2).shift(k)
        f[f"ichi{t}"] = (c > np.maximum(sa, sb)) & (ten > kij)
    for af in (0.01, 0.02, 0.03):
        f[f"psar{af}"] = psar(h, l, af, 0.2)
    a10 = atr(d, 10)
    for n in (10, 20, 30):
        f[f"ema{n}"] = ema(c, n)
    f["atr10"] = a10
    roc = lambda n: c.pct_change(n) * 100
    kst = sma(roc(10), 10) + 2 * sma(roc(15), 10) + 3 * sma(roc(20), 10) + 4 * sma(roc(30), 15)
    f["kst"], f["kstsig"] = kst, sma(kst, 9)
    for n in (9, 15, 21):
        t3 = ema(ema(ema(c, n), n), n)
        tr = t3.pct_change() * 100
        f[f"trix{n}"], f[f"trixsig{n}"] = tr, ema(tr, 9)
    for n in (20, 60, 120, 250):
        f[f"roc{n}"] = roc(n)
    for a, b, w in ((231, 294, 210), (126, 168, 105), (63, 84, 42)):
        f[f"copp{w}"] = wma(roc(a) + roc(b), w)
    for n in (20, 50, 100):
        f[f"hma{n}"] = wma(2 * wma(c, n // 2) - wma(c, n), int(np.sqrt(n)))
    for n in (10, 20):
        f[f"kama{n}"] = kama(c, n)
    hc, ho = heikin(d)
    f["ha_green"] = hc > ho
    e13 = ema(c, 13)
    hist = f["macd12_26"] - f["macdsig12_26"]
    f["imp_green"] = (e13 > e13.shift()) & (hist > hist.shift())
    f["imp_red"] = (e13 < e13.shift()) & (hist < hist.shift())
    f["e13up"] = e13 > e13.shift()
    f["bear_power"] = l - e13
    for n in (9, 14, 21):
        ll, hh = l.rolling(n).min(), h.rolling(n).max()
        f[f"stoch{n}"] = 100 * (c - ll) / (hh - ll).replace(0, np.nan)
    tp = (h + l + c) / 3
    for n in (14, 20, 30):
        md = tp.rolling(n).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
        f[f"cci{n}"] = (tp - sma(tp, n)) / (0.015 * md)
    f["crsi"] = connors_rsi(c)
    pc = c.shift()
    bp, tr = c - np.minimum(l, pc), np.maximum(h, pc) - np.minimum(l, pc)
    av = lambda n: bp.rolling(n).sum() / tr.rolling(n).sum()
    f["uo"] = 100 * (4 * av(7) + 2 * av(14) + av(28)) / 7
    for n in (10, 20, 50):
        f[f"z{n}"] = (c - sma(c, n)) / c.rolling(n).std()
    if has_vol:
        v = d["volume"].astype(float)
        mf = tp * v
        pos = mf.where(tp > tp.shift(), 0.0)
        neg = mf.where(tp < tp.shift(), 0.0)
        for n in (10, 14, 20):
            f[f"mfi{n}"] = 100 - 100 / (1 + pos.rolling(n).sum() / neg.rolling(n).sum().replace(0, np.nan))
        mfm = ((c - l) - (h - c)) / (h - l).replace(0, np.nan)
        for n in (10, 20, 40):
            f[f"cmf{n}"] = (mfm * v).rolling(n).sum() / v.rolling(n).sum()
        adl = (mfm.fillna(0) * v).cumsum()
        for a, b in ((3, 10), (5, 20), (10, 30)):
            f[f"cho{a}_{b}"] = ema(adl, a) - ema(adl, b)
    return f


def rules(f: dict, has_vol: bool) -> dict:
    """indicator -> list of (variant, kind, entry, exit). kind: trend | rev."""
    c, up = f["close"], f["close"] > f["sma200"]
    R = {}
    x = lambda a, b: (a > b) & (a.shift() <= b.shift())          # cross above
    R["MACD cross"] = [(f"{a}/{b}", "trend", x(f[f"macd{a}_{b}"], f[f"macdsig{a}_{b}"]), x(f[f"macdsig{a}_{b}"], f[f"macd{a}_{b}"]))
                       for a, b in ((8, 21), (12, 26), (16, 34))]
    R["MACD > 0"] = [(f"{a}/{b}", "trend", f[f"macd{a}_{b}"] > 0, f[f"macd{a}_{b}"] < 0) for a, b in ((8, 21), (12, 26), (16, 34))]
    R["Ichimoku"] = [(f"{t}", "trend", f[f"ichi{t}"], ~f[f"ichi{t}"]) for t in (7, 9, 12)]
    R["Parabolic SAR"] = [(f"af {af}", "trend", c > f[f"psar{af}"], c < f[f"psar{af}"]) for af in (0.01, 0.02, 0.03)]
    R["Keltner breakout"] = [(f"EMA{n} +{m}ATR", "trend", c > f[f"ema{n}"] + m * f["atr10"], c < f[f"ema{n}"])
                             for n, m in ((10, 1.5), (20, 2.0), (30, 2.0), (20, 1.5))]
    R["KST"] = [("10/15/20/30", "trend", f["kst"] > f["kstsig"], f["kst"] < f["kstsig"]),
                ("KST > 0", "trend", f["kst"] > 0, f["kst"] < 0)]
    R["TRIX"] = [(f"{n}", "trend", f[f"trix{n}"] > f[f"trixsig{n}"], f[f"trix{n}"] < f[f"trixsig{n}"]) for n in (9, 15, 21)]
    R["ROC > 0"] = [(f"{n}d", "trend", f[f"roc{n}"] > 0, f[f"roc{n}"] < 0) for n in (20, 60, 120, 250)]
    R["Coppock"] = [(f"wma{w}", "trend", f[f"copp{w}"] > 0, f[f"copp{w}"] < 0) for w in (210, 105, 42)]
    R["Hull MA slope"] = [(f"{n}", "trend", f[f"hma{n}"] > f[f"hma{n}"].shift(), f[f"hma{n}"] < f[f"hma{n}"].shift()) for n in (20, 50, 100)]
    R["KAMA"] = [(f"{n}", "trend", c > f[f"kama{n}"], c < f[f"kama{n}"]) for n in (10, 20)]
    ha = f["ha_green"]
    R["Heikin-Ashi"] = [("1 bar", "trend", ha, ~ha),
                        ("2 bars", "trend", ha & ha.shift(1, fill_value=False), ~ha & ~ha.shift(1, fill_value=True)),
                        ("3 bars", "trend", ha & ha.shift(1, fill_value=False) & ha.shift(2, fill_value=False),
                         ~ha & ~ha.shift(1, fill_value=True) & ~ha.shift(2, fill_value=True))]
    R["Elder Impulse"] = [("green/red", "trend", f["imp_green"], f["imp_red"]),
                          ("green / not green", "trend", f["imp_green"], ~f["imp_green"])]
    bp = f["bear_power"]
    R["Elder Ray"] = [("bear<0 rising", "trend", f["e13up"] & (bp < 0) & (bp > bp.shift()), ~f["e13up"]),
                      ("bear<0 rising, above 200", "trend", up & f["e13up"] & (bp < 0) & (bp > bp.shift()), ~f["e13up"])]
    R["Stochastic"] = [(f"{n} <{lo} / >{hi}", "rev", up & (f[f"stoch{n}"] < lo), f[f"stoch{n}"] > hi)
                       for n, lo, hi in ((14, 20, 80), (9, 20, 80), (21, 20, 80), (14, 10, 70), (14, 25, 60))]
    R["Williams %R"] = [(f"{n} <{lo - 100} / >{hi - 100}", "rev", up & (f[f"stoch{n}"] < lo), f[f"stoch{n}"] > hi)
                        for n, lo, hi in ((14, 10, 70), (9, 5, 50), (21, 10, 80))]
    R["CCI reversion"] = [(f"{n} <-{t}", "rev", up & (f[f"cci{n}"] < -t), f[f"cci{n}"] > 0) for n, t in ((20, 100), (14, 100), (30, 100), (20, 150))]
    R["CCI trend"] = [(f"{n} >{t}", "trend", x(f[f"cci{n}"], pd.Series(t, index=c.index)), f[f"cci{n}"] < 0) for n, t in ((20, 100), (14, 100), (30, 100))]
    R["Connors RSI"] = [(f"<{lo} / >{hi}", "rev", up & (f["crsi"] < lo), f["crsi"] > hi) for lo, hi in ((10, 70), (5, 70), (15, 70), (10, 50))]
    R["Ultimate Osc"] = [(f"<{lo} / >{hi}", "rev", up & (f["uo"] < lo), f["uo"] > hi) for lo, hi in ((30, 60), (35, 65), (25, 55))]
    R["Z-score"] = [(f"z{n} <-{t}", "rev", up & (f[f"z{n}"] < -t), f[f"z{n}"] > 0) for n, t in ((20, 2.0), (10, 2.0), (50, 2.0), (20, 1.5))]
    if has_vol:
        R["MFI"] = [(f"{n} <{lo} / >{hi}", "rev", up & (f[f"mfi{n}"] < lo), f[f"mfi{n}"] > hi) for n, lo, hi in ((14, 20, 50), (10, 20, 50), (20, 20, 50), (14, 30, 60))]
        R["Chaikin Money Flow"] = [(f"{n} >{t}", "trend", x(f[f"cmf{n}"], pd.Series(t, index=c.index)), f[f"cmf{n}"] < 0)
                                   for n, t in ((20, 0.05), (10, 0.05), (40, 0.05), (20, 0.10))]
        R["Chaikin osc"] = [(f"{a}/{b} cross up, above 200", "trend", up & x(f[f"cho{a}_{b}"], pd.Series(0.0, index=c.index)),
                             x(pd.Series(0.0, index=c.index), f[f"cho{a}_{b}"])) for a, b in ((3, 10), (5, 20), (10, 30))]
    return R


# ─────────────────────────────── engine ───────────────────────────────

def positions(entry, exit_, cap: int | None) -> np.ndarray:
    e = entry.fillna(False).to_numpy(bool)
    x = exit_.fillna(False).to_numpy(bool)
    pos = np.zeros(len(e), bool)
    inpos, held = False, 0
    for i in range(len(e)):
        if inpos:
            held += 1
            if x[i] or (cap and held >= cap):
                inpos = False
                continue
            pos[i] = True
        elif e[i] and not x[i]:
            inpos, held = True, 0
            pos[i] = True
    return pos


def trades_from(pos: np.ndarray, op: np.ndarray, dates: np.ndarray, cost: float) -> pd.DataFrame:
    """pos[i] = long after the close of bar i. Entry at open[i+1] of the first long bar, exit at open[j+1]."""
    p = np.concatenate([[False], pos, [False]])
    starts = np.where(~p[:-1] & p[1:])[0]          # first long bar
    ends = np.where(p[:-1] & ~p[1:])[0]             # one past the last long bar
    ent, ex = starts + 1, ends + 1 - 1 + 1          # entry open index, exit open index
    ok = ex < len(op)
    ent, ex = ent[ok], ex[ok]
    ok = ent < len(op)
    ent, ex = ent[ok], ex[ok]
    if not len(ent):
        return pd.DataFrame(columns=["date", "ret", "bars"])
    return pd.DataFrame({"date": dates[ent], "ret": op[ex] / op[ent] - 1 - cost, "bars": ex - ent,
                         "i0": ent})


# ─────────────────────────────── part A: NIFTY ───────────────────────────────

def load_nifty():
    d = pd.read_csv(PROJECT_ROOT / "data" / "index_daily" / "NIFTY_1D.csv")
    d["date"] = pd.to_datetime(d["datetime"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
    return d.drop_duplicates("date").sort_values("date").reset_index(drop=True)


def part_a():
    d = load_nifty()
    f = features(d, False)
    R = rules(f, False)
    op, dates = d["open"].to_numpy(float), d["date"].to_numpy()
    oo = np.append(op[1:] / op[:-1] - 1, 0.0)            # open[i] -> open[i+1]
    split = np.datetime64("2019-12-31")
    rng = np.random.default_rng(7)
    rows = []
    for ind, variants in R.items():
        for var, kind, ent, ex in variants:
            pos = positions(ent, ex, None if kind == "trend" else 20)
            t = trades_from(pos, op, dates, 0.0005)
            dr = np.concatenate([[0.0], pos[:-1]]) * oo       # long from open[i+1] after pos[i]
            row = {"Indicator": ind, "Variant": var, "Kind": kind}
            for per, m, md in (("IS", t["date"] <= split, dates <= split), ("OOS", t["date"] > split, dates > split)):
                x = t[m]
                r = dr[md]
                gw, gl = x["ret"][x["ret"] > 0].sum(), -x["ret"][x["ret"] <= 0].sum()
                # random timing: same holding lengths, random starts inside the period
                idx = np.where(md)[0]
                rnd = []
                if len(x):
                    for _ in range(200):
                        s0 = rng.choice(idx[:-int(x["bars"].max()) - 2] if len(idx) > x["bars"].max() + 2 else idx, len(x))
                        e0 = np.minimum(s0 + x["bars"].to_numpy(), len(op) - 1)
                        rnd.append((op[e0] / op[s0] - 1 - 0.0005).mean())
                row.update({f"{per} trades": len(x), f"{per} win%": round((x["ret"] > 0).mean() * 100) if len(x) else 0,
                            f"{per} PF": round(gw / gl, 2) if gl > 0 else np.nan,
                            f"{per} avg%": round(x["ret"].mean() * 100, 2) if len(x) else np.nan,
                            f"{per} Sharpe": round(r.mean() / r.std() * np.sqrt(252), 2) if r.std() > 0 else 0,
                            f"{per} exposure%": round(np.concatenate([[0.0], pos[:-1]])[md].mean() * 100),
                            f"{per} rand95 avg%": round(np.percentile(rnd, 95) * 100, 2) if rnd else np.nan})
            rows.append(row)
    T = pd.DataFrame(rows)
    T["IS ok"] = (T["IS PF"] >= 1.15) & (T["IS Sharpe"] >= 0.30) & (T["IS trades"] >= 30)
    T["beats random both"] = (T["IS avg%"] > T["IS rand95 avg%"]) & (T["OOS avg%"] > T["OOS rand95 avg%"])
    rob = T.groupby("Indicator")["IS PF"].apply(lambda s: (s > 1).mean() * 100).rename("variants profitable IS %")
    T = T.merge(rob, on="Indicator")
    T["PASS"] = T["IS ok"] & (T["variants profitable IS %"] >= 60) & (T["OOS PF"] >= 1.15) & T["beats random both"]
    bh = {}
    for per, md in (("IS", dates <= split), ("OOS", dates > split)):
        r = oo[md]
        bh[per] = round(r.mean() / r.std() * np.sqrt(252), 2)
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / "nifty_indicators.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    cols = ["Indicator", "Variant", "IS trades", "IS win%", "IS PF", "IS avg%", "IS rand95 avg%", "IS Sharpe",
            "OOS trades", "OOS PF", "OOS avg%", "OOS rand95 avg%", "OOS Sharpe", "OOS exposure%", "variants profitable IS %", "PASS"]
    print(f"\nA. NIFTY daily — buy & hold Sharpe IS {bh['IS']} / OOS {bh['OOS']}")
    print(T[cols].to_string(index=False))
    print(f"\nNIFTY variants passing everything: {int(T['PASS'].sum())} of {len(T)}")
    return T


# ─────────────────────────────── part B: stocks ───────────────────────────────

def load_stock(p: Path):
    d = pd.read_csv(p)
    d["date"] = pd.to_datetime(d["datetime"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
    d = d.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    g = d["open"] / d["close"].shift() - 1
    if (g.abs() > 0.30).any():                       # unadjusted split/bonus -> unreliable, skip the stock
        return None
    return d if len(d) > 300 else None


def _stock_job(p: str):
    d = load_stock(Path(p))
    if d is None:
        return []
    f = features(d, True)
    R = rules(f, True)
    op, dates = d["open"].to_numpy(float), d["date"].to_numpy()
    upmask = (f["close"] > f["sma200"]).to_numpy()
    rng = np.random.default_rng(abs(hash(p)) % 2**32)
    split = np.datetime64("2020-12-31")
    pools = {"rev": np.where(upmask)[0], "trend": np.arange(len(op))}
    out = []
    for ind, variants in R.items():
        for var, kind, ent, ex in variants:
            pos = positions(ent, ex, 60 if kind == "trend" else 20)
            t = trades_from(pos, op, dates, 0.003)
            if t.empty:
                continue
            L = t["bars"].to_numpy()
            pool = pools[kind]
            rnd = np.full((20, len(t)), np.nan)
            is_t = (t["date"] <= split).to_numpy()
            for flag in (True, False):
                k = np.where(is_t == flag)[0]
                cand = pool[(dates[pool] <= split) == flag]
                if not len(k) or not len(cand):
                    continue
                i0 = rng.choice(cand, size=(20, len(k)))
                e0 = np.minimum(i0 + L[k], len(op) - 1)
                rnd[:, k] = op[e0] / op[i0] - 1 - 0.003
            t["Indicator"], t["Variant"] = ind, var
            for s in range(20):
                t[f"r{s}"] = rnd[s]
            out.append(t.drop(columns=["i0"]))
    return out


def part_b(max_stocks=None):
    from concurrent.futures import ProcessPoolExecutor
    files = sorted((PROJECT_ROOT / "data" / "stock_daily_n500").glob("*.csv"))[:max_stocks]
    allt = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for n, res in enumerate(ex.map(_stock_job, [str(p) for p in files], chunksize=4), 1):
            allt += res
            if n % 50 == 0:
                print(f"  {n}/{len(files)} stocks", flush=True)
    T = pd.concat(allt, ignore_index=True)
    T = T[T["date"] >= np.datetime64("2015-01-01")]
    split = np.datetime64("2020-12-31")
    rows = []
    for (ind, var), g in T.groupby(["Indicator", "Variant"], sort=False):
        row = {"Indicator": ind, "Variant": var}
        ok = True
        for per, m in (("IS", g["date"] <= split), ("OOS", g["date"] > split)):
            x = g[m]
            seeds = x[[f"r{s}" for s in range(20)]].mean()
            gw, gl = x["ret"][x["ret"] > 0].sum(), -x["ret"][x["ret"] <= 0].sum()
            row.update({f"{per} trades": len(x), f"{per} win%": round((x["ret"] > 0).mean() * 100),
                        f"{per} avg%": round(x["ret"].mean() * 100, 2), f"{per} PF": round(gw / gl, 2) if gl else np.nan,
                        f"{per} days held": round(x["bars"].mean(), 1),
                        f"{per} random best avg%": round(seeds.max() * 100, 2)})
            row[f"{per} pass"] = bool(len(x) >= 100 and x["ret"].mean() > 0 and x["ret"].mean() > seeds.max())
        rows.append(row)
    S = pd.DataFrame(rows)
    rob = S.groupby("Indicator")["IS pass"].mean().mul(100).rename("variants passing IS %")
    S = S.merge(rob, on="Indicator")
    S["PASS"] = S["IS pass"] & S["OOS pass"] & (S["variants passing IS %"] >= 60)
    OUT.mkdir(parents=True, exist_ok=True)
    S.to_csv(OUT / "stock_indicators.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    print("\nB. NIFTY 500 stocks (pooled, cost 0.30%)")
    print(S.drop(columns=["IS pass", "OOS pass"]).to_string(index=False))
    print(f"\nStock variants passing everything: {int(S['PASS'].sum())} of {len(S)}")
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="AB")
    ap.add_argument("--max-stocks", type=int)
    a = ap.parse_args()
    if "A" in a.part:
        part_a()
    if "B" in a.part:
        part_b(a.max_stocks)


if __name__ == "__main__":
    main()
