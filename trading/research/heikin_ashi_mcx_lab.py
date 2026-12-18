"""Heikin-Ashi candles + one confirming indicator on MCX commodities — daily swing and 15-minute intraday.

Heikin-Ashi (HA): ha_close = (O+H+L+C)/4, ha_open = (prev ha_open + prev ha_close)/2. A green HA candle
(ha_close > ha_open) = up-trend bar. Entry LONG after N green HA candles in a row (N = 1, 2, 3) when the
filter agrees; exit after N red HA candles (or when the filter turns against). SHORT is the mirror.
Signals on a bar's CLOSE, fills at the NEXT bar's OPEN.

Filters (each with the plain HA rule as reference):
  NONE        HA only
  EMA         price above (long) / below (short) EMA 50 (daily) or EMA 100 (15m)
  EMA200      price vs EMA 200
  SUPERTREND  Supertrend(10, 3) direction agrees
  ADX25       ADX(14) > 25 (trend strength, either side)
  RSI50       RSI(14) > 50 for long / < 50 for short
  MACD        MACD(12,26,9) histogram > 0 for long / < 0 for short
  EFI13       Elder Force Index(13) > 0 for long / < 0 for short (volume)
  VWAP        15m only: close above / below the session VWAP (from 09:00)

A. DAILY (GOLDM, SILVERM, CRUDEOIL, NATURALGAS, COPPER, ZINC, ALUMINIUM, LEAD; 2015-20 select / 2021-26
   judge; daily returns capped at +-12% for roll jumps; cost 0.06% round trip). Pass: PF >= 1.15 and the
   average trade above the 95th percentile of 200 random-timing runs (same count, same holding lengths)
   in BOTH periods, >= 15 trades per period.
B. 15-MINUTE (CRUDEOILM, GOLDM, SILVERM, NATURALGAS, COPPER; Sep25-Apr26 / May-Dec26; flat at 23:15;
   cost 0.04% round trip). Pass: average trade > 0 and above the best of 20 random-side seeds (same entry
   bars, same holding length) in BOTH halves, >= 30 trades per half.

Usage: python trading/research/heikin_ashi_mcx_lab.py [--part A|B|AB]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MH = PROJECT_ROOT / "data" / "mcx_history"
OUT = PROJECT_ROOT / "data" / "backtests" / "heikin_ashi_mcx"
DAILY = ["GOLDM", "SILVERM", "CRUDEOIL", "NATURALGAS", "COPPER", "ZINC", "ALUMINIUM", "LEAD"]
INTRA = ["CRUDEOILM", "GOLDM", "SILVERM", "NATURALGAS", "COPPER"]


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def heikin(o, h, l, c):
    hc = ((o + h + l + c) / 4).to_numpy(float)
    ho = np.empty(len(hc))
    ho[0] = (o.iat[0] + c.iat[0]) / 2
    for i in range(1, len(hc)):
        ho[i] = (ho[i - 1] + hc[i - 1]) / 2
    return hc > ho


def atr(d, n):
    pc = d["close"].shift()
    tr = pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()], axis=1).max(axis=1)
    return tr, tr.ewm(alpha=1 / n, adjust=False).mean()


def supertrend(d, n=10, m=3.0):
    _, a = atr(d, n)
    hl2 = ((d["high"] + d["low"]) / 2).to_numpy()
    up, dn = hl2 - m * a.to_numpy(), hl2 + m * a.to_numpy()
    c = d["close"].to_numpy()
    fu, fd, dirn = up.copy(), dn.copy(), np.ones(len(c))
    for i in range(1, len(c)):
        fu[i] = max(up[i], fu[i - 1]) if c[i - 1] > fu[i - 1] else up[i]
        fd[i] = min(dn[i], fd[i - 1]) if c[i - 1] < fd[i - 1] else dn[i]
        dirn[i] = 1 if c[i] > fd[i - 1] else -1 if c[i] < fu[i - 1] else dirn[i - 1]
    return pd.Series(dirn, index=d.index)


def adx(d, n=14):
    up, dn = d["high"].diff(), -d["low"].diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=d.index)
    ndm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=d.index)
    _, a = atr(d, n)
    pdi = 100 * pdm.ewm(alpha=1 / n, adjust=False).mean() / a
    ndi = 100 * ndm.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean()


def rsi(c, n=14):
    dl = c.diff()
    u, v = dl.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(), (-dl.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + u / v.replace(0, np.nan))


def filters(d: pd.DataFrame, intraday: bool) -> dict:
    """filter -> (long_ok, short_ok) boolean arrays."""
    c = d["close"]
    e1 = ema(c, 100 if intraday else 50)
    e2 = ema(c, 200)
    st = supertrend(d)
    ax = adx(d)
    r = rsi(c)
    m = ema(c, 12) - ema(c, 26)
    hist = m - ema(m, 9)
    efi = ema(c.diff() * d["volume"].astype(float), 13)
    F = {"NONE": (c > -1, c > -1), "EMA": (c > e1, c < e1), "EMA200": (c > e2, c < e2),
         "SUPERTREND": (st > 0, st < 0), "ADX25": (ax > 25, ax > 25), "RSI50": (r > 50, r < 50),
         "MACD": (hist > 0, hist < 0), "EFI13": (efi > 0, efi < 0)}
    if intraday:
        tp = (d["high"] + d["low"] + c) / 3
        v = d["volume"].astype(float)
        g = d["date"]
        vwap = (tp * v).groupby(g).cumsum() / v.groupby(g).cumsum().replace(0, np.nan)
        F["VWAP"] = (c > vwap, c < vwap)
    return {k: (a.fillna(False).to_numpy(bool), b.fillna(False).to_numpy(bool)) for k, (a, b) in F.items()}


def runs(x: np.ndarray, n: int) -> np.ndarray:
    """True where the last n values are all True."""
    out = x.copy()
    for k in range(1, n):
        out &= np.concatenate([np.zeros(k, bool), x[:-k]])
    return out


def trades(green, ok, n, side, op, day_end=None):
    """State machine. Entry: n HA candles of the side's colour + filter. Exit: n of the other colour,
    filter against, or (intraday) the session-end bar. Returns list of (entry_idx, exit_idx) as OPEN indexes."""
    col = green if side > 0 else ~green
    ent = runs(col, n) & ok
    ext = runs(~col, n) | ~ok
    out, i0 = [], None
    N = len(op)
    for i in range(N - 1):
        if i0 is None:
            if ent[i] and not (day_end is not None and day_end[i]):
                i0 = i + 1
        else:
            forced = day_end is not None and bool(day_end[i])
            if ext[i] or forced:
                out.append((i0, i if forced else i + 1, forced))
                i0 = None
    return out


# ─────────────────────────────── A. daily ───────────────────────────────

def load_daily(sym):
    d = pd.read_csv(MH / f"{sym}_ONE_DAY.csv")
    d["date"] = pd.to_datetime(d["datetime"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
    d = d.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    return d


def part_a():
    rng = np.random.default_rng(5)
    rows = []
    split = np.datetime64("2020-12-31")
    for sym in DAILY:
        d = load_daily(sym)
        green = heikin(d["open"], d["high"], d["low"], d["close"])
        F = filters(d, False)
        op = d["open"].to_numpy(float)
        oo = np.clip(np.append(op[1:] / op[:-1] - 1, 0.0), -0.12, 0.12)
        cum = np.concatenate([[0.0], np.cumsum(np.log1p(oo))])        # log-return path, roll jumps capped
        dates = d["date"].to_numpy()
        for fname, (lok, sok) in F.items():
            for n in (1, 2, 3):
                for side in (1, -1):
                    tr = trades(green, lok if side > 0 else sok, n, side, op)
                    if not tr:
                        continue
                    t = pd.DataFrame(tr, columns=["i0", "i1", "forced"])
                    t["ret"] = side * (np.exp(cum[t["i1"]] - cum[t["i0"]]) - 1) - 0.0006
                    t["bars"] = t["i1"] - t["i0"]
                    t["date"] = dates[t["i0"]]
                    row = {"Commodity": sym, "Filter": fname, "HA bars": n, "Side": "LONG" if side > 0 else "SHORT"}
                    ok = True
                    for per, m, md in (("IS", t["date"] <= split, dates <= split), ("OOS", t["date"] > split, dates > split)):
                        x = t[m]
                        idx = np.where(md)[0]
                        if len(x) < 15:
                            ok = False
                            row[f"{per} trades"] = len(x)
                            continue
                        L = x["bars"].to_numpy()
                        s0 = rng.choice(idx[: max(len(idx) - int(L.max()) - 1, 1)], size=(200, len(x)))
                        e0 = np.minimum(s0 + L, len(op) - 1)
                        rnd = (side * (np.exp(cum[e0] - cum[s0]) - 1) - 0.0006).mean(axis=1)
                        gw, gl = x["ret"][x["ret"] > 0].sum(), -x["ret"][x["ret"] <= 0].sum()
                        pf = gw / gl if gl > 0 else np.nan
                        r95 = np.percentile(rnd, 95)
                        row.update({f"{per} trades": len(x), f"{per} win%": round((x["ret"] > 0).mean() * 100),
                                    f"{per} PF": round(pf, 2), f"{per} avg%": round(x["ret"].mean() * 100, 2),
                                    f"{per} rand95%": round(r95 * 100, 2)})
                        ok &= bool(pf >= 1.15 and x["ret"].mean() > r95)
                    row["PASS"] = ok
                    rows.append(row)
    T = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / "daily.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print("\nA. DAILY Heikin-Ashi + filter (2015-20 / 2021-26)")
    print(f"Variants: {len(T)} | passed: {int(T['PASS'].sum())}")
    s = T.groupby(["Filter", "Side"])[["IS avg%", "OOS avg%"]].mean().round(2)
    s["passed"] = T.groupby(["Filter", "Side"])["PASS"].sum()
    s["of"] = T.groupby(["Filter", "Side"]).size()
    print("\nAverage trade by filter (all commodities, all HA bar counts):")
    print(s.to_string())
    if T["PASS"].any():
        print("\nPassing variants:")
        print(T[T["PASS"]].to_string(index=False))
    return T


# ─────────────────────────────── B. 15-minute ───────────────────────────────

def load_15m(sym):
    d = pd.read_csv(MH / f"{sym}_FIFTEEN_MINUTE.csv")
    d["dt"] = pd.to_datetime(d["datetime"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    d = d[d["volume"] > 0].sort_values("dt").drop_duplicates("dt").reset_index(drop=True)
    d["date"] = d["dt"].dt.normalize()
    d["tm"] = d["dt"].dt.strftime("%H:%M")
    n = d.groupby("date")["close"].transform("size")
    return d[n >= 40].reset_index(drop=True)


def part_b():
    rng = np.random.default_rng(9)
    split = np.datetime64("2026-04-30")
    rows = []
    for sym in INTRA:
        d = load_15m(sym)
        green = heikin(d["open"], d["high"], d["low"], d["close"])
        F = filters(d, True)
        op = d["open"].to_numpy(float)
        cl = d["close"].to_numpy(float)
        last_bar = (d["date"] != d["date"].shift(-1)).to_numpy() | (d["tm"] >= "23:15").to_numpy()
        dates = d["date"].to_numpy()
        for fname, (lok, sok) in F.items():
            for n in (1, 2):
                for side in (1, -1):
                    tr = trades(green, lok if side > 0 else sok, n, side, op, day_end=last_bar)
                    if not tr:
                        continue
                    t = pd.DataFrame(tr, columns=["i0", "i1", "forced"])
                    # exit at the next open, or at the session-end bar's CLOSE when forced flat
                    px1 = np.where(t["forced"].to_numpy(bool), cl[t["i1"]], op[t["i1"]])
                    t["ret"] = side * (px1 / op[t["i0"]] - 1) - 0.0004
                    t["date"] = dates[t["i0"]]
                    rs = rng.choice([-1, 1], size=(20, len(t)))
                    rnd = rs * (px1 / op[t["i0"]] - 1)[None, :] - 0.0004
                    row = {"Commodity": sym, "Filter": fname, "HA bars": n, "Side": "LONG" if side > 0 else "SHORT"}
                    ok = True
                    for per, m in (("H1", (t["date"] <= split).to_numpy()), ("H2", (t["date"] > split).to_numpy())):
                        x = t["ret"][m]
                        best = rnd[:, m].mean(axis=1).max() if m.any() else np.nan
                        row.update({f"{per} trades": int(m.sum()), f"{per} win%": round((x > 0).mean() * 100) if len(x) else 0,
                                    f"{per} avg%": round(x.mean() * 100, 3) if len(x) else np.nan,
                                    f"{per} rand best%": round(best * 100, 3) if m.any() else np.nan})
                        ok &= bool(len(x) >= 30 and x.mean() > 0 and x.mean() > best)
                    row["PASS"] = ok
                    rows.append(row)
    T = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / "intraday_15m.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print("\nB. 15-MINUTE Heikin-Ashi + filter (Sep25-Apr26 / May-Dec26, flat at 23:15)")
    print(f"Variants: {len(T)} | passed: {int(T['PASS'].sum())}")
    s = T.groupby(["Filter", "Side"])[["H1 avg%", "H2 avg%"]].mean().round(3)
    s["passed"] = T.groupby(["Filter", "Side"])["PASS"].sum()
    s["of"] = T.groupby(["Filter", "Side"]).size()
    s["trades/half (avg)"] = T.groupby(["Filter", "Side"])["H1 trades"].mean().round(0)
    print("\nAverage trade by filter (all commodities, 1-2 HA bars):")
    print(s.to_string())
    if T["PASS"].any():
        print("\nPassing variants:")
        print(T[T["PASS"]].to_string(index=False))
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="AB")
    a = ap.parse_args()
    if "A" in a.part:
        part_a()
    if "B" in a.part:
        part_b()


if __name__ == "__main__":
    main()
