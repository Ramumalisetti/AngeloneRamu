"""User rule (10 Dec 2026), Nifty 500 daily:
  Stoch-RSI %K crosses above 80  AND  EFI > 0  AND  OBV rising  AND  +DI > -DI  AND  ADX >= 20 and above previous day.
  Buy next morning 9:16 (= next open + 0.05% slip). Exit next open after EFI crosses below 0 (cap 60 sessions).
Variants: EFI(13) vs EFI(2); OBV rising = above yesterday vs above its 20-EMA.
Costs: 0.25% round trip (delivery STT + charges + slippage).
Baseline: each trade re-placed at a random date in the same stock with the same holding length (20 draws).
IS 2015-2020 / OOS 2021-2026. Universe = today's Nifty 500 (survivorship -> baseline is the fair comparison).

    python -m trading.research.stochrsi_efi_adx_lab
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

from trading.research.efi_obv_vp_strategy import load_stock

ROOT = Path(__file__).resolve().parents[2]
COST = 0.0025
SHORT = os.environ.get("SIDE") == "short"   # sell side: StochRSI %K crosses below 20, EFI<0, OBV falling, -DI>+DI
SG = -1 if SHORT else 1
ADXMIN_ = 20
RNG = np.random.default_rng(7)


def ind(d):
    c, h, l, v = d.close, d.high, d.low, d.volume
    ch = c.diff()
    up = ch.clip(lower=0).ewm(alpha=1 / 14).mean(); dn = (-ch.clip(upper=0)).ewm(alpha=1 / 14).mean()
    rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    st = (rsi - rsi.rolling(14).min()) / (rsi.rolling(14).max() - rsi.rolling(14).min()).replace(0, np.nan)
    d["k"] = 100 * st.rolling(3).mean()
    raw = ch * v
    d["efi13"] = raw.ewm(span=13).mean(); d["efi2"] = raw.ewm(span=2).mean()
    obv = (np.sign(ch).fillna(0) * v).cumsum()
    d["obv_up1"] = obv > obv.shift(1); d["obv_upema"] = obv > obv.ewm(span=20).mean()
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    upm = h.diff(); dnm = -l.diff()
    pdm = np.where((upm > dnm) & (upm > 0), upm, 0.0); ndm = np.where((dnm > upm) & (dnm > 0), dnm, 0.0)
    atr = tr.ewm(alpha=1 / 14).mean()
    pdi = 100 * pd.Series(pdm, d.index).ewm(alpha=1 / 14).mean() / atr
    ndi = 100 * pd.Series(ndm, d.index).ewm(alpha=1 / 14).mean() / atr
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    d["adx"] = dx.ewm(alpha=1 / 14).mean(); d["pdi"] = pdi; d["ndi"] = ndi
    return d


def seq_signal(d, efi, sg=1, level=60, win=5):
    """Stoch-RSI %K crosses `level` (above for long) and THEN EFI crosses 0 within `win` candles (same candle allowed).
    Short mirror: %K crosses below 100-level, then EFI crosses below 0."""
    k, e = sg * d.k, sg * d[efi]
    lv = sg * (level if sg == 1 else 100 - level)
    kx = (k > lv) & (k.shift(1) <= lv)
    recent = kx.astype(int).rolling(win + 1, min_periods=1).max().astype(bool)
    return (recent & (e > 0) & (e.shift(1) <= 0) & (k > lv)).values


def trades(sym, d, efi, obv):
    sig = ((d.k > 80) & (d.k.shift(1) <= 80) & (d[efi] > 0) & d[obv] & (d.pdi > d.ndi)
           & (d.adx >= 20) & (d.adx > d.adx.shift(1))).values
    if os.environ.get("SIMPLE") == "1":   # only Stoch-RSI cross 80 + EFI > 0
        sig = ((d.k > 80) & (d.k.shift(1) <= 80) & (d[efi] > 0)).values
    if SHORT:
        sig = ((d.k < 20) & (d.k.shift(1) >= 20) & (d[efi] < 0) & ~d[obv] & (d.ndi > d.pdi) & (d.adx >= ADXMIN_) & (d.adx > d.adx.shift(1))).values
        if os.environ.get("SIMPLE") == "1":
            sig = ((d.k < 20) & (d.k.shift(1) >= 20) & (d[efi] < 0)).values

    if os.environ.get("SEQ") == "1":   # Stoch-RSI cross 60, then EFI cross 0
        sig = seq_signal(d, efi, SG)
    o = d.open.values; e = d[efi].values; n = len(d); out = []; i = 200
    while i < n - 2:
        if sig[i]:
            en = i + 1; j = en
            while j < n - 1 and j - en < 60 and not (SG * e[j] < 0 and SG * e[j - 1] >= 0):
                j += 1
            ex = min(j + 1, n - 1)
            r = SG * (o[ex] / o[en] - 1) - 0.0005 - COST
            hold = ex - en
            rb = []
            for _ in range(20):
                s = RNG.integers(200, n - hold - 1)
                rb.append(SG * (o[s + hold] / o[s] - 1) - 0.0005 - COST)
            out.append((sym, d.date.iat[en], hold, r, np.mean(rb)))
            i = ex
        else:
            i += 1
    return out


def main():
    data = {}
    for f in sorted((ROOT / "data" / "stock_daily_n500").glob("*.csv")):
        d = load_stock(f)
        if len(d) > 300:
            data[f.stem] = ind(d)
    rows = []
    for efi in ("efi13", "efi2"):
        for obv in ("obv_up1", "obv_upema"):
            t = pd.DataFrame([x for s, d in data.items() for x in trades(s, d, efi, obv)],
                             columns=["sym", "date", "hold", "r", "base"])
            t.to_csv(ROOT / "data" / "backtests" / f"stochrsi_efi_adx_{efi}_{obv}{os.environ.get('SIMPLE', '')}{'_short' if SHORT else ''}{'_seq' if os.environ.get('SEQ') == '1' else ''}.csv", index=False)
            yrs = (t.date.max() - t.date.min()).days / 365.25
            row = {"EFI": efi, "OBV": obv, "trades": len(t), "per yr": round(len(t) / yrs),
                   "avg hold d": t.hold.mean()}
            for p, m in (("IS 15-20", t.date < "2021-01-01"), ("OOS 21-26", t.date >= "2021-01-01")):
                x = t[m]
                row[p + " %"] = 100 * x.r.mean(); row[p + " base %"] = 100 * x.base.mean()
                row[p + " PF"] = x.r[x.r > 0].sum() / -x.r[x.r < 0].sum()
            row["win%"] = 100 * (t.r > 0).mean()
            row["edge vs base %"] = 100 * (t.r.mean() - t.base.mean())
            rows.append(row)
            for y, g in t.groupby(t.date.dt.year):
                rows[-1].setdefault("yrs", []).append(f"{y}:{100*(g.r.mean()-g.base.mean()):+.2f}")
    pd.set_option("display.width", 240)
    r = pd.DataFrame(rows)
    print(r.drop(columns="yrs").round(2).to_string(index=False))
    for _, x in r.iterrows():
        print(x.EFI, x.OBV, "edge vs random by year:", " ".join(x.yrs))


if __name__ == "__main__":
    main()
