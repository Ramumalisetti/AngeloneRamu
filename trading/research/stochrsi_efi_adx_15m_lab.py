"""Same rule as stochrsi_efi_adx_lab on a 15-minute chart, 50 Nifty-50 stocks (5m Jun 2025 - Dec 2026 -> 15m).
  Stoch-RSI %K crosses above 80 AND EFI > 0 AND OBV rising AND +DI > -DI AND ADX >= 20 and rising (all on 15m).
  Entry = next 15m candle open. Exit = next candle open after EFI crosses below 0.
Modes: INTRADAY (no new entry after 14:45, forced exit at the 15:15 candle close; cost 0.05%)
       SWING (positions may run overnight, cap 60 candles; cost 0.15%).
EFI(13) and EFI(2). Baseline: same stock, random start candle, same hold length (20 draws).
"Already moved?" check: stock move from the day open to entry, and the prior 8 candles (2 hours), vs a random candle.
H1 = Jun25-Feb26, H2 = Mar26-Dec26.

    python -m trading.research.stochrsi_efi_adx_15m_lab [15min|5min]
"""
import os
from pathlib import Path

import sys

import numpy as np
import pandas as pd

from trading.research.stochrsi_efi_adx_lab import ind, seq_signal

ROOT = Path(__file__).resolve().parents[2]
RNG = np.random.default_rng(11)
SHORT = os.environ.get("SIDE") == "short"   # sell side: StochRSI %K crosses below 20, EFI<0, OBV falling, -DI>+DI
SG = -1 if SHORT else 1
ADXMIN_ = 20
TF = sys.argv[1] if len(sys.argv) > 1 else "15min"   # "5min" also supported
LAST = "15:15" if TF == "15min" else "15:20"


def load15(f, tf=None):
    tf = tf or TF
    d = pd.read_csv(f); d.index = pd.to_datetime(d.datetime.str[:19])
    d = d.resample(tf, label="left", closed="left", offset="0min").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    d = d[(d.index.strftime("%H:%M") >= "09:15") & (d.index.strftime("%H:%M") <= LAST)]
    d = d.reset_index().rename(columns={"datetime": "dt"})
    d["day"] = d.dt.dt.normalize(); d["hm"] = d.dt.dt.strftime("%H:%M")
    d["dayopen"] = d.groupby("day").open.transform("first")
    return ind(d)


def run(sym, d, efi, mode, fixed=None):
    sig = ((d.k > 80) & (d.k.shift(1) <= 80) & (d[efi] > 0) & d.obv_up1 & (d.pdi > d.ndi)
           & (d.adx >= 20) & (d.adx > d.adx.shift(1))).values
    if os.environ.get("SIMPLE") == "1":   # only Stoch-RSI cross 80 + EFI > 0
        sig = ((d.k > 80) & (d.k.shift(1) <= 80) & (d[efi] > 0)).values
    if SHORT:
        sig = ((d.k < 20) & (d.k.shift(1) >= 20) & (d[efi] < 0) & ~d["obv_up1"] & (d.ndi > d.pdi) & (d.adx >= ADXMIN_) & (d.adx > d.adx.shift(1))).values
        if os.environ.get("SIMPLE") == "1":
            sig = ((d.k < 20) & (d.k.shift(1) >= 20) & (d[efi] < 0)).values

    if os.environ.get("SEQ") == "1":   # Stoch-RSI cross 60, then EFI cross 0
        sig = seq_signal(d, efi, SG)
    o, c, e = d.open.values, d.close.values, d[efi].values
    hm, day = d.hm.values, d.day.values
    cost = 0.0005 if mode == "intraday" else 0.0015
    n = len(d); out = []; i = 60
    while i < n - 2:
        if sig[i] and not (mode == "intraday" and (hm[i] >= "14:45" or day[i + 1] != day[i])):
            en = i + 1; j = en; px = None
            while j < n - 1:
                if mode == "intraday" and (hm[j] == LAST or day[j + 1] != day[j]):
                    px = c[j]; break
                if (fixed is None and SG * e[j] < 0 and SG * e[j - 1] >= 0) or (fixed is not None and j - en >= fixed) or (mode == "swing" and j - en >= 60):
                    px = o[j + 1]; j += 1; break
                j += 1
            if px is None:
                break
            hold = max(j - en, 1)
            r = SG * (px / o[en] - 1) - cost
            rb = [SG * (o[s + hold] / o[s] - 1) - cost for s in RNG.integers(60, n - hold - 1, 20)]
            out.append({"sym": sym, "dt": d.dt.iat[en], "hold": hold, "r": r, "base": np.mean(rb),
                        "from_open": o[en] / d.dayopen.iat[en] - 1, "prior8": o[en] / c[max(i - 8, 0)] - 1})
            i = j
        else:
            i += 1
    return out


def main():
    data = {f.stem: load15(f) for f in sorted((ROOT / "data" / "stock_5m").glob("*.csv"))}
    allc = pd.concat([pd.DataFrame({"from_open": d.open / d.dayopen - 1, "prior8": d.open / d.close.shift(9) - 1})
                      for d in data.values()])
    rows = []
    combos = [(m, e, None) for m in ("intraday", "swing") for e in ("efi13", "efi2")]
    if TF == "5min":
        combos = [("intraday", e, None) for e in ("efi13", "efi2")] + [("intraday", "efi13", k) for k in (3, 6, 12)]
    for mode, efi, fixed in combos:
            t = pd.DataFrame([x for s, d in data.items() for x in run(s, d, efi, mode, fixed)])
            t.to_csv(ROOT / "data" / "backtests" / f"stochrsi{TF}_{mode}_{efi}_{fixed}{os.environ.get('SIMPLE', '')}{'_short' if SHORT else ''}{'_seq' if os.environ.get('SEQ') == '1' else ''}.csv", index=False)
            h1 = t.dt < "2026-03-01"
            row = {"mode": mode, "exit": f"EFI{efi[3:]}<0" if fixed is None else f"{fixed} bars", "trades": len(t), "hold (bars)": t.hold.mean(),
                   "H1 %": 100 * t.r[h1].mean(), "H1 base %": 100 * t.base[h1].mean(),
                   "H2 %": 100 * t.r[~h1].mean(), "H2 base %": 100 * t.base[~h1].mean(),
                   "win%": 100 * (t.r > 0).mean(), "PF": t.r[t.r > 0].sum() / -t.r[t.r < 0].sum(),
                   "Rs/trade on 1L": 1000 * t.r.mean(),
                   "already up from open %": 100 * t.from_open.mean(), "up prior 2h %": 100 * t.prior8.mean()}
            rows.append(row)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print(f"\nrandom candle: up from day open {100*allc.from_open.mean():+.2f}% | prior 2h {100*allc.prior8.mean():+.2f}%")


if __name__ == "__main__":
    main()
