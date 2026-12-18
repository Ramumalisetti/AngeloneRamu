"""User rule on MCX commodities (10 Dec 2026):
  Stoch-RSI %K crosses above 80 AND EFI > 0 AND OBV rising AND +DI > -DI AND ADX >= 20 and rising.
  Entry next candle open; exit next open after EFI crosses below 0.
A. DAILY 2015-2026: GOLDM SILVERM CRUDEOIL NATURALGAS COPPER ZINC ALUMINIUM LEAD (continuous futures; open-to-open
   daily moves capped at +-12% for roll jumps). EFI13 / EFI2. Cost 0.06%. IS 2015-20 / OOS 21-26.
B. 15-MINUTE Sep25-Dec26: CRUDEOILM GOLDM SILVERM NATURALGAS COPPER. Intraday (no entry after 22:45, flat at 23:15
   candle close) cost 0.04%; EFI exit or fixed 4/8 candles. H1 to Apr26 / H2 May-Dec26.
Baseline: same commodity, random start, same hold (20 draws).

    python -m trading.research.stochrsi_efi_adx_mcx_lab
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

from trading.research.heikin_ashi_mcx_lab import load_15m, load_daily
from trading.research.stochrsi_efi_adx_lab import ind, seq_signal

ROOT = Path(__file__).resolve().parents[2]
RNG = np.random.default_rng(3)
DAILY = ["GOLDM", "SILVERM", "CRUDEOIL", "NATURALGAS", "COPPER", "ZINC", "ALUMINIUM", "LEAD"]
INTRA = ["CRUDEOILM", "GOLDM", "SILVERM", "NATURALGAS", "COPPER"]


ADXMIN = float(os.environ.get("ADX", "20"))      # ADX threshold (user: try lower)
SIMPLE = os.environ.get("SIMPLE") == "1"
SHORT = os.environ.get("SIDE") == "short"   # sell side: StochRSI %K crosses below 20, EFI<0, OBV falling, -DI>+DI
SG = -1 if SHORT else 1
ADXMIN_ = ADXMIN   # 1 = only Stoch-RSI cross 80 + EFI > 0


def signal(d, efi):
    if os.environ.get("SEQ") == "1":   # Stoch-RSI cross 60, then EFI cross 0
        return seq_signal(d, efi, SG, int(os.environ.get("LEVEL", 60)), int(os.environ.get("WIN", 5)))
    if SHORT:
        if SIMPLE:
            return ((d.k < 20) & (d.k.shift(1) >= 20) & (d[efi] < 0)).values
        return ((d.k < 20) & (d.k.shift(1) >= 20) & (d[efi] < 0) & ~d["obv_up1"] & (d.ndi > d.pdi) & (d.adx >= ADXMIN_) & (d.adx > d.adx.shift(1))).values
    if SIMPLE:
        return ((d.k > 80) & (d.k.shift(1) <= 80) & (d[efi] > 0)).values
    return ((d.k > 80) & (d.k.shift(1) <= 80) & (d[efi] > 0) & d.obv_up1 & (d.pdi > d.ndi)
            & (d.adx >= ADXMIN) & (d.adx > d.adx.shift(1))).values


def part_a():
    rows = []
    for efi in ("efi13", "efi2"):
        allt = []
        for sym in DAILY:
            d = ind(load_daily(sym)[["date", "open", "high", "low", "close", "volume"]].copy())
            oo = np.clip(d.open.pct_change().fillna(0).values, -0.12, 0.12)
            cum = np.concatenate([[0.0], np.cumsum(np.log1p(oo))])[1:]   # cum[i] = log price at open i
            sig = signal(d, efi); e = d[efi].values; n = len(d); i = 60
            while i < n - 2:
                if sig[i]:
                    en = i + 1; j = en
                    while j < n - 1 and not (SG * e[j] < 0 and SG * e[j - 1] >= 0) and j - en < 60:
                        j += 1
                    ex = min(j + 1, n - 1); h = ex - en
                    r = SG * np.expm1(cum[ex] - cum[en]) - 0.0006
                    s = RNG.integers(60, n - h - 1, 20)
                    allt.append({"sym": sym, "date": d.date.iat[en], "hold": h, "r": r,
                                 "base": SG * np.mean(np.expm1(cum[s + h] - cum[s])) - 0.0006})
                    i = ex
                else:
                    i += 1
        t = pd.DataFrame(allt); isx = t.date < "2021-01-01"
        t.to_csv(ROOT / "data" / "backtests" / f"stochrsi_mcx_daily_{efi}{'_simple' if SIMPLE else ''}_adx{int(ADXMIN)}{'_short' if SHORT else ''}{'_seq' + os.environ.get('LEVEL', '60') + '_' + os.environ.get('WIN', '5') if os.environ.get('SEQ') == '1' else ''}.csv", index=False)
        rows.append({"tf": "daily", "exit": f"EFI{efi[3:]}<0", "trades": len(t), "hold": t.hold.mean(),
                     "H1 %": 100 * t.r[isx].mean(), "H1 base %": 100 * t.base[isx].mean(),
                     "H2 %": 100 * t.r[~isx].mean(), "H2 base %": 100 * t.base[~isx].mean(),
                     "win%": 100 * (t.r > 0).mean(), "PF": t.r[t.r > 0].sum() / -t.r[t.r < 0].sum(),
                     "per sym edge %": " ".join(f"{s}:{100*(g.r.mean()-g.base.mean()):+.1f}" for s, g in t.groupby("sym"))})
    return rows


def part_b():
    rows = []
    for efi, fixed in (("efi13", None), ("efi2", None), ("efi13", 4), ("efi13", 8)):
        allt = []
        for sym in INTRA:
            d = load_15m(sym)
            d = ind(d[["dt", "date", "tm", "open", "high", "low", "close", "volume"]].copy())
            sig = signal(d, efi); o, c, e = d.open.values, d.close.values, d[efi].values
            tm, day = d.tm.values, d.date.values; n = len(d); i = 60
            while i < n - 2:
                if sig[i] and tm[i] < "22:45" and day[i + 1] == day[i]:
                    en = i + 1; j = en
                    while True:
                        if tm[j] >= "23:15" or j == n - 1 or day[j + 1] != day[j]:
                            px = c[j]; break
                        if (fixed is None and SG * e[j] < 0 and SG * e[j - 1] >= 0) or (fixed and j - en >= fixed):
                            px = o[j + 1]; j += 1; break
                        j += 1
                    h = max(j - en, 1)
                    s = RNG.integers(60, n - h - 1, 20)
                    allt.append({"sym": sym, "dt": d.dt.iat[en], "r": SG * (px / o[en] - 1) - 0.0004, "hold": h,
                                 "base": SG * np.mean(o[s + h] / o[s] - 1) - 0.0004})
                    i = j
                else:
                    i += 1
        t = pd.DataFrame(allt); h1 = t.dt < "2026-05-01"
        t.to_csv(ROOT / "data" / "backtests" / f"stochrsi_mcx_15m_{efi}_{fixed}{'_simple' if SIMPLE else ''}_adx{int(ADXMIN)}{'_short' if SHORT else ''}{'_seq' + os.environ.get('LEVEL', '60') + '_' + os.environ.get('WIN', '5') if os.environ.get('SEQ') == '1' else ''}.csv", index=False)
        rows.append({"tf": "15m", "exit": f"EFI{efi[3:]}<0" if fixed is None else f"{fixed} candles", "trades": len(t),
                     "hold": t.hold.mean(), "H1 %": 100 * t.r[h1].mean(), "H1 base %": 100 * t.base[h1].mean(),
                     "H2 %": 100 * t.r[~h1].mean(), "H2 base %": 100 * t.base[~h1].mean(),
                     "win%": 100 * (t.r > 0).mean(), "PF": t.r[t.r > 0].sum() / -t.r[t.r < 0].sum(),
                     "per sym edge %": " ".join(f"{s}:{100*(g.r.mean()-g.base.mean()):+.2f}" for s, g in t.groupby("sym"))})
    return rows


def main():
    r = pd.DataFrame(part_a() + part_b())
    r.round(3).to_csv(ROOT / "data" / "backtests" / f"stochrsi_efi_adx_mcx{'_simple' if SIMPLE else ''}{'_short' if SHORT else ''}{'_seq' + os.environ.get('LEVEL', '60') + '_' + os.environ.get('WIN', '5') if os.environ.get('SEQ') == '1' else ''}.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
    print(r.drop(columns="per sym edge %").round(2).to_string(index=False))
    for _, x in r.iterrows():
        print(x.tf, x.exit, "| edge vs random:", x["per sym edge %"])


if __name__ == "__main__":
    main()
