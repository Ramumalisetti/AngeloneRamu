"""Only Stoch-RSI + EFI (no ADX / OBV / DI) on MCX daily, 8 commodities 2015-2026 (10 Dec 2026).

Entries (long):
  A  %K crosses above 60 AND EFI2 > 0 (same candle)
  B  EFI2 crosses above 0 AND %K > 60
  C  %K crosses 60, THEN EFI2 crosses 0 within 5 candles   (= the live paper rule)
  D  %K crosses above 80 AND EFI2 > 0
  E  %K crosses above 20 (from oversold) AND EFI2 > 0
Exits: EFI2 crosses below 0  |  %K crosses below 50.  Next-open fills, cost 0.06%, daily moves capped +-12% (rolls).
Baseline: same commodity, random start, same hold (20 draws). IS 2015-20 / OOS 2021-26.

    python -m trading.research.stochrsi_efi_only_mcx_lab
"""
import numpy as np
import pandas as pd

from trading.research.heikin_ashi_mcx_lab import load_daily
from trading.research.stochrsi_efi_adx_lab import ind, seq_signal

NAMES = ["GOLDM", "SILVERM", "CRUDEOIL", "NATURALGAS", "COPPER", "ZINC", "ALUMINIUM", "LEAD"]
RNG = np.random.default_rng(21)


def entries(d):
    k, e = d.k, d.efi2
    kx = lambda lv: (k > lv) & (k.shift(1) <= lv)
    return {"A K cross60 & EFI>0": (kx(60) & (e > 0)).values,
            "B EFI cross0 & K>60": ((e > 0) & (e.shift(1) <= 0) & (k > 60)).values,
            "C K60 then EFI cross (live)": seq_signal(d, "efi2", 1, 60, 5),
            "D K cross80 & EFI>0": (kx(80) & (e > 0)).values,
            "E K cross20 & EFI>0": (kx(20) & (e > 0)).values}


def main():
    data = {}
    for s in NAMES:
        d = ind(load_daily(s)[["date", "open", "high", "low", "close", "volume"]].copy())
        oo = np.clip(d.open.pct_change().fillna(0).values, -0.12, 0.12)
        d["cum"] = np.cumsum(np.log1p(oo))
        data[s] = d
    rows = []
    for ename in entries(data["GOLDM"]):
        for xname in ("EFI<0", "K<50"):
            tr = []
            for s, d in data.items():
                sig = entries(d)[ename]; e = d.efi2.values; k = d.k.values; cum = d.cum.values; n = len(d); i = 60
                while i < n - 2:
                    if sig[i]:
                        en = i + 1; j = en
                        while j < n - 1 and j - en < 60:
                            if xname == "EFI<0" and e[j] < 0 and e[j - 1] >= 0:
                                break
                            if xname == "K<50" and k[j] < 50 and k[j - 1] >= 50:
                                break
                            j += 1
                        ex = min(j + 1, n - 1); h = ex - en
                        st = RNG.integers(60, n - h - 1, 20)
                        tr.append((s, d.date.iat[en], h, np.expm1(cum[ex] - cum[en]) - 0.0006,
                                   np.mean(np.expm1(cum[st + h] - cum[st])) - 0.0006))
                        i = ex
                    else:
                        i += 1
            t = pd.DataFrame(tr, columns=["sym", "date", "hold", "r", "base"]); t["e"] = t.r - t.base
            row = {"entry": ename, "exit": xname, "n": len(t), "hold": round(t.hold.mean(), 1)}
            for p, m in (("IS", t.date < "2021-01-01"), ("OOS", t.date >= "2021-01-01")):
                x = t[m]
                row[f"{p} net%"] = 100 * x.r.mean(); row[f"{p} edge%"] = 100 * x.e.mean()
                row[f"{p} t"] = x.e.mean() / x.e.std() * np.sqrt(len(x))
                row[f"{p} PF"] = x.r[x.r > 0].sum() / -x.r[x.r < 0].sum()
            row["PASS"] = row["IS t"] >= 2 and row["OOS t"] >= 2
            rows.append(row)
    r = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(r.round(2).to_string(index=False))
    r.round(3).to_csv("data/backtests/stochrsi_efi_only_mcx.csv", index=False)


if __name__ == "__main__":
    main()
