"""ORB + Elder Force Index on MCX commodities (15m front-month, Sep 2025 - Dec 2026).

Elder Force Index (EFI) = EMA_n( (close - prev close) * volume ). Positive = buyers in control.
(Index candles from Angel One carry no volume, so EFI can only be tested on MCX / stocks.)

ORB: reference = 09:00-09:15 bar (also tested 09:00-10:00). Entry at the first 15m close beyond it,
stop = other side of the range, target 2R, else exit 23:15. Cost 0.04% round trip.
Filters at the entry bar:
  RAW            no filter
  EFI2_15m       EFI(2) on 15m bars agrees with the breakout side
  EFI13_15m      EFI(13) on 15m bars agrees
  EFI13_DAILY    yesterday's daily EFI(13) agrees (daily bars built from the 15m data)
  EFI13_BOTH     EFI13_15m and EFI13_DAILY both agree
Baseline: same entry bars, random side (20 seeds). Split Sep25-Apr26 / May-Dec26.

Usage:
  python trading/research/mcx_orb_efi_lab.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.research.mcx_time_of_day_lab import SPLIT, SYMS, load  # noqa: E402

COST = 0.0004
FILTERS = ["RAW", "EFI2_15m", "EFI13_15m", "EFI13_DAILY", "EFI13_BOTH"]


def efi(close, vol, n):
    return (close.diff() * vol).ewm(span=n, adjust=False).mean()


def trade(b, i, side, stop, end_tm="23:15"):
    ep = b["close"].iat[i]
    risk = abs(ep - stop)
    if risk <= 0:
        return None
    tgt = ep + side * 2 * risk
    for j in range(i + 1, len(b)):
        h, l = b["high"].iat[j], b["low"].iat[j]
        if (side > 0 and l <= stop) or (side < 0 and h >= stop):
            return side * (stop / ep - 1) - COST
        if (side > 0 and h >= tgt) or (side < 0 and l <= tgt):
            return side * (tgt / ep - 1) - COST
        if b["tm"].iat[j] >= end_tm:
            return side * (b["close"].iat[j] / ep - 1) - COST
    return side * (b["close"].iat[-1] / ep - 1) - COST


def main():
    pd.set_option("display.width", 220)
    rng = np.random.default_rng(9)
    rows = []
    for sym in SYMS:
        d = load(sym).sort_values("datetime").reset_index(drop=True)
        d["efi2"] = efi(d["close"], d["volume"], 2)
        d["efi13"] = efi(d["close"], d["volume"], 13)
        daily = d.groupby("date").agg(close=("close", "last"), volume=("volume", "sum"))
        daily["efi13d"] = efi(daily["close"], daily["volume"], 13).shift(1)     # known before today
        d["efi13d"] = d["date"].map(daily["efi13d"])
        for orb_end in ("09:15", "10:00"):
            recs = []
            for day, b in d.groupby("date"):
                b = b.reset_index(drop=True)
                m = b["tm"] < orb_end
                if m.sum() < 1 or b["tm"].iat[0] != "09:00":
                    continue
                hi, lo = b.loc[m, "high"].max(), b.loc[m, "low"].min()
                for i in range(int(m.sum()), len(b)):
                    if b["tm"].iat[i] >= "22:00":
                        break
                    c = b["close"].iat[i]
                    if c > hi or c < lo:
                        s = 1 if c > hi else -1
                        stop = lo if s > 0 else hi
                        r = trade(b, i, s, stop)
                        if r is None:
                            break
                        ok = {"RAW": True,
                              "EFI2_15m": np.sign(b["efi2"].iat[i]) == s,
                              "EFI13_15m": np.sign(b["efi13"].iat[i]) == s,
                              "EFI13_DAILY": np.sign(b["efi13d"].iat[i]) == s}
                        ok["EFI13_BOTH"] = ok["EFI13_15m"] and ok["EFI13_DAILY"]
                        rnd = [trade(b, i, sd, lo if sd > 0 else hi) for sd in rng.choice([-1, 1], 20)]
                        recs.append({"date": day, "r": r * 100, "rand": [x * 100 for x in rnd], **ok})
                        break
            R = pd.DataFrame(recs)
            for f in FILTERS:
                x0 = R[R[f]]
                row = {"Commodity": sym, "ORB": f"09:00-{orb_end}", "Filter": f}
                ok_both = True
                for per, m in (("H1", x0["date"] <= SPLIT), ("H2", x0["date"] > SPLIT)):
                    x = x0[m]
                    if len(x) < 10:
                        ok_both = False
                        row[f"{per} avg%"] = None
                        continue
                    best = np.array(x["rand"].tolist()).mean(axis=0).max()
                    row[f"{per} n"] = len(x)
                    row[f"{per} avg%"] = round(x["r"].mean(), 3)
                    row[f"{per} win%"] = round((x["r"] > 0).mean() * 100)
                    row[f"{per} rand best"] = round(best, 3)
                    ok_both &= x["r"].mean() > max(best, 0)
                row["PASS both"] = "YES" if ok_both else "no"
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(PROJECT_ROOT / "data" / "backtests" / "mcx_orb_efi.csv", index=False)
    print(out.to_string(index=False))
    print(f"\nPassed in both halves: {(out['PASS both'] == 'YES').sum()} of {len(out)}")


if __name__ == "__main__":
    main()
