"""MCX: trade ONLY the active windows with a SMALL stop-loss and a bigger target.

Windows (IST), from the time-of-day profile:
  MORNING   reference = 09:00-09:15 bar range; entry on the first 15m close beyond it from 09:15; exit by 11:00
  EVENING   reference = 18:00-18:15 bar range; entry on the first 15m close beyond it from 18:15; exit by 21:30
Stop = small fixed % from entry (0.15 / 0.25 / 0.40%); target = 2R or 3R; if both are touched in the same
15m bar the STOP is assumed (conservative). Cost 0.04% round trip + 0.02% slippage when stopped.
Baseline: same entry bar, RANDOM side (20 seeds; mean and best). Split Sep25-Apr26 / May-Dec26.

Usage:
  python trading/research/mcx_window_scalp_lab.py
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

COST, SLIP = 0.0004, 0.0002
WINDOWS = {"MORNING": ("09:00", "11:00"), "EVENING": ("18:00", "21:30")}


def trade(b, i, side, stop_pct, r_mult, end_tm):
    ep = b["close"].iat[i]
    stop = ep * (1 - side * stop_pct)
    tgt = ep * (1 + side * stop_pct * r_mult)
    for j in range(i + 1, len(b)):
        h, l = b["high"].iat[j], b["low"].iat[j]
        hit_stop = l <= stop if side > 0 else h >= stop
        hit_tgt = h >= tgt if side > 0 else l <= tgt
        if hit_stop:
            return -stop_pct - COST - SLIP
        if hit_tgt:
            return stop_pct * r_mult - COST
        if b["tm"].iat[j] >= end_tm:
            return side * (b["close"].iat[j] / ep - 1) - COST
    return side * (b["close"].iat[-1] / ep - 1) - COST


def main():
    pd.set_option("display.width", 220)
    rng = np.random.default_rng(11)
    rows = []
    for sym in SYMS:
        d = load(sym)
        days = [(day, b.reset_index(drop=True)) for day, b in d.groupby("date")]
        for wname, (ref_tm, end_tm) in WINDOWS.items():
            entries = []
            for day, b in days:
                ir = b.index[b["tm"] == ref_tm]
                if not len(ir):
                    continue
                hi, lo = b["high"].iat[ir[0]], b["low"].iat[ir[0]]
                for i in range(ir[0] + 1, len(b)):
                    if b["tm"].iat[i] >= end_tm:
                        break
                    c = b["close"].iat[i]
                    if c > hi or c < lo:
                        entries.append((day, b, i, 1 if c > hi else -1))
                        break
            for sp in (0.0015, 0.0025, 0.004):
                for rm in (2, 3):
                    res = pd.DataFrame([{"date": day, "r": trade(b, i, s, sp, rm, end_tm) * 100,
                                         "rand": [trade(b, i, rng.choice([-1, 1]), sp, rm, end_tm) * 100 for _ in range(20)]}
                                        for day, b, i, s in entries])
                    if res.empty:
                        continue
                    row = {"Commodity": sym, "Window": wname, "Stop %": sp * 100, "Target": f"{rm}R"}
                    ok = True
                    for per, m in (("H1", res["date"] <= SPLIT), ("H2", res["date"] > SPLIT)):
                        x = res[m]
                        rnd = np.array(x["rand"].tolist())
                        best = rnd.mean(axis=0).max()
                        row[f"{per} avg%"] = round(x["r"].mean(), 3)
                        row[f"{per} win%"] = round((x["r"] > 0).mean() * 100)
                        row[f"{per} rand best"] = round(best, 3)
                        row[f"{per} n"] = len(x)
                        ok &= x["r"].mean() > best and x["r"].mean() > 0
                    row["PASS both"] = "YES" if ok else "no"
                    rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(PROJECT_ROOT / "data" / "backtests" / "mcx_window_scalp.csv", index=False)
    print(out.to_string(index=False))
    print(f"\nPassed in both halves: {(out['PASS both'] == 'YES').sum()} of {len(out)}")


if __name__ == "__main__":
    main()
