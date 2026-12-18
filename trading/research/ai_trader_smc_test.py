"""Test of the 'AI trader' in C:\\Work\\Developments\\LLM_ChromeExtension\\files (Paytm SMC option-flow agent).

Its rule layer (smc_option_flow_analyzer.build_recommendation):
  combined = 0.5 * flow_score (PCR / OI change / option volume) + 0.5 * smc_score (BOS/CHoCH, order block,
  FVG, liquidity sweep on 10-minute candles, ~5 days); BUY_CE if combined >= 68, BUY_PE if <= 32.
  An optional local LLM then reads the same numbers.

Historical option-chain OI is not available, so only the SMC half can be replayed. It is the agent's own code,
imported unchanged, run every 10-minute bar on the last 130 candles (no look-ahead: swings and order blocks
need later candles that are already inside the window).
  SMC >= T bullish / <= 100-T bearish for T = 56, 68, 86.
  86 = what SMC alone needs to fire when flow is neutral (50); 56 = when flow is maximally on the same side.
Outcome: index points moved in the signal's direction from the NEXT bar's open over +30 min, +60 min and to
15:25, vs the average of all bars (the drift). Option buying needs roughly >= 8-10 NIFTY points
(>= 20-25 BANKNIFTY) of edge per trade to cover spread, charges and time decay on a ~0.5-delta ATM option.

Data: NIFTY / BANKNIFTY 5-minute (Aug-Oct 2024 and Mar-Nov 2026) resampled to 10 minutes.

Usage:
  python trading/research/ai_trader_smc_test.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
AGENT_DIR = Path(r"C:\Work\Developments\LLM_ChromeExtension\files")
sys.path.insert(0, str(AGENT_DIR))
from smc_option_flow_analyzer import smc_structure_score  # noqa: E402

FILES = {
    ("NIFTY", "2024 Aug-Oct"): "data/aug_oct_intraday/NIFTY_aug_oct_5m.csv",
    ("NIFTY", "2026 Mar-Nov"): "data/2026_mar_nov_intraday/NIFTY_5m.csv",
    ("BANKNIFTY", "2024 Aug-Oct"): "data/aug_oct_intraday/BANKNIFTY_aug_oct_5m.csv",
    ("BANKNIFTY", "2026 Mar-Nov"): "data/2026_mar_nov_intraday/BANKNIFTY_5m.csv",
}
WINDOW = 130
THRESH = (56, 68, 86)


def load10(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    d["ts"] = pd.to_datetime(d["datetime"]).dt.tz_localize(None) if pd.to_datetime(d["datetime"]).dt.tz is None \
        else pd.to_datetime(d["datetime"]).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    d = d.set_index("ts")
    out = []
    for day, g in d.groupby(d.index.date):
        r = g.resample("10min", origin=pd.Timestamp(f"{day} 09:15")).agg(
            {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        out.append(r)
    r = pd.concat(out)
    r["day"] = r.index.date
    return r


def replay(d: pd.DataFrame) -> pd.DataFrame:
    o, c = d["open"].values, d["close"].values
    days = d["day"].values
    candles = [{"o": a, "h": b, "l": e, "c": f} for a, b, e, f in d[["open", "high", "low", "close"]].values]
    # last bar of each day for the to-close outcome
    last_idx = pd.Series(np.arange(len(d))).groupby(days).transform("max").values
    rows = []
    for i in range(WINDOW, len(d) - 1):
        if days[i + 1] != days[i]:
            continue                                   # no overnight holds: signal must be acted on same day
        s = smc_structure_score(candles[i - WINDOW + 1:i + 1])["smc_score"]
        e = o[i + 1]
        row = {"ts": d.index[i], "smc": s}
        for lab, k in (("+30m", 3), ("+60m", 6)):
            j = min(i + k, last_idx[i])
            row[lab] = c[j] - e
        row["to close"] = c[last_idx[i]] - e
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 220)
    out = []
    for (sym, per), f in FILES.items():
        r = replay(load10(PROJECT_ROOT / f))
        base = {h: r[h].mean() for h in ("+30m", "+60m", "to close")}
        for t in THRESH:
            for side, mask, sign in (("BUY_CE", r["smc"] >= t, 1), ("BUY_PE", r["smc"] <= 100 - t, -1)):
                g = r[mask]
                row = {"Index": sym, "Period": per, "SMC rule": f"{side} (smc {'>=' if sign > 0 else '<='} {t if sign > 0 else 100 - t})",
                       "Signals": len(g), "Days with signal": g["ts"].dt.date.nunique()}
                for h in ("+30m", "+60m", "to close"):
                    row[f"{h} pts"] = round(sign * g[h].mean(), 1) if len(g) else np.nan
                    row[f"{h} edge"] = round(sign * (g[h].mean() - base[h]), 1) if len(g) else np.nan
                row["win% to close"] = round((sign * g["to close"] > 0).mean() * 100, 1) if len(g) else np.nan
                out.append(row)
        print(f"{sym} {per}: {len(r)} bars | SMC score distribution: "
              + ", ".join(f"{k}:{v}" for k, v in r["smc"].value_counts().sort_index().items()))
    print()
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    main()
