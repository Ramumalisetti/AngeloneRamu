"""CCI + OBV breakout as INDEX swing (user, 18 Dec 2026). Index spot has no volume -> ETF proxy:
NIFTYBEES (Nifty) and BANKBEES (Bank Nifty) daily, 2010/11-2026. Same rules and exits as cci_obv_breakout_lab.py
(close > 50-DMA filter, next-open entry, 3-day-low - 0.5 ATR stop, exit TRAIL (20-EMA, 40d) or DMA50 (120d)), cost 0.30%.
Baseline: 200-seed random entries on uptrend days (same count), and plain buy & hold. IS <= 2020."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import trading.research.institutional_footprint_lab as fp  # noqa: E402
from trading.research.cci_obv_breakout_lab import cci, run, IS_END  # noqa: E402

rows = []
for etf in ("NIFTYBEES", "BANKBEES"):
    raw = pd.read_csv(ROOT / "data" / "etf_daily" / f"{etf}.csv").rename(columns={"dt": "date"})
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw[raw.volume > 0].reset_index(drop=True)
    d = fp.prepare(raw).reset_index(drop=True)
    c, v = d["close"], d["volume"].astype(float)
    cc = cci(d["high"], d["low"], c)
    obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    up = (c > d["sma50"]).values
    yrs = (d.date.iat[-1] - d.date.iat[200]).days / 365.25
    bh = (c.iat[-1] / c.iat[200]) ** (1 / yrs) - 1
    sig = {}
    for L in (0, 100, 150):
        sig[f"CCI{L}"] = ((cc > L) & (cc.shift(1) <= L)).values
        for N in (20, 50, 120):
            sig[f"CCI{L}+OBV{N}"] = sig[f"CCI{L}"] & (obv > obv.rolling(N).max().shift(1)).values
    for N in (20, 50, 120):
        sig[f"OBV{N}"] = (obv > obv.rolling(N).max().shift(1)).values
    rng = np.random.default_rng(1)
    for k, e in sig.items():
        e = e & up
        for ex in ("TRAIL", "DMA50"):
            t = pd.DataFrame(run(d, e, ex), columns=["date", "days", "ret"])
            if len(t) < 8:
                continue
            rb = []
            pool = np.flatnonzero(up[200:]) + 200
            for s in range(200):
                m = np.zeros(len(d), bool)
                m[rng.choice(pool, min(len(t), len(pool)), replace=False)] = True
                rb.append(np.mean([x[2] for x in run(d, m, ex)]))
            comp = np.prod(1 + t.ret / 100) - 1
            rows.append(dict(etf=etf, signal=k, exit=ex, trades=len(t), per_yr=round(len(t) / yrs, 1),
                             win=round((t.ret > 0).mean() * 100), avg=round(t.ret.mean(), 2),
                             is_avg=round(t[t.date <= IS_END].ret.mean(), 2), oos_avg=round(t[t.date > IS_END].ret.mean(), 2),
                             beats_random_pct=round((t.ret.mean() > np.array(rb)).mean() * 100),
                             cagr_in_trades=round(((1 + comp) ** (1 / yrs) - 1) * 100, 1),
                             time_in_mkt=round(t.days.sum() / (len(d) - 200) * 100), buyhold_cagr=round(bh * 100, 1)))
R = pd.DataFrame(rows)
R.to_csv(ROOT / "data" / "backtests" / "cci_obv_breakout" / "index_etf.csv", index=False)
pd.set_option("display.width", 220, "display.max_rows", 200)
print(R.to_string(index=False))
