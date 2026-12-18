"""Ablation for CCI150+OBV120 + PROM90 (cci_obv_news_lab.py): is it CCI+OBV, or just 'promoter bought in the last 90 days'?
Random baseline = 20 seeds of random days that ALSO have a promoter buy in the last 90 days and close > 50-DMA,
same count per stock and per period as the rule. Plus overlap with Portfolio B entries. Data to Apr 2026."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import trading.research.efi_obv_vp_strategy as st
import trading.research.institutional_footprint_lab as fp
from trading.research.cci_obv_breakout_lab import cci, run, IS_END
from trading.research.cci_obv_news_lab import promoter_days, recent
p01 = promoter_days(0.1); END = np.datetime64("2026-04-30")
rule, rand = [], {s: [] for s in range(20)}; rng = np.random.default_rng(4)
for f in sorted((ROOT / "data" / "stock_daily_n500").glob("*.csv")):
    if f.stem not in p01: continue
    try: raw = st.load_stock(f)
    except Exception: continue
    if len(raw) < 300: continue
    d = fp.prepare(raw).reset_index(drop=True); c, v = d.close, d.volume.astype(float)
    cc = cci(d.high, d.low, c); obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    dates = d.date.values
    pool_mask = (c > d.sma50).values & recent(p01[f.stem], dates, 90) & (dates.astype("datetime64[D]") <= END)
    e = pool_mask & ((cc > 150) & (cc.shift(1) <= 150)).values & (obv > obv.rolling(120).max().shift(1)).values
    rule += run(d, e, "DMA50")
    ism = dates <= np.datetime64(IS_END)
    for s in range(20):
        m = np.zeros(len(d), bool)
        for part in (ism, ~ism):
            pool = np.flatnonzero(pool_mask & part); k = int((e & part).sum())
            if k and len(pool): m[rng.choice(pool, min(k, len(pool)), replace=False)] = True
        rand[s] += run(d, m, "DMA50")
t = pd.DataFrame(rule, columns=["date", "days", "ret"])
print(f"RULE CCI150+OBV120+PROM90: n {len(t)} avg {t.ret.mean():.2f} IS {t[t.date<=IS_END].ret.mean():.2f} OOS {t[t.date>IS_END].ret.mean():.2f}")
bi, bo = [], []
for s in range(20):
    r = pd.DataFrame(rand[s], columns=["date", "days", "ret"]); bi.append(r[r.date <= IS_END].ret.mean()); bo.append(r[r.date > IS_END].ret.mean())
print(f"RANDOM promoter-buy uptrend days: IS {np.mean(bi):.2f} (max {np.max(bi):.2f}) OOS {np.mean(bo):.2f} (max {np.max(bo):.2f}) | "
      f"rule beats IS {sum(t[t.date<=IS_END].ret.mean()>np.array(bi))}/20 OOS {sum(t[t.date>IS_END].ret.mean()>np.array(bo))}/20")
by = t.groupby(t.date.dt.year).ret.agg(["count", "mean"]).round(2); print(by.T.to_string())
