"""Evaluate the silent news-agent forward test (run ~Mar 2027, after ~60 sessions of logs).

For every logged day D (data/news_agent/YYYY-MM-DD.json, collected ~19:00 IST):
  entry = OPEN of the first session after D; exit = CLOSE 5 / 20 / 60 sessions later.
  POSITIVE = score >= 2, NEGATIVE = score <= -2. A stock is counted again only after 5 sessions.
Baseline: 1,000 random groups of the same size drawn from all Nifty 500 stocks on the same days.
Verdict rule (decided up front): POSITIVE must beat >= 95% of random groups at 20 sessions AND have a
positive average after 0.3% round-trip cost; otherwise the news agent is rejected.

    python trading/research/news_agent_eval.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "data" / "news_agent"
PRICES = ROOT / "data" / "stock_daily_n500"
HORIZONS = (5, 20, 60)
COST = 0.003


def load_prices():
    px = {}
    for f in PRICES.glob("*.csv"):
        d = pd.read_csv(f)
        d.index = pd.to_datetime(d.iloc[:, 0].astype(str).str[:10])
        px[f.stem] = d.iloc[:, 1:5].set_axis(["open", "high", "low", "close"], axis=1)
    return px


def fwd(d: pd.DataFrame, day: pd.Timestamp, h: int):
    after = d.index[d.index > day]
    if len(after) <= h - 1 + 0:
        return None
    i = d.index.get_loc(after[0])
    if i + h - 1 >= len(d):
        return None
    return d["close"].iat[i + h - 1] / d["open"].iat[i] - 1 - COST


def main():
    px = load_prices()
    logs = sorted(LOGS.glob("20??-??-??.json"))
    if not logs:
        print("no news logs yet"); return
    rows, last = [], {}
    for f in logs:
        rec = json.loads(f.read_text(encoding="utf-8"))
        day = pd.Timestamp(rec["date"])
        for s in rec["stocks"]:
            grp = "POSITIVE" if s["score"] >= 2 else "NEGATIVE" if s["score"] <= -2 else None
            if not grp or s["symbol"] not in px:
                continue
            k = (s["symbol"], grp)
            if k in last and (day - last[k]).days < 7:
                continue
            last[k] = day
            rows.append({"day": day, "symbol": s["symbol"], "grp": grp,
                         **{f"r{h}": fwd(px[s["symbol"]], day, h) for h in HORIZONS}})
    t = pd.DataFrame(rows)
    print(f"logs: {len(logs)} days ({logs[0].stem} .. {logs[-1].stem}), events: {len(t)}")
    rng = np.random.default_rng(1)
    for h in HORIZONS:
        col = f"r{h}"
        x = t.dropna(subset=[col])
        if x.empty:
            print(f"{h} sessions: not enough data yet"); continue
        # random baseline: same days, same count per day, any Nifty 500 stock
        per_day = x[x.grp == "POSITIVE"].groupby("day").size()
        pools = {d: [v for v in (fwd(p, d, h) for p in px.values()) if v is not None] for d in per_day.index}
        sims = []
        for _ in range(1000):
            sims.append(np.mean([r for d, n in per_day.items() for r in rng.choice(pools[d], n)]))
        pos = x[x.grp == "POSITIVE"][col]; neg = x[x.grp == "NEGATIVE"][col]
        allm = np.mean([r for d in per_day.index for r in pools[d]])
        pct = (np.array(sims) < pos.mean()).mean() * 100 if len(pos) else float("nan")
        print(f"{h:>2} sessions | POSITIVE n={len(pos)} avg {pos.mean()*100:+.2f}% win {(pos>0).mean()*100:.0f}% "
              f"| NEGATIVE n={len(neg)} avg {neg.mean()*100:+.2f}% | all stocks {allm*100:+.2f}% "
              f"| POSITIVE beats {pct:.0f}% of random groups")
    print("Pass rule: POSITIVE beats >= 95% of random at 20 sessions and avg > 0 after costs.")


if __name__ == "__main__":
    main()
