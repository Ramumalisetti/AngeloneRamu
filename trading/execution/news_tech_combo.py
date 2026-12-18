"""NEWS agent + TRADING (technical) check combined — message ONLY when both agree (user request 18 Dec 2026).

Every trading day ~10:02 IST (task NewsTechCombo):
  NEWS OK : previous evening's news-agent file (data/news_agent/<last date before today>.json) score >= +3
  TECH OK : (data to yesterday + live 10:00 quote)
     1. trend   : yesterday's close above BOTH 50-DMA and 200-DMA
     2. today   : 10:00 price above today's open AND above yesterday's close
     3. volume  : volume so far (by 10:00) >= 40% of the 50-day average   (all 3 must pass)
  52-week-high nearness is NOT required (Portfolio B and Darvas already cover stocks at 52w highs); it is only logged.
Telegram only when at least one stock passes BOTH. Every NEWS+ stock is logged (pass or fail) to
data/paper_trades/news_tech_combo.csv so passes can be compared with fails later:
    python trading/execution/news_tech_combo.py --eval     # same-day close / +5 / +20 sessions, pass vs fail vs Nifty 500
NOT validated. Paper only. Never places orders.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LOG = ROOT / "data" / "paper_trades" / "news_tech_combo.csv"
NEWS = ROOT / "data" / "news_agent"


def news_plus(today: str) -> dict:
    files = [f for f in sorted(glob.glob(str(NEWS / "20*.json"))) if Path(f).stem < today]
    if not files:
        return {}
    d = json.loads(Path(files[-1]).read_text(encoding="utf-8"))
    return {s["symbol"]: (s["score"], (s.get("headlines") or [{}])[0].get("title", "")[:110])
            for s in d.get("stocks", []) if s.get("score", 0) >= 3}


def run(send: bool):
    from trading.research.multibagger_study import load_all
    from trading.execution.portfolio_b_preclose import tokens
    from trading.execution.daily_scanner import _create_api_client
    from trading.research.option_chain_snapshot import quote
    today = datetime.now().strftime("%Y-%m-%d")
    nw = news_plus(today)
    if not nw:
        print("no NEWS+ stocks"); return
    st = {k: v[v.date < today].set_index("date") for k, v in load_all().items() if k in nw}
    cl = _create_api_client()
    if not cl:
        print("Angel login failed"); return
    tok = tokens(list(st))
    q = {tok[str(r["symbolToken"])]: r for r in quote(cl, "NSE", list(tok))} if tok else {}
    rows, ok = [], []
    for s, (score, head) in nw.items():
        if s not in st or s not in q or not q[s].get("ltp"):
            continue
        d, r = st[s], q[s]
        y = d.iloc[-1]
        ltp, op = float(r["ltp"]), float(r["open"])
        hi52 = d.high.tail(252).max()
        t_trend = bool(y.close > y.sma50 and y.close > y.sma200)
        t_today = bool(ltp > op and ltp > y.close)
        near = y.close >= 0.9 * hi52
        volx = float(r.get("tradeVolume", 0)) / y.vol50
        t_vol = bool(volx >= 0.4)
        passed = t_trend and t_today and t_vol
        stop = float(r["low"])
        rows.append(dict(date=today, symbol=s, score=score, px_10=ltp, open=op, prev_close=float(y.close),
                         day_low=stop, trend=t_trend, today_up=t_today, near_high=bool(near), vol_ok=t_vol, vol_pace=round(volx, 2),
                         passed=passed, headline=head))
        if passed:
            ok.append(rows[-1])
    if not rows:
        return
    df = pd.DataFrame(rows)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
    print(df.drop(columns="headline").to_string(index=False))
    if ok and send:
        lines = [f"📰➕📈 News + Technical — రెండూ OK ({datetime.now():%d %b %H:%M})",
                 f"NEWS+ stocks {len(rows)} లో {len(ok)} technical check కూడా pass అయ్యాయి:"]
        for o in ok:
            risk = 100 * (1 - o["day_low"] / o["px_10"])
            lines.append(f"\n• {o['symbol']} ~₹{o['px_10']:.2f} (score {o['score']}) | stop ఈ రోజు low ₹{o['day_low']:.2f} ({risk:.1f}%)"
                         f"\n   ✅ trend ✅ today up ✅ volume {o['vol_pace']:.2f}x (50d avg)"
                         + (" | 📌 52w high దగ్గర (Portfolio B / Darvas లో కూడా ఉండొచ్చు)" if o['near_high'] else "")
                         + f"\n   {o['headline']}")
        lines.append("\nPaper / watch-list మాత్రమే — ఈ కలయిక ఇంకా test కాలేదు. నేను licensed advisor ని కాదు.")
        from trading.execution.telegram_notifier import send_telegram_message
        send_telegram_message("\n".join(lines))
    elif send:
        print("no stock passed both checks -> no Telegram")


def evaluate():
    from trading.research.multibagger_study import load_all
    t = pd.read_csv(LOG)
    st = load_all()
    out = []
    for r in t.itertuples():
        if r.symbol not in st:
            continue
        d = st[r.symbol].set_index("date")
        fut = d.loc[r.date:]
        if fut.empty:
            continue
        rec = dict(passed=r.passed, d0=(fut.close.iat[0] / r.px_10 - 1) * 100)
        for k in (5, 20):
            rec[f"d{k}"] = (fut.close.iat[k] / r.px_10 - 1) * 100 if len(fut) > k else np.nan
        out.append(rec)
    e = pd.DataFrame(out)
    print(e.groupby("passed").agg(n=("d0", "size"), same_day=("d0", "mean"), d5=("d5", "mean"), d20=("d20", "mean")).round(2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--telegram", action="store_true")
    ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()
    evaluate() if a.eval else run(a.telegram)
