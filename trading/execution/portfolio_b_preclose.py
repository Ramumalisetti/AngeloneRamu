"""Portfolio B pre-close alert (~15:15 IST): buy today, not at tomorrow's open.

Why: after Portfolio B signals (FIRST 52w-high cross + accumulation cluster) the next open gapped up on
average +0.62% (2015-20) / +0.72% (2021-26), higher 67% of the time. A 15:15 check on 5-minute data
(Nifty 50, Jun 2025-Dec 2026) agreed with the final close 83% of the time (and caught 89% of final signals).

How: at ~15:14 take live quotes for the stocks that COULD signal today (near their 52w high, no new high
for 120 sessions, an accumulation day in the last 9 sessions), add today's partial bar (volume scaled up
by the typical 91.6% of the day done by 15:15), and recompute the exact Portfolio B rule and position size.
Telegram is sent only when there is a buy. If the 15:45 report does not show the stock as BOUGHT (the signal
failed at the close, ~1 in 6), sell it at the next morning's open.

Usage:
  python trading/execution/portfolio_b_preclose.py            # waits until 15:14, prints
  python trading/execution/portfolio_b_preclose.py --telegram
  python trading/execution/portfolio_b_preclose.py --now      # no waiting (testing)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.execution import model_portfolio as mp

IST = ZoneInfo("Asia/Kolkata")
VOL_FRAC_1515 = 0.916
CHECK_AT = dtime(15, 14)


def f52_today(d: pd.DataFrame) -> tuple[bool, float]:
    """Exact Portfolio B rule on the last row (today's partial bar). Returns (signal, vol_x)."""
    c, v, h, l = d["close"], d["volume"], d["high"], d["low"]
    sma50, vol50 = c.rolling(50).mean(), v.rolling(50).mean()
    clv = ((c - l) / (h - l).replace(0, np.nan)).fillna(0.5)
    acc_raw = (v >= 2 * vol50) & (c / c.shift(1) - 1 >= 0.01) & (clv >= 0.75)
    c10 = acc_raw.astype(int).rolling(10).sum()
    clu = (c10 >= 2) & (c10.shift(1) < 2) & acc_raw & (c > sma50)
    hh = h.rolling(252).max().shift(1)
    nh = (c > hh).astype(float)
    first = (nh == 1) & (nh.shift(1).rolling(120).max() == 0) & hh.notna()
    sig = first & clu.astype(int).rolling(10, min_periods=1).max().astype(bool)
    return bool(sig.iat[-1]), float(v.iat[-1] / vol50.iat[-1])


def candidates(m: mp.Market, held: set) -> list[str]:
    out = []
    for sym, a in m.stocks.items():
        if sym in held or len(a) < 260:
            continue
        c, h, v = a["close"], a["high"], a["volume"]
        hh_today = h.iloc[-252:].max()
        nh = (c > h.rolling(252).max().shift(1)).astype(float)
        if nh.iloc[-120:].max() > 0 or c.iat[-1] < 0.85 * hh_today:
            continue
        vol50 = v.rolling(50).mean()
        rng = (a["high"] - a["low"]).replace(0, np.nan)
        clv = ((c - a["low"]) / rng).fillna(0.5)
        acc = (v >= 2 * vol50) & (c / c.shift(1) - 1 >= 0.01) & (clv >= 0.75)
        if acc.iloc[-9:].sum() >= 1:
            out.append(sym)
    return out


def tokens(symbols: list[str]) -> dict:
    s = json.loads((PROJECT_ROOT / "scrip_master.json").read_text(encoding="utf-8"))
    want = {f"{x}-EQ": x for x in symbols}
    return {r["token"]: want[r["symbol"]] for r in s if r.get("exch_seg") == "NSE" and r.get("symbol") in want}


def build(wait: bool = True) -> str | None:
    state = mp.load_state(mp.DIR_B / "state.json")
    if not state:
        return None
    m = mp.Market(mp.N500_DIR)
    today = pd.Timestamp(datetime.now(IST).date())
    for sym in list(m.stocks):                               # drop a partial row for today if present
        if m.stocks[sym].index[-1] >= today:
            m.stocks[sym] = m.stocks[sym][m.stocks[sym].index < today]
    held = {p["symbol"] for p in state["positions"]}
    cands = candidates(m, held)
    if wait:
        now = datetime.now(IST)
        target = datetime.combine(now.date(), CHECK_AT, IST)
        if now < target:
            time.sleep((target - now).total_seconds())
    from trading.execution.daily_scanner import _create_api_client
    from trading.research.option_chain_snapshot import quote
    client = _create_api_client()
    if not client:
        return "⚠️ Portfolio B 3:15 check: Angel One login కాలేదు — ఈ రోజు check జరగలేదు."
    tok = tokens(cands)
    q = quote(client, "NSE", list(tok)) if tok else []
    eq = state["history"][-1]["equity"] if state.get("history") else state["cash"]
    stock_pos = state["positions"]
    open_cnt = len(stock_pos)
    exposure = sum(p["qty"] * p.get("last_px", p["entry_px"]) for p in stock_pos)
    cash = state["cash"]
    sigs, near = [], []
    for r in q:
        sym = tok.get(str(r.get("symbolToken")))
        if not sym or not r.get("ltp"):
            continue
        a = m.stocks[sym]
        bar = pd.DataFrame({"open": [float(r["open"])], "high": [float(r["high"])], "low": [float(r["low"])],
                            "close": [float(r["ltp"])], "volume": [float(r.get("tradeVolume", 0)) / VOL_FRAC_1515]},
                           index=[today])
        d = pd.concat([a[["open", "high", "low", "close", "volume"]], bar])
        near.append((100 * (float(r["ltp"]) / a["high"].iloc[-252:].max() - 1), sym))
        ok, vx = f52_today(d)
        if ok:
            stop = float(min(d["low"].iloc[-3:].min(), d["low"].iat[-1]) - 0.5 * a["atr"].iat[-1])
            sigs.append((-vx, sym, float(r["ltp"]), stop))
    sigs.sort()
    L = []
    for _, sym, px, stop in sigs:
        if open_cnt >= mp.MAX_STOCKS or px <= stop:
            continue
        qty = math.floor(min(mp.RISK_PER_TRADE * eq / (px - stop), mp.MAX_POS_FRAC * eq / px))
        qty = min(qty, math.floor(max(eq - exposure, 0) / px), math.floor(cash / px))
        if qty < 1 or qty * px < mp.MIN_POS_FRAC * eq:
            continue
        L.append(f"👉 ఇప్పుడే కొనండి (3:25 లోపు): {sym} {qty} shares @ ~₹{px:,.2f}\n"
                 f"   Stop ₹{stop:,.2f} (గరిష్ఠ నష్టం ~₹{qty * (px - stop):,.0f}) | "
                 f"అమ్మడం: close 50-DMA కిందకి వెళ్ళినప్పుడు")
        open_cnt += 1
        exposure += qty * px
        cash -= qty * px
    head = (f"📈 Portfolio B — 3:15 check ({today:%d %b})\n"
            f"   Nifty 500 లో {len(m.stocks)} stocks అన్నీ చూశాను → {len(cands)} మాత్రమే rule కి దగ్గరగా ఉన్నాయి "
            f"(మొదటిసారి 52-week high కి దగ్గర + పెద్ద కొనుగోలు రోజు)")
    if near:
        near.sort(reverse=True)
        head += "\n   52-week high కి దూరం: " + ", ".join(f"{s_} {x:+.1f}%" for x, s_ in near[:8])
    if not L:
        return head + "\n👉 ఈ రోజు కొనుగోలు లేదు (ఏదీ 52-week high దాటలేదు / rule పూర్తి కాలేదు). ఏమీ చేయక్కర్లేదు."
    return "\n".join([head, *L,
                      "   సాయంత్రం Portfolio B message లో ఈ stock 'మీ దగ్గర ఉన్న stocks' లో రాకపోతే, "
                      "రేపు open లో అమ్మండి (6 లో 1 సారి close కి సిగ్నల్ పోతుంది).",
                      "   Paper మాత్రమే — సలహా కాదు."])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--telegram", action="store_true")
    ap.add_argument("--now", action="store_true", help="do not wait for 15:14")
    args = ap.parse_args()
    if datetime.now(IST).weekday() >= 5 and not args.now:
        print("weekend — nothing to do"); return
    text = build(wait=not args.now)
    if text:
        print(text)
        if args.telegram:
            from trading.execution.telegram_notifier import send_telegram_message
            send_telegram_message("```\n" + text + "\n```")


if __name__ == "__main__":
    main()
