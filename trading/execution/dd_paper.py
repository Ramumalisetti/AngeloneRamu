"""DD super-candle PAPER forward test (started 14 Dec 2026, review ~Mar 2027). NO real orders.

Research: trading/research/dd_supercandle_lab.py (base, 5m), dd_reverse_lab.py. NOT validated:
  CE side profitable only Dec25-Dec26; PE side beats random in 4/4 periods but net positive only Dec25-Dec26.

Rules (NIFTY index, 5-minute candles, same code as the backtest):
  CE : Supertrend(10,3) up AND RSI14 > 70 AND close > R1 (classic daily pivot) AND close > upper BB(20,2)
  PE : Supertrend down AND RSI14 < 30 AND close < S1 AND close < lower BB(20,2)
  Entry = next 5m candle open. Exit = first candle that closes against Supertrend -> next candle open, or 15:20 close.
  One trade at a time per direction run (no new entry until Supertrend flips).
Paper P&L (premium ~1% of spot, delta ~0.65): opt pts = 0.65 x index pts - 2.5 cost - 0.03/min theta; Rs = x 65 (1 lot).

Runs Mon-Fri 15:40 after the close: fetches the last ~15 days of NIFTY 5m candles, simulates today's trades exactly as
the backtest would, appends to data/paper_trades/dd_trades.csv, sends Telegram only when there was a trade.
Kill rule (per side): after 25 trades, average Rs/lot < 0 -> side marked STOP.

    python trading/execution/dd_paper.py [--telegram] [--dry] [--date YYYY-MM-DD]
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LOG = ROOT / "data" / "paper_trades" / "dd_trades.csv"
DELTA, COST, THETA, LOT = 0.65, 2.5, 0.03, 65
KILL_N = 25
T = lambda s: pd.Timestamp(s).time()


def fetch_5m(client, upto: datetime) -> pd.DataFrame:
    start = upto - timedelta(days=15)
    res = {}
    for attempt in range(5):
        res = client.get_candle_data("NSE", "99926000", "FIVE_MINUTE", start.strftime("%Y-%m-%d 09:15"), upto.strftime("%Y-%m-%d 15:30"))
        if res.get("data"):
            break
        time.sleep(6 * (attempt + 1))
    d = pd.DataFrame(res.get("data") or [], columns=["datetime", "open", "high", "low", "close", "volume"])
    if d.empty:
        return d
    d["dt"] = pd.to_datetime(d["datetime"].astype(str).str[:19])
    return d.drop_duplicates("dt").sort_values("dt").set_index("dt")[["open", "high", "low", "close"]].astype(float)


def simulate(m5: pd.DataFrame, day: pd.Timestamp) -> list[dict]:
    """Same logic as dd_supercandle_lab.run(5) base variant, restricted to trades entered on `day`."""
    import trading.research.dd_supercandle_lab as L   # loads history on import (indicator code reused verbatim)
    L.m = m5
    b = L.ind(5)
    Lg = (b.st_dir == 1) & (b.close > b.R1) & (b.rsi > 70) & (b.close > b.bbu)
    Sg = (b.st_dir == -1) & (b.close < b.S1) & (b.rsi < 30) & (b.close < b.bbl)
    sig = np.where(Lg, 1, np.where(Sg, -1, 0))
    out, busy_until = [], -1
    for i in np.flatnonzero(sig):
        if i <= busy_until or b.day.iat[i] != day:
            continue
        side = int(sig[i]); j = i + 1
        if j >= len(b) or b.day.iat[j] != day:
            continue
        e = b.open.iat[j]; k = j; xp = None; xt = None
        while k + 1 < len(b) and b.day.iat[k + 1] == day and b.dt.iat[k].time() < T("15:20"):
            if b.st_dir.iat[k] != side:
                xp, xt = b.open.iat[k + 1], b.dt.iat[k + 1]; break
            k += 1
        if xp is None:
            xp, xt = b.close.iat[k], b.dt.iat[k] + pd.Timedelta(minutes=5)
        pts = side * (xp - e); hold = (xt - b.dt.iat[j]).seconds / 60
        opt = DELTA * pts - COST - THETA * hold
        out.append(dict(date=str(day.date()), side="CE" if side == 1 else "PE", signal=b.dt.iat[i].strftime("%H:%M"),
                        entry_time=b.dt.iat[j].strftime("%H:%M"), entry=round(float(e), 2), exit_time=xt.strftime("%H:%M"),
                        exit=round(float(xp), 2), index_pts=round(float(pts), 2), hold_min=int(hold), opt_pts=round(float(opt), 2),
                        rs_lot=int(round(LOT * opt))))
        k2 = i + 1
        while k2 < len(b) and b.day.iat[k2] == day and b.st_dir.iat[k2] == side:
            k2 += 1
        busy_until = k2
    return out


def summary(log: pd.DataFrame) -> str:
    lines = []
    for s in ("CE", "PE"):
        x = log[log.side == s] if "side" in log.columns else log
        if x.empty:
            lines.append(f"{s}: ఇంకా trades లేవు"); continue
        avg = x.rs_lot.mean()
        status = "STOP (kill rule)" if len(x) >= KILL_N and avg < 0 else ("కొనసాగు" if len(x) >= KILL_N else f"{len(x)}/{KILL_N}")
        lines.append(f"{s}: {len(x)} trades, మొత్తం ₹{x.rs_lot.sum():,.0f}, సగటు ₹{avg:,.0f}/lot, win {100*(x.rs_lot>0).mean():.0f}% | {status}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--telegram", action="store_true")
    ap.add_argument("--dry", action="store_true", help="print only, do not save")
    ap.add_argument("--date", help="session date YYYY-MM-DD (default today)")
    a = ap.parse_args()
    day = pd.Timestamp(a.date) if a.date else pd.Timestamp(datetime.now().date())
    if day.weekday() >= 5:
        print("weekend"); return

    from trading.execution.daily_scanner import _create_api_client
    client = _create_api_client()
    if not client:
        sys.exit("Angel One login failed")
    m5 = fetch_5m(client, datetime.combine(day.date(), datetime.min.time()) + timedelta(hours=15, minutes=30))
    if m5.empty or (m5.index.normalize() == day).sum() < 70:
        print(f"{day.date()}: no/partial session data ({(m5.index.normalize() == day).sum() if not m5.empty else 0} bars) - holiday or not closed yet")
        return
    trades = simulate(m5, day)
    old = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame()
    if not old.empty:
        old = old[old.date != str(day.date())]          # re-run of the same day replaces it
    log = pd.concat([old, pd.DataFrame(trades)], ignore_index=True)
    print(f"{day.date()}: {len(trades)} paper trade(s)")
    for t in trades:
        print(t)
    print(summary(log))
    if a.dry:
        return
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(LOG, index=False)
    if trades and a.telegram:
        msg = [f"📒 DD paper test ({day.date()}) — real order కాదు"]
        for t in trades:
            msg.append(f"{t['side']} {t['entry_time']}→{t['exit_time']}: NIFTY {t['index_pts']:+.1f} pts → ₹{t['rs_lot']:+,}/lot")
        msg.append(summary(log))
        from trading.execution.telegram_notifier import send_telegram_message
        send_telegram_message("\n".join(msg))


if __name__ == "__main__":
    main()
