"""BANKNIFTY morning CCI + high-break PAPER tracker (user approved 18 Dec 2026). Never places orders.

Rule (morning_cci_break_lab.py, the one robust cell; NOT pre-registered -> paper only):
  1. 15m BANKNIFTY spot. CCI(20) of the 09:15 candle crosses ABOVE 0 (yesterday's last candle CCI <= 0 < 09:15 CCI).
  2. Buy-stop (CE side) at 09:15 HIGH x 1.002, valid on candles starting 09:30..14:00. Gap-through fills at the open.
  3. Exit 15:30 close (EOD). Also logged: STOP variant (exit if price falls to the 09:15 low).
  Cost per trade (futures proxy): 6 + 60/30 pts + 0.02% STT; Rs 30 per point (1 lot).
  Backtest 2016-2026: ~19 trades/yr, 56% win, +55 pts avg (IS +49 / OOS +70), ~Rs 31k/yr per lot, max DD -81k.
  An ATM CE moves ~0.5x the index and pays theta: expect roughly half or less.

Runs (Mon-Fri):  --morning  09:31  Telegram only on a signal day (trigger + stop levels).
                 --eod      15:35  compute the day exactly as the backtest, log CSV, Telegram result on a signal day.
                 --report   print the paper log summary.   --check  replay the backtest data through this code.
Log: data/paper_trades/banknifty_morning_cci.csv   Review ~Mar 2027.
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
from trading.execution.stochrsi_alerts import cci  # noqa: E402
from trading.research.morning_cci_break_lab import day_trade  # noqa: E402  (same engine as the backtest)

TOKEN = "99926009"
X = 0.002
FIXED, RS = 6.0 + 60 / 30, 30
LOG = ROOT / "data" / "paper_trades" / "banknifty_morning_cci.csv"


def fetch(client, days=20) -> pd.DataFrame:
    end = datetime.now()
    res = {}
    for attempt in range(4):
        res = client.get_candle_data("NSE", TOKEN, "FIFTEEN_MINUTE", (end - timedelta(days=days)).strftime("%Y-%m-%d 09:00"),
                                     end.strftime("%Y-%m-%d %H:%M"))
        if res.get("data"):
            break
        time.sleep(3 * (attempt + 1))
    d = pd.DataFrame(res.get("data") or [], columns=["datetime", "open", "high", "low", "close", "volume"])
    if d.empty:
        return d
    d["ts"] = pd.to_datetime(d["datetime"].astype(str).str[:19])
    d = d.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    d = d[d["ts"] + pd.Timedelta(minutes=15) <= pd.Timestamp(end)].reset_index(drop=True)   # completed candles only
    d["day"] = d.ts.dt.date
    return d


def signal(d: pd.DataFrame, day):
    """(is_signal, cci_prev, cci_915, high0, low0) for `day`; None if the 09:15 candle is missing."""
    d = d.copy()
    d["cci"] = cci(d).values
    idx = np.flatnonzero(d.day.values == day)
    if len(idx) == 0 or idx[0] == 0 or d.ts.iat[idx[0]].strftime("%H:%M") != "09:15":
        return None
    i = idx[0]
    cp, c0 = d.cci.iat[i - 1], d.cci.iat[i]
    return bool(cp <= 0 < c0), cp, c0, d.high.iat[i], d.low.iat[i]


def evaluate(d: pd.DataFrame, day) -> dict | None:
    s = signal(d, day)
    if s is None or not s[0]:
        return None
    g = d[d.day == day].reset_index(drop=True)
    rec = dict(date=str(day), cci_prev=round(s[1], 1), cci_915=round(s[2], 1), high0=s[3], low0=s[4],
               trigger=round(s[3] * (1 + X), 2), filled=False)
    r = day_trade(g, 1, X, "EOD")
    if r:
        px, ex, j = r
        net = ex - px - FIXED - 0.0002 * px
        rec.update(filled=True, entry_time=g.ts.iat[j].strftime("%H:%M"), entry=round(px, 2), exit=round(ex, 2),
                   net_pts=round(net, 1), net_rs=round(net * RS))
        r2 = day_trade(g, 1, X, "STOP")
        px2, ex2, _ = r2
        net2 = ex2 - px2 - FIXED - 0.0002 * px2
        rec.update(stop_exit=round(ex2, 2), stop_net_pts=round(net2, 1), stop_net_rs=round(net2 * RS))
    return rec


def send(text: str, telegram: bool):
    print(text)
    if telegram:
        from trading.execution.telegram_notifier import send_telegram_message
        send_telegram_message(text)


def client():
    from trading.execution.daily_scanner import _create_api_client
    return _create_api_client()


def morning(telegram: bool):
    d = fetch(client(), 20)
    today = datetime.now().date()
    s = signal(d, today) if not d.empty else None
    if s is None:
        print(f"{today}: no 09:15 candle yet / holiday")
        return
    if not s[0]:
        print(f"{today}: no signal (CCI {s[1]:.0f} -> {s[2]:.0f})")
        return
    send(f"📝 BANKNIFTY ఉదయం CCI paper signal ({today})\n"
         f"9:15 candle లో CCI {s[1]:.0f} → {s[2]:.0f} (0 పైకి cross)\n"
         f"BankNifty {s[3] * (1 + X):,.0f} పైకి వెళ్తే (9:15 high {s[3]:,.0f} + 0.2%) CE paper entry, 2:00 వరకు మాత్రమే\n"
         f"Exit 3:30 | stop వెర్షన్: {s[4]:,.0f} (9:15 low)\n"
         f"Paper మాత్రమే — test దశ, real trade కాదు.", telegram)


def eod(telegram: bool):
    if datetime.now().strftime("%H:%M") < "15:31":
        print("eod runs only after 15:30 (day not complete)")
        return
    d = fetch(client(), 20)
    today = datetime.now().date()
    rec = evaluate(d, today) if not d.empty else None
    if rec is None:
        print(f"{today}: no signal day")
        return
    LOG.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame()
    if len(old) and str(today) in old.date.astype(str).values:
        print("already logged")
        return
    pd.concat([old, pd.DataFrame([rec])], ignore_index=True).to_csv(LOG, index=False)
    log = pd.read_csv(LOG)
    f = log[log.filled]
    if rec["filled"]:
        body = (f"Entry {rec['entry_time']} @ {rec['entry']:,.0f} → 3:30 {rec['exit']:,.0f}\n"
                f"ఈ రోజు: {rec['net_pts']:+.0f} pts = ₹{rec['net_rs']:+,} (1 lot futures లెక్క) | stop వెర్షన్ ₹{rec['stop_net_rs']:+,}")
    else:
        body = f"Trigger {rec['trigger']:,.0f} 2:00 లోపు రాలేదు — trade లేదు."
    send(f"📝 BANKNIFTY ఉదయం CCI paper ఫలితం ({today})\n{body}\n"
         f"మొత్తం: {len(f)} trades | గెలుపు {(f.net_pts > 0).mean() * 100 if len(f) else 0:.0f}% | ₹{f.net_rs.sum() if len(f) else 0:+,.0f}\n"
         f"CE లో సుమారు సగం లేదా తక్కువ వస్తుంది.", telegram)


def report():
    if not LOG.exists():
        print("no log yet")
        return
    log = pd.read_csv(LOG)
    print(log.to_string(index=False))
    f = log[log.filled]
    print(f"\nsignal days {len(log)} | trades {len(f)} | win {(f.net_pts > 0).mean() * 100 if len(f) else 0:.0f}% | "
          f"EOD Rs {f.net_rs.sum():+,.0f} | STOP Rs {f.stop_net_rs.sum():+,.0f}")


def check():
    """Replay the backtest file through this code: must match morning_cci_break_lab (BANKNIFTY CE CROSS0 0.2% EOD)."""
    d = pd.read_csv(ROOT / "data" / "index_intraday" / "BANKNIFTY_15m.csv")
    d["ts"] = pd.to_datetime(d["datetime"].astype(str).str[:19])
    d = d.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    d["day"] = d.ts.dt.date
    recs = []
    days = sorted(d.day.unique())
    for k, day in enumerate(days[1:], 1):
        lo = max(0, np.flatnonzero(d.day.values == days[max(0, k - 20)])[0])
        sub = d.iloc[lo:np.flatnonzero(d.day.values == day)[-1] + 1]     # ~20-day window, like the live fetch
        r = evaluate(sub.reset_index(drop=True), day)
        if r and r["filled"]:
            recs.append(r)
    t = pd.DataFrame(recs)
    print(f"trades {len(t)} | avg {t.net_pts.mean():.1f} pts | win {(t.net_pts > 0).mean() * 100:.0f}%  (lab: 206 trades, +55.4, 56%)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--morning", action="store_true")
    ap.add_argument("--eod", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--telegram", action="store_true")
    a = ap.parse_args()
    if a.morning:
        morning(a.telegram)
    elif a.eod:
        eod(a.telegram)
    elif a.check:
        check()
    else:
        report()
