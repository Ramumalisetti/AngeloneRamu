#!/usr/bin/env python3
"""
NSE F&O 5m base-breakout scanner (Angel One SmartAPI data) -> Telegram alerts.

Setup:
    pip install smartapi-python pyotp pandas requests

Env vars (never hardcode secrets):
    ANGEL_API_KEY, ANGEL_CLIENT_CODE, ANGEL_PIN, ANGEL_TOTP_SECRET
    TG_TOKEN, TG_CHAT_ID            (optional; without them alerts print to console)

Run:
    python base_breakout_live.py --test --limit 5   # diagnostics on 5 stocks, any time
    python base_breakout_live.py --once             # single scan, last completed bar
    python base_breakout_live.py                    # live loop 09:20-15:15 IST, every 5m

Logic (5m bars, last COMPLETED bar = signal bar):
    base      : previous BASE_BARS bars, range <= BASE_RANGE_ATR * ATR14
    LONG      : close > base high, > VWAP, > EMA9, bullish body >= 60% of range,
                vol >= VOL_MULT x avg(prev 20), day chg >= MIN_CHG%, not extended
    SHORT     : mirror
    SL        : base opposite end, capped at SL_ATR * ATR
    Targets   : 1R / 2R
    Rank      : vol multiple x |day chg|
"""
import os
import sys
import json
import time
import argparse
import logging
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import requests

IST = ZoneInfo("Asia/Kolkata")

# ---------------- tunables ----------------
BASE_BARS = 20          # 20 x 5m = 100 min base
BASE_RANGE_ATR = 6.0    # base range <= 6 x ATR14 (tight-ish)
VOL_MULT = 3.0
BODY_MIN = 0.60
MIN_CHG = 1.0           # % vs previous close
EXT_MAX = 2.5           # max % distance from VWAP at signal (anti-chase)
SL_ATR = 2.5
REQ_SLEEP = 0.4         # Angel historical API ~3 req/s; stay under
SCRIP_URL = "https://margincalculator.angelbroking.com/OpenAPI_Files/files/OpenAPIScripMaster.json"
SCRIP_CACHE = "scrip_master.json"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("scanner")


# ---------------- login / universe ----------------
def login():
    import pyotp
    from SmartApi import SmartConnect
    api = SmartConnect(api_key=os.environ["ANGEL_API_KEY"])
    d = api.generateSession(
        os.environ["ANGEL_CLIENT_CODE"],
        os.environ["ANGEL_PIN"],
        pyotp.TOTP(os.environ["ANGEL_TOTP_SECRET"]).now(),
    )
    if not d or not d.get("status"):
        raise RuntimeError(f"Angel login failed: {d}")
    log.info("Angel One login OK")
    return api


def load_universe():
    """F&O stocks = names having FUTSTK in NFO; map to NSE cash -EQ tokens."""
    fresh = os.path.exists(SCRIP_CACHE) and time.time() - os.path.getmtime(SCRIP_CACHE) < 86400
    if not fresh:
        log.info("Downloading scrip master...")
        r = requests.get(SCRIP_URL, timeout=60)
        r.raise_for_status()
        with open(SCRIP_CACHE, "w") as f:
            f.write(r.text)
    df = pd.DataFrame(json.load(open(SCRIP_CACHE)))
    names = set(df[(df.exch_seg == "NFO") & (df.instrumenttype == "FUTSTK")]["name"])
    eq = df[(df.exch_seg == "NSE") & (df.symbol.str.endswith("-EQ")) & (df.name.isin(names))]
    eq = eq.drop_duplicates("name")[["name", "symbol", "token"]].reset_index(drop=True)
    log.info("Universe: %d F&O stocks", len(eq))
    return eq


# ---------------- data / indicators ----------------
def fetch_5m(api, token, days=5):
    now = datetime.now(IST)
    params = {
        "exchange": "NSE",
        "symboltoken": str(token),
        "interval": "FIVE_MINUTE",
        "fromdate": (now - timedelta(days=days)).strftime("%Y-%m-%d 09:15"),
        "todate": now.strftime("%Y-%m-%d %H:%M"),
    }
    r = api.getCandleData(params)
    if not r or not r.get("status") or not r.get("data"):
        return None
    df = pd.DataFrame(r["data"], columns=["ts", "o", "h", "l", "c", "v"])
    ts = pd.to_datetime(df["ts"])
    df["ts"] = ts.dt.tz_localize(IST) if ts.dt.tz is None else ts.dt.tz_convert(IST)
    df = df[df.ts + pd.Timedelta(minutes=5) <= now]          # drop in-progress bar
    return df.reset_index(drop=True) if len(df) else None


def add_indicators(df):
    df["date"] = df.ts.dt.date
    tp = (df.h + df.l + df.c) / 3
    df["vwap"] = (tp * df.v).groupby(df.date).cumsum() / df.v.groupby(df.date).cumsum()
    df["ema9"] = df.c.ewm(span=9, adjust=False).mean()
    pc = df.c.shift()
    tr = pd.concat([df.h - df.l, (df.h - pc).abs(), (df.l - pc).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    return df


def check(df):
    """Returns (signal_or_None, diagnostics dict)."""
    if df is None or len(df) < BASE_BARS + 16:
        return None, {"why": "not enough bars"}
    df = add_indicators(df)
    sig = df.iloc[-1]
    today = sig.date
    prev = df[df.date < today]
    if prev.empty or sig.date != datetime.now(IST).date():
        return None, {"why": "no prev day / stale"}
    pclose = prev.c.iloc[-1]
    base = df.iloc[-1 - BASE_BARS:-1]
    bh, bl = base.h.max(), base.l.min()
    avgv = df.v.iloc[-21:-1].mean()
    volx = sig.v / avgv if avgv > 0 else 0
    rng = sig.h - sig.l
    body = abs(sig.c - sig.o) / rng if rng > 0 else 0
    chg = (sig.c / pclose - 1) * 100
    ext = (sig.c - sig.vwap) / sig.vwap * 100
    tight = (bh - bl) <= BASE_RANGE_ATR * sig.atr
    diag = dict(volx=round(volx, 1), chg=round(chg, 2), body=round(body, 2),
                ext=round(ext, 2), tight=bool(tight), close=sig.c, base_h=bh, base_l=bl)

    common = tight and volx >= VOL_MULT and body >= BODY_MIN
    side = None
    if (common and sig.c > bh and sig.c > sig.vwap and sig.c > sig.ema9
            and sig.c > sig.o and chg >= MIN_CHG and ext <= EXT_MAX):
        side = "LONG"
        sl = max(bl, sig.c - SL_ATR * sig.atr)
        risk = sig.c - sl
        t1, t2 = sig.c + risk, sig.c + 2 * risk
    elif (common and sig.c < bl and sig.c < sig.vwap and sig.c < sig.ema9
            and sig.c < sig.o and chg <= -MIN_CHG and ext >= -EXT_MAX):
        side = "SHORT"
        sl = min(bh, sig.c + SL_ATR * sig.atr)
        risk = sl - sig.c
        t1, t2 = sig.c - risk, sig.c - 2 * risk
    if not side or risk <= 0:
        return None, diag
    return dict(side=side, ts=sig.ts, entry=round(sig.c, 2), sl=round(sl, 2),
                t1=round(t1, 2), t2=round(t2, 2), score=round(volx * abs(chg), 1),
                **{k: diag[k] for k in ("volx", "chg", "ext")}), diag


# ---------------- alerts ----------------
def send_tg(text):
    tok, chat = os.getenv("TG_TOKEN"), os.getenv("TG_CHAT_ID")
    if not tok or not chat:
        print(text, "\n")
        return
    try:
        requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                      data={"chat_id": chat, "text": text}, timeout=15)
    except Exception as e:
        log.error("Telegram failed: %s", e)


def fmt(sym, s):
    return (f"{'🟢' if s['side']=='LONG' else '🔴'} {sym} {s['side']} | {s['ts']:%H:%M} bar\n"
            f"Entry ~{s['entry']}  SL {s['sl']}\n"
            f"T1 {s['t1']}  T2 {s['t2']}\n"
            f"Vol {s['volx']}x | Chg {s['chg']}% | VWAP ext {s['ext']}% | Score {s['score']}")


# ---------------- scan ----------------
ALERTED = set()


def scan(api, uni, test=False):
    hits, fails = [], 0
    for _, row in uni.iterrows():
        try:
            df = fetch_5m(api, row.token)
            time.sleep(REQ_SLEEP)
        except Exception as e:
            fails += 1
            log.warning("%s fetch error: %s", row["name"], e)
            time.sleep(2)
            if fails >= 10:
                raise RuntimeError("too many fetch errors, re-login")
            continue
        sig, diag = check(df)
        if test:
            print(row["name"], "SIGNAL" if sig else "-", diag)
        if sig:
            key = (row["name"], sig["ts"])
            if key not in ALERTED:
                ALERTED.add(key)
                hits.append((row["name"], sig))
    hits.sort(key=lambda x: x[1]["score"], reverse=True)
    for sym, s in hits:
        send_tg(fmt(sym, s))
        # --- hook for auto-trade (Kite Connect Personal API) goes here ---
    log.info("Scan done: %d signals", len(hits))


def sleep_to_next_bar():
    n = datetime.now(IST)
    nxt = n.replace(second=8, microsecond=0) + timedelta(minutes=5 - n.minute % 5)
    time.sleep(max(1, (nxt - datetime.now(IST)).total_seconds()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--test", action="store_true", help="print diagnostics per stock")
    ap.add_argument("--limit", type=int, default=0, help="only first N stocks")
    a = ap.parse_args()

    api = login()
    uni = load_universe()
    if a.limit:
        uni = uni.head(a.limit)

    if a.once or a.test:
        scan(api, uni, test=a.test)
        return

    while True:
        n = datetime.now(IST)
        if n.weekday() >= 5 or n.time() > datetime.strptime("15:30", "%H:%M").time():
            log.info("Market closed, exiting")
            break
        if n.time() >= datetime.strptime("09:20", "%H:%M").time() and \
           n.time() <= datetime.strptime("15:15", "%H:%M").time():
            try:
                scan(api, uni)
            except Exception as e:
                log.error("scan error: %s; re-login", e)
                try:
                    api = login()
                except Exception as e2:
                    log.error("re-login failed: %s", e2)
        sleep_to_next_bar()


if __name__ == "__main__":
    main()
