"""Telegram alert when CCI(20) crosses ABOVE +100 / BELOW -100 (Stoch RSI alerts REMOVED 17 Dec 2026 at the user's request; stoch_rsi_k kept for the bot / labs) on MCX CRUDEOILM, GOLDM, NATGASMINI (5m and 15m).

Information only, not a validated buy/sell rule (requested by the user 15 Dec 2026).
Stoch RSI = 14-period RSI, 14-period stochastic of that RSI, %K = 3-candle average
(the same formula as trading/research/stochrsi_efi_adx_lab.ind).
A cross is: %K of the previous completed candle <= LEVEL and %K of the latest completed candle > LEVEL (LEVEL = 78 since 16 Dec 2026).
Only completed candles are used; each candle alerts once (state file survives restarts).

Runs as a loop during MCX hours (09:00-23:59), checking 20 s after every 5-minute boundary.
    python trading/execution/stochrsi_alerts.py            # loop, Telegram on
    python trading/execution/stochrsi_alerts.py --once     # one check now, print only
    python trading/execution/stochrsi_alerts.py --once --telegram --test   # send a sample message
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

NAMES = {"CRUDEOILM": "క్రూడ్ ఆయిల్", "GOLDM": "గోల్డ్", "NATGASMINI": "నేచురల్ గ్యాస్"}
TFS = {"5m": ("FIVE_MINUTE", 5, 6), "15m": ("FIFTEEN_MINUTE", 15, 15)}   # interval, minutes, days of history
LEVEL = 78.0            # user lowered 80 -> 78 on 16 Dec 2026 (chart data shows the cross ~1 candle earlier)
LOW_LEVEL = 20.0          # DOWN alert: %K crosses below 20
CCI_LEVEL = 90.0          # FAST THRUST (user, 16 Dec 2026 night): CCI crosses ABOVE +90 and was <= -80 within the
CCI_PRIOR = 80.0          # previous 3 candles; or crosses BELOW -90 and was >= +80 within the previous 3 candles.
CCI_LOOKBACK = 3          # (replaces the plain +-100 cross; backtest: trading/research/cci_thrust_mcx_lab.py)
STATE = ROOT / "data" / "paper_trades" / "stochrsi_alerts_state.json"
LOG = ROOT / "data" / "paper_trades" / "stochrsi_alerts.csv"
END_HHMM = (23, 59)

PV = {"CRUDEOILM": 10, "GOLDM": 10, "NATGASMINI": 250}     # Rs per point per lot


def levels(d: pd.DataFrame, name: str, tf: str, side: int) -> str:
    """Entry ~ next candle open (= this close), stop = 1 x ATR(14) of this timeframe, target = 1.5 x risk.
    Stop/target are a simple fixed plan, NOT backtested (the CCI backtest used a 4-candle time exit)."""
    h, l, c = d["high"], d["low"], d["close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = float(tr.ewm(alpha=1 / 14).mean().iat[-1])
    e = float(c.iat[-1])
    sl, tg = e - side * atr, e + side * 1.5 * atr
    pv = PV.get(name, 1)
    word = "BUY" if side > 0 else "SELL"
    extra = " | tested exit: 4 candles (~60 min)" if (name == "GOLDM" and tf == "15m" and side < 0) else ""
    return (f"\n   👉 {word} ~{e:.2f} (next candle open) | SL {sl:.2f} | Target {tg:.2f}"
            f"\n   1 lot: risk ~₹{atr * pv:,.0f}, target ~₹{1.5 * atr * pv:,.0f}{extra}")


def stoch_rsi_k(close: pd.Series) -> pd.Series:
    ch = close.diff()
    up = ch.clip(lower=0).ewm(alpha=1 / 14).mean()
    dn = (-ch.clip(upper=0)).ewm(alpha=1 / 14).mean()
    rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    lo, hi = rsi.rolling(14).min(), rsi.rolling(14).max()
    st = (rsi - lo) / (hi - lo).replace(0, np.nan)
    return 100 * st.rolling(3).mean()


def cci(d: pd.DataFrame, n: int = 20) -> pd.Series:
    """Commodity Channel Index: (typical price - SMA) / (0.015 x mean absolute deviation), standard TradingView CCI(20)."""
    tp = (d["high"] + d["low"] + d["close"]) / 3
    sma = tp.rolling(n).mean()
    mad = tp.rolling(n).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    return (tp - sma) / (0.015 * mad.replace(0, np.nan))


def front_month(scrips, name, today):
    m = []
    for x in scrips:
        if x.get("exch_seg") == "MCX" and x.get("instrumenttype") == "FUTCOM" and x.get("name") == name:
            e = datetime.strptime(x["expiry"], "%d%b%Y").date()
            if e > today + timedelta(days=3):
                m.append((e, x))
    return sorted(m, key=lambda t: t[0])[0][1] if m else None


def candles(client, token, interval, minutes, days):
    end = datetime.now()
    res = {}
    for attempt in range(4):
        res = client.get_candle_data("MCX", token, interval, (end - timedelta(days=days)).strftime("%Y-%m-%d 09:00"),
                                     end.strftime("%Y-%m-%d %H:%M"))
        if res.get("data"):
            break
        time.sleep(3 * (attempt + 1))
    d = pd.DataFrame(res.get("data") or [], columns=["datetime", "open", "high", "low", "close", "volume"])
    if d.empty:
        return d
    d["ts"] = pd.to_datetime(d["datetime"].astype(str).str[:19])
    d = d.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    return d[d["ts"] + pd.Timedelta(minutes=minutes) <= pd.Timestamp(end)].reset_index(drop=True)   # completed only


def silver_1h(client, scrips, state) -> list[str]:
    """SILVERM 1-hour fast CCI thrust (user approved 16 Dec 2026): alert + paper track (silver_cci_paper.py).
    1h candles = completed 15m candles grouped by clock hour, as in the backtest. Morning (09:00) candle ignored for alerts."""
    from trading.execution.silver_cci_paper import to_1h, update
    from trading.research.cci_thrust_mcx_lab import thrust
    fm = front_month(scrips, "SILVERM", datetime.now().date())
    if not fm:
        return []
    d15 = candles(client, str(fm["token"]), "FIFTEEN_MINUTE", 15, 20)
    time.sleep(1.2)
    if len(d15) < 120:
        print(f"SILVERM 15m: only {len(d15)} candles")
        return []
    d = to_1h(d15)
    out = []
    try:
        out += update(d, fm["symbol"])
    except Exception as e:
        print(f"silver cci paper error: {e}")
    c = cci(d)
    up, dn = thrust(c.values, CCI_LEVEL, CCI_PRIOR, CCI_LOOKBACK)
    last_ts = str(d["ts"].iat[-1])
    print(f"{datetime.now():%H:%M:%S} {fm['symbol']} 1h candle {last_ts[11:16]} close {d.close.iat[-1]} CCI {c.iat[-1]:.0f}")
    if d["ts"].iat[-1].date() != d["ts"].iat[-2].date():
        return out
    end_t = (d["ts"].iat[-1] + pd.Timedelta(hours=1)).strftime("%H:%M")
    for flag, side, key, emo, txt, ref in ((up[-1], 1, "SILVERM_1h_up", "🟠", f"-{CCI_PRIOR:.0f} నుండి +{CCI_LEVEL:.0f} పైకి",
                                            c.iloc[-1 - CCI_LOOKBACK:-1].min()),
                                           (dn[-1], -1, "SILVERM_1h_dn", "🔵", f"+{CCI_PRIOR:.0f} నుండి -{CCI_LEVEL:.0f} కిందకి",
                                            c.iloc[-1 - CCI_LOOKBACK:-1].max())):
        if flag and state.get(key) != last_ts:
            state[key] = last_ts
            out.append(rank_tag("SILVERM", "1h") + f"{emo} *సిల్వర్* ({fm['symbol']}) — *1h* CCI వేగంగా {txt} ({CCI_LOOKBACK} candles లోపు)\n"
                       f"   {end_t} candle close: {d.close.iat[-1]:,.0f} | CCI {ref:.0f} → {c.iat[-1]:.0f}"
                       f"\n   👉 {'BUY' if side > 0 else 'SELL'} ~{d.close.iat[-1]:,.0f} (next candle open) | tested exit: 2 గంటలు (2 hourly candles)")
            pd.DataFrame([dict(time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"), symbol=fm["symbol"],
                               tf="1h CCI THRUST " + ("UP" if side > 0 else "DOWN"), candle=last_ts, close=d.close.iat[-1],
                               k_prev=round(ref, 1), k=round(c.iat[-1], 1))]).to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
    return out


def rank_tag(name: str, tf: str) -> str:
    """Priority label (user 18 Dec 2026: rank by backtest; 1h signals work best on MCX)."""
    if tf == "1h":
        return "⭐ *ప్రధాన signal* (1h — backtest లో అన్ని quarters +)\n"
    if name == "GOLDM" and tf == "15m":
        return "🟡 *Watch* (gold 15m — backtest లో కొంచెం +, 2 గంటల hold)\n"
    return "ℹ️ _Info మాత్రమే (5m/15m crude/gas/gold 5m — backtest లో edge లేదు)_\n"


def check(client, scrips, state, tfs_due, send):
    from trading.execution.telegram_notifier import send_telegram_message
    msgs = []
    for name, te in NAMES.items():
        fm = front_month(scrips, name, datetime.now().date())
        if not fm:
            print(f"{name}: no contract")
            continue
        for tf in [x for x in tfs_due if x in TFS]:
            interval, minutes, days = TFS[tf]
            d = candles(client, str(fm["token"]), interval, minutes, days)
            time.sleep(1.2)
            if len(d) < 40:
                print(f"{name} {tf}: only {len(d)} candles")
                continue
            last_ts = str(d["ts"].iat[-1])
            key = f"{name}_{tf}"
            print(f"{datetime.now():%H:%M:%S} {fm['symbol']} {tf} candle {last_ts[11:16]} close {d.close.iat[-1]} CCI {cci(d).iat[-1]:.0f}")
            if name == "GOLDM" and tf == "15m":            # paper track of the gold CCI -100 short (17 Dec 2026)
                try:
                    from trading.execution.gold_cci_paper import update as gold_cci_update
                    msgs += gold_cci_update(d, fm["symbol"])
                except Exception as e:
                    print(f"gold cci paper error: {e}")
            c = cci(d)
            if d["ts"].iat[-1].date() != d["ts"].iat[-2].date():   # user 16 Dec 2026: ignore the morning (first) candle
                continue
            ck = key + "_cci"
            if c.iat[-2] <= CCI_LEVEL < c.iat[-1] and c.iloc[-1 - CCI_LOOKBACK:-1].min() <= -CCI_PRIOR and state.get(ck) != last_ts:
                state[ck] = last_ts
                end_t = (d["ts"].iat[-1] + pd.Timedelta(minutes=minutes)).strftime("%H:%M")
                msgs.append(rank_tag(name, tf) + f"🟠 *{te}* ({fm['symbol']}) — *{tf}* CCI వేగంగా -{CCI_PRIOR:.0f} నుండి +{CCI_LEVEL:.0f} పైకి ({CCI_LOOKBACK} candles లోపు)\n"
                            f"   {end_t} candle close: {d.close.iat[-1]:.2f} | CCI {c.iloc[-1 - CCI_LOOKBACK:-1].min():.0f} → {c.iat[-1]:.0f}" + levels(d, name, tf, +1))
                row = pd.DataFrame([dict(time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"), symbol=fm["symbol"], tf=tf + " CCI THRUST UP",
                                         candle=last_ts, close=d.close.iat[-1], k_prev=round(c.iat[-2], 1),
                                         k=round(c.iat[-1], 1))])
                row.to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
            cd = key + "_cci_dn"
            if c.iat[-2] >= -CCI_LEVEL > c.iat[-1] and c.iloc[-1 - CCI_LOOKBACK:-1].max() >= CCI_PRIOR and state.get(cd) != last_ts:
                state[cd] = last_ts
                end_t = (d["ts"].iat[-1] + pd.Timedelta(minutes=minutes)).strftime("%H:%M")
                msgs.append(rank_tag(name, tf) + f"🔵 *{te}* ({fm['symbol']}) — *{tf}* CCI వేగంగా +{CCI_PRIOR:.0f} నుండి -{CCI_LEVEL:.0f} కిందకి ({CCI_LOOKBACK} candles లోపు)\n"
                            f"   {end_t} candle close: {d.close.iat[-1]:.2f} | CCI {c.iloc[-1 - CCI_LOOKBACK:-1].max():.0f} → {c.iat[-1]:.0f}" + levels(d, name, tf, -1))
                row = pd.DataFrame([dict(time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"), symbol=fm["symbol"], tf=tf + " CCI THRUST DOWN",
                                         candle=last_ts, close=d.close.iat[-1], k_prev=round(c.iat[-2], 1),
                                         k=round(c.iat[-1], 1))])
                row.to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
    if "1h" in tfs_due:
        msgs += silver_1h(client, scrips, state)
    if msgs:
        msgs.sort(key=lambda m: 0 if m.startswith("⭐") else 1 if m.startswith("🟡") else 2)   # most useful first
        text = ("🔔 *MCX CCI అలర్ట్*\n\n" + "\n\n".join(msgs) +
                "\n\n👉 SL = 1 ATR, Target = 1.5 ATR (fixed plan, test చేయలేదు). సమాచారం మాత్రమే. కొత్త fast-CCI rule ఇంకా paper లో ఉంది. ఒంటరిగా buy/sell చేయకండి.")
        print(text)
        if send:
            send_telegram_message(text)
    return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--telegram", action="store_true", help="with --once: also send Telegram")
    ap.add_argument("--test", action="store_true", help="send a sample message to check Telegram")
    a = ap.parse_args()
    if a.test:
        from trading.execution.telegram_notifier import send_telegram_message
        ok = send_telegram_message("🔔 *MCX CCI అలర్ట్* — టెస్ట్ మెసేజ్\n\nక్రూడ్, గోల్డ్, నేచురల్ గ్యాస్ "
                                   "5m / 15m లో CCI +100 పైకి / -100 కిందకి క్రాస్ అయినప్పుడు ఇక్కడ మెసేజ్ వస్తుంది (09:00–23:59).")
        print("test sent:", ok)
        return
    from trading.execution.daily_scanner import _create_api_client
    client = _create_api_client()
    if not client:
        sys.exit("Angel One login failed")
    scrips = json.loads((ROOT / "scrip_master.json").read_text(encoding="utf-8"))
    STATE.parent.mkdir(parents=True, exist_ok=True)
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    if a.once:
        state = check(client, scrips, state, list(TFS) + ["1h"], a.telegram)
        STATE.write_text(json.dumps(state, indent=1), encoding="utf-8")
        return
    while True:
        now = datetime.now()
        if (now.hour, now.minute) >= END_HHMM or now.weekday() >= 5:
            print("MCX session over")
            break
        nxt = now.replace(second=20, microsecond=0) + timedelta(minutes=5 - now.minute % 5)
        if now.hour < 9:
            nxt = max(nxt, now.replace(hour=9, minute=5, second=20, microsecond=0))
        time.sleep(max(1.0, (nxt - datetime.now()).total_seconds()))
        due = ["5m"] + (["15m"] if nxt.minute % 15 == 0 else []) + (["1h"] if nxt.minute == 0 else [])
        try:
            state = check(client, scrips, state, due, True)
            STATE.write_text(json.dumps(state, indent=1), encoding="utf-8")
        except Exception as e:   # keep the loop alive through API hiccups
            print(f"{datetime.now():%H:%M:%S} error: {e}")
            try:
                client = _create_api_client() or client
            except Exception:
                pass


if __name__ == "__main__":
    main()
