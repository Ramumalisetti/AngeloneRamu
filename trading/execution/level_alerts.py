"""Intraday Level Sheet + live level-cross alerts (NIFTY, BANKNIFTY) -> Telegram.

At start (run it at ~09:31 IST, after the opening range is complete):
  levels per index: opening range high/low (09:15-09:30), previous day high/low/close,
  classic pivot / R1 / S1, nearest option OI walls (call wall above, put wall below, from
  option_chain_snapshot.py), daily ATR(14). The sheet is sent to Telegram once.
Then until 15:30: polls the index LTP every 30 s and sends an alert the moment price crosses a level.
  Anti-spam: a level re-arms only after price moves 0.15% away from it AND 10 minutes pass;
  max 3 alerts per level per day.

These are LEVELS, not predictions. In this repo's tests a breakout's direction was close to a coin
flip (13,142 stock breakouts; NIFTY ORB lost money). The one intraday rule that tested positive is
BANKNIFTY ORB + 7-agent: a 5-minute CLOSE above the opening-range high (09:30-11:30), stop at the
range midpoint, target 2R, breakeven at 0.8R, exit by 15:15. Alerts mention it where it applies.

Usage:
  python trading/execution/level_alerts.py            # run the day (sheet + live alerts)
  python trading/execution/level_alerts.py --sheet    # print/send the sheet once and exit
  python trading/execution/level_alerts.py --no-telegram
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, time as dtime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.execution.daily_scanner import _create_api_client

IST = ZoneInfo("Asia/Kolkata")
INDEXES = {"NIFTY": ("NSE", "99926000"), "BANKNIFTY": ("NSE", "99926009")}
POLL_SEC = 30
REARM_PCT = 0.0015
REARM_MIN = 10
MAX_ALERTS_PER_LEVEL = 3
LOG = PROJECT_ROOT / "logs" / "level_alerts.log"


def log(msg: str):
    line = f"[{datetime.now(IST):%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def candles(client, exch, tok, interval, start, end) -> pd.DataFrame:
    for attempt in range(4):
        r = client.get_candle_data(exch, tok, interval, start.strftime("%Y-%m-%d %H:%M"), end.strftime("%Y-%m-%d %H:%M"))
        if r.get("rate_limited"):
            time.sleep(3 * (attempt + 1)); continue
        break
    d = pd.DataFrame(r.get("data") or [], columns=["ts", "open", "high", "low", "close", "volume"])
    if not d.empty:
        d["ts"] = pd.to_datetime(d["ts"])
        if d["ts"].dt.tz is not None:
            d["ts"] = d["ts"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    return d


def build_levels(client, name: str, today: datetime) -> dict:
    exch, tok = INDEXES[name]
    daily = candles(client, exch, tok, "ONE_DAY", today - timedelta(days=40), today)
    daily = daily[daily["ts"].dt.date < today.date()]
    prev = daily.iloc[-1]
    tr = pd.concat([daily["high"] - daily["low"], (daily["high"] - daily["close"].shift()).abs(),
                    (daily["low"] - daily["close"].shift()).abs()], axis=1).max(axis=1)
    atr = float(tr.tail(14).mean())
    p = (prev["high"] + prev["low"] + prev["close"]) / 3
    lv = {"PDH (prev high)": prev["high"], "PDL (prev low)": prev["low"], "PDC (prev close)": prev["close"],
          "Pivot": p, "R1": 2 * p - prev["low"], "S1": 2 * p - prev["high"]}
    time.sleep(0.7)
    intr = candles(client, exch, tok, "FIVE_MINUTE", today.replace(hour=9, minute=15, second=0, microsecond=0), today)
    orb = intr[intr["ts"].dt.time < dtime(9, 30)] if not intr.empty else intr
    if len(orb):
        lv["ORB high"] = float(orb["high"].max())
        lv["ORB low"] = float(orb["low"].min())
    walls = {}
    try:
        from trading.research.option_chain_snapshot import snapshot
        s = snapshot(client, name, 0, 15)
        if s.get("call_walls_resistance"):
            walls["call_wall"] = s["call_walls_resistance"][0][0]
            lv["Call OI wall"] = float(walls["call_wall"])
        if s.get("put_walls_support"):
            walls["put_wall"] = s["put_walls_support"][0][0]
            lv["Put OI wall"] = float(walls["put_wall"])
        walls["pcr"] = s.get("pcr_oi")
        walls["max_pain"] = s.get("max_pain")
    except Exception as e:
        log(f"{name}: option chain unavailable ({str(e)[:80]})")
    prev_move = (prev["close"] / daily["close"].iloc[-2] - 1) * 100 if len(daily) >= 2 else None
    return {"name": name, "levels": {k: round(float(v), 1) for k, v in lv.items()}, "atr": round(atr, 1),
            "prev_move_pct": round(prev_move, 2) if prev_move is not None else None, **walls}


def sheet_text(sheets: list) -> str:
    L = [f"INTRADAY LEVEL SHEET {datetime.now(IST):%d %b %H:%M} — levels, not predictions"]
    for s in sheets:
        L.append("")
        extra = f" | PCR {s.get('pcr')} | max pain {s.get('max_pain')}" if s.get("pcr") is not None else ""
        L.append(f"{s['name']} (daily ATR {s['atr']}){extra}")
        for k, v in sorted(s["levels"].items(), key=lambda kv: -kv[1]):
            L.append(f"  {v:>10,.1f}  {k}")
        if s["name"] == "BANKNIFTY" and "ORB high" in s["levels"]:
            hi, lo = s["levels"]["ORB high"], s["levels"]["ORB low"]
            mid = (hi + lo) / 2
            L.append(f"  Tested rule (paper): 5-min CLOSE above {hi:,.1f} before 11:30 -> stop {mid:,.1f} (range mid), "
                     f"target 2R, breakeven at 0.8R, exit by 15:15")
    L.append("\nAlerts follow when price crosses a level. Breakout direction tested ~50/50; size small, stop first.")
    return "\n".join(L)


LEVEL_TE = {"PDH (prev high)": "నిన్నటి high", "PDL (prev low)": "నిన్నటి low", "PDC (prev close)": "నిన్నటి close",
            "Pivot": "Pivot", "R1": "R1 (పైన అడ్డు)", "S1": "S1 (కింద మద్దతు)",
            "ORB high": "9:15–9:30 high", "ORB low": "9:15–9:30 low",
            "Call OI wall": "Call OI గోడ (పైన అడ్డు)", "Put OI wall": "Put OI గోడ (కింద మద్దతు)"}


def sheet_text_te(sheets: list) -> str:
    """Telugu level sheet for Telegram (the English sheet_text still goes to the log / dashboard)."""
    L = [f"📍 ఈ రోజు Levels — {datetime.now(IST):%d %b %H:%M}",
         "ఇవి గుర్తులు మాత్రమే, buy/sell సిగ్నల్స్ కాదు"]
    for s in sheets:
        L.append("")
        extra = f" | PCR {s.get('pcr')}" if s.get("pcr") is not None else ""
        L.append(f"{s['name']} (సగటు రోజు కదలిక {s['atr']:,.0f} pts){extra}")
        for k, v in sorted(s["levels"].items(), key=lambda kv: -kv[1]):
            L.append(f"  {v:>10,.1f}  {LEVEL_TE.get(k, k)}")
    L.append("\nLevel దాటితే alert వస్తుంది. దాటిన తర్వాత దిశ test లో 50/50 — దాని మీద trade చేయకండి.")
    return "\n".join(L)


def condor_te(ic: dict) -> list:
    """Iron-condor legs from spread_legs.build() in Telugu."""
    L = []
    for r in ic["legs"]:
        verb = "అమ్మండి" if r["action"].upper().startswith("SELL") else "కొనండి"
        L.append(f"   {verb}: {r['strike']:.0f} {r['type']} ({r['expiry']}) — ధర {r['ltp']:.2f}")
    p = ic.get("realistic") or ic.get("ltp_based")
    if p:
        mp = f"₹{p['max_profit_rs']:,}" if p.get("max_profit_rs") is not None else "-"
        L.append(f"   గరిష్ఠ లాభం {mp}/lot | గరిష్ఠ నష్టం ₹{p['max_loss_rs']:,}/lot")
    return L


def condor_1510_te(client) -> str | None:
    """On NIFTY expiry day only: fresh condor legs at 15:10 (strikes from the 09:31 sheet go stale)."""
    from trading.execution import spread_legs as sl
    exps = sl.expiries("NIFTY")
    if not exps or exps[0] != pd.Timestamp(datetime.now(IST).date()):
        return None
    ic = sl.build(client, "NIFTY", "iron_condor", expiry_index=1)
    credit = save_condor(ic)
    L = [f"🦅 Iron condor — 3:10 PM తాజా legs ({datetime.now(IST):%d %b}, expiry రోజు)",
         "   👉 మీకు: ఇప్పుడు (3:15–3:25) paper లో ఈ 4 legs రాయండి:"] + condor_te(ic)
    L.append("   ఉదయం 9:31 strikes తో తేడా ఉంటే, ఇవే వాడండి.")
    if credit:
        L.append(f"   🛑 Stop: నష్టం ₹{2 * credit * ic['lot']:,.0f}/lot (credit కి 2 రెట్లు) దాటితే 4 legs close. "
                 "రోజూ 3:10 కి నేను check చేసి చెబుతాను.")
    return "\n".join(L)


# Condor stop rule (tested 8 Dec 2026, modelled 2010-26): close all 4 legs at the daily 15:15 check when the
# loss reaches 2x the credit received — same profit as holding, max drawdown 86k -> 67k per lot in 2020-26.
CONDOR_FILE = PROJECT_ROOT / "data" / "condor_paper" / "open.json"
STOP_X = 2.0


def save_condor(ic: dict) -> float | None:
    """Remember the legs sent at 15:10 so the daily stop check can price them. Returns the credit (points)."""
    import json
    p = ic.get("realistic") or ic.get("ltp_based") or {}
    credit = p.get("net_credit")
    if not credit or credit <= 0:
        return None
    CONDOR_FILE.parent.mkdir(parents=True, exist_ok=True)
    CONDOR_FILE.write_text(json.dumps({
        "entry_date": str(datetime.now(IST).date()), "expiry": ic["legs"][0]["expiry"], "lot": ic["lot"],
        "credit": credit, "status": "open",
        "legs": [{k: r[k] for k in ("action", "symbol", "token", "strike", "type", "ltp")} for r in ic["legs"]],
    }, indent=1), encoding="utf-8")
    return credit


def condor_stop_check(client) -> str | None:
    """Daily ~15:10: price the open paper condor; Telugu alert only when the 2x-credit stop is hit."""
    import json
    from trading.execution import spread_legs as sl
    if not CONDOR_FILE.exists():
        return None
    c = json.loads(CONDOR_FILE.read_text(encoding="utf-8"))
    today = str(datetime.now(IST).date())
    if c.get("status") != "open" or c["entry_date"] >= today or c["expiry"] <= today:
        return None                       # not yet a day old, already closed, or settles today
    q = sl._q(client, sl.UNDERLYING["NIFTY"][0], [r["token"] for r in c["legs"]])
    px = {r["token"]: float((q.get(r["token"]) or {}).get("ltp") or 0) for r in c["legs"]}
    if not all(px.values()):
        log("condor stop check: some leg quotes missing")
        return None
    close_cost = sum((px[r["token"]] if r["action"] == "SELL" else -px[r["token"]]) for r in c["legs"])
    loss = close_cost - c["credit"]                   # points per unit; >0 means losing
    log(f"condor stop check: credit {c['credit']:.2f}, close cost {close_cost:.2f}, "
        f"P&L {-loss * c['lot']:+,.0f}/lot, stop at -{STOP_X * c['credit'] * c['lot']:,.0f}")
    if loss < STOP_X * c["credit"]:
        return None
    c.update(status="stopped", stop_date=today, close_cost=round(close_cost, 2))
    CONDOR_FILE.write_text(json.dumps(c, indent=1), encoding="utf-8")
    L = [f"🛑 Iron condor STOP — {datetime.now(IST):%d %b %H:%M}",
         f"   నష్టం ₹{loss * c['lot']:,.0f}/lot — credit ({c['credit']:.0f} pts) కి 2 రెట్లు దాటింది.",
         "   👉 మీకు: ఇప్పుడే (3:15 లోపు) 4 legs అన్నీ close చేయండి:"]
    for r in c["legs"]:
        verb = "కొనండి (వెనక్కి)" if r["action"] == "SELL" else "అమ్మండి"
        L.append(f"   {verb}: {r['strike']:.0f} {r['type']} — ఇప్పుడు {px[r['token']]:.2f}")
    L.append("   ఈ వారం ఇక condor లేదు. తదుపరి condor expiry రోజు 3:10 కి.")
    return "\n".join(L)


def playbook_text(client, sheets: list) -> tuple[str, str]:
    """Returns (English text for the log, Telugu text for Telegram)."""
    """Options playbook for today, from option_playbook_lab.py / option_selling_lab.py results:
    - neutral weekly iron condor beat every directional credit/debit playbook (direction did not help)
    - debit spreads (bull call / bear put) lost money weekly, except the tested BANKNIFTY ORB rule
    - skipping 'hot' weeks (VIX >= 1.15x its 50-day avg, or a >= 1.5% NIFTY day) halved drawdowns
    All of that is MODELLED (VIX as IV, no skew) — paper only."""
    L = ["", "OPTIONS PLAYBOOK (tested rules, modelled prices — paper only)"]
    T = ["", "🦅 Iron condor (paper మాత్రమే)"]
    # hot-week check
    hot, why = False, []
    try:
        vix_hist = pd.read_csv(PROJECT_ROOT / "data" / "index_daily" / "INDIAVIX_1D.csv")["close"]
        from trading.research.option_chain_snapshot import quote
        vq = quote(client, "NSE", ["99926017"])
        vix = float(vq[0]["ltp"]) if vq else float(vix_hist.iloc[-1])
        ratio = vix / vix_hist.tail(50).mean()
        if ratio >= 1.15:
            hot = True; why.append(f"India VIX {vix:.1f} is {ratio:.2f}x its 50-day average")
    except Exception:
        pass
    nf = next((s for s in sheets if s["name"] == "NIFTY"), None)
    if nf and nf.get("prev_move_pct") is not None and abs(nf["prev_move_pct"]) >= 1.5:
        hot = True; why.append(f"NIFTY moved {nf['prev_move_pct']:+.1f}% yesterday")
    if hot:
        L.append("  HOT WEEK: " + "; ".join(why) + " -> do not open new short-premium trades "
                 "(selling after big moves/IV spikes lost money in tests)")
    # weekly condor: entered on expiry day for the next weekly expiry
    try:
        from trading.execution import spread_legs as sl
        exps = sl.expiries("NIFTY")
        today = pd.Timestamp(datetime.now(IST).date())
        if exps and exps[0] == today:
            if hot:
                L.append("  NIFTY expiry day — weekly iron condor: SKIP this week (hot week)")
                T.append("   ⚠️ ఈ వారం మార్కెట్ వేడిగా ఉంది (" + "; ".join(why) + ")")
                T.append("   👉 మీకు: ఈ వారం condor వేయకండి")
            else:
                ic = sl.build(client, "NIFTY", "iron_condor", expiry_index=1)
                L.append("  NIFTY expiry day — weekly IRON CONDOR for next expiry (enter near 15:15):")
                L += ["    " + x for x in sl.to_text(ic).splitlines()[1:]]
                T.append("   ఈ రోజు expiry — కొత్త condor రోజు ✅")
                T.append("   👉 మీకు: 3:15 దగ్గర paper లో ఈ 4 legs రాయండి:")
                T += condor_te(ic)
        else:
            nxt = exps[0] if exps else None
            L.append(f"  Weekly iron condor: no new entry today (next entry on expiry day {nxt.date() if nxt else '?'}); "
                     "manage the open one to expiry")
            T.append(f"   👉 మీకు: ఈ రోజు ఏమీ చేయక్కర్లేదు. తదుపరి condor {nxt:%d %b} (expiry రోజు)" if nxt
                     else "   👉 మీకు: ఈ రోజు ఏమీ చేయక్కర్లేదు")
            if hot:
                T.append("   ⚠️ మార్కెట్ వేడిగా ఉంది: " + "; ".join(why))
    except Exception as e:
        L.append(f"  (condor legs unavailable: {str(e)[:60]})")
        T.append(f"   (condor legs రాలేదు: {str(e)[:60]})")
    L.append("  Directional spreads: tested no edge from guessing direction — prefer the neutral condor.")
    L.append("  Debit spreads (bull call / bear put): lost money weekly in tests; only the BANKNIFTY ORB rule above.")
    return "\n".join(L), "\n".join(T)


def ltp(client, exch, tok):
    from trading.research.option_chain_snapshot import quote
    q = quote(client, exch, [tok])
    return float(q[0]["ltp"]) if q else None


def run(send: bool, sheet_only: bool):
    from trading.execution.telegram_notifier import send_telegram_message
    tg = (lambda m: send_telegram_message("```\n" + m + "\n```")) if send else (lambda m: None)

    now = datetime.now(IST)
    if now.weekday() >= 5:
        log("weekend — nothing to do"); return
    if now.time() < dtime(9, 31) and not sheet_only:
        wait = (datetime.combine(now.date(), dtime(9, 31), IST) - now).total_seconds()
        log(f"waiting {wait/60:.0f} min for the opening range to complete")
        time.sleep(max(wait, 0))
    client = _create_api_client()
    if not client:
        log("Angel One login failed"); return

    today = datetime.now(IST).replace(tzinfo=None)
    sheets = []
    for name in INDEXES:
        try:
            sheets.append(build_levels(client, name, today))
        except Exception as e:
            log(f"{name}: could not build levels ({e})")
        time.sleep(1)
    text, text_te, pb_te = sheet_text(sheets), sheet_text_te(sheets), ""
    try:
        pb_en, pb_te = playbook_text(client, sheets)
        text += "\n" + pb_en
    except Exception as e:
        log(f"playbook unavailable: {e}")
    log(text)                     # English stays in the log (the dashboard parses it)
    tg(text_te)
    if pb_te.strip():
        tg(pb_te.strip())         # condor in its own message so it is not buried under the levels
    if sheet_only:
        return

    state = {s["name"]: {k: {"armed": True, "count": 0, "last": None} for k in s["levels"]} for s in sheets}
    condor_sent = datetime.now(IST).time() >= dtime(15, 10)
    prev = {}
    while datetime.now(IST).time() <= dtime(15, 30):
        for s in sheets:
            name = s["name"]
            exch, tok = INDEXES[name]
            try:
                px = ltp(client, exch, tok)
            except Exception as e:
                log(f"{name}: LTP error {e}"); px = None
            if px is None or px <= 0:
                continue
            p0 = prev.get(name)
            prev[name] = px
            if p0 is None:
                continue
            now = datetime.now(IST)
            for lvl_name, lvl in s["levels"].items():
                st = state[name][lvl_name]
                # re-arm once price has moved away and some time has passed
                if (not st["armed"] and abs(px - lvl) / lvl >= REARM_PCT
                        and (st["last"] is None or now - st["last"] >= timedelta(minutes=REARM_MIN))):
                    st["armed"] = True
                if not st["armed"] or st["count"] >= MAX_ALERTS_PER_LEVEL:
                    continue
                up, down = p0 < lvl <= px, p0 > lvl >= px
                if not (up or down):
                    continue
                st.update(armed=False, count=st["count"] + 1, last=now)
                arrow = "ABOVE ⬆" if up else "BELOW ⬇"
                msg = f"⚡ {name} crossed {arrow} {lvl_name} {lvl:,.1f} at {now:%H:%M} (LTP {px:,.1f})"
                if name == "BANKNIFTY" and lvl_name == "ORB high" and up and now.time() <= dtime(11, 30):
                    lo = s["levels"].get("ORB low", lvl)
                    msg += (f"\nTested rule needs a 5-min CLOSE above {lvl:,.1f}; plan: stop {(lvl + lo) / 2:,.1f} "
                            f"(range mid), target 2R, breakeven at 0.8R, exit by 15:15. Paper first.")
                else:
                    msg += "\nLevel cross only — direction after a cross tested ~50/50. Not a buy/sell call."
                log(msg)
                tg(f"⚡ {name} {LEVEL_TE.get(lvl_name, lvl_name)} {lvl:,.1f} ని {'పైకి ⬆' if up else 'కిందకి ⬇'} "
                   f"దాటింది — {now:%H:%M} (ఇప్పుడు {px:,.1f})\nసమాచారం మాత్రమే — buy/sell సిగ్నల్ కాదు.")
            time.sleep(0.5)
        if not condor_sent and datetime.now(IST).time() >= dtime(15, 10):
            condor_sent = True
            try:
                stop = condor_stop_check(client)
                if stop:
                    log("15:10 condor STOP:\n" + stop)
                    tg(stop)
            except Exception as e:
                log(f"15:10 condor stop check failed: {e}")
            try:
                msg = condor_1510_te(client)
                if msg:
                    log("15:10 condor message:\n" + msg)
                    tg(msg)
            except Exception as e:
                log(f"15:10 condor message failed: {e}")
        time.sleep(POLL_SEC)
    log("market closed — level alerts finished")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", action="store_true", help="build and send the level sheet once, then exit")
    ap.add_argument("--no-telegram", action="store_true")
    args = ap.parse_args()
    run(send=not args.no_telegram, sheet_only=args.sheet)


if __name__ == "__main__":
    main()
