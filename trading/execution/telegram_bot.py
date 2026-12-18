"""Free Telegram command bot: answers the user's commands from this project's own data (no AI, no cost).

Replies ONLY to TELEGRAM_CHAT_ID from .env; messages from anyone else are ignored.
Commands (Telugu replies):
  /help                  list of commands
  /crude /gold /gas      live price + CCI(20) on 5m and 15m (front-month mini future)
  /mcx                   all three
  /nifty                 NIFTY and India VIX, latest 1-minute price
  /signals               today's signal summary (TOM, Aroon, condor, stock holdings) from data/signals
  /portfolio             Portfolio B and Momentum paper portfolios
  /alerts                today's CCI alerts (+ gold CCI paper trades)
  /status                when each scheduled task last ran, and its result

Runs forever with Telegram long polling (task TelegramBot: at logon + daily 08:30).
    python trading/execution/telegram_bot.py
    python trading/execution/telegram_bot.py --cmd /mcx     # print a reply without Telegram (testing)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trading.execution.stochrsi_alerts import NAMES, candles, cci, front_month  # noqa: E402
from trading.execution.telegram_notifier import get_telegram_creds  # noqa: E402

OFFSET_FILE = ROOT / "data" / "paper_trades" / "telegram_bot_offset.json"
TASKS = ["DailySignals", "PortfolioBPreclose", "LevelAlerts", "StochRSIAlerts", "MCXSeqPaper", "StraddleRecorder",
         "NewsAgent", "WatchlistPaper", "DDPaper", "OIWallEngine"]
CMD_MCX = {"/crude": "CRUDEOILM", "/gold": "GOLDM", "/gas": "NATGASMINI"}

HELP = ("🤖 కమాండ్లు:\n"
        "/crude /gold /gas — ధర + CCI (5m, 15m)\n"
        "/mcx — మూడూ ఒకేసారి\n"
        "/nifty — NIFTY, VIX\n"
        "/signals — ఈరోజు సిగ్నల్స్ సారాంశం\n"
        "/portfolio — Portfolio B, Momentum పేపర్ పోర్ట్‌ఫోలియోలు\n"
        "/alerts — ఈరోజు CCI అలర్ట్లు + gold paper trades\n"
        "/status — షెడ్యూల్ టాస్క్‌లు చివరిగా ఎప్పుడు నడిచాయి")


class Angel:
    """One login, reused; re-login only after an error."""
    client = None

    @classmethod
    def get(cls):
        if cls.client is None:
            from trading.execution.daily_scanner import _create_api_client
            cls.client = _create_api_client()
        return cls.client

    @classmethod
    def reset(cls):
        cls.client = None


def mcx_text(name: str) -> str:
    scrips = json.loads((ROOT / "scrip_master.json").read_text(encoding="utf-8"))
    fm = front_month(scrips, name, datetime.now().date())
    if not fm:
        return f"{NAMES[name]}: కాంట్రాక్ట్ దొరకలేదు"
    lines = [f"📊 {NAMES[name]} ({fm['symbol']})"]
    price = None
    for tf, (interval, minutes, days) in {"5m": ("FIVE_MINUTE", 5, 6), "15m": ("FIFTEEN_MINUTE", 15, 15)}.items():
        d = candles(Angel.get(), str(fm["token"]), interval, minutes, days)
        time.sleep(1.0)
        if len(d) < 40:
            lines.append(f"  {tf}: డేటా లేదు")
            continue
        k = cci(d)
        price = d["close"].iat[-1]
        zone = "🟠 +100 పైన" if k.iat[-1] > 100 else ("🔵 -100 కింద" if k.iat[-1] < -100 else "⚪ మధ్యలో")
        lines.append(f"  {tf}: CCI {k.iat[-1]:.0f} (ముందు {k.iat[-2]:.0f}) {zone} — candle {str(d['ts'].iat[-1])[11:16]}")
    if price is not None:
        lines.insert(1, f"  ధర (చివరి పూర్తి candle): {price:,.2f}")
    return "\n".join(lines)


def nifty_text() -> str:
    out = []
    for label, tok in (("NIFTY", "99926000"), ("INDIA VIX", "99926017")):
        end = datetime.now()
        d = []
        for attempt in range(4):                      # Angel answers empty under rate limits
            res = Angel.get().get_candle_data("NSE", tok, "ONE_DAY", (end - timedelta(days=10)).strftime("%Y-%m-%d 09:00"),
                                              end.strftime("%Y-%m-%d %H:%M"))
            d = res.get("data") or []
            if d:
                break
            time.sleep(2 * (attempt + 1))
        time.sleep(1.0)
        if len(d) >= 2:
            c, p = d[-1][4], d[-2][4]
            out.append(f"{label}: {c:,.2f} ({100 * (c / p - 1):+.2f}%) — {str(d[-1][0])[:10]}")
        else:
            out.append(f"{label}: డేటా లేదు")
    return "📈 " + "\n".join(out)


def signals_text() -> str:
    files = sorted((ROOT / "data" / "signals").glob("*.json"))
    if not files:
        return "సిగ్నల్ ఫైల్ లేదు"
    s = json.loads(files[-1].read_text(encoding="utf-8"))
    lines = [f"📋 సిగ్నల్స్ ({s.get('as_of')})"]
    for n in s.get("nifty", []):
        lines.append(f"• {n.get('strategy')}: {n.get('action')}")
    ic = s.get("iron_condor") or {}
    if ic:
        lines.append(f"• Condor (పేపర్): {ic.get('action', '')}")
    buys = s.get("stock_buys") or []
    lines.append(f"• కొత్త స్టాక్ BUY: {', '.join(b.get('symbol', '') for b in buys) if buys else 'లేవు'}")
    hold = s.get("stock_holdings") or []
    if hold:
        lines.append("• హోల్డింగ్స్: " + ", ".join(f"{h['symbol']} {h.get('pnl_%', 0):+.1f}%" for h in hold[:12]))
    return "\n".join(lines)


def portfolio_text() -> str:
    lines = ["💼 పేపర్ పోర్ట్‌ఫోలియోలు"]
    for label, path in (("Portfolio B", "model_portfolio_b"), ("Momentum", "model_portfolio_mom")):
        p = ROOT / "data" / path / "state.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text(encoding="utf-8"))
        h = s.get("history") or [{}]
        eq, cap = h[-1].get("equity", s.get("start_capital")), s.get("start_capital", 1)
        pos = s.get("positions") or []
        lines.append(f"• {label}: ₹{eq:,.0f} ({100 * (eq / cap - 1):+.2f}% from {s.get('start_date')}), "
                     f"{len(pos)} స్టాక్స్, cash ₹{s.get('cash', 0):,.0f} — {h[-1].get('date', '')}")
        if pos:
            best = sorted(pos, key=lambda x: x["last_px"] / x["entry_px"], reverse=True)
            lines.append("   టాప్: " + ", ".join(f"{x['symbol']} {100 * (x['last_px'] / x['entry_px'] - 1):+.1f}%" for x in best[:3]))
            lines.append("   బాటమ్: " + ", ".join(f"{x['symbol']} {100 * (x['last_px'] / x['entry_px'] - 1):+.1f}%" for x in best[-3:]))
    return "\n".join(lines)


def alerts_text() -> str:
    p = ROOT / "data" / "paper_trades" / "stochrsi_alerts.csv"
    if not p.exists():
        return "ఈరోజు అలర్ట్లు లేవు"
    d = pd.read_csv(p)
    d = d[d["time"].str[:10] == datetime.now().strftime("%Y-%m-%d")]
    if d.empty:
        out = "ఈరోజు CCI అలర్ట్లు లేవు"
    else:
        out = "🔔 ఈరోజు అలర్ట్లు:\n" + "\n".join(f"• {r.time[11:16]} {r.symbol} {r.tf}: {r.close} ({r.k_prev:.0f}→{r.k:.0f})"
                                                   for r in d.itertuples())
    g = ROOT / "data" / "paper_trades" / "gold_cci_short.csv"
    if g.exists():
        t = pd.read_csv(g)
        out += (f"\n\n🧪 Gold CCI paper: {len(t)} trades | గెలుపు {(t.rs_net > 0).mean() * 100:.0f}% | "
                f"₹{t.rs_net.sum():+,.0f}/lot")
    return out


def status_text() -> str:
    ps = ("$n=@(" + ",".join(f"'{t}'" for t in TASKS) + "); foreach($t in $n){ try { $i=Get-ScheduledTaskInfo -TaskName $t "
          "-ErrorAction Stop; $s=(Get-ScheduledTask $t).State; \"$t|$($i.LastRunTime.ToString('dd-MM HH:mm'))|$($i.LastTaskResult)|$s\" } catch {} }")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=60)
    lines = ["⚙️ టాస్క్‌లు (చివరి రన్ | ఫలితం)"]
    for row in r.stdout.strip().splitlines():
        name, last, code, state = row.split("|")
        if state == "Running":
            ok, extra = "🟢", " (నడుస్తోంది)"
        elif state == "Disabled":
            ok, extra = "⏸️", " (ఆఫ్)"
        elif code == "0":
            ok, extra = "✅", ""
        elif code == "3221225786":
            ok, extra = "❌", " (విండో మూసేయడంతో ఆగిపోయింది)"
        elif code == "267014":
            ok, extra = "⚠️", " (మధ్యలో ఆపేశారు)"
        else:
            ok, extra = "⚠️", f" (కోడ్ {code})"
        lines.append(f"{ok} {name}: {last}{extra}")
    return "\n".join(lines)


def answer(cmd: str) -> str:
    cmd = cmd.strip().split()[0].split("@")[0].lower() if cmd.strip() else ""
    try:
        if cmd in CMD_MCX:
            return mcx_text(CMD_MCX[cmd])
        if cmd == "/mcx":
            return "\n\n".join(mcx_text(n) for n in NAMES)
        if cmd == "/nifty":
            return nifty_text()
        if cmd == "/signals":
            return signals_text()
        if cmd == "/portfolio":
            return portfolio_text()
        if cmd == "/alerts":
            return alerts_text()
        if cmd == "/status":
            return status_text()
        return HELP
    except Exception as e:
        Angel.reset()
        return f"⚠️ లోపం వచ్చింది: {str(e)[:150]}\nమళ్ళీ ప్రయత్నించండి."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd", help="print the reply to one command and exit")
    a = ap.parse_args()
    if a.cmd:
        print(answer(a.cmd))
        return
    token, chat_id = get_telegram_creds()
    if not token or not chat_id:
        sys.exit("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID missing in .env")
    api = f"https://api.telegram.org/bot{token}"
    offset = json.loads(OFFSET_FILE.read_text()).get("offset") if OFFSET_FILE.exists() else None
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} bot started", flush=True)
    while True:
        try:
            r = requests.get(f"{api}/getUpdates", params={"timeout": 50, "offset": offset,
                                                          "allowed_updates": json.dumps(["message"])}, timeout=60).json()
        except Exception as e:
            print(f"{datetime.now():%H:%M:%S} poll error: {__import__('re').sub(r'bot[0-9]+:[A-Za-z0-9_-]+', 'bot***', str(e))[:200]}", flush=True)
            time.sleep(10)
            continue
        for u in r.get("result", []):
            offset = u["update_id"] + 1
            OFFSET_FILE.write_text(json.dumps({"offset": offset}))
            msg = u.get("message") or {}
            if str(msg.get("chat", {}).get("id")) != str(chat_id):
                continue                                   # only the owner gets answers
            text = msg.get("text") or ""
            print(f"{datetime.now():%H:%M:%S} <- {text[:40]}", flush=True)
            if not text.startswith("/"):
                reply = "కమాండ్లు మాత్రమే అర్థమవుతాయి.\n\n" + HELP
            else:
                requests.post(f"{api}/sendChatAction", json={"chat_id": chat_id, "action": "typing"}, timeout=10)
                reply = answer(text)
            requests.post(f"{api}/sendMessage", json={"chat_id": chat_id, "text": reply[:4000],
                                                      "disable_web_page_preview": True}, timeout=15)


if __name__ == "__main__":
    main()
