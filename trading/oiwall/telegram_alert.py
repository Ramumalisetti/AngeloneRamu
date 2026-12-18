"""Telegram message formats + Bot API sender (token / chat_id from .env, never hardcoded).

Plain text only (no Markdown parse mode), so symbols like '_' or '<' can never break a message.
HTML-free string concatenation on purpose.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import requests

log = logging.getLogger("oiwall.telegram")
ROOT = Path(__file__).resolve().parents[2]


def _env() -> tuple[Optional[str], Optional[str]]:
    envf = ROOT / ".env"
    if envf.exists():
        for line in envf.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    return (os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID") or os.environ.get("MY_CHAT_ID"))


def send(text: str, dry_run: bool = False) -> bool:
    if dry_run:
        print("----- [TELEGRAM DRY RUN] -----\n" + text + "\n------------------------------")
        return True
    token, chat = _env()
    if not token or not chat:
        log.warning("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID missing in .env - message not sent")
        print(text)
        return False
    try:
        r = requests.post("https://api.telegram.org/bot" + token + "/sendMessage",
                          json={"chat_id": chat, "text": text[:4000], "disable_web_page_preview": True}, timeout=10)
        ok = bool(r.json().get("ok"))
        if not ok:
            log.error("Telegram error: " + str(r.json().get("description")))
        return ok
    except Exception as e:  # never let alerting crash the engine
        log.error("Telegram send failed: " + str(e))
        return False


def f0(x) -> str:
    if x is None:
        return "-"
    return ("%.0f" % x) if abs(x) >= 100 else ("%.1f" % x)


def plan_message(p: dict) -> str:
    """p: instrument, expiry, time, price_label, price, regime, support, resistance, bias, buildup,
    setups (list of Setup), position, suggestion, size_line, invalidation, log_id, headline, reliable, reasons."""
    L = []
    L.append(p["instrument"] + " | " + p["expiry"] + " | " + p["time"] + " IST")
    L.append(p["price_label"] + ": " + f0(p["price"]) + " | Regime: " + p["regime"])
    if p.get("headline"):
        L.append("HEADLINE REGIME - reduce size, no weekend holds")
    if not p.get("reliable", True):
        L.append("CHAIN UNRELIABLE: " + "; ".join(p.get("reasons", [])))
        L.append("No options-based signals.")
        L.append("[PAPER]")
        return "\n".join(L)
    L.append("Range: " + f0(p["support"]) + " (PE wall, " + p.get("sup_src", "") + ") - "
             + f0(p["resistance"]) + " (CE wall, " + p.get("res_src", "") + ")")
    L.append("Price is " + p["position"])   # Bias/Buildup removed 17 Dec 2026: backtest = coin flip (oi_bias_lab.py)
    for s in p.get("setups", []):
        L.append("")
        name = "fade the wall" if s.trigger == "A" else ("breakout" if s.side == "LONG" else "breakdown")
        verb = "Buy" if s.side == "LONG" else "Sell"
        beyond = "<" if s.side == "LONG" else ">"
        if s.status == "WATCH":
            L.append("TRIGGER " + s.trigger + " - WATCH (R:R " + ("%.1f" % s.rr) + ", not valid)"
                     + ((" - " + s.note) if s.note else ""))
        else:
            L.append("TRIGGER " + s.trigger + " - " + name + " (R:R " + ("%.1f" % s.rr) + ")")
        L.append(verb + " zone: " + f0(s.entry) + " | SL: 15m close " + beyond + " " + f0(s.stop))
        L.append("T1 (2R): " + f0(s.t1) + "  T2 (wall): " + f0(s.t2))
    if not p.get("setups"):
        L.append("")
        L.append("No setup - mid-range. Waiting for price near a wall or a 15m close beyond one.")
    if p.get("suggestion"):
        L.append("")
        L.append("Suggestion: " + p["suggestion"])
    if p.get("size_line"):
        L.append("Size: " + p["size_line"])
    if p.get("invalidation"):
        L.append("Invalidation: " + p["invalidation"])
    L.append("[PAPER]" + (" Log ID: " + p["log_id"] if p.get("log_id") else " (alert only - not counted)"))
    return "\n".join(L)


def update_message(instrument: str, log_id: str, what: str, detail: str) -> str:
    return instrument + " | " + what + "\n" + detail + "\n[PAPER] Log ID: " + log_id


def eod_message(day: str, rows: list) -> str:
    L = ["END OF DAY " + day + " - paper trades (points, after charges)"]
    if not rows:
        L.append("No paper trades today.")
    for r in rows:
        L.append("")
        L.append(r["log_id"] + " " + r["instrument"] + " " + r["trigger_side"] + " @ " + f0(r["entry"]))
        for k in ("E1", "E2", "E3"):
            L.append("  " + k + ": " + f0(r["exit_" + k]) + " -> " + ("%+.1f" % r["net_" + k]) + " pts ("
                     + ("%+.0f" % r["rs_" + k]) + " Rs/lot) " + str(r["why_" + k]))
    L.append("")
    L.append("Reminder: framework had NO edge in backtest - paper only.")
    return "\n".join(L)
