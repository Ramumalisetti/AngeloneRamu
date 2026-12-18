"""Movers + Reason digest — why did today's big Nifty 500 movers move?

For the last completed session (run after the data refresh in daily_signals.py):
  1. Movers: |day change| >= 3% on volume >= 1.5x its 50-day average (top 8 gainers, top 5 losers)
  2. Our tested signals on that stock today: Accumulation Day, FIRST 52w-high cross + cluster (Portfolio B)
  3. Growth check (Yahoo Finance, current figures): revenue / earnings growth label
  4. News: Google News headlines from the last 2 days + a keyword reason label:
       RESULTS, ORDER/CONTRACT, CORPORATE (merger/stake/acquisition), DEAL (block/bulk/OFS),
       BROKER CALL (upgrade/target), NEGATIVE (downgrade/probe/penalty/plunge), or NO CLEAR REASON

What the tests say: big moves on heavy volume (accumulation days) beat random entries, and the moves
behind growing businesses are the ones that kept going (PNB). Chasing news intraday is too late.
The news label is keyword-based and NOT backtested (no historical news archive) — it is context for
a human, not a trade signal.

Usage:
  python trading/execution/movers_digest.py
"""

from __future__ import annotations

import re
import sys
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MIN_MOVE, MIN_VOLX, MAX_UP, MAX_DOWN = 3.0, 1.5, 8, 5

REASONS = [
    ("RESULTS", r"\b(q[1-4]|quarter(ly)?|results?|earnings|net profit|net income|pat|ebitda)\b"),
    ("ORDER/CONTRACT", r"\b(orders?|contracts?|wins?|bags?|secures?|awarded|tender)\b"),
    ("CORPORATE", r"\b(merger|acquisition|acquires?|stake|demerger|buyback|bonus|split|dividend|fund ?rais\w*|qip|"
                  r"ipo|listing|list(s|ed)?|restructur\w*)\b"),
    ("DEAL", r"\b(block deal|bulk deal|ofs|offer for sale|promoter (sell|sold|buy|pledge)\w*)\b"),
    ("BROKER CALL", r"\b(upgrade[sd]?|target price|buy rating|overweight|initiates? coverage|outperform|bullish chart)\b"),
    ("MACRO/RBI", r"\b(rbi|repo|rate hike|rate cut|policy|inflation|gdp|budget|fed|crude|rupee)\b"),
    ("SECTOR MOVE", r"\b(psu bank|bank stocks|sector|midcap stocks|smallcap stocks|stocks rally|stocks fall|peers)\b"),
    ("NEGATIVE", r"\b(downgrade[sd]?|probe|penalty|raid|fraud|plunge[sd]?|slump\w*|crash\w*|ban|resign\w*|"
                 r"default|loss widens|fades?|registrations? fall|fall in \w+ (sales|registrations))\b"),
]
GENERIC = re.compile(r"\b(share price( today)?|live nse|stock price|option chain|top gainers|most active|"
                     r"cash flow, financial statements)\b", re.I)


def relevant(headlines: list[dict], symbol: str, name: str) -> list[dict]:
    """Keep headlines that name the company and are not generic quote pages."""
    keys = {symbol.lower()}
    first = re.sub(r"[^a-z ]", " ", name.lower()).split()
    if first:
        keys.add(first[0])
        if len(first) > 1 and first[0] in {"bank", "the", "state"}:
            keys.add(" ".join(first[:2]))
    out = []
    for h in headlines:
        t = h["title"].lower()
        if GENERIC.search(t) and not re.search(r"\b(rise|rall|jump|fall|slide|sink|surge|gain|drop)\w*", t):
            continue
        if any(k in t for k in keys):
            out.append(h)
    return out


def news(query: str, n: int = 3) -> list[dict]:
    """Recent Google News headlines (public RSS)."""
    url = ("https://news.google.com/rss/search?q=" + urllib.parse.quote(f"{query} when:2d")
           + "&hl=en-IN&gl=IN&ceid=IN:en")
    try:
        r = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        root = ET.fromstring(r.content)
        out = []
        for it in root.iter("item"):
            out.append({"title": (it.findtext("title") or "").strip(),
                        "source": (it.findtext("source") or "").strip()})
            if len(out) >= n:
                break
        return out
    except Exception:
        return []


def reason_label(headlines: list[dict]) -> str:
    text = " ".join(h["title"].lower() for h in headlines)
    hits = [lab for lab, pat in REASONS if re.search(pat, text)]
    return ", ".join(hits) if hits else "NO CLEAR REASON"


def movers(market) -> pd.DataFrame:
    day = market.sessions()[-1]
    rows = []
    for sym, d in market.stocks.items():
        if day not in d.index:
            continue
        i = d.index.get_loc(day)
        if i < 1:
            continue
        r, p = d.iloc[i], d.iloc[i - 1]
        chg = (r["close"] / p["close"] - 1) * 100
        if abs(chg) >= MIN_MOVE and r["vol_x"] >= MIN_VOLX:
            rows.append({"symbol": sym, "close": r["close"], "chg": chg, "vol_x": r["vol_x"],
                         "acc": bool(r["acc_sig"]), "f52": bool(r["f52_sig"])})
    m = pd.DataFrame(rows)
    if m.empty:
        return m
    up = m[m["chg"] > 0].sort_values("chg", ascending=False).head(MAX_UP)
    dn = m[m["chg"] < 0].sort_values("chg").head(MAX_DOWN)
    return pd.concat([up, dn])


def build(market=None) -> str:
    from trading.execution import model_portfolio as mp
    market = market or mp.Market(mp.N500_DIR)
    day = market.sessions()[-1]
    m = movers(market)
    head = f"MOVERS + REASON — Nifty 500, {day:%d %b %Y} (|move| >= {MIN_MOVE:.0f}% on >= {MIN_VOLX}x volume)"
    if m.empty:
        return head + "\n  No qualifying movers today."
    try:
        from trading.research.growth_check import check
        g = check(m["symbol"].tolist(), pause=0.3).set_index("symbol")
    except Exception:
        g = pd.DataFrame()
    L = [head]
    for _, r in m.iterrows():
        sym = r["symbol"]
        gi = g.loc[sym] if sym in g.index else None
        name = gi["name"] if gi is not None and isinstance(gi.get("name"), str) else sym
        growth = ""
        if gi is not None and gi.get("label") not in (None, "NO DATA"):
            def fmt(v):
                return "n/a" if v is None or pd.isna(v) else f"{v:+.0f}%"
            growth = f" | Growth: {gi['label']} (sales {fmt(gi.get('revenue_growth_%'))}, profit {fmt(gi.get('earnings_growth_%'))})"
        sig = []
        if r["f52"]:
            sig.append("52w FIRST CROSS + cluster ✅ (Portfolio B rule)")
        if r["acc"]:
            sig.append("ACCUMULATION DAY ✅")
        sig_txt = " | " + ", ".join(sig) if sig else ""
        hl = relevant(news(f"{name} share", n=8), sym, name)
        time.sleep(0.5)
        L.append(f"\n{sym} {r['chg']:+.1f}% @ {r['close']:,.2f} | {r['vol_x']:.1f}x volume{sig_txt}{growth}")
        L.append(f"  Reason (keywords): {reason_label(hl)}")
        for h in hl[:2]:
            L.append(f"  • {h['title'][:110]}")
    L.append("\nContext only: news labels are keyword-based and untested; signals ✅ are the tested rules.")
    return "\n".join(L)[:3900]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--telegram", action="store_true", help="also send to your Telegram bot")
    args = ap.parse_args()
    text = build()
    print(text)
    if args.telegram:
        from trading.execution.telegram_notifier import send_telegram_message
        send_telegram_message("```\n" + text + "\n```")


if __name__ == "__main__":
    main()
