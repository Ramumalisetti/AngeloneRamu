"""News agent — SILENT 3-month forward test (started 8 Dec 2026). Nothing goes to Telegram.

Question: does reading the news give an edge? It cannot be backtested honestly (no point-in-time news
archive, and an AI that reads old news already knows what happened next), so we collect it going forward.

Every evening (~19:00 IST, task NewsAgent):
  1. Google News RSS, last 24h, for every Nifty 500 company ("<company name> share").
  2. Keep headlines that name the company (movers_digest.relevant), drop generic quote pages.
  3. Score each headline with a fixed keyword list (POSITIVE / NEGATIVE), stock score = sum, capped -3..+3.
  4. Save everything to data/news_agent/YYYY-MM-DD.json — headlines are archived so a later AI scorer can be
     tested on the SAME headlines. Only use an AI whose knowledge cutoff is before Dec 2026, and never show it prices.
Evaluate with trading/research/news_agent_eval.py (~Mar 2027): buy at the next session's OPEN after the news
day, returns after 5 / 20 / 60 sessions, compared with every Nifty 500 stock on the same days (random baseline),
the negative-news group, and Portfolio B.
"""
from __future__ import annotations

import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.execution.movers_digest import news, relevant, reason_label  # noqa: E402

IST = ZoneInfo("Asia/Kolkata")
OUT = PROJECT_ROOT / "data" / "news_agent"
NAMES = OUT / "ind_nifty500list.csv"          # NSE Nifty 500 list (Company Name, Symbol)
PAUSE = 1.0

# fixed BEFORE any results are seen — do not tune these after looking at returns
POS = re.compile(r"\b(wins?|bags?|secures?|awarded|bagged|order (book|inflow)|new orders?|contract worth|"
                 r"profit (jumps|rises|surges|soars|up|grows)|record (profit|revenue|sales|high)|beats? estimates|"
                 r"strong (q[1-4]|results|growth)|upgrade[sd]?|buy rating|target (raised|hiked)|outperform|"
                 r"approval|approves?|launch(es|ed)?|expansion|capacity|acquires?|buyback|bonus|"
                 r"surges?|soars?|jumps?|rall(y|ies|ied)|zooms?|skyrockets?|hits? (52-week|record|all-time) high)\b", re.I)
NEG = re.compile(r"\b(downgrade[sd]?|sell rating|strong sell|rated sell|bearish|target (cut|lowered)|probe|penalty|raid|fraud|sebi (order|notice)|"
                 r"ban|resign\w*|default|loss (widens|of)|profit (falls|drops|declines|slumps|down)|misses? estimates|"
                 r"weak (q[1-4]|results)|plunges?|slumps?|crash(es|ed)?|tanks?|sinks?|slides?|falls?|drops?|"
                 r"hits? 52-week low|pledge|block deal|stake sale|ofs|offer for sale)\b", re.I)


def score(title: str) -> int:
    return (1 if POS.search(title) else 0) - (1 if NEG.search(title) else 0)


def run(limit: int | None = None) -> dict:
    names = pd.read_csv(NAMES)
    day = datetime.now(IST)
    rows = []
    for k, r in enumerate(names.itertuples(index=False)):
        if limit and k >= limit:
            break
        sym, name = r.Symbol, re.sub(r"\s+(Ltd\.?|Limited)$", "", r._0.strip())
        words = re.sub(r"[^a-z0-9 ]", " ", name.lower()).split()
        keys = [sym.lower()] + ([" ".join(words[:2])] if len(words) >= 2 else words[:1])
        hl = [h for h in relevant(news(f"{name} share", n=10), sym, name)
              if any(re.search(r"\b" + re.escape(k) + r"\b", h["title"].lower()) for k in keys)]
        # news() asks for the last 2 days; keep it (dedupe across days happens in the evaluator)
        if hl:
            sc = [score(h["title"]) for h in hl]
            rows.append({"symbol": sym, "name": name, "score": max(-3, min(3, sum(sc))),
                         "label": reason_label(hl),
                         "headlines": [{"title": h["title"], "source": h["source"], "s": s} for h, s in zip(hl, sc)]})
        time.sleep(PAUSE)
    rec = {"run_at": day.isoformat(timespec="seconds"), "date": str(day.date()),
           "universe": int(min(len(names), limit or len(names))), "stocks_with_news": len(rows), "stocks": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{day.date()}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return rec


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only the first N companies (testing)")
    a = ap.parse_args()
    rec = run(a.limit)
    pos = sorted((s for s in rec["stocks"] if s["score"] >= 2), key=lambda s: -s["score"])
    neg = [s for s in rec["stocks"] if s["score"] <= -2]
    print(f"{rec['date']}: {rec['stocks_with_news']}/{rec['universe']} stocks had news | "
          f"strong positive {len(pos)} | strong negative {len(neg)}")
    for s in pos[:10]:
        print(f"  +{s['score']} {s['symbol']}: {s['headlines'][0]['title'][:100]}")


if __name__ == "__main__":
    main()
