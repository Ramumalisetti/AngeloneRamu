"""Momentum paper portfolio (PAPER money only) — runs beside Portfolio B for a 3-month comparison.

Rule (factor_rotation_lab.py, the bias-reduced variant that passed 2015-20 and 2021-26):
  At the LAST session of each month (and on the start day), rank Nifty 500 stocks by 12-1 momentum
  = close 21 sessions ago / close 252 sessions ago - 1. Eligible: >= 260 sessions of history, price > Rs 20,
  60-day median traded value >= Rs 25 crore/day, a bar on the decision day, and no unexplained > 30% gap
  in the last 260 sessions. Hold the top 30 equally weighted (Rs 3,00,000 / 30 each).
  Orders are decided on the close and filled at the NEXT session's open. Only names that leave the
  top 30 are sold; new names are bought with equity / 30 each (no re-weighting of holdings).
  Costs 0.15% per side (0.30% round trip, as tested). A name priced above 2x its allocation is skipped
  and the next-ranked name is used.

State: data/model_portfolio_mom/state.json, closed trades: ledger.csv.
Usage:
  python trading/execution/momentum_portfolio.py            # process up to the latest completed session
  python trading/execution/momentum_portfolio.py --dry-run  # show today's ranking, change nothing
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.execution import model_portfolio as mp  # noqa: E402

DIR = PROJECT_ROOT / "data" / "model_portfolio_mom"
TOP = 30
CAPITAL = 300_000.0
COST = 0.0015            # per side
MIN_TV_CR = 25.0
MIN_PX = 20.0


def rank(m: mp.Market, day: pd.Timestamp) -> pd.DataFrame:
    rows = []
    for sym, d in m.stocks.items():
        if day not in d.index:
            continue
        x = d.loc[:day]
        if len(x) < 260:
            continue
        c = x["close"].to_numpy(float)
        if c[-1] <= MIN_PX:
            continue
        tv = float((x["close"] * x["volume"]).iloc[-60:].median()) / 1e7
        if not np.isfinite(tv) or tv < MIN_TV_CR:
            continue
        gaps = (x["open"].iloc[-260:] / x["close"].shift(1).iloc[-260:] - 1).abs()
        if (gaps > 0.30).any():
            continue
        rows.append({"symbol": sym, "mom": c[-22] / c[-253] - 1, "close": c[-1], "tv_cr": round(tv, 1)})
    r = pd.DataFrame(rows)
    return r.sort_values("mom", ascending=False).reset_index(drop=True) if len(r) else r


def is_month_end(day: pd.Timestamp) -> bool:
    nxt = pd.bdate_range(day + pd.Timedelta(days=1), periods=1)[0]
    return nxt.month != day.month


def equity(s: dict, m: mp.Market, day) -> float:
    val = s["cash"]
    for p in s["positions"]:
        d = m.stocks.get(p["symbol"])
        if d is not None and day in d.index:
            p["last_px"] = float(d.at[day, "close"])
        val += p["qty"] * p["last_px"]
    return val


def decide(s: dict, m: mp.Market, day: pd.Timestamp) -> dict:
    eq = equity(s, m, day)
    alloc = eq / TOP
    r = rank(m, day)
    held = {p["symbol"] for p in s["positions"]}
    keep, buys = [], []
    for row in r.itertuples():
        if len(keep) + len(buys) >= TOP:
            break
        if row.symbol in held:
            keep.append(row.symbol)
        elif row.close <= 2 * alloc:
            buys.append({"symbol": row.symbol, "est_px": round(row.close, 2), "alloc": round(alloc),
                         "est_qty": max(1, math.floor(alloc / row.close)), "mom_%": round(row.mom * 100, 1)})
    sells = [p["symbol"] for p in s["positions"] if p["symbol"] not in keep]
    s["pending"] = [{"side": "SELL", "symbol": x, "decided": str(day.date())} for x in sells] + \
                   [{"side": "BUY", "decided": str(day.date()), **b} for b in buys]
    s["last_rebalance"] = str(day.date())
    return {"type": "rebalance", "day": str(day.date()), "sells": sells, "buys": buys, "keep": keep,
            "equity": round(eq), "ranked": len(r)}


def fill(s: dict, m: mp.Market, day: pd.Timestamp, ledger: list) -> list:
    done, left = [], []
    for o in s["pending"]:
        d = m.stocks.get(o["symbol"])
        if d is None or day not in d.index:
            if (day - pd.Timestamp(o["decided"])).days <= 7:
                left.append(o)              # no bar today (holiday / suspension): try again tomorrow
            continue
        px = float(d.at[day, "open"])
        if o["side"] == "SELL":
            p = next((p for p in s["positions"] if p["symbol"] == o["symbol"]), None)
            if p is None:
                continue
            s["cash"] += p["qty"] * px * (1 - COST)
            s["positions"].remove(p)
            pnl = p["qty"] * (px * (1 - COST) - p["entry_px"] * (1 + COST))
            ledger.append({"symbol": p["symbol"], "entry_date": p["entry_date"], "entry_px": p["entry_px"],
                           "exit_date": str(day.date()), "exit_px": px, "qty": p["qty"], "pnl_rs": round(pnl, 2)})
            done.append(("SELL", o["symbol"], p["qty"], px, pnl))
    for o in s["pending"]:
        if o["side"] != "BUY" or o in left:
            continue
        d = m.stocks.get(o["symbol"])
        if d is None or day not in d.index:
            continue
        px = float(d.at[day, "open"])
        qty = max(1, math.floor(o["alloc"] / px))
        qty = min(qty, math.floor(s["cash"] / (px * (1 + COST))))
        if qty < 1:
            continue
        s["cash"] -= qty * px * (1 + COST)
        s["positions"].append({"symbol": o["symbol"], "qty": qty, "entry_px": px, "entry_date": str(day.date()),
                               "last_px": px})
        done.append(("BUY", o["symbol"], qty, px, None))
    s["pending"] = left
    return done


def update(m: mp.Market, state_dir: Path = DIR, as_of=None) -> tuple[dict, list]:
    end = pd.Timestamp(as_of) if as_of else mp.last_completed_session(m)
    path = state_dir / "state.json"
    s = mp.load_state(path)
    new = not s
    if new:
        s = {"start_date": str(end.date()), "start_capital": CAPITAL, "cash": CAPITAL, "positions": [],
             "pending": [], "history": [], "last_rebalance": None, "last_processed": str((end - pd.Timedelta(days=1)).date())}
    days = [d for d in m.sessions() if pd.Timestamp(s["last_processed"]) < d <= end]
    events, ledger = [], []
    for day in days:
        if s["pending"]:
            f = fill(s, m, day, ledger)
            if f:
                events.append({"type": "filled", "day": str(day.date()), "fills": f})
        eq = equity(s, m, day)
        nf = m.bar("NIFTY", day)
        s["history"].append({"date": str(day.date()), "equity": round(eq, 2), "cash": round(s["cash"], 2),
                             "nifty": float(nf["close"]) if nf is not None else None})
        lr = pd.Timestamp(s["last_rebalance"]) if s["last_rebalance"] else None
        missed = lr is not None and day.to_period("M") > lr.to_period("M") + 1
        if lr is None or (is_month_end(day) and day > lr) or missed:
            events.append(decide(s, m, day))
        s["last_processed"] = str(day.date())
    mp.save_state(path, s)
    if ledger:
        lp = state_dir / "ledger.csv"
        pd.DataFrame(ledger).to_csv(lp, mode="a", header=not lp.exists(), index=False)
    return s, events


def _d(x) -> str:
    return pd.Timestamp(x).strftime("%d %b")


def text_te(s: dict, events: list) -> list[str]:
    """Telugu Telegram messages — only on rebalance and fill days (nothing on other days)."""
    msgs = []
    h = s["history"]
    status = ""
    if h:
        last, first = h[-1], h[0]
        ret = (last["equity"] / s["start_capital"] - 1) * 100
        nret = (last["nifty"] / first["nifty"] - 1) * 100 if first.get("nifty") and last.get("nifty") else 0.0
        status = (f"   విలువ ₹{last['equity']:,.0f} ({ret:+.2f}%) | Nifty అదే కాలంలో {nret:+.2f}% | "
                  f"{len(s['positions'])} stocks")
    for e in events:
        if e["type"] == "rebalance":
            L = [f"🚀 Momentum portfolio (paper) — నెల మార్పు {_d(e['day'])}",
                 f"   {e['ranked']} stocks లో గత 12 నెలల్లో ఎక్కువ పెరిగిన 30 (చివరి నెల వదిలి)"]
            if status:
                L.append(status)
            L.append("")
            if not e["sells"] and not e["buys"]:
                L.append("👉 మీకు: ఈ నెల మార్పులు లేవు. అన్నీ ఉంచండి.")
            else:
                L.append("👉 మీకు: రేపు open లో (paper):")
                if e["sells"]:
                    L.append(f"   అమ్మండి ({len(e['sells'])}): " + ", ".join(e["sells"]))
                if e["buys"]:
                    L.append(f"   కొనండి ({len(e['buys'])}) — ఒక్కో stock కి ~₹{e['buys'][0]['alloc']:,}:")
                    for b in e["buys"]:
                        L.append(f"   • {b['symbol']} ~{b['est_qty']} shares (₹{b['est_px']:,.0f}) | 12-1 నెలల పెరుగుదల {b['mom_%']:+.0f}%")
                if e["keep"]:
                    L.append(f"   ఉంచండి ({len(e['keep'])}): " + ", ".join(e["keep"]))
            L.append("   తదుపరి మార్పు: వచ్చే నెల చివరి trading రోజు")
            msgs.append("\n".join(L))
        elif e["type"] == "filled":
            b = [f"{x[1]} {x[2]}@₹{x[3]:,.0f}" for x in e["fills"] if x[0] == "BUY"]
            sl = [f"{x[1]} ({x[4]:+,.0f})" for x in e["fills"] if x[0] == "SELL"]
            L = [f"✅ Momentum portfolio — {_d(e['day'])} open లో paper trades జరిగాయి"]
            if sl:
                L.append("   అమ్మినవి (లాభం/నష్టం ₹): " + ", ".join(sl))
            if b:
                L.append(f"   కొన్నవి ({len(b)}): " + ", ".join(b))
            if status:
                L.append(status)
            msgs.append("\n".join(L))
    return msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--as-of")
    a = ap.parse_args()
    m = mp.Market(mp.N500_DIR)
    if a.dry_run:
        day = pd.Timestamp(a.as_of) if a.as_of else mp.last_completed_session(m)
        r = rank(m, day)
        print(f"{day.date()}: {len(r)} eligible stocks; top {TOP}:")
        print(r.head(TOP).to_string())
        return
    s, ev = update(m, as_of=a.as_of)
    for t in text_te(s, ev):
        print(t + "\n")


if __name__ == "__main__":
    main()
