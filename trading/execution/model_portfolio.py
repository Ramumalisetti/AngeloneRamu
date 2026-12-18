"""Model portfolio tracker — PAPER money only, following the validated strategies.

Starts with Rs 3,00,000 (paper) on the first day it processes and only takes signals that appear
from then on (it never buys positions the strategies opened before its start — no chasing run-ups).

Strategies and rules (unchanged from the backtests):
  Stocks (Nifty 50), up to 70% of equity:
    ACC   Accumulation Day: volume >= 2x 50-day avg, up >= 1%, close in top 25% of range, above 50-DMA.
          Exit: close < stop (3-day low - 0.5 ATR), close < 20-EMA (from the day after entry), or 40 sessions.
    BAND  Lower Bollinger touch + EFI(2) turns up + OBV not at its 20-day low + above 200-DMA.
          Exit: close < stop, close >= upper band, or 20 sessions.
  Index (NIFTY as an ETF proxy, no leverage):
    TOM   Turn-of-Month window, 15% of equity.
    AROON Aroon 25 trend (enters only on a NEW crossover), 15% of equity.

Risk rules: 1% of equity at risk per stock trade (qty = risk / (close - stop)), max 10% of equity per
stock, max 10 stocks, max 3 per sector, no leverage. Orders are decided on a close and filled at the
next session's open. Costs: stocks 0.15% per side, index ETF 0.025% per side.

State: data/model_portfolio/state.json, closed trades: data/model_portfolio/ledger.csv.
Running it twice for the same date does nothing. During market hours today's unfinished candle is
ignored. Limitation: a split while a position is open would need the stored entry price adjusted.

Variant B (data/model_portfolio_b/, universe = Nifty 500 in data/stock_daily_n500) trades ONE rule
(from 2026-12-04): strategy tag F52 = the FIRST close above the prior 52-week high after 120 sessions
without one, with an accumulation cluster (2nd accumulation day within 10 sessions) in the last 10
sessions; exit on a close below the 50-DMA, stop 3-day low - 0.5 ATR, max 120 sessions. No index legs,
so stocks may use up to 100% of equity; sector cap applies only to names in the sector map.
See multibagger_study.py. (Dec 3-4 it ran an earlier B rule; it only opened a DRREDDY BAND position,
which is managed to its own exit.)

Usage:
  python trading/execution/model_portfolio.py                      # process the latest completed session
  python trading/execution/model_portfolio.py --variant B          # same for portfolio B
  python trading/execution/model_portfolio.py --replay-from 2026-11-03 --state-dir <dir>   # test replay
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import trading.research.nifty_swing_strategies as ns
import trading.research.nifty_ai_lab as lab
import trading.research.efi_obv_vp_strategy as st
import trading.research.institutional_footprint_lab as fp
import trading.execution.daily_signals as ds

IST = ZoneInfo("Asia/Kolkata")
DEFAULT_DIR = PROJECT_ROOT / "data" / "model_portfolio"
START_CAPITAL = 300_000.0
RISK_PER_TRADE = 0.01
MAX_POS_FRAC = 0.10
MIN_POS_FRAC = 0.03       # skip "dust" positions when the stock sleeve is nearly full
MAX_STOCKS = 10
MAX_PER_SECTOR = 3
STOCK_SLEEVE = 0.70
INDEX_LEG_FRAC = 0.15
COST = {"stock": 0.0015, "index": 0.00025}       # per side

SECTOR = {}
for sec, names in {
    "Banks/Fin": ["AXISBANK", "HDFCBANK", "ICICIBANK", "KOTAKBANK", "SBIN", "BAJFINANCE", "BAJAJFINSV",
                  "SHRIRAMFIN", "JIOFIN", "HDFCLIFE", "SBILIFE"],
    "IT": ["TCS", "INFY", "HCLTECH", "TECHM", "WIPRO"],
    "Pharma/Health": ["SUNPHARMA", "CIPLA", "DRREDDY", "APOLLOHOSP", "MAXHEALTH"],
    "Auto": ["MARUTI", "M&M", "TMPV", "BAJAJ-AUTO", "EICHERMOT"],
    "Consumer": ["ITC", "HINDUNILVR", "NESTLEIND", "TATACONSUM", "ASIANPAINT", "TITAN", "TRENT", "ETERNAL", "INDIGO"],
    "Metals/Energy": ["TATASTEEL", "JSWSTEEL", "HINDALCO", "COALINDIA", "ONGC", "NTPC", "POWERGRID", "RELIANCE"],
    "Infra/Other": ["ADANIENT", "ADANIPORTS", "LT", "BEL", "ULTRACEMCO", "GRASIM", "BHARTIARTL"],
}.items():
    for n in names:
        SECTOR[n] = sec


# ─────────────────────────────── data ───────────────────────────────

class Market:
    """All indicator frames computed once on the full history; queries slice rows <= as_of."""

    def __init__(self, data_dir: Path | None = None):
        self.stocks = {}
        for f in sorted((data_dir or st.DATA_DIR).glob("*.csv")):
            try:
                d = st.load_stock(f)
            except Exception:
                continue
            if len(d) < 300:
                continue
            a = st.indicators(d)
            b = fp.prepare(d)
            a["ema20"] = b["ema20"].values
            a["sma50"] = b["sma50"].values
            a["acc_sig"] = b["sig_Accumulation day"].values
            a["vol_x"] = (b["volume"] / b["vol50"]).values
            # Cluster entry (accumulation_cluster_lab.py): 2nd accumulation day within 10 sessions
            acc_raw = ((b["volume"] >= 2 * b["vol50"]) & (b["close"] / b["close"].shift(1) - 1 >= 0.01)
                       & (b["clv"] >= 0.75))
            c10 = acc_raw.astype(int).rolling(10).sum()
            clu = (c10 >= 2) & (c10.shift(1) < 2) & acc_raw & (b["close"] > b["sma50"])
            a["clu_sig"] = clu.values
            # FIRST 52-week-high cross after 120 sessions without one, with an accumulation cluster
            # in the last 10 sessions (multibagger_study.py, "first cross + cluster")
            hh = b["high"].rolling(252).max().shift(1)
            new_high = (b["close"] > hh).astype(float)
            first_cross = (new_high == 1) & (new_high.shift(1).rolling(120).max() == 0) & hh.notna()
            a["f52_sig"] = (first_cross & clu.astype(int).rolling(10, min_periods=1).max().astype(bool)).values
            self.stocks[f.stem] = a.set_index("date")
        self.nifty = lab.add_trend_indicators(ns.add_indicators(ns.load_data()))

    def sessions(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.nifty["date"])

    def bar(self, sym: str, day: pd.Timestamp):
        if sym == "NIFTY":
            x = self.nifty[self.nifty["date"] == day]
            return None if x.empty else x.iloc[0]
        d = self.stocks.get(sym)
        return None if d is None or day not in d.index else d.loc[day]

    def nifty_upto(self, day):
        return self.nifty[self.nifty["date"] <= day].reset_index(drop=True)


def last_completed_session(m: Market) -> pd.Timestamp:
    days = m.sessions()
    last = days[-1]
    now = datetime.now(IST)
    if last.date() == now.date() and now.time() < dtime(15, 35):
        return days[-2]                      # today's candle is still forming
    return last


# ─────────────────────────────── state ───────────────────────────────

def load_state(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_state(path: Path, s: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(s, indent=2, default=str), encoding="utf-8")


def equity(s: dict, m: Market, day) -> float:
    val = s["cash"]
    for p in s["positions"]:
        b = m.bar(p["symbol"], day)
        px = float(b["close"]) if b is not None else p["last_px"]
        p["last_px"] = px
        val += p["qty"] * px
    return val


# ─────────────────────────────── one trading day ───────────────────────────────

def process_day(s: dict, m: Market, day: pd.Timestamp, ledger: list, variant: str = "A") -> list:
    """Fill yesterday's orders at today's open, mark to market, then decide tomorrow's orders."""
    actions = []
    dstr = str(day.date())

    # 1) fills at today's open
    still_pending = []
    for o in s["pending"]:
        if o["order_date"] >= dstr:
            still_pending.append(o); continue
        b = m.bar(o["symbol"], day)
        if b is None:                                         # no bar (holiday for that series) -> wait
            still_pending.append(o); continue
        kind = "index" if o["symbol"] == "NIFTY" else "stock"
        if o["action"] == "SELL":
            p = next((x for x in s["positions"] if x["id"] == o["pos_id"]), None)
            if p is None:
                continue
            px = float(b["open"]) * (1 - COST[kind])
            s["cash"] += p["qty"] * px
            pnl = p["qty"] * (px - p["entry_px"])
            ledger.append({"strategy": p["strategy"], "symbol": p["symbol"], "qty": p["qty"],
                           "entry_date": p["entry_date"], "entry_px": round(p["entry_px"], 2),
                           "exit_date": dstr, "exit_px": round(px, 2), "pnl_rs": round(pnl, 2),
                           "ret_pct": round((px / p["entry_px"] - 1) * 100, 2), "reason": o["reason"]})
            s["positions"].remove(p)
            actions.append(f"SOLD {p['symbol']} ({p['strategy']}) {p['qty']:g} @ {px:,.2f}  P&L Rs {pnl:+,.0f}  [{o['reason']}]")
        else:
            px = float(b["open"]) * (1 + COST[kind])
            qty = o["qty"]
            if kind == "stock":
                qty = min(qty, math.floor(s["cash"] / px))
            else:
                qty = min(qty, s["cash"] / px)
            if qty <= 0:
                actions.append(f"SKIPPED {o['symbol']} — not enough cash"); continue
            s["cash"] -= qty * px
            s["next_id"] += 1
            s["positions"].append({"id": s["next_id"], "strategy": o["strategy"], "symbol": o["symbol"],
                                   "qty": qty, "entry_date": dstr, "entry_px": px, "stop": o.get("stop"),
                                   "sector": SECTOR.get(o["symbol"], "Index" if o["symbol"] == "NIFTY" else "Other"), "last_px": px})
            stop_txt = f" stop {o['stop']:,.2f}" if o.get("stop") else ""
            actions.append(f"BOUGHT {o['symbol']} ({o['strategy']}) {qty:g} @ {px:,.2f}{stop_txt}")
    s["pending"] = still_pending

    eq = equity(s, m, day)
    nd = m.nifty_upto(day)

    # 2) exits decided on today's close
    pending_pos = {o.get("pos_id") for o in s["pending"] if o["action"] == "SELL"}
    tom = ds.turn_of_month(nd)
    ar_pos, ar_pending = ds.replay_state(nd, lab.make_aroon())
    for p in s["positions"]:
        if p["id"] in pending_pos:
            continue
        b = m.bar(p["symbol"], day)
        if b is None:
            continue
        held = int(((m.sessions() > pd.Timestamp(p["entry_date"])) & (m.sessions() <= day)).sum())
        c = float(b["close"])
        reason = None
        if p["strategy"] == "ACC":
            reason = ("stop" if c < p["stop"] else "close < 20-EMA" if held > 0 and c < b["ema20"]
                      else "40 sessions" if held >= 40 else None)
        elif p["strategy"] in ("CLU", "F52"):
            reason = ("stop" if c < p["stop"] else "close < 50-DMA" if held > 0 and c < b["sma50"]
                      else "120 sessions" if held >= 120 else None)
        elif p["strategy"] == "BAND":
            reason = ("stop" if c < p["stop"] else "target: upper band" if c >= b["bb_up"]
                      else "20 sessions" if held >= 20 else None)
        elif p["strategy"] == "TOM":
            reason = None if tom["in_window_tomorrow"] else "window ends"
        elif p["strategy"] == "AROON":
            reason = "Aroon reversal" if (ar_pending == "exit" or ar_pos is None) else None
        if reason:
            s["pending"].append({"action": "SELL", "symbol": p["symbol"], "pos_id": p["id"],
                                 "order_date": dstr, "reason": reason, "strategy": p["strategy"]})
            actions.append(f"ORDER: sell {p['symbol']} at next open ({reason})")

    # 3) new entries decided on today's close
    held_syms = {p["symbol"] for p in s["positions"]} | {o["symbol"] for o in s["pending"]}
    nclose = float(nd["close"].iat[-1])

    def leg_active(strat):
        return (any(p["strategy"] == strat for p in s["positions"])
                or any(o["strategy"] == strat and o["action"] == "BUY" for o in s["pending"]))

    index_legs = variant != "B"              # portfolio B trades only its single stock rule
    if index_legs and tom["action"].startswith("BUY") and not leg_active("TOM"):
        qty = INDEX_LEG_FRAC * eq / nclose
        s["pending"].append({"action": "BUY", "symbol": "NIFTY", "qty": qty, "strategy": "TOM", "order_date": dstr})
        actions.append(f"ORDER: buy NIFTY ETF-proxy {qty:.2f} units at next open (Turn-of-Month)")
    if index_legs and ar_pending == 1 and not leg_active("AROON"):
        qty = INDEX_LEG_FRAC * eq / nclose
        s["pending"].append({"action": "BUY", "symbol": "NIFTY", "qty": qty, "strategy": "AROON", "order_date": dstr})
        actions.append(f"ORDER: buy NIFTY ETF-proxy {qty:.2f} units at next open (Aroon crossover)")

    cands = []
    for sym, d in m.stocks.items():
        if sym in held_syms or day not in d.index:
            continue
        i = d.index.get_loc(day)
        if i < 3:
            continue
        r = d.iloc[i]
        stop = float(d["low"].iloc[i - 2:i + 1].min() - 0.5 * r["atr"])
        if variant == "B":
            if bool(r["f52_sig"]):
                cands.append((0, -float(r["vol_x"]), sym, "F52", float(r["close"]), stop))
            continue                         # B: no Accumulation / BAND entries
        if bool(r["acc_sig"]):
            cands.append((0, -float(r["vol_x"]), sym, "ACC", float(r["close"]), stop))
        efi = d["efi2"]
        if (bool(r["touch_dn"]) and r["close"] > r["bb_dn"] and r["close"] > r["sma200"]
                and efi.iat[i] > 0 >= efi.iat[i - 1] and r["obv_rank"] >= 0.30):
            cands.append((1, 0.0, sym, "BAND", float(r["close"]), stop))
    cands.sort()
    stock_pos = [p for p in s["positions"] if p["symbol"] != "NIFTY"]
    open_cnt = len(stock_pos) + sum(1 for o in s["pending"] if o["action"] == "BUY" and o["symbol"] != "NIFTY")
    sector_cnt = {}
    for p in stock_pos:
        sector_cnt[p["sector"]] = sector_cnt.get(p["sector"], 0) + 1
    exposure = sum(p["qty"] * p["last_px"] for p in stock_pos)
    committed = sum(o["qty"] * o["est_px"] for o in s["pending"] if o["action"] == "BUY" and o["symbol"] != "NIFTY")
    taken = set()
    sleeve = 1.0 if variant == "B" else STOCK_SLEEVE   # B has no index legs, so stocks may use all equity
    for _, _, sym, strat, close, stop in cands:
        if sym in taken or open_cnt >= MAX_STOCKS:
            continue
        sec = SECTOR.get(sym)                 # Nifty 500 names outside the map: no sector cap (unknown)
        if (sec is not None and sector_cnt.get(sec, 0) >= MAX_PER_SECTOR) or close <= stop:
            continue
        sec = sec or f"?{sym}"
        qty = math.floor(min(RISK_PER_TRADE * eq / (close - stop), MAX_POS_FRAC * eq / close))
        room = sleeve * eq - exposure - committed
        qty = min(qty, math.floor(max(room, 0) / close))
        if qty < 1 or qty * close < MIN_POS_FRAC * eq:
            continue
        if variant == "B":
            # B buys at ~15:15 on the signal day (portfolio_b_preclose.py alert); the close stands in for that
            # price. Tested: after B signals the next open gapped up +0.62% / +0.72% on average.
            px = close * (1 + COST["stock"])
            qty = min(qty, math.floor(s["cash"] / px))
            if qty < 1:
                continue
            s["cash"] -= qty * px
            s["next_id"] += 1
            s["positions"].append({"id": s["next_id"], "strategy": strat, "symbol": sym, "qty": qty,
                                   "entry_date": dstr, "entry_px": px, "stop": round(stop, 2),
                                   "sector": SECTOR.get(sym, "Other"), "last_px": close})
            exposure += qty * close
            open_cnt += 1
            sector_cnt[sec] = sector_cnt.get(sec, 0) + 1
            taken.add(sym)
            actions.append(f"BOUGHT {sym} ({strat}) {qty} @ {px:,.2f} at the close (= the 15:15 buy), stop {stop:,.2f} "
                           f"(risk Rs {qty * (close - stop):,.0f})")
            continue
        s["pending"].append({"action": "BUY", "symbol": sym, "qty": qty, "stop": round(stop, 2), "strategy": strat,
                             "order_date": dstr, "est_px": close})
        committed += qty * close
        open_cnt += 1
        sector_cnt[sec] = sector_cnt.get(sec, 0) + 1
        taken.add(sym)
        actions.append(f"ORDER: buy {sym} ({strat}) {qty} shares at next open, stop {stop:,.2f} "
                       f"(risk Rs {qty * (close - stop):,.0f})")

    s["history"].append({"date": dstr, "equity": round(eq, 2), "cash": round(s["cash"], 2), "nifty": round(nclose, 2)})
    s["last_processed"] = dstr
    return actions


VARIANT_LABEL = {"A": "A: Nifty 50 — Accumulation Day + 20-EMA exit (+ Band, Turn-of-Month, Aroon)",
                 "B": "B: Nifty 500 — FIRST 52w-high cross + accumulation cluster, 50-DMA exit"}
DIR_B = PROJECT_ROOT / "data" / "model_portfolio_b"
N500_DIR = PROJECT_ROOT / "data" / "stock_daily_n500"


def update(state_dir: Path = DEFAULT_DIR, as_of=None, replay_from=None, m: Market | None = None,
           variant: str = "A") -> tuple[dict, list]:
    """Process every completed session since the last run. A new state remembers its variant."""
    m = m or Market()
    end = pd.Timestamp(as_of) if as_of else last_completed_session(m)
    path = state_dir / "state.json"
    s = load_state(path)
    if not s:
        start = pd.Timestamp(replay_from) if replay_from else end
        s = {"start_date": str(start.date()), "start_capital": START_CAPITAL, "cash": START_CAPITAL,
             "positions": [], "pending": [], "history": [], "next_id": 0, "variant": variant,
             "last_processed": str((start - pd.Timedelta(days=1)).date())}
    variant = s.get("variant", "A")
    days = [d for d in m.sessions() if pd.Timestamp(s["last_processed"]) < d <= end]
    ledger, log = [], []
    for day in days:
        acts = process_day(s, m, day, ledger, variant)
        log.append((str(day.date()), acts))
    save_state(path, s)
    if ledger:
        lp = state_dir / "ledger.csv"
        df = pd.DataFrame(ledger)
        df.to_csv(lp, mode="a", header=not lp.exists(), index=False)
    return s, log


def summary_text(s: dict, log: list, state_dir: Path = DEFAULT_DIR) -> str:
    h = s["history"]
    if not h:
        return "MODEL PORTFOLIO (paper): not started yet"
    last, first = h[-1], h[0]
    eq = last["equity"]
    ret = (eq / s["start_capital"] - 1) * 100
    nret = (last["nifty"] / first["nifty"] - 1) * 100 if first.get("nifty") else 0.0
    label = VARIANT_LABEL.get(s.get("variant", "A"), "")
    L = [f"MODEL PORTFOLIO {label} (paper, started {s['start_date']} with Rs {s['start_capital']:,.0f})",
         f"  Equity Rs {eq:,.0f} ({ret:+.2f}%) | cash Rs {last['cash']:,.0f} | NIFTY since start {nret:+.2f}%"]
    for p in s["positions"]:
        pr = (p["last_px"] / p["entry_px"] - 1) * 100
        stop = f" stop {p['stop']:,.2f}" if p.get("stop") else ""
        L.append(f"  • {p['symbol']} ({p['strategy']}) {p['qty']:g} @ {p['entry_px']:,.2f} -> {p['last_px']:,.2f} "
                 f"({pr:+.2f}%){stop}")
    if not s["positions"]:
        L.append("  • no open positions")
    for o in s["pending"]:
        L.append(f"  ⏳ next open: {o['action']} {o['symbol']} ({o['strategy']})")
    if log:
        for day, acts in log[-1:]:
            for a in acts:
                L.append(f"  {day}: {a}")
    lp = state_dir / "ledger.csv"
    if lp.exists():
        t = pd.read_csv(lp)
        if len(t):
            L.append(f"  Closed trades: {len(t)} | win {(t['pnl_rs'] > 0).mean() * 100:.0f}% | "
                     f"realised Rs {t['pnl_rs'].sum():+,.0f}")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of")
    ap.add_argument("--replay-from", help="start the paper portfolio on this date (only for a new state)")
    ap.add_argument("--variant", choices=["A", "B"], default="A",
                    help="A = Accumulation + 20-EMA; B = Accumulation cluster + 50-DMA (new states only)")
    ap.add_argument("--state-dir", help="default: data/model_portfolio (A) or data/model_portfolio_b (B)")
    args = ap.parse_args()
    sd = Path(args.state_dir) if args.state_dir else (DIR_B if args.variant == "B" else DEFAULT_DIR)
    m = Market(N500_DIR if args.variant == "B" else None)
    s, log = update(sd, args.as_of, args.replay_from, m=m, variant=args.variant)
    for day, acts in log:
        for a in acts:
            print(f"{day}  {a}")
    print()
    print(summary_text(s, log, sd))


if __name__ == "__main__":
    main()
