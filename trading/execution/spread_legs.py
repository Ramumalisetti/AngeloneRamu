"""Spread legs: exactly which option to BUY and which to SELL, with live premiums.

Spread types (strikes are rounded to the exchange strike step; ATM = nearest strike to spot):
  bull_call    BUY  ATM CE            SELL ATM+width CE        (debit, bullish)
  bear_put     BUY  ATM PE            SELL ATM-width PE        (debit, bearish)
  credit_put   SELL ATM-width PE      BUY  ATM-2*width PE      (credit, bullish/neutral; "bull put")
  credit_call  SELL ATM+width CE      BUY  ATM+2*width CE      (credit, bearish/neutral; "bear call")
  calendar     SELL near-expiry ATM   BUY  next-expiry ATM      (same strike & type; debit, neutral)
  iron_condor  SELL ATM±m CE/PE       BUY  ATM±2m CE/PE         (credit, neutral; m = ATM straddle price)
Defaults: width NIFTY 100, BANKNIFTY 300, SENSEX 300; nearest expiry (calendar: nearest + next).
Override with --width, --strike (centre strike instead of ATM), --expiry-index, --type for calendar.

Prices come from Angel One FULL quotes: LTP plus best bid/ask. "Realistic" net uses the ask for legs
you buy and the bid for legs you sell (what a market order would pay); "LTP" net uses last prices.
Payoffs are at expiry, per lot (lot size from the scrip master). Calendar max profit is not fixed.

Usage:
  python trading/execution/spread_legs.py NIFTY bull_call
  python trading/execution/spread_legs.py BANKNIFTY credit_put --width 500
  python trading/execution/spread_legs.py NIFTY calendar --type PE
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

IST = ZoneInfo("Asia/Kolkata")
UNDERLYING = {"NIFTY": ("NFO", "NSE", "99926000", 50, 100),
              "BANKNIFTY": ("NFO", "NSE", "99926009", 100, 300),
              "SENSEX": ("BFO", "BSE", "99919000", 100, 300)}
_CHAIN: dict = {}


def chain(name: str) -> pd.DataFrame:
    if name not in _CHAIN:
        seg = UNDERLYING[name][0]
        scr = json.loads((PROJECT_ROOT / "scrip_master.json").read_text(encoding="utf-8"))
        o = pd.DataFrame([x for x in scr if x.get("exch_seg") == seg and x.get("name") == name
                          and x.get("instrumenttype") == "OPTIDX"])
        o["exp"] = pd.to_datetime(o["expiry"], format="%d%b%Y")
        o["strike_f"] = o["strike"].astype(float) / 100
        o["type"] = o["symbol"].str[-2:]
        o["lot"] = o["lotsize"].astype(int)
        _CHAIN[name] = o
    return _CHAIN[name]


def expiries(name: str) -> list:
    today = pd.Timestamp(datetime.now(IST).date())
    return sorted(e for e in chain(name)["exp"].unique() if e >= today)


def contract(name, exp, strike, typ):
    o = chain(name)
    x = o[(o["exp"] == exp) & (o["strike_f"] == strike) & (o["type"] == typ)]
    return None if x.empty else x.iloc[0]


def _q(client, seg, tokens):
    from trading.research.option_chain_snapshot import quote
    return {x["symbolToken"]: x for x in quote(client, seg, tokens)}


def build(client, name: str, kind: str, width: float | None = None, centre: float | None = None,
          expiry_index: int = 0, cal_type: str = "CE") -> dict:
    seg, spot_seg, spot_tok, step, default_w = UNDERLYING[name]
    width = width or default_w
    spot_q = _q(client, spot_seg, [spot_tok]).get(spot_tok)
    spot = float(spot_q["ltp"]) if spot_q else None
    if spot is None:
        raise RuntimeError("spot quote unavailable")
    atm = centre if centre else round(spot / step) * step
    exps = expiries(name)
    e0 = exps[min(expiry_index, len(exps) - 1)]

    if kind == "iron_condor":
        # 1-sigma move implied by the market: the ATM straddle price, rounded outward to the strike step
        ce, pe = contract(name, e0, atm, "CE"), contract(name, e0, atm, "PE")
        qq = _q(client, seg, [ce["token"], pe["token"]])
        straddle = float(qq[ce["token"]]["ltp"]) + float(qq[pe["token"]]["ltp"])
        em = width if width and width != default_w else max(step, math.ceil(straddle / step) * step)
        legs_spec_ic = [("SELL", e0, atm + em, "CE"), ("SELL", e0, atm - em, "PE"),
                        ("BUY", e0, atm + 2 * em, "CE"), ("BUY", e0, atm - 2 * em, "PE")]
    legs_spec = legs_spec_ic if kind == "iron_condor" else {
        "bull_call":   [("BUY", e0, atm, "CE"), ("SELL", e0, atm + width, "CE")],
        "bear_put":    [("BUY", e0, atm, "PE"), ("SELL", e0, atm - width, "PE")],
        "credit_put":  [("SELL", e0, atm - width, "PE"), ("BUY", e0, atm - 2 * width, "PE")],
        "credit_call": [("SELL", e0, atm + width, "CE"), ("BUY", e0, atm + 2 * width, "CE")],
        "calendar":    [("SELL", e0, atm, cal_type),
                        ("BUY", exps[min(expiry_index + 1, len(exps) - 1)], atm, cal_type)],
    }.get(kind)

    rows = []
    for action, exp, k, typ in legs_spec:
        c = contract(name, exp, k, typ)
        if c is None:
            raise RuntimeError(f"no contract for {name} {exp.date()} {k} {typ}")
        rows.append({"action": action, "symbol": c["symbol"], "token": c["token"], "strike": k, "type": typ,
                     "expiry": str(exp.date()), "lot": int(c["lot"])})
    q = _q(client, seg, [r["token"] for r in rows])
    for r in rows:
        x = q.get(r["token"], {})
        d = x.get("depth") or {}
        bid = (d.get("buy") or [{}])[0].get("price") if d else None
        ask = (d.get("sell") or [{}])[0].get("price") if d else None
        r.update(ltp=float(x.get("ltp") or 0), bid=float(bid) if bid else None, ask=float(ask) if ask else None,
                 oi=int(x.get("opnInterest") or 0))

    lot = rows[0]["lot"]
    sign = {"BUY": -1, "SELL": 1}                       # cash flow: buy pays, sell receives
    net_ltp = sum(sign[r["action"]] * r["ltp"] for r in rows)
    real = [(r["ask"] if r["action"] == "BUY" else r["bid"]) for r in rows]
    net_real = sum(sign[r["action"]] * p for r, p in zip(rows, real)) if all(real) else None
    w = abs(rows[1]["strike"] - rows[0]["strike"])

    def payoff(net):
        if net is None:
            return {}
        if kind == "iron_condor":
            wing = abs(rows[2]["strike"] - rows[0]["strike"])
            return {"net_credit": round(net, 2), "max_profit_rs": round(net * lot),
                    "max_loss_rs": round((wing - net) * lot),
                    "breakeven": f"{rows[1]['strike'] - net:,.0f} / {rows[0]['strike'] + net:,.0f}"}
        if kind in ("bull_call", "bear_put"):
            debit = -net
            be = rows[0]["strike"] + debit if kind == "bull_call" else rows[0]["strike"] - debit
            return {"net_debit": round(debit, 2), "max_profit_rs": round((w - debit) * lot), "max_loss_rs": round(debit * lot),
                    "breakeven": round(be, 1)}
        if kind in ("credit_put", "credit_call"):
            be = rows[0]["strike"] - net if kind == "credit_put" else rows[0]["strike"] + net
            return {"net_credit": round(net, 2), "max_profit_rs": round(net * lot), "max_loss_rs": round((w - net) * lot),
                    "breakeven": round(be, 1)}
        return {"net_debit": round(-net, 2), "max_loss_rs": round(-net * lot),
                "max_profit_rs": None, "breakeven": "depends on volatility; best if price sits near the strike at near expiry"}

    return {"underlying": name, "spot": spot, "kind": kind, "width": w, "lot": lot, "legs": rows,
            "ltp_based": payoff(net_ltp), "realistic": payoff(net_real), "time": datetime.now(IST).strftime("%H:%M")}


LABEL = {"bull_call": "BULL CALL SPREAD (debit, bullish)", "bear_put": "BEAR PUT SPREAD (debit, bearish)",
         "credit_put": "BULL PUT / CREDIT PUT SPREAD (credit, bullish-neutral)",
         "credit_call": "BEAR CALL / CREDIT CALL SPREAD (credit, bearish-neutral)",
         "calendar": "CALENDAR SPREAD (debit, neutral)",
         "iron_condor": "IRON CONDOR (credit, neutral; strikes = ATM straddle away, wings twice that)"}


def to_text(s: dict) -> str:
    L = [f"{s['underlying']} {LABEL[s['kind']]} | spot {s['spot']:,.1f} | {s['time']} | lot {s['lot']}"]
    for r in s["legs"]:
        ba = f" (bid {r['bid']} / ask {r['ask']})" if r["bid"] and r["ask"] else ""
        L.append(f"  {r['action']:4s} {r['symbol']}  [{r['expiry']} {r['strike']:.0f} {r['type']}]  LTP {r['ltp']:.2f}{ba}")
    for lab, p in (("At LTP", s["ltp_based"]), ("Realistic (ask/bid)", s["realistic"])):
        if not p:
            continue
        net = f"credit {p['net_credit']}" if "net_credit" in p else f"debit {p['net_debit']}"
        mp = f"Rs {p['max_profit_rs']:,}" if p.get("max_profit_rs") is not None else "not fixed"
        be = f"{p['breakeven']:,}" if isinstance(p["breakeven"], (int, float)) else str(p["breakeven"])
        L.append(f"  {lab}: net {net} pts | max profit {mp} | max loss Rs {p['max_loss_rs']:,} | breakeven {be}")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=list(UNDERLYING))
    ap.add_argument("kind", choices=list(LABEL))
    ap.add_argument("--width", type=float)
    ap.add_argument("--strike", type=float, help="centre strike instead of ATM")
    ap.add_argument("--expiry-index", type=int, default=0)
    ap.add_argument("--type", default="CE", choices=["CE", "PE"], help="option type for calendar")
    args = ap.parse_args()
    from trading.execution.daily_scanner import _create_api_client
    client = _create_api_client()
    print(to_text(build(client, args.name, args.kind, args.width, args.strike, args.expiry_index, args.type)))


if __name__ == "__main__":
    main()
