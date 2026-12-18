"""Option-chain snapshot + analysis (NIFTY / BANKNIFTY) from Angel One live quotes.

For the chosen expiry, fetches every strike within +/- N strikes of ATM (FULL quote mode:
LTP, OI, volume, total buy/sell quantity, 5-level depth) and computes:
  - PCR by OI and by volume
  - Max pain
  - OI walls: top-3 call-OI strikes (resistance) and put-OI strikes (support)
  - ATM straddle price -> market-implied move to expiry
  - Implied volatility per strike (Black-Scholes, solved here; Angel's greeks API is often empty)
  - Order-flow: buy vs sell quantity imbalance for calls and puts, and near-ATM depth imbalance
  - OI change vs the previous snapshot of the same expiry (if one exists)

Angel One gives NO historical option chain, so each run is saved to data/option_chain/.
Run it daily (e.g. 15:20 IST) to build the history needed to backtest OI-based rules.

Usage:
  python trading/research/option_chain_snapshot.py                 # NIFTY + BANKNIFTY, nearest expiry
  python trading/research/option_chain_snapshot.py --name NIFTY --expiry-index 1 --strikes 25
"""

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.execution.daily_scanner import _create_api_client
from trading.research.smartapi_client import BASE_URL

OUT_DIR = PROJECT_ROOT / "data" / "option_chain"
SPOT_TOKENS = {"NIFTY": "99926000", "BANKNIFTY": "99926009"}
STEP = {"NIFTY": 50, "BANKNIFTY": 100}
RATE = 0.065


# ─────────────────────────────── helpers ───────────────────────────────

def quote(client, exch: str, tokens: list) -> list:
    out = []
    for k in range(0, len(tokens), 50):                       # API max 50 tokens per call
        r = requests.post(f"{BASE_URL}/rest/secure/angelbroking/market/v1/quote/",
                          json={"mode": "FULL", "exchangeTokens": {exch: tokens[k:k + 50]}},
                          headers=client.headers, timeout=15).json()
        out += (r.get("data") or {}).get("fetched", [])
    return out


def _ncdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs_price(s, k, t, r, vol, call: bool) -> float:
    if t <= 0 or vol <= 0:
        return max(0.0, (s - k) if call else (k - s))
    d1 = (math.log(s / k) + (r + vol * vol / 2) * t) / (vol * math.sqrt(t))
    d2 = d1 - vol * math.sqrt(t)
    if call:
        return s * _ncdf(d1) - k * math.exp(-r * t) * _ncdf(d2)
    return k * math.exp(-r * t) * _ncdf(-d2) - s * _ncdf(-d1)


def implied_vol(price, s, k, t, r, call: bool):
    intrinsic = max(0.0, (s - k) if call else (k - s))
    if price is None or price <= intrinsic + 0.05 or t <= 0:
        return None
    lo, hi = 0.01, 3.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if bs_price(s, k, t, r, mid, call) > price:
            hi = mid
        else:
            lo = mid
    return round((lo + hi) / 2 * 100, 2)


def max_pain(chain: pd.DataFrame) -> float:
    ks = chain["strike"].unique()
    calls = chain[chain["type"] == "CE"]
    puts = chain[chain["type"] == "PE"]
    pain = {x: (calls["oi"] * (x - calls["strike"]).clip(lower=0)).sum() +
               (puts["oi"] * (puts["strike"] - x).clip(lower=0)).sum() for x in ks}
    return float(min(pain, key=pain.get))


def depth_side(depth: dict, side: str) -> int:
    return int(sum(x.get("quantity", 0) for x in (depth or {}).get(side, [])))


# ─────────────────────────────── snapshot ───────────────────────────────

def snapshot(client, name: str, expiry_index: int, n_strikes: int) -> dict:
    scrips = json.loads((PROJECT_ROOT / "scrip_master.json").read_text(encoding="utf-8"))
    opts = pd.DataFrame([x for x in scrips if x.get("exch_seg") == "NFO" and x.get("instrumenttype") == "OPTIDX"
                         and x.get("name") == name])
    opts["exp"] = pd.to_datetime(opts["expiry"], format="%d%b%Y")
    opts["strike"] = opts["strike"].astype(float) / 100
    today = pd.Timestamp(datetime.now().date())
    exps = sorted(e for e in opts["exp"].unique() if e >= today)
    exp = exps[min(expiry_index, len(exps) - 1)]

    spot_q = quote(client, "NSE", [SPOT_TOKENS[name]])
    spot = float(spot_q[0]["ltp"]) if spot_q else None
    if not spot:
        raise RuntimeError("could not fetch spot")
    atm = round(spot / STEP[name]) * STEP[name]
    sel = opts[(opts["exp"] == exp) & ((opts["strike"] - atm).abs() <= n_strikes * STEP[name])]
    q = {x["symbolToken"]: x for x in quote(client, "NFO", sel["token"].tolist())}

    now = datetime.now()
    t_years = max((exp + pd.Timedelta(hours=15, minutes=30) - pd.Timestamp(now)).total_seconds(), 0) / (365 * 86400)
    rows = []
    for _, o in sel.iterrows():
        x = q.get(o["token"])
        if not x:
            continue
        typ = "CE" if o["symbol"].endswith("CE") else "PE"
        ltp = float(x.get("ltp") or 0)
        rows.append({"strike": o["strike"], "type": typ, "ltp": ltp, "oi": int(x.get("opnInterest") or 0),
                     "volume": int(x.get("tradeVolume") or 0), "buy_qty": int(x.get("totBuyQuan") or 0),
                     "sell_qty": int(x.get("totSellQuan") or 0), "depth_bid": depth_side(x.get("depth"), "buy"),
                     "depth_ask": depth_side(x.get("depth"), "sell"),
                     "iv": implied_vol(ltp, spot, o["strike"], t_years, RATE, typ == "CE"),
                     "symbol": x.get("tradingSymbol")})
    chain = pd.DataFrame(rows).sort_values(["strike", "type"]).reset_index(drop=True)

    # OI change vs previous snapshot of the same expiry
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prev_files = sorted(OUT_DIR.glob(f"{name}_{exp:%Y%m%d}_*.csv"))
    if prev_files:
        prev = pd.read_csv(prev_files[-1])[["strike", "type", "oi"]].rename(columns={"oi": "oi_prev"})
        chain = chain.merge(prev, on=["strike", "type"], how="left")
        chain["oi_chg"] = chain["oi"] - chain["oi_prev"]
    else:
        chain["oi_chg"] = None

    ce, pe = chain[chain["type"] == "CE"], chain[chain["type"] == "PE"]
    straddle = ce.loc[ce["strike"] == atm, "ltp"].sum() + pe.loc[pe["strike"] == atm, "ltp"].sum()
    near = chain[(chain["strike"] - atm).abs() <= 3 * STEP[name]]
    summary = {
        "time": now.strftime("%Y-%m-%d %H:%M"), "name": name, "expiry": exp.strftime("%Y-%m-%d"),
        "days_to_expiry": round(t_years * 365, 2), "spot": spot, "atm": atm,
        "pcr_oi": round(pe["oi"].sum() / max(ce["oi"].sum(), 1), 3),
        "pcr_volume": round(pe["volume"].sum() / max(ce["volume"].sum(), 1), 3),
        "max_pain": max_pain(chain),
        # walls only count on the correct side of price: resistance above, support below
        "call_walls_resistance": ce[ce["strike"] >= atm].nlargest(3, "oi")[["strike", "oi"]].values.tolist(),
        "put_walls_support": pe[pe["strike"] <= atm].nlargest(3, "oi")[["strike", "oi"]].values.tolist(),
        "atm_straddle": round(straddle, 2),
        "implied_move_pct": round(straddle / spot * 100, 2),
        "expected_range": [round(spot - straddle), round(spot + straddle)],
        "atm_iv_ce": ce.loc[ce["strike"] == atm, "iv"].squeeze() if (ce["strike"] == atm).any() else None,
        "atm_iv_pe": pe.loc[pe["strike"] == atm, "iv"].squeeze() if (pe["strike"] == atm).any() else None,
        "call_flow_buy_sell": round(ce["buy_qty"].sum() / max(ce["sell_qty"].sum(), 1), 3),
        "put_flow_buy_sell": round(pe["buy_qty"].sum() / max(pe["sell_qty"].sum(), 1), 3),
        "near_atm_depth_bid_ask": round(near["depth_bid"].sum() / max(near["depth_ask"].sum(), 1), 3),
        "biggest_call_oi_add": (ce.nlargest(1, "oi_chg")[["strike", "oi_chg"]].values.tolist() if ce["oi_chg"].notna().any() else None),
        "biggest_put_oi_add": (pe.nlargest(1, "oi_chg")[["strike", "oi_chg"]].values.tolist() if pe["oi_chg"].notna().any() else None),
    }
    stamp = now.strftime("%Y%m%d_%H%M")
    chain.to_csv(OUT_DIR / f"{name}_{exp:%Y%m%d}_{stamp}.csv", index=False)
    with open(OUT_DIR / "summary_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(summary, default=str) + "\n")
    return summary


def describe(s: dict) -> str:
    """Plain-language reading of the snapshot (descriptive, not a trade instruction)."""
    lines = [f"{s['name']} spot {s['spot']:.1f} | expiry {s['expiry']} ({s['days_to_expiry']} days)",
             f"  PCR (OI) {s['pcr_oi']}  |  PCR (volume) {s['pcr_volume']}  |  Max pain {s['max_pain']:.0f}",
             f"  Resistance (call OI walls): {[int(k) for k, _ in s['call_walls_resistance']]}",
             f"  Support    (put OI walls) : {[int(k) for k, _ in s['put_walls_support']]}",
             f"  ATM straddle {s['atm_straddle']} -> market expects +/-{s['implied_move_pct']}% "
             f"(range {s['expected_range'][0]} - {s['expected_range'][1]}) by expiry",
             f"  ATM IV  CE {s['atm_iv_ce']}%  PE {s['atm_iv_pe']}%",
             f"  Order flow (buy/sell qty): calls {s['call_flow_buy_sell']}  puts {s['put_flow_buy_sell']}  "
             f"| near-ATM depth bid/ask {s['near_atm_depth_bid_ask']}"]
    if s.get("biggest_call_oi_add"):
        lines.append(f"  OI change vs last snapshot: biggest call add {s['biggest_call_oi_add']}, put add {s['biggest_put_oi_add']}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="NIFTY,BANKNIFTY")
    ap.add_argument("--expiry-index", type=int, default=0)
    ap.add_argument("--strikes", type=int, default=20)
    args = ap.parse_args()
    client = _create_api_client()
    if not client:
        sys.exit("Angel One login failed (check .env)")
    for nm in args.name.split(","):
        try:
            print(describe(snapshot(client, nm, args.expiry_index, args.strikes)) + "\n")
        except Exception as e:
            print(f"{nm}: {e}")


if __name__ == "__main__":
    main()
