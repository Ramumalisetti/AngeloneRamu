"""Download CRUDEOIL futures + an option strike ladder (5-minute candles + OI) from Angel One.

Angel One serves history only for contracts that are still listed, so this covers the CURRENT option
expiry (expired months are gone from the scrip master). Strikes: every 50-pt strike within the futures'
low/high over the period, +-150 pts. Output (long format, ready for crude_option_scalp_lab.py):
  data/crude_options/fut_5m.csv   datetime,open,high,low,close,volume,oi
  data/crude_options/opt_5m.csv   datetime,strike,type,open,high,low,close,volume,oi

Usage:
  python trading/research/download_crude_options.py [--days 60] [--expiry 16DEC2026]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.execution.daily_scanner import _create_api_client  # noqa: E402
from trading.research.smartapi_client import BASE_URL  # noqa: E402

OUT = PROJECT_ROOT / "data" / "crude_options"
FMT = "%Y-%m-%d %H:%M"


def candles(client, token, start, end) -> pd.DataFrame:
    for attempt in range(5):
        r = client.get_candle_data("MCX", token, "FIVE_MINUTE", start.strftime(FMT), end.strftime(FMT))
        if r.get("rate_limited"):
            time.sleep(3 * (attempt + 1)); continue
        break
    d = pd.DataFrame(r.get("data") or [], columns=["datetime", "open", "high", "low", "close", "volume"])
    return d


def oi(client, token, start, end) -> pd.DataFrame:
    url = f"{BASE_URL}/rest/secure/angelbroking/historical/v1/getOIData"
    payload = {"exchange": "MCX", "symboltoken": token, "interval": "FIVE_MINUTE",
               "fromdate": start.strftime(FMT), "todate": end.strftime(FMT)}
    for attempt in range(5):
        try:
            resp = requests.post(url, json=payload, headers=client.headers, timeout=20)
            if resp.status_code in (403, 429):
                time.sleep(3 * (attempt + 1)); continue
            data = resp.json().get("data") or []
            d = pd.DataFrame(data)
            if d.empty:
                return pd.DataFrame(columns=["datetime", "oi"])
            return d.rename(columns={"time": "datetime"})[["datetime", "oi"]]
        except Exception:
            time.sleep(2)
    return pd.DataFrame(columns=["datetime", "oi"])


def with_oi(client, token, start, end) -> pd.DataFrame:
    c = candles(client, token, start, end)
    time.sleep(0.4)
    o = oi(client, token, start, end)
    time.sleep(0.4)
    if c.empty:
        return c
    return c.merge(o, on="datetime", how="left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--expiry", help="option expiry like 16DEC2026 (default: nearest)")
    ap.add_argument("--name", default="CRUDEOIL")
    ap.add_argument("--pad-pct", type=float, help="strike ladder padding as pct of price (default 150 pts)")
    a = ap.parse_args()
    global OUT
    if a.name != "CRUDEOIL":
        OUT = PROJECT_ROOT / "data" / f"{a.name.lower()}_options"
    if a.expiry:                                   # one folder per expiry so runs do not overwrite each other
        OUT = PROJECT_ROOT / "data" / "mcx_options" / f"{a.name}_{a.expiry.upper()}"
    scr = json.loads((PROJECT_ROOT / "scrip_master.json").read_text(encoding="utf-8"))
    crude = [x for x in scr if x.get("exch_seg") == "MCX" and x.get("name") == a.name]
    opts = pd.DataFrame([x for x in crude if x["instrumenttype"] == "OPTFUT"])
    opts["exp"] = pd.to_datetime(opts["expiry"], format="%d%b%Y")
    opts["strike"] = opts["strike"].astype(float) / 100
    opts["type"] = opts["symbol"].str[-2:]
    exp = pd.Timestamp(datetime.strptime(a.expiry, "%d%b%Y")) if a.expiry else opts["exp"][opts["exp"] >= pd.Timestamp.today().normalize()].min()
    futs = sorted((pd.to_datetime(x["expiry"], format="%d%b%Y"), x["token"], x["symbol"])
                  for x in crude if x["instrumenttype"] == "FUTCOM")
    fut = next(f for f in futs if f[0] >= exp)          # the future the options settle into
    print(f"Options expiry {exp:%d %b %Y} | underlying {fut[2]} ({fut[1]})")

    client = _create_api_client()
    if not client:
        sys.exit("Angel One login failed")
    end = datetime.now()
    start = end - timedelta(days=a.days)
    OUT.mkdir(parents=True, exist_ok=True)
    f = with_oi(client, fut[1], start, end)
    if f.empty:
        sys.exit("no futures candles returned")
    f.to_csv(OUT / "fut_5m.csv", index=False)
    pad = f["close"].iat[-1] * a.pad_pct / 100 if a.pad_pct else 150
    lo, hi = f["low"].min() - pad, f["high"].max() + pad
    ladder = opts[(opts["exp"] == exp) & opts["strike"].between(lo, hi)].sort_values(["strike", "type"])
    print(f"Futures {len(f)} candles, {f['low'].min():.0f}-{f['high'].max():.0f} | {len(ladder)} option contracts")
    rows = []
    for n, r in enumerate(ladder.itertuples(), 1):
        d = with_oi(client, r.token, start, end)
        if not d.empty:
            d.insert(1, "strike", r.strike)
            d.insert(2, "type", r.type)
            rows.append(d)
        print(f"  [{n}/{len(ladder)}] {r.symbol}: {len(d)} candles", flush=True)
    o = pd.concat(rows, ignore_index=True)
    o.to_csv(OUT / "opt_5m.csv", index=False)
    print(f"Saved {OUT / 'fut_5m.csv'} and {OUT / 'opt_5m.csv'} ({len(o)} option candles)")


if __name__ == "__main__":
    main()
