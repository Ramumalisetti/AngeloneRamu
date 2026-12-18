"""Download long MCX intraday history (continuous front-month) from Angel One.

Angel One returns a continuous series for the current front-month MCX token
(e.g. CRUDEOILM18DEC26FUT has daily data back to Sep 2025), so one token covers
the whole history. Files go to data/mcx_history/<SYMBOL>_<INTERVAL>.csv.

Usage:
  python trading/research/download_mcx_history.py                    # from 2025-09-01, 15m
  python trading/research/download_mcx_history.py --start 2025-09-01 --interval FIVE_MINUTE
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.execution.daily_scanner import _create_api_client
from trading.execution.mcx_paper_trader import resolve_mcx_specs

OUT_DIR = PROJECT_ROOT / "data" / "mcx_history"
# Angel One max days per request: 5m = 100, 15m = 200; stay well under
CHUNK_DAYS = {"FIVE_MINUTE": 25, "FIFTEEN_MINUTE": 25, "ONE_HOUR": 60, "ONE_DAY": 300}


def download(client, symbol: str, token: str, interval: str, start: datetime, end: datetime) -> pd.DataFrame:
    rows, cur = [], start
    step = timedelta(days=CHUNK_DAYS.get(interval, 25))
    while cur <= end:
        chunk_end = min(cur + step, end)
        for attempt in range(3):
            res = client.get_candle_data("MCX", token, interval,
                                         cur.strftime("%Y-%m-%d 09:00"), chunk_end.strftime("%Y-%m-%d 23:59"))
            if res.get("rate_limited"):
                time.sleep(5 * (attempt + 1))
                continue
            break
        data = res.get("data") or []
        print(f"  {symbol} {cur:%Y-%m-%d} -> {chunk_end:%Y-%m-%d}: {len(data)} bars"
              + ("" if data or res.get("status") else f"  ({res.get('message')})"))
        rows.extend(data)
        time.sleep(0.6)
        cur = chunk_end + timedelta(days=1)
    df = pd.DataFrame(rows, columns=["datetime", "open", "high", "low", "close", "volume"])
    if df.empty:
        return df
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df.sort_values("datetime").drop_duplicates("datetime").reset_index(drop=True)


def front_month(name: str) -> dict | None:
    """Nearest-expiry MCX future for any commodity name (Angel One serves it as a continuous series)."""
    import json
    scrips = json.loads((PROJECT_ROOT / "scrip_master.json").read_text(encoding="utf-8"))
    today = datetime.now().date()
    m = []
    for x in scrips:
        if x.get("exch_seg") == "MCX" and x.get("instrumenttype") == "FUTCOM" and x.get("name") == name:
            try:
                e = datetime.strptime(x["expiry"], "%d%b%Y").date()
            except Exception:
                continue
            if e > today + timedelta(days=2):
                m.append((e, x))
    if not m:
        return None
    x = sorted(m, key=lambda t: t[0])[0][1]
    return {"token": str(x["token"]), "tradingsymbol": x["symbol"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-09-01")
    ap.add_argument("--end", default=datetime.now().strftime("%Y-%m-%d"))
    ap.add_argument("--interval", default="FIFTEEN_MINUTE")
    ap.add_argument("--symbols", default="CRUDEOILM,GOLDM")
    args = ap.parse_args()

    client = _create_api_client()
    if not client:
        sys.exit("Angel One login failed (check .env)")

    specs = resolve_mcx_specs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    start, end = datetime.strptime(args.start, "%Y-%m-%d"), datetime.strptime(args.end, "%Y-%m-%d")
    for sym in args.symbols.split(","):
        spec = specs.get(sym) or front_month(sym)
        if not spec:
            print(f"{sym}: no MCX futures contract in scrip_master.json")
            continue
        print(f"\n{sym} via {spec['tradingsymbol']} (token {spec['token']}), {args.interval}")
        df = download(client, sym, spec["token"], args.interval, start, end)
        if df.empty:
            print(f"  no data for {sym}")
            continue
        out = OUT_DIR / f"{sym}_{args.interval}.csv"
        df.to_csv(out, index=False)
        print(f"  saved {len(df)} bars, {df['datetime'].dt.date.nunique()} sessions "
              f"({df['datetime'].min():%Y-%m-%d} .. {df['datetime'].max():%Y-%m-%d}) -> {out}")


if __name__ == "__main__":
    main()
