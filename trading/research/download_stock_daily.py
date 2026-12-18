"""Download long daily history for NSE stocks (default: current Nifty 50) from Angel One.

Output: data/stock_daily/<SYMBOL>.csv
Note: using today's Nifty 50 list over past years introduces survivorship bias
(stocks that dropped out of the index are not included).

Usage:
  python trading/research/download_stock_daily.py --start 2015-01-01
"""

import argparse
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.execution.daily_scanner import _create_api_client

OUT_DIR = PROJECT_ROOT / "data" / "stock_daily"

NIFTY50 = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK", "BAJAJ-AUTO", "BAJFINANCE",
    "BAJAJFINSV", "BEL", "BHARTIARTL", "CIPLA", "COALINDIA", "DRREDDY", "EICHERMOT", "ETERNAL",
    "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE", "HINDALCO", "HINDUNILVR", "ICICIBANK", "INDIGO",
    "INFY", "ITC", "JIOFIN", "JSWSTEEL", "KOTAKBANK", "LT", "M&M", "MARUTI", "MAXHEALTH",
    "NESTLEIND", "NTPC", "ONGC", "POWERGRID", "RELIANCE", "SBILIFE", "SBIN", "SHRIRAMFIN",
    "SUNPHARMA", "TCS", "TATACONSUM", "TMPV", "TATASTEEL", "TECHM", "TITAN", "TRENT",
    "ULTRACEMCO", "WIPRO",
]


def eq_tokens() -> dict:
    scrips = json.loads((PROJECT_ROOT / "scrip_master.json").read_text(encoding="utf-8"))
    return {s["symbol"][:-3]: s["token"] for s in scrips
            if s.get("exch_seg") == "NSE" and str(s.get("symbol", "")).endswith("-EQ")}


def fetch(client, token: str, start: datetime, end: datetime) -> pd.DataFrame:
    rows, cur = [], start
    while cur <= end:
        chunk_end = min(cur + timedelta(days=1500), end)
        res = {}
        for attempt in range(3):
            res = client.get_candle_data("NSE", token, "ONE_DAY",
                                         cur.strftime("%Y-%m-%d 09:15"), chunk_end.strftime("%Y-%m-%d 15:30"))
            if res.get("rate_limited"):
                time.sleep(5 * (attempt + 1))
                continue
            break
        rows += res.get("data") or []
        time.sleep(0.5)
        cur = chunk_end + timedelta(days=1)
    df = pd.DataFrame(rows, columns=["datetime", "open", "high", "low", "close", "volume"])
    if df.empty:
        return df
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df.sort_values("datetime").drop_duplicates("datetime").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default=datetime.now().strftime("%Y-%m-%d"))
    ap.add_argument("--symbols", default=",".join(NIFTY50))
    ap.add_argument("--symbols-file", help="JSON list, or dict of lists (e.g. {large:[..], mid:[..], small:[..]})")
    ap.add_argument("--out-dir", help="output folder (default data/stock_daily — keep other universes separate)")
    ap.add_argument("--skip-existing", action="store_true", help="resume: skip symbols already downloaded")
    args = ap.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else OUT_DIR
    symbols = args.symbols.split(",")
    if args.symbols_file:
        raw = json.loads(Path(args.symbols_file).read_text(encoding="utf-8"))
        symbols = raw if isinstance(raw, list) else [s for v in raw.values() if isinstance(v, list) for s in v]
        symbols = list(dict.fromkeys(symbols))

    client = _create_api_client()
    if not client:
        sys.exit("Angel One login failed (check .env)")
    toks = eq_tokens()
    out_dir.mkdir(parents=True, exist_ok=True)
    start, end = datetime.strptime(args.start, "%Y-%m-%d"), datetime.strptime(args.end, "%Y-%m-%d")
    for k, sym in enumerate(symbols, 1):
        if args.skip_existing and (out_dir / f"{sym}.csv").exists():
            continue
        tok = toks.get(sym)
        if not tok:
            print(f"  [{k}/{len(symbols)}] {sym}: no NSE-EQ token in scrip master, skipped", flush=True)
            continue
        df = fetch(client, tok, start, end)
        if df.empty:
            print(f"  [{k}/{len(symbols)}] {sym}: no data", flush=True)
            continue
        df.to_csv(out_dir / f"{sym}.csv", index=False)
        print(f"  [{k}/{len(symbols)}] {sym}: {len(df)} days ({df['datetime'].min():%Y-%m-%d} .. {df['datetime'].max():%Y-%m-%d})",
              flush=True)


if __name__ == "__main__":
    main()
