"""Download 5-minute candles for NSE stocks (default: Nifty 50) from Angel One.

Angel One allows ~100 days of FIVE_MINUTE data per request; we use 90-day chunks.
Output: data/stock_5m/<SYMBOL>.csv   (resumable: existing files are extended, not re-downloaded)

Usage:
  python trading/research/download_stock_intraday.py --start 2025-06-01
"""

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
from trading.research.download_stock_daily import NIFTY50, eq_tokens

OUT_DIR = PROJECT_ROOT / "data" / "stock_5m"


def fetch(client, token: str, start: datetime, end: datetime) -> list:
    rows, cur = [], start
    while cur <= end:
        chunk_end = min(cur + timedelta(days=90), end)
        res = {}
        for attempt in range(5):
            res = client.get_candle_data("NSE", token, "FIVE_MINUTE",
                                         cur.strftime("%Y-%m-%d 09:15"), chunk_end.strftime("%Y-%m-%d 15:30"))
            if res.get("rate_limited"):
                time.sleep(5 * (attempt + 1))
                continue
            break
        rows += res.get("data") or []
        time.sleep(0.7)
        cur = chunk_end + timedelta(days=1)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-06-01")
    ap.add_argument("--end", default=datetime.now().strftime("%Y-%m-%d"))
    ap.add_argument("--symbols", default=",".join(NIFTY50))
    args = ap.parse_args()

    client = _create_api_client()
    if not client:
        sys.exit("Angel One login failed (check .env)")
    toks = eq_tokens()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    end = datetime.strptime(args.end, "%Y-%m-%d")
    for sym in args.symbols.split(","):
        tok = toks.get(sym)
        if not tok:
            print(f"  {sym}: no token, skipped"); continue
        path = OUT_DIR / f"{sym}.csv"
        start = datetime.strptime(args.start, "%Y-%m-%d")
        old = None
        if path.exists():
            old = pd.read_csv(path, parse_dates=["datetime"])
            start = max(start, old["datetime"].max().tz_localize(None).to_pydatetime().replace(hour=0, minute=0) - timedelta(days=1))
        rows = fetch(client, tok, start, end)
        new = pd.DataFrame(rows, columns=["datetime", "open", "high", "low", "close", "volume"])
        if new.empty and old is None:
            print(f"  {sym}: no data"); continue
        new["datetime"] = pd.to_datetime(new["datetime"])
        df = pd.concat([old, new]) if old is not None else new
        df = df.drop_duplicates("datetime", keep="last").sort_values("datetime")
        df.to_csv(path, index=False)
        print(f"  {sym}: {len(df):,} bars, {df['datetime'].dt.date.nunique()} sessions")


if __name__ == "__main__":
    main()
