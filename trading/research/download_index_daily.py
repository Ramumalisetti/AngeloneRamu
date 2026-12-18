"""Download long daily history for NIFTY / BANKNIFTY / INDIA VIX from Angel One.

Angel One allows up to ~2000 days per ONE_DAY request; we use 1500-day chunks.
Output: data/index_daily/<NAME>_1D.csv

Usage:
  python trading/research/download_index_daily.py --start 2012-01-01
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

OUT_DIR = PROJECT_ROOT / "data" / "index_daily"
TOKENS = {"NIFTY": "99926000", "BANKNIFTY": "99926009", "INDIAVIX": "99926017"}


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
        data = res.get("data") or []
        print(f"  {cur:%Y-%m-%d} -> {chunk_end:%Y-%m-%d}: {len(data)} days"
              + ("" if data else f"  ({res.get('message')})"))
        rows += data
        time.sleep(0.6)
        cur = chunk_end + timedelta(days=1)
    df = pd.DataFrame(rows, columns=["datetime", "open", "high", "low", "close", "volume"])
    if df.empty:
        return df
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df.sort_values("datetime").drop_duplicates("datetime").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2012-01-01")
    ap.add_argument("--end", default=datetime.now().strftime("%Y-%m-%d"))
    ap.add_argument("--names", default="NIFTY,INDIAVIX,BANKNIFTY")
    args = ap.parse_args()

    client = _create_api_client()
    if not client:
        sys.exit("Angel One login failed (check .env)")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    start, end = datetime.strptime(args.start, "%Y-%m-%d"), datetime.strptime(args.end, "%Y-%m-%d")
    for name in args.names.split(","):
        print(f"\n{name} (token {TOKENS[name]})")
        df = fetch(client, TOKENS[name], start, end)
        if df.empty:
            print("  no data")
            continue
        out = OUT_DIR / f"{name}_1D.csv"
        df.to_csv(out, index=False)
        print(f"  saved {len(df)} days ({df['datetime'].min():%Y-%m-%d} .. {df['datetime'].max():%Y-%m-%d}) -> {out}")


if __name__ == "__main__":
    main()
