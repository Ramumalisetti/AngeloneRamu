"""Download NIFTY spot and INDIA VIX 1-minute candles from Angel One.

Angel serves ONE_MINUTE data in chunks of at most 30 days.
Output: data/index_1m/<NAME>_1m.csv (datetime, open, high, low, close, volume).
Re-running appends only the missing days.

Usage:
  python trading/research/download_index_1m.py --start 2024-12-01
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

from trading.execution.daily_scanner import _create_api_client  # noqa: E402

OUT_DIR = PROJECT_ROOT / "data" / "index_1m"
TOKENS = {"NIFTY": "99926000", "INDIAVIX": "99926017"}
CHUNK_DAYS = 20  # Angel caps a reply at 8000 bars; 20 days * 375 stays below it


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-12-01")
    ap.add_argument("--days", nargs="*", default=[], help="re-fetch only these YYYY-MM-DD days")
    args = ap.parse_args()
    client = _create_api_client()
    if not client:
        sys.exit("login failed")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    end = datetime.now()
    failed = []
    for name, tok in TOKENS.items():
        out = OUT_DIR / f"{name}_1m.csv"
        old = pd.read_csv(out) if out.exists() else pd.DataFrame()
        cur = datetime.strptime(args.start, "%Y-%m-%d")
        if len(old):
            cur = max(cur, datetime.fromisoformat(old["datetime"].iloc[-1][:19]).replace(hour=0, minute=0))
        rows = []
        for day in args.days:
            res = client.get_candle_data("NSE", tok, "ONE_MINUTE", f"{day} 09:00", f"{day} 15:30")
            data = res.get("data") or []
            print(f"  {name} {day}: {len(data)} bars", flush=True)
            rows.extend(data)
            time.sleep(1.5)
        if args.days:
            cur = end + timedelta(days=1)
        while cur <= end:
            ce = min(cur + timedelta(days=CHUNK_DAYS), end)
            res = {}
            for attempt in range(5):
                res = client.get_candle_data("NSE", tok, "ONE_MINUTE",
                                             cur.strftime("%Y-%m-%d 09:00"), ce.strftime("%Y-%m-%d 15:30"))
                if res.get("rate_limited") or not res.get("status", True):
                    time.sleep(5 * (attempt + 1))
                    continue
                break
            data = res.get("data") or []
            if not data:
                failed.append(f"{name} {cur:%Y-%m-%d}")
            print(f"  {name} {cur:%Y-%m-%d} -> {ce:%Y-%m-%d}: {len(data)} bars", flush=True)
            rows.extend(data)
            time.sleep(1.2)
            cur = ce + timedelta(days=1)
        df = pd.DataFrame(rows, columns=["datetime", "open", "high", "low", "close", "volume"])
        df = pd.concat([old, df]).drop_duplicates("datetime", keep="last").sort_values("datetime")
        df.to_csv(out, index=False)
        print(f"{name}: {len(df)} bars saved -> {out}")
    if failed:
        print("EMPTY CHUNKS (check):", ", ".join(failed))


if __name__ == "__main__":
    main()
