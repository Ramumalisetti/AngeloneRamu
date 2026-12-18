"""Download NIFTY / BANKNIFTY 15-minute index candles from Angel One (as far back as it serves).

Output: data/index_intraday/<NAME>_15m.csv (datetime, open, high, low, close, volume).

Usage:
  python trading/research/download_index_intraday.py --start 2016-01-01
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

OUT_DIR = PROJECT_ROOT / "data" / "index_intraday"
TOKENS = {"NIFTY": "99926000", "BANKNIFTY": "99926009"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2016-01-01")
    args = ap.parse_args()
    client = _create_api_client()
    if not client:
        sys.exit("login failed")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    end = datetime.now()
    for name, tok in TOKENS.items():
        rows, cur = [], datetime.strptime(args.start, "%Y-%m-%d")
        while cur <= end:
            ce = min(cur + timedelta(days=90), end)
            res = {}
            for attempt in range(4):
                res = client.get_candle_data("NSE", tok, "FIFTEEN_MINUTE",
                                             cur.strftime("%Y-%m-%d 09:00"), ce.strftime("%Y-%m-%d 15:30"))
                if res.get("rate_limited"):
                    time.sleep(5 * (attempt + 1))
                    continue
                break
            data = res.get("data") or []
            print(f"  {name} {cur:%Y-%m-%d} -> {ce:%Y-%m-%d}: {len(data)} bars", flush=True)
            rows.extend(data)
            time.sleep(1.2)
            cur = ce + timedelta(days=1)
        df = pd.DataFrame(rows, columns=["datetime", "open", "high", "low", "close", "volume"])
        df = df.drop_duplicates("datetime").sort_values("datetime")
        df.to_csv(OUT_DIR / f"{name}_15m.csv", index=False)
        print(f"{name}: {len(df)} bars saved")


if __name__ == "__main__":
    main()
