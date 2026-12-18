"""Download 90 days of 15m and 5m candles for MCX CRUDEOILM and GOLDM from Angel One."""
import os
import sys
import time
from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.execution.daily_scanner import _create_api_client

MCX_DIR = PROJECT_ROOT / "data" / "mcx"
MCX_DIR.mkdir(parents=True, exist_ok=True)

client = _create_api_client()
if not client:
    print("Failed to authenticate with Angel One")
    sys.exit(1)

INSTRUMENTS = [
    ("CRUDEOILM", "576265", 10),      # Lot: 10
    ("GOLDM", "575011", 100),         # Lot: 100 (1 pt = Rs 100 per 1 kg / 100g)
]

end_date = datetime.now()
start_date = end_date - timedelta(days=90)

for sym, token, lot in INSTRUMENTS:
    for interval in ["FIFTEEN_MINUTE", "FIVE_MINUTE"]:
        out_name = f"{sym}_{interval}.csv"
        out_path = MCX_DIR / out_name
        all_candles = []
        print(f"\nDownloading {sym} ({interval}, Token {token})...")

        curr_start = start_date
        while curr_start < end_date:
            curr_end = min(curr_start + timedelta(days=29), end_date)
            from_str = curr_start.strftime("%Y-%m-%d 09:00")
            to_str = curr_end.strftime("%Y-%m-%d 23:30")

            try:
                res = client.get_candle_data("MCX", token, interval, from_str, to_str)
                data = res.get("data", [])
                if data:
                    print(f"  {from_str[:10]} to {to_str[:10]}: {len(data)} candles")
                    all_candles.extend(data)
                else:
                    print(f"  {from_str[:10]} to {to_str[:10]}: 0 candles")
            except Exception as e:
                print(f"  Error: {e}")

            time.sleep(0.4)
            curr_start = curr_end + timedelta(days=1)

        if all_candles:
            df = pd.DataFrame(all_candles, columns=["datetime", "open", "high", "low", "close", "volume"])
            df["datetime"] = pd.to_datetime(df["datetime"])
            df.sort_values("datetime", inplace=True)
            df.drop_duplicates(subset=["datetime"], inplace=True)
            df.reset_index(drop=True, inplace=True)
            df.to_csv(out_path, index=False)
            print(f"  Saved {len(df)} candles to {out_path.name}")

print("\nAll MCX data downloaded successfully!")
