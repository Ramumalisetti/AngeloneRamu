import os
import sys
import time
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Load .env
env_path = PROJECT_ROOT / ".env"
if env_path.exists():
    for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ[k.strip()] = v.strip().strip('"').strip("'")

from trading.research.smartapi_client import SmartConnectClient

client = SmartConnectClient(api_key=os.environ["ANGEL_API_KEY"])
sess = client.generate_session(os.environ["ANGEL_CLIENT_CODE"], os.environ["ANGEL_PIN"], os.environ["ANGEL_TOTP_SECRET"])
print("Angel login:", sess.get("status"))

chunks = [
    ("2024-08-01 09:15", "2024-08-31 15:30", "Aug 2024"),
    ("2024-09-01 09:15", "2024-09-30 15:30", "Sep 2024"),
    ("2024-10-01 09:15", "2024-10-31 15:30", "Oct 2024"),
]

OUT_DIR = PROJECT_ROOT / "data" / "aug_oct_intraday"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for sym, token in [("NIFTY", "99926000"), ("BANKNIFTY", "99926009")]:
    all_candles = []
    print(f"\nFetching {sym} (Token {token})...")
    for start, end, label in chunks:
        time.sleep(0.5)
        res = client.get_candle_data("NSE", token, "FIVE_MINUTE", start, end)
        data = res.get("data", [])
        print(f"  {label}: {len(data)} candles")
        all_candles.extend(data)
    
    if all_candles:
        df = pd.DataFrame(all_candles, columns=["datetime", "open", "high", "low", "close", "volume"])
        df.drop_duplicates(subset=["datetime"], inplace=True)
        df.sort_values("datetime", inplace=True)
        out_path = OUT_DIR / f"{sym}_aug_oct_5m.csv"
        df.to_csv(out_path, index=False)
        print(f"Saved {sym} total {len(df)} candles to {out_path.name}")
