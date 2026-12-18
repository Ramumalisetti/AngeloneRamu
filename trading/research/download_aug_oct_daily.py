"""Download daily candles for Aug, Sep, Oct 2024 for top stocks."""
import os
import sys
import time
import json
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

STOCKS = [
    ("SBIN", "3045"),
    ("RELIANCE", "2885"),
    ("ICICIBANK", "4963"),
    ("HDFCBANK", "1333"),
    ("TCS", "11536"),
    ("INFY", "1594"),
    ("MARUTI", "10999"),
    ("BAJFINANCE", "317"),
    ("BHARTIARTL", "10604"),
    ("HINDUNILVR", "1394"),
    ("LT", "11483"),
    ("KOTAKBANK", "1922"),
    ("AXISBANK", "5900"),
    ("TATASTEEL", "3499"),
    ("ITC", "1660"),
    ("SUNPHARMA", "3351"),
    ("TITAN", "3506"),
    ("NTPC", "11630"),
    ("POWERGRID", "14977"),
    ("TATAMOTORS", "3456")
]

OUT_DIR = PROJECT_ROOT / "data" / "aug_oct_2024"
OUT_DIR.mkdir(parents=True, exist_ok=True)

client = SmartConnectClient(api_key=os.environ["ANGEL_API_KEY"])
sess = client.generate_session(os.environ["ANGEL_CLIENT_CODE"], os.environ["ANGEL_PIN"], os.environ["ANGEL_TOTP_SECRET"])
print("Angel login:", sess.get("status"))

for sym, token in STOCKS:
    out_file = OUT_DIR / f"{sym}.csv"
    if out_file.exists():
        continue
    time.sleep(0.5)
    res = client.get_candle_data("NSE", token, "ONE_DAY", "2024-08-01 09:15", "2024-10-31 15:30")
    candles = res.get("data", [])
    if candles:
        df = pd.DataFrame(candles, columns=["datetime", "open", "high", "low", "close", "volume"])
        df.to_csv(out_file, index=False)
        print(f"Downloaded {sym}: {len(df)} daily candles.")
    else:
        print(f"Failed {sym}: {res}")

print("Download complete.")
