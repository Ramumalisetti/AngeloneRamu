import os
import sys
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

# Test tokens for NIFTY and BANKNIFTY
tokens_to_test = [
    ("99926000", "NSE", "Nifty 50 AMXIDX"),
    ("99926009", "NSE", "Nifty Bank AMXIDX"),
    ("26000", "NSE", "NIFTY Index"),
    ("26009", "NSE", "BANKNIFTY Index"),
]

for interval in ["FIVE_MINUTE", "FIFTEEN_MINUTE", "ONE_DAY"]:
    print(f"\nTesting Interval: {interval}")
    for token, exch, name in tokens_to_test:
        # Check October 2024
        res = client.get_candle_data(exch, token, interval, "2024-10-01 09:15", "2024-10-31 15:30")
        candles = res.get("data", [])
        print(f"  {name} ({token}, {exch}): {len(candles)} candles returned.")
        if candles:
            print(f"    First: {candles[0][0]}, Last: {candles[-1][0]}")
