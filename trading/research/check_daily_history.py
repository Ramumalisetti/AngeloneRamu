import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from trading.research.smartapi_client import SmartConnectClient

env_path = Path(".env")
for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
    if "=" in line and not line.strip().startswith("#"):
        k, v = line.split("=", 1)
        os.environ[k.strip()] = v.strip().strip('"').strip("'")

client = SmartConnectClient(api_key=os.environ["ANGEL_API_KEY"])
sess = client.generate_session(os.environ["ANGEL_CLIENT_CODE"], os.environ["ANGEL_PIN"], os.environ["ANGEL_TOTP_SECRET"])
print("Login status:", sess.get("status"))

for token, name in [("3045", "SBIN"), ("2885", "RELIANCE"), ("26000", "NIFTY_IND"), ("99926000", "NIFTY_50")]:
    res = client.get_candle_data("NSE", token, "ONE_DAY", "2024-08-01 09:15", "2024-10-31 15:30")
    candles = res.get("data", [])
    print(f"{name} ({token}): {len(candles)} daily candles returned.")
    if candles:
        df = pd.DataFrame(candles, columns=["datetime", "open", "high", "low", "close", "volume"])
        print(f"  Range: {df['datetime'].iloc[0]} to {df['datetime'].iloc[-1]}")
