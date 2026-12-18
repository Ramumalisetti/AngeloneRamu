"""Fetch Aug, Sep, Oct 2024 historical candles from Angel One SmartAPI."""
import os
import sys
import json
import time
from datetime import datetime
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

def fetch_period(symbol_name, token, exchange, from_dt, to_dt, interval="FIVE_MINUTE"):
    api_key = os.environ.get("ANGEL_API_KEY")
    client_code = os.environ.get("ANGEL_CLIENT_CODE")
    pin = os.environ.get("ANGEL_PIN")
    totp = os.environ.get("ANGEL_TOTP_SECRET")
    
    client = SmartConnectClient(api_key=api_key)
    sess = client.generate_session(client_code, pin, totp)
    if not sess.get("status"):
        print("Login failed:", sess)
        return None
        
    print(f"Logged in. Fetching {symbol_name} ({token}) from {from_dt} to {to_dt}...")
    res = client.get_candle_data(exchange, token, interval, from_dt, to_dt)
    if res.get("status") and res.get("data"):
        candles = res["data"]
        df = pd.DataFrame(candles, columns=["datetime", "open", "high", "low", "close", "volume"])
        print(f"Fetched {len(df)} candles.")
        return df
    else:
        print("Fetch failed or no data:", res)
        return None

if __name__ == "__main__":
    # Test NIFTY (Token 99926000 for Nifty Index or F&O token)
    # Check scrip_master for NIFTY index token
    with open("scrip_master.json") as f:
        scrip = json.load(f)
    nifty_items = [x for x in scrip if x.get("name") == "NIFTY" and x.get("instrumenttype") == ""]
    token = nifty_items[0]["token"] if nifty_items else "99926000"
    print("Using Nifty Token:", token)
    df = fetch_period("NIFTY", token, "NSE", "2024-08-01 09:15", "2024-08-25 15:30")
    if df is not None:
        print(df.head(3))
