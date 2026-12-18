import os
import sys
import time
import json
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

env_path = PROJECT_ROOT / ".env"
if env_path.exists():
    for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ[k.strip()] = v.strip().strip('"').strip("'")

from trading.research.smartapi_client import SmartConnectClient
client = SmartConnectClient(api_key=os.environ["ANGEL_API_KEY"])
client.generate_session(os.environ["ANGEL_CLIENT_CODE"], os.environ["ANGEL_PIN"], os.environ["ANGEL_TOTP_SECRET"])

DAILY_DIR = PROJECT_ROOT / "data" / "2026_mar_nov_daily"

scrip_file = PROJECT_ROOT / "scrip_master.json"
scrip_map = {}
if scrip_file.exists():
    scrips = json.loads(scrip_file.read_text(encoding="utf-8"))
    for s in scrips:
        if s.get("exch_seg") == "NSE" and s.get("symbol", "").endswith("-EQ"):
            base_sym = s["symbol"].replace("-EQ", "")
            scrip_map[base_sym] = s["token"]

# Add known tokens directly if needed
scrip_map["TATAMOTORS"] = "3456"

REMAINING_STOCKS = [
    "TCS", "INFY", "PERSISTENT", "COFORGE", "WIPRO", "HCLTECH", "LTIM",
    "DIXON", "TRENT", "POLYCAB", "HAL", "BEL", "LT", "MAZDOCK", "KAYNES",
    "HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK", "BAJFINANCE", "FEDERALBNK",
    "RELIANCE", "ONGC", "NTPC", "POWERGRID", "BHARTIARTL", "TATAMOTORS"
]

print(f"Downloading {len(REMAINING_STOCKS)} remaining stocks with rate limit protection...")
for sym in REMAINING_STOCKS:
    token = scrip_map.get(sym)
    if not token:
        print(f"Token not found for {sym}")
        continue
    out_file = DAILY_DIR / f"{sym}.csv"
    if out_file.exists() and out_file.stat().st_size > 1000:
        continue
    time.sleep(1.2)  # Safe rate limit delay
    res = client.get_candle_data("NSE", token, "ONE_DAY", "2026-03-01 09:15", "2026-11-29 15:30")
    data = res.get("data", [])
    if data:
        df = pd.DataFrame(data, columns=["datetime", "open", "high", "low", "close", "volume"])
        df.to_csv(out_file, index=False)
        print(f"  Downloaded {sym:<12}: {len(df)} daily candles")
    else:
        print(f"  Retry {sym}: {res}")
        time.sleep(2.0)
        res = client.get_candle_data("NSE", token, "ONE_DAY", "2026-03-01 09:15", "2026-11-29 15:30")
        data = res.get("data", [])
        if data:
            df = pd.DataFrame(data, columns=["datetime", "open", "high", "low", "close", "volume"])
            df.to_csv(out_file, index=False)
            print(f"  Downloaded {sym:<12}: {len(df)} daily candles (on retry)")

print("Remaining download complete!")
