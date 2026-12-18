import os
import sys
from pathlib import Path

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
sess = client.generate_session(os.environ["ANGEL_CLIENT_CODE"], os.environ["ANGEL_PIN"], os.environ["ANGEL_TOTP_SECRET"])
print("Angel login:", sess.get("status"))

res = client.get_candle_data("NSE", "99926000", "ONE_DAY", "2026-03-01 09:15", "2026-11-29 15:30")
candles = res.get("data", [])
print(f"Daily candles from 2026-03-01 to 2026-11-29: {len(candles)}")
if candles:
    print("First candle:", candles[0])
    print("Last candle:", candles[-1])
else:
    print("Response:", res)
