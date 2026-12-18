"""Download historical market data for March 2024 to November 2024 from Angel One SmartAPI.
- 5-minute candles for NIFTY & BANKNIFTY (in 30-day chunks)
- Daily candles for Top 40 Stocks (including high Relative Strength leaders across Pharma, Tech, Auto, FMCG, CapGoods)
"""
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

client = SmartConnectClient(api_key=os.environ["ANGEL_API_KEY"])
sess = client.generate_session(os.environ["ANGEL_CLIENT_CODE"], os.environ["ANGEL_PIN"], os.environ["ANGEL_TOTP_SECRET"])
print("Angel login status:", sess.get("status"))

INTRADAY_DIR = PROJECT_ROOT / "data" / "mar_nov_intraday"
DAILY_DIR = PROJECT_ROOT / "data" / "mar_nov_daily"
INTRADAY_DIR.mkdir(parents=True, exist_ok=True)
DAILY_DIR.mkdir(parents=True, exist_ok=True)

# 1. 5-minute chunks from March 2024 to November 2024
intraday_chunks = [
    ("2024-03-01 09:15", "2024-03-31 15:30", "Mar 2024"),
    ("2024-04-01 09:15", "2024-04-30 15:30", "Apr 2024"),
    ("2024-05-01 09:15", "2024-05-31 15:30", "May 2024"),
    ("2024-06-01 09:15", "2024-06-30 15:30", "Jun 2024"),
    ("2024-07-01 09:15", "2024-07-31 15:30", "Jul 2024"),
    ("2024-08-01 09:15", "2024-08-31 15:30", "Aug 2024"),
    ("2024-09-01 09:15", "2024-09-30 15:30", "Sep 2024"),
    ("2024-10-01 09:15", "2024-10-31 15:30", "Oct 2024"),
    ("2024-11-01 09:15", "2024-11-30 15:30", "Nov 2024"),
]

for sym, token in [("NIFTY", "99926000"), ("BANKNIFTY", "99926009")]:
    out_path = INTRADAY_DIR / f"{sym}_mar_nov_5m.csv"
    if out_path.exists():
        print(f"{sym} 5m file already exists: {out_path.name}")
        continue
    all_candles = []
    print(f"\nFetching 5m data for {sym} (Token {token})...")
    for start, end, label in intraday_chunks:
        time.sleep(0.4)
        res = client.get_candle_data("NSE", token, "FIVE_MINUTE", start, end)
        data = res.get("data", [])
        print(f"  {label}: {len(data)} candles")
        if data:
            all_candles.extend(data)
    if all_candles:
        df = pd.DataFrame(all_candles, columns=["datetime", "open", "high", "low", "close", "volume"])
        df.drop_duplicates(subset=["datetime"], inplace=True)
        df.sort_values("datetime", inplace=True)
        df.to_csv(out_path, index=False)
        print(f"Successfully saved {sym}: {len(df)} 5m candles to {out_path.name}")

# 2. Daily data for broad basket of liquid stocks (40 stocks across sectors)
# Loading scrip master to get accurate tokens
scrip_file = PROJECT_ROOT / "scrip_master.json"
scrip_map = {}
if scrip_file.exists():
    scrips = json.loads(scrip_file.read_text(encoding="utf-8"))
    for s in scrips:
        if s.get("exch_seg") == "NSE" and s.get("symbol", "").endswith("-EQ"):
            base_sym = s["symbol"].replace("-EQ", "")
            scrip_map[base_sym] = s["token"]

TARGET_STOCKS = [
    # Pharma / Healthcare (Classic counter-cyclical / Bear market runners)
    "SUNPHARMA", "LUPIN", "CIPLA", "DIVISLAB", "APOLLOHOSP", "MAXHEALTH",
    # Auto / Momentum
    "MARUTI", "M&M", "TATAMOTORS", "BAJAJ-AUTO", "EICHERMOT",
    # FMCG / Defensive
    "ITC", "HINDUNILVR", "BRITANNIA", "COLPAL", "VBL",
    # IT / Tech
    "TCS", "INFY", "PERSISTENT", "COFORGE", "WIPRO", "HCLTECH",
    # Capital Goods / Electronics / Infra (Big Multi-bagger Rally runners)
    "DIXON", "TRENT", "POLYCAB", "HAL", "BEL", "LT",
    # Banking / Financials
    "HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK", "BAJFINANCE",
    # Energy / Commodities
    "RELIANCE", "ONGC", "NTPC", "POWERGRID", "TATASTEEL", "BHARTIARTL"
]

print(f"\nFetching Daily Candles for {len(TARGET_STOCKS)} stocks (Mar 2024 to Nov 2024)...")
for sym in TARGET_STOCKS:
    token = scrip_map.get(sym)
    if not token:
        print(f"Token not found for {sym}")
        continue
    out_file = DAILY_DIR / f"{sym}.csv"
    if out_file.exists():
        continue
    time.sleep(0.3)
    res = client.get_candle_data("NSE", token, "ONE_DAY", "2024-03-01 09:15", "2024-11-30 15:30")
    data = res.get("data", [])
    if data:
        df = pd.DataFrame(data, columns=["datetime", "open", "high", "low", "close", "volume"])
        df.to_csv(out_file, index=False)
        print(f"  Downloaded {sym:<12}: {len(df)} daily candles")
    else:
        print(f"  Failed {sym}: {res.get('message')}")

print("\nAll data download steps complete.")
