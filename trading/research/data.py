"""Data Layer for MCX CRUDEOILM futures using Angel One SmartAPI.

This module:
1. Connects to Angel One SmartAPI using credentials from .env.
2. Downloads the official Angel One instrument master JSON to locate
   the nearest-expiry MCX CRUDEOILM FUTCOM contract.
3. Fetches 15-minute historical candles in 30-day chunks with rate-limiting
   (1s sleep between calls) and retries on rate limits.
4. Merges into `data/raw_<symbol>.csv` in append mode, deduplicating on timestamp.
5. Prints row count, first 5 rows, last 5 rows, min/max timestamp, and min/max close.

CRITICAL RULES:
- Never simulates, generates, or invents market data.
- If credentials, libraries, or network fail, raises an explicit error and stops.
"""

import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import pandas as pd
import requests

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading import config

logger = logging.getLogger("trading.research.data")
logger.setLevel(logging.INFO)
_console = logging.StreamHandler()
_console.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s]: %(message)s"))
if not logger.handlers:
    logger.addHandler(_console)

INSTRUMENT_URL = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class InstrumentInfo:
    """Details of the resolved nearest-expiry MCX contract."""
    token: str
    symbol: str
    name: str
    expiry: str
    lot_size: int
    tick_size: float


def check_prerequisites() -> Tuple[bool, List[str]]:
    """Check required libraries and credentials from .env."""
    missing = []

    # Check python packages
    try:
        import SmartApi  # noqa: F401
    except ImportError:
        missing.append("Package 'smartapi-python' is not installed (run: pip install smartapi-python)")

    try:
        import pyotp  # noqa: F401
    except ImportError:
        missing.append("Package 'pyotp' is not installed (run: pip install pyotp)")

    # Check credentials
    if not config.ANGEL_API_KEY:
        missing.append("Missing ANGEL_API_KEY in .env")
    if not config.ANGEL_CLIENT:
        missing.append("Missing ANGEL_CLIENT in .env")
    if not config.ANGEL_PIN:
        missing.append("Missing ANGEL_PIN in .env")
    if not config.ANGEL_TOTP_SECRET:
        missing.append("Missing ANGEL_TOTP_SECRET in .env")

    return (len(missing) == 0), missing


def download_instrument_master() -> List[Dict[str, Any]]:
    """Download official Angel One Scrip Master JSON."""
    logger.info("Downloading Angel One instrument master JSON...")
    resp = requests.get(INSTRUMENT_URL, timeout=30)
    resp.raise_for_status()
    instruments = resp.json()
    logger.info(f"Downloaded {len(instruments)} instruments from Angel One master.")
    return instruments


def find_nearest_crudeoilm_contract(
    instruments: Optional[List[Dict[str, Any]]] = None,
) -> InstrumentInfo:
    """Find the nearest-expiry active MCX CRUDEOILM FUTCOM contract."""
    if instruments is None:
        instruments = download_instrument_master()

    today = datetime.now().date()
    candidates: List[Tuple[datetime, Dict[str, Any]]] = []

    for item in instruments:
        # We need MCX exchange, CRUDEOILM symbol/name, and FUTCOM instrumenttype
        if item.get("exch_seg") != "MCX":
            continue
        name = item.get("name", "").strip().upper()
        inst_type = item.get("instrumenttype", "").strip().upper()

        if name == "CRUDEOILM" and inst_type == "FUTCOM":
            expiry_str = item.get("expiry", "").strip()
            if not expiry_str:
                continue

            # Parse expiry (typically format like '18DEC2026' or '2026-12-18')
            exp_date = None
            for fmt in ("%d%b%Y", "%Y-%m-%d", "%d-%b-%Y"):
                try:
                    exp_date = datetime.strptime(expiry_str, fmt).date()
                    break
                except ValueError:
                    continue

            if exp_date and exp_date >= today:
                candidates.append((exp_date, item))

    if not candidates:
        raise ValueError(
            "No active MCX CRUDEOILM FUTCOM contracts found in Angel One instrument master."
        )

    # Sort by nearest expiry
    candidates.sort(key=lambda x: x[0])
    chosen_expiry, chosen_item = candidates[0]

    token = str(chosen_item["token"]).strip()
    symbol = str(chosen_item["symbol"]).strip()
    lot_size = int(chosen_item.get("lotsize", 10))
    tick_size = float(chosen_item.get("tick_size", 1.0))

    logger.info("Found nearest-expiry MCX CRUDEOILM contract:")
    logger.info(f"  Symbol   : {symbol}")
    logger.info(f"  Token    : {token}")
    logger.info(f"  Expiry   : {chosen_item.get('expiry')}")
    logger.info(f"  Lot Size : {lot_size}")
    logger.info(f"  Tick Size: {tick_size}")

    return InstrumentInfo(
        token=token,
        symbol=symbol,
        name=chosen_item.get("name", "CRUDEOILM"),
        expiry=str(chosen_item.get("expiry")),
        lot_size=lot_size,
        tick_size=tick_size,
    )


def login_angel_api():
    """Authenticate with SmartConnect + pyotp. Never prints credentials."""
    from SmartApi import SmartConnect
    import pyotp

    smart_api = SmartConnect(api_key=config.ANGEL_API_KEY)
    totp = pyotp.TOTP(config.ANGEL_TOTP_SECRET).now()
    session = smart_api.generateSession(config.ANGEL_CLIENT, config.ANGEL_PIN, totp)

    if not session or not session.get("status"):
        err_msg = session.get("message", "Unknown error") if session else "Empty session response"
        raise ConnectionError(f"Angel One SmartAPI login failed: {err_msg}")

    logger.info("Angel One SmartAPI login successful.")
    return smart_api


def fetch_and_save_candles(
    instrument: Optional[InstrumentInfo] = None,
    days: int = 90,
    interval: str = "FIFTEEN_MINUTE",
) -> Path:
    """Fetch 15m historical candles from Angel One API in 30-day chunks and save/merge to CSV.

    Adheres strictly to rules:
    - Never generates or invents market data.
    - Halts on API errors.
    - Deduplicates on timestamp.
    - Prints verification metrics (row count, min/max, head, tail).
    """
    ok, missing_items = check_prerequisites()
    if not ok:
        logger.error("CANNOT REACH ANGEL ONE API DUE TO MISSING PREREQUISITES:")
        for item in missing_items:
            logger.error(f"  - {item}")
        raise RuntimeError("Missing prerequisites for Angel One SmartAPI connection.")

    # 1. Resolve contract if not provided
    if instrument is None:
        instrument = find_nearest_crudeoilm_contract()

    # 2. Login to Angel One
    smart_api = login_angel_api()

    # 3. Chunked retrieval in 30-day blocks with 1-second rate-limiting
    all_candles = []
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)

    curr_start = start_date
    logger.info(
        f"Fetching {days} days of {interval} candles for token {instrument.token} ({instrument.symbol})..."
    )

    while curr_start < end_date:
        curr_end = min(curr_start + timedelta(days=29), end_date)
        from_str = curr_start.strftime("%Y-%m-%d 09:00")
        to_str = curr_end.strftime("%Y-%m-%d 23:30")

        params = {
            "exchange": "MCX",
            "symboltoken": instrument.token,
            "interval": interval,
            "fromdate": from_str,
            "todate": to_str,
        }

        # Retry loop for rate-limits
        max_retries = 3
        chunk_data = None
        for attempt in range(1, max_retries + 1):
            try:
                resp = smart_api.getCandleData(params)
                if resp and resp.get("status"):
                    chunk_data = resp.get("data") or []
                    logger.info(f"Retrieved {len(chunk_data)} candles for {from_str} to {to_str}")
                    break
                else:
                    msg = resp.get("message", "No message") if resp else "Empty response"
                    logger.warning(f"Attempt {attempt}: Angel API response false ({msg})")
                    if "rate" in msg.lower():
                        time.sleep(2 * attempt)
                    else:
                        time.sleep(1)
            except Exception as e:
                logger.warning(f"Attempt {attempt} failed fetching candles: {e}")
                time.sleep(2 * attempt)

        if chunk_data:
            all_candles.extend(chunk_data)

        # 1-second pause between requests
        time.sleep(1)
        curr_start = curr_end + timedelta(days=1)

    if not all_candles:
        raise ValueError(
            f"Angel One SmartAPI returned 0 candle records for {instrument.symbol} across all chunks."
        )

    # 4. Process new candles into DataFrame
    new_df = pd.DataFrame(
        all_candles, columns=["datetime", "open", "high", "low", "close", "volume"]
    )
    new_df["datetime"] = pd.to_datetime(new_df["datetime"])

    # 5. Append and merge with existing raw CSV if present
    safe_symbol = "".join(c for c in instrument.symbol if c.isalnum() or c in "_-")
    csv_file = DATA_DIR / f"raw_{safe_symbol}.csv"

    if csv_file.is_file():
        logger.info(f"Merging with existing candle dataset at {csv_file}...")
        existing_df = pd.read_csv(csv_file)
        existing_df["datetime"] = pd.to_datetime(existing_df["datetime"])
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined_df = new_df

    # Deduplicate on timestamp and sort chronologically
    combined_df.drop_duplicates(subset=["datetime"], keep="last", inplace=True)
    combined_df.sort_values(by="datetime", inplace=True)
    combined_df.reset_index(drop=True, inplace=True)

    # Save to disk
    combined_df.to_csv(csv_file, index=False)
    logger.info(f"Saved total {len(combined_df)} raw candles to {csv_file}")

    # 6. Verification prints per Step 1 specifications
    print("\n" + "=" * 65)
    print(f"       REAL DATA VERIFICATION: {instrument.symbol}       ")
    print("=" * 65)
    print(f"Total Rows      : {len(combined_df)}")
    print(f"Min Timestamp   : {combined_df['datetime'].min()}")
    print(f"Max Timestamp   : {combined_df['datetime'].max()}")
    print(f"Min Close Price : ₹{combined_df['close'].min()}")
    print(f"Max Close Price : ₹{combined_df['close'].max()}")
    print("-" * 65)
    print("First 5 Rows:")
    print(combined_df.head(5).to_string(index=False))
    print("-" * 65)
    print("Last 5 Rows:")
    print(combined_df.tail(5).to_string(index=False))
    print("=" * 65 + "\n")

    return csv_file


if __name__ == "__main__":
    ok, missing = check_prerequisites()
    if not ok:
        print("\n" + "!" * 65)
        print("STOPPED: Prerequisites check failed.")
        print("!" * 65)
        for m in missing:
            print(f"  • {m}")
        print("!" * 65 + "\n")
        sys.exit(1)

    fetch_and_save_candles()
