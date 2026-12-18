"""Native Angel One SmartAPI client wrapper without external dependencies.

Implements official Angel One REST API endpoints directly via `requests`
and native standard library HMAC-SHA1 TOTP generation, ensuring zero
external package failure (works without `smartapi-python` or `pyotp`).
"""

import base64
import hashlib
import hmac
import logging
import struct
import time
from datetime import datetime
from typing import Dict, Any, Optional, List, Tuple
import requests

logger = logging.getLogger("trading.research.smartapi_client")
logger.setLevel(logging.INFO)

BASE_URL = "https://apiconnect.angelbroking.com"


def generate_totp(secret: str) -> str:
    """Generate 6-digit TOTP token using native standard library."""
    clean_secret = secret.replace(" ", "").upper()
    # Add padding if required
    missing_padding = len(clean_secret) % 8
    if missing_padding:
        clean_secret += "=" * (8 - missing_padding)

    key = base64.b32decode(clean_secret, casefold=True)
    counter = int(time.time() // 30)
    msg = struct.pack(">Q", counter)
    digest = hmac.new(key, msg, hashlib.sha1).digest()
    offset = digest[19] & 15
    code = (struct.unpack(">I", digest[offset : offset + 4])[0] & 0x7FFFFFFF) % 1000000
    return f"{code:06d}"


class SmartConnectClient:
    """Zero-dependency Angel One SmartAPI REST client."""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.jwt_token: Optional[str] = None
        self.refresh_token: Optional[str] = None
        self.feed_token: Optional[str] = None
        self.headers: Dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-UserType": "USER",
            "X-SourceID": "WEB",
            "X-ClientLocalIP": "127.0.0.1",
            "X-ClientPublicIP": "106.193.147.98",
            "X-MACAddress": "fe80::216e:6507:4b9c:904",
            "X-PrivateKey": api_key,
        }

    def generate_session(self, client_code: str, pin: str, totp_secret: str) -> Dict[str, Any]:
        """Authenticate and establish session using TOTP."""
        totp = generate_totp(totp_secret)
        url = f"{BASE_URL}/rest/auth/angelbroking/user/v1/loginByPassword"
        payload = {
            "clientcode": client_code,
            "password": pin,
            "totp": totp,
        }

        try:
            resp = requests.post(url, json=payload, headers=self.headers, timeout=15)
            data = resp.json()
            if data.get("status") and data.get("data"):
                self.jwt_token = data["data"].get("jwtToken")
                self.refresh_token = data["data"].get("refreshToken")
                self.feed_token = data["data"].get("feedToken")
                self.headers["Authorization"] = f"Bearer {self.jwt_token}"
                logger.info(f"Angel One session generated successfully for client {client_code}")
                return {"status": True, "message": "Success", "data": data["data"]}
            else:
                msg = data.get("message", "Login failed")
                logger.error(f"Angel One login rejected: {msg}")
                return {"status": False, "message": msg, "errorcode": data.get("errorcode")}
        except Exception as e:
            logger.error(f"Error connecting to Angel One login endpoint: {e}")
            return {"status": False, "message": str(e)}

    def get_candle_data(
        self,
        exchange: str,
        symbol_token: str,
        interval: str,
        from_date: str,
        to_date: str,
    ) -> Dict[str, Any]:
        """Fetch historical candle data.

        Intervals: ONE_MINUTE, THREE_MINUTE, FIVE_MINUTE, TEN_MINUTE,
                   FIFTEEN_MINUTE, THIRTY_MINUTE, ONE_HOUR, ONE_DAY.
        """
        if not self.jwt_token:
            return {"status": False, "message": "Not authenticated"}

        url = f"{BASE_URL}/rest/secure/angelbroking/historical/v1/getCandleData"
        payload = {
            "exchange": exchange,
            "symboltoken": symbol_token,
            "interval": interval,
            "fromdate": from_date,
            "todate": to_date,
        }

        try:
            for attempt in range(2):
                resp = requests.post(url, json=payload, headers=self.headers, timeout=15)
                body = (resp.text or "").strip()
                if resp.status_code in (403, 429) or "exceeding access rate" in body.lower():
                    logger.warning(
                        f"Angel One rate limit on getCandleData ({resp.status_code}) for {exchange}:{symbol_token}; "
                        f"{'retrying after 2.5s...' if attempt == 0 else 'skipping cycle.'}"
                    )
                    if attempt == 0:
                        time.sleep(2.5)
                        continue
                    return {"status": False, "message": f"Rate limited ({resp.status_code})", "rate_limited": True}

                if not body.startswith("{"):
                    msg = f"Non-JSON response ({resp.status_code}): {body[:120]}"
                    logger.warning(f"Angel One getCandleData note: {msg}")
                    return {"status": False, "message": msg}

                return resp.json()
        except Exception as e:
            logger.error(f"Error fetching candle data: {e}")
            return {"status": False, "message": str(e)}

        return {"status": False, "message": "Unknown error"}

    def get_ltp_data(
        self,
        exchange: str,
        tradingsymbol: str,
        symbol_token: str,
    ) -> Dict[str, Any]:
        """Fetch lightweight Last Traded Price quote (much higher rate limit than getCandleData)."""
        if not self.jwt_token:
            return {"status": False, "message": "Not authenticated"}

        url = f"{BASE_URL}/rest/secure/angelbroking/order/v1/getLtpData"
        payload = {
            "exchange": exchange,
            "tradingsymbol": tradingsymbol,
            "symboltoken": symbol_token,
        }
        try:
            resp = requests.post(url, json=payload, headers=self.headers, timeout=10)
            body = (resp.text or "").strip()
            if not body.startswith("{"):
                return {"status": False, "message": f"Non-JSON ({resp.status_code}): {body[:100]}"}
            return resp.json()
        except Exception as e:
            logger.warning(f"Error fetching LTP for {tradingsymbol}: {e}")
            return {"status": False, "message": str(e)}
