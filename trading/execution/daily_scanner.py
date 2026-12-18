"""Daily Stock Scanner Module — 52-Week High Momentum with Mansfield RS.

Scans 48 target F&O stocks via Angel One SmartAPI for breakout candidates.
Entry Conditions (ALL must be true):
  1. Close > 40-day rolling high (proxy for fresh 52-week high)
  2. Stage 2: Close > 20-EMA > 50-EMA
  3. Mansfield RS > 2.0 vs NIFTY
  4. Volume ratio >= 1.25x (institutional accumulation)
  5. Market Regime: NIFTY > 20-EMA AND NIFTY > 50-EMA
  6. Follow-Through Day: NIFTY above 50-EMA for >= 3 consecutive sessions
  7. Extension Filter: NIFTY not stretched > 1.5% above 20-EMA

Returns ranked list of breakout candidates sorted by RS × VolumeRatio score.
"""

import os
import sys
import json
import time
import logging
from pathlib import Path
from datetime import datetime, timedelta, time as dtime
from zoneinfo import ZoneInfo
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Load .env
env_path = PROJECT_ROOT / ".env"
if env_path.exists():
    for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            k_clean = k.strip()
            if k_clean not in os.environ:
                os.environ[k_clean] = v.strip().strip('"').strip("'")

log = logging.getLogger("daily_scanner")

# ── Target Universe (48 liquid F&O stocks) ──────────────────────────────────
TARGET_STOCKS = [
    # Pharma & Healthcare
    "SUNPHARMA", "LUPIN", "CIPLA", "DIVISLAB", "APOLLOHOSP", "MAXHEALTH", "ALKEM", "BIOCON",
    # Auto
    "MARUTI", "M&M", "TATAMOTORS", "BAJAJ-AUTO", "EICHERMOT", "HEROMOTOCO",
    # FMCG
    "ITC", "HINDUNILVR", "BRITANNIA", "COLPAL", "VBL", "MARICO", "NESTLEIND",
    # IT
    "TCS", "INFY", "PERSISTENT", "COFORGE", "WIPRO", "HCLTECH",
    # Capital Goods / Defense / Manufacturing
    "DIXON", "TRENT", "POLYCAB", "HAL", "BEL", "LT", "MAZDOCK", "KAYNES",
    # Banking & Financial
    "HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK", "BAJFINANCE", "FEDERALBNK",
    # Diversified / Energy / Commodities
    "RELIANCE", "ONGC", "NTPC", "POWERGRID", "TATASTEEL", "BHARTIARTL", "COALINDIA",
]

# Angel One token mappings (from scrip_master.json)
_TOKEN_CACHE: Dict[str, str] = {}


def _load_token_map() -> Dict[str, str]:
    """Load symbol -> token mapping from scrip_master.json."""
    global _TOKEN_CACHE
    if _TOKEN_CACHE:
        return _TOKEN_CACHE

    scrip_path = PROJECT_ROOT / "scrip_master.json"
    if not scrip_path.exists():
        log.warning("scrip_master.json not found — using fallback token search")
        return {}

    try:
        with open(scrip_path, "r", encoding="utf-8") as f:
            scrips = json.load(f)
        for item in scrips:
            sym = item.get("symbol", "")
            token = item.get("token", "")
            exch = item.get("exch_seg", "")
            if exch == "NSE" and sym and token:
                # Map both "RELIANCE-EQ" -> token and "RELIANCE" -> token
                _TOKEN_CACHE[sym] = token
                base = sym.split("-")[0]
                if base not in _TOKEN_CACHE:
                    _TOKEN_CACHE[base] = token
        # Special hardcoded fallbacks
        _TOKEN_CACHE.setdefault("TATAMOTORS", "3456")
        _TOKEN_CACHE.setdefault("NIFTY", "99926000")
        _TOKEN_CACHE.setdefault("BANKNIFTY", "99926009")
        log.info(f"Loaded {len(_TOKEN_CACHE)} tokens from scrip_master.json")
    except Exception as e:
        log.error(f"Failed to load scrip_master.json: {e}")
    return _TOKEN_CACHE


def _get_token(symbol: str) -> Optional[str]:
    """Resolve Angel One symbol token."""
    # Strict index tokens for Angel One SmartAPI
    if symbol == "NIFTY":
        return "99926000"
    if symbol == "BANKNIFTY":
        return "99926009"
    if symbol == "FINNIFTY":
        return "99926037"
    if symbol == "SENSEX":
        return "99919000"

    tmap = _load_token_map()
    # Try exact match first, then with -EQ suffix
    return tmap.get(symbol) or tmap.get(f"{symbol}-EQ")


@dataclass
class MarketRegime:
    """NIFTY market health assessment."""
    nifty_close: float = 0.0
    nifty_ema20: float = 0.0
    nifty_ema50: float = 0.0
    above_ema20: bool = False
    above_ema50: bool = False
    ftd_3days: bool = False          # Follow-Through Day: 3 consecutive closes above EMA50
    not_overextended: bool = False   # <= 1.5% above EMA20
    extension_pct: float = 0.0
    is_healthy: bool = False         # All conditions met

    # Options filter
    avg_daily_range_5d: float = 0.0
    options_active: bool = False     # Range >= 220 AND above EMA20


@dataclass
class BreakoutCandidate:
    """A stock that meets all 52-week high breakout criteria."""
    symbol: str
    close: float
    ema20: float
    ema50: float
    rolling_high40: float
    mansfield_rs: float
    vol_ratio: float
    score: float                     # RS × VolRatio composite ranking
    sector: str = ""


def _create_api_client():
    """Create authenticated SmartAPI client."""
    from trading.research.smartapi_client import SmartConnectClient
    api_key = os.environ.get("ANGEL_API_KEY", "")
    client_code = os.environ.get("ANGEL_CLIENT_CODE", "")
    pin = os.environ.get("ANGEL_PIN", "")
    totp_secret = os.environ.get("ANGEL_TOTP_SECRET", "")

    if not all([api_key, client_code, pin, totp_secret]):
        log.error("Angel One credentials incomplete in .env")
        return None

    client = SmartConnectClient(api_key)
    result = client.generate_session(client_code, pin, totp_secret)
    if result.get("status"):
        log.info("Angel One session established for scanner")
        return client
    else:
        log.error(f"Angel One login failed: {result.get('message')}")
        return None


IST = ZoneInfo("Asia/Kolkata")
NSE_CLOSE = dtime(15, 30)


def _drop_unfinished_day(df: pd.DataFrame, now: Optional[datetime] = None) -> pd.DataFrame:
    """Remove today's daily candle while the NSE session is still open.

    During market hours the API's last daily candle is a partial day (e.g. 2 minutes of
    volume at 09:17). Comparing it with full-day averages breaks the volume and breakout
    filters, so signals are computed on the last completed session instead.
    """
    if df is None or df.empty:
        return df
    now = now or datetime.now(IST)
    last_date = df["datetime"].iloc[-1]
    if getattr(last_date, "tzinfo", None) is not None:
        last_date = last_date.tz_convert(IST)
    if last_date.date() == now.date() and now.time() < NSE_CLOSE:
        return df.iloc[:-1].reset_index(drop=True)
    return df


def _fetch_daily_candles(client, symbol: str, token: str, days: int = 90,
                         exchange: str = "NSE", completed_only: bool = True) -> Optional[pd.DataFrame]:
    """Fetch last N days of daily candles from Angel One API.

    With completed_only=True (default), today's partial candle is dropped during market hours.
    """
    to_dt = datetime.now(IST)
    from_dt = to_dt - timedelta(days=days)

    result = client.get_candle_data(
        exchange=exchange,
        symbol_token=token,
        interval="ONE_DAY",
        from_date=from_dt.strftime("%Y-%m-%d 09:15"),
        to_date=to_dt.strftime("%Y-%m-%d 15:30"),
    )

    if not result.get("data"):
        return None

    candles = result["data"]
    if not candles:
        return None

    df = pd.DataFrame(candles, columns=["datetime", "open", "high", "low", "close", "volume"])
    df["datetime"] = pd.to_datetime(df["datetime"])
    df.sort_values("datetime", inplace=True)
    df.reset_index(drop=True, inplace=True)
    if completed_only:
        df = _drop_unfinished_day(df)
    return df


def _fetch_5m_candles(client, symbol: str, token: str, days: int = 7,
                      exchange: str = "NSE") -> Optional[pd.DataFrame]:
    """Fetch last N days of 5-minute candles for intraday range calculation."""
    to_dt = datetime.now(IST)
    from_dt = to_dt - timedelta(days=days)

    result = client.get_candle_data(
        exchange=exchange,
        symbol_token=token,
        interval="FIVE_MINUTE",
        from_date=from_dt.strftime("%Y-%m-%d 09:15"),
        to_date=to_dt.strftime("%Y-%m-%d 15:30"),
    )

    if not result.get("data"):
        return None

    candles = result["data"]
    if not candles:
        return None

    df = pd.DataFrame(candles, columns=["datetime", "open", "high", "low", "close", "volume"])
    df["datetime"] = pd.to_datetime(df["datetime"])
    df.sort_values("datetime", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def assess_market_regime(client) -> MarketRegime:
    """Fetch NIFTY data and assess market health for both swing and options engines.

    Returns MarketRegime with all health flags computed.
    """
    regime = MarketRegime()
    nifty_token = _get_token("NIFTY") or "99926000"

    # 1. Fetch 120 days of NIFTY daily data
    df_daily = _fetch_daily_candles(client, "NIFTY", nifty_token, days=120, exchange="NSE")
    if df_daily is None or len(df_daily) < 55:
        log.warning("Insufficient NIFTY daily data for regime assessment")
        return regime

    df_daily["ema20"] = df_daily["close"].ewm(span=20, adjust=False).mean()
    df_daily["ema50"] = df_daily["close"].ewm(span=50, adjust=False).mean()

    latest = df_daily.iloc[-1]
    regime.nifty_close = latest["close"]
    regime.nifty_ema20 = latest["ema20"]
    regime.nifty_ema50 = latest["ema50"]
    regime.above_ema20 = latest["close"] >= latest["ema20"]
    regime.above_ema50 = latest["close"] >= latest["ema50"]

    # Extension: distance from 20-EMA
    regime.extension_pct = (latest["close"] - latest["ema20"]) / latest["ema20"]
    regime.not_overextended = regime.extension_pct <= 0.015

    # Follow-Through Day: 3 consecutive closes above EMA50
    df_daily["above50"] = df_daily["close"] >= df_daily["ema50"]
    last3 = df_daily["above50"].iloc[-3:].values
    regime.ftd_3days = all(last3)

    # Market healthy = all conditions met
    regime.is_healthy = (
        regime.above_ema20 and regime.above_ema50 and
        regime.ftd_3days and regime.not_overextended
    )

    # 2. Options filter: 5-day average daily range from 5m data
    time.sleep(0.5)  # Rate limit
    df_5m = _fetch_5m_candles(client, "NIFTY", nifty_token, days=10, exchange="NSE")
    if df_5m is not None and len(df_5m) > 50:
        df_5m["date"] = df_5m["datetime"].dt.date
        daily_ranges = df_5m.groupby("date").apply(
            lambda g: g["high"].max() - g["low"].min(),
            include_groups=False
        )
        if len(daily_ranges) >= 5:
            regime.avg_daily_range_5d = daily_ranges.iloc[-5:].mean()
        elif len(daily_ranges) > 0:
            regime.avg_daily_range_5d = daily_ranges.mean()
    else:
        log.warning("Insufficient 5m data for range calculation; options filter disabled")

    regime.options_active = (regime.avg_daily_range_5d >= 220.0) and regime.above_ema20

    log.info(
        f"Market Regime: NIFTY={regime.nifty_close:.0f} | "
        f"EMA20={regime.nifty_ema20:.0f} | EMA50={regime.nifty_ema50:.0f} | "
        f"Healthy={regime.is_healthy} | Extension={regime.extension_pct*100:.2f}% | "
        f"FTD3={regime.ftd_3days} | "
        f"5D Range={regime.avg_daily_range_5d:.0f} | Options={regime.options_active}"
    )

    return regime


def scan_breakout_candidates(client, regime: MarketRegime,
                              max_results: int = 10) -> List[BreakoutCandidate]:
    """Scan 48 target stocks for 52-week high breakout candidates.

    Returns sorted list (best first) of stocks meeting all entry criteria.
    Only runs when market regime is healthy.
    """
    if not regime.is_healthy:
        log.info("Market regime unhealthy — swing scanner skipped")
        return []

    nifty_token = _get_token("NIFTY") or "99926000"

    # Fetch NIFTY daily for RS calculation
    df_nifty = _fetch_daily_candles(client, "NIFTY", nifty_token, days=120, exchange="NSE")
    if df_nifty is None or len(df_nifty) < 40:
        log.warning("Cannot fetch NIFTY data for RS computation")
        return []
    nifty_map = dict(zip(df_nifty["datetime"].dt.date, df_nifty["close"]))

    candidates: List[BreakoutCandidate] = []
    scanned = 0

    for sym in TARGET_STOCKS:
        token = _get_token(sym)
        if not token:
            log.debug(f"Token not found for {sym} — skipping")
            continue

        time.sleep(1.1)  # Rate limit: stay safely under Angel One historical API cap

        try:
            df = _fetch_daily_candles(client, sym, token, days=120)
            if df is None or len(df) < 42:
                continue
            scanned += 1

            # Merge NIFTY close for RS
            df["date"] = df["datetime"].dt.date
            df["nifty_close"] = df["date"].map(nifty_map)
            df.dropna(subset=["nifty_close"], inplace=True)
            if len(df) < 42:
                continue

            # Indicators
            df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
            df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
            df["rs_ratio"] = df["close"] / df["nifty_close"]
            df["rs_ma"] = df["rs_ratio"].rolling(30).mean()
            df["mansfield_rs"] = ((df["rs_ratio"] / df["rs_ma"]) - 1.0) * 100.0
            df["vol_avg20"] = df["volume"].rolling(20).mean().replace(0, 1)
            df["vol_ratio"] = df["volume"] / df["vol_avg20"]
            df["rolling_high40"] = df["high"].rolling(40).max().shift(1)

            latest = df.iloc[-1]

            # All entry conditions
            is_new_high = latest["close"] > latest["rolling_high40"]
            stage2 = latest["close"] > latest["ema20"] > latest["ema50"]
            rs_lead = latest["mansfield_rs"] >= 2.0
            vol_ok = latest["vol_ratio"] >= 1.25

            if is_new_high and stage2 and rs_lead and vol_ok:
                score = latest["mansfield_rs"] * latest["vol_ratio"]
                candidates.append(BreakoutCandidate(
                    symbol=sym,
                    close=round(latest["close"], 2),
                    ema20=round(latest["ema20"], 2),
                    ema50=round(latest["ema50"], 2),
                    rolling_high40=round(latest["rolling_high40"], 2),
                    mansfield_rs=round(latest["mansfield_rs"], 2),
                    vol_ratio=round(latest["vol_ratio"], 2),
                    score=round(score, 2),
                ))
                log.info(f"  ✅ {sym} BREAKOUT! RS={latest['mansfield_rs']:.2f} Vol={latest['vol_ratio']:.2f}")
            else:
                log.debug(
                    f"  ❌ {sym}: NewHigh={is_new_high} Stage2={stage2} "
                    f"RS={latest['mansfield_rs']:.2f}(≥2.0:{rs_lead}) Vol={latest['vol_ratio']:.2f}(≥1.25:{vol_ok})"
                )

        except Exception as e:
            log.warning(f"Error scanning {sym}: {e}")
            continue

    # Sort by composite score (highest first)
    candidates.sort(key=lambda c: c.score, reverse=True)
    log.info(f"Scanner complete: {scanned} stocks scanned, {len(candidates)} candidates found")

    return candidates[:max_results]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
    log.info("Running standalone scanner test...")

    client = _create_api_client()
    if client is None:
        log.error("Cannot create API client. Check .env credentials.")
        sys.exit(1)

    regime = assess_market_regime(client)
    print(f"\n{'='*80}")
    print(f"NIFTY Market Regime Assessment")
    print(f"{'='*80}")
    print(f"  NIFTY Close:    {regime.nifty_close:,.0f}")
    print(f"  20-EMA:         {regime.nifty_ema20:,.0f}")
    print(f"  50-EMA:         {regime.nifty_ema50:,.0f}")
    print(f"  Above 20-EMA:   {regime.above_ema20}")
    print(f"  FTD 3-Day:      {regime.ftd_3days}")
    print(f"  Extension:      {regime.extension_pct*100:+.2f}%")
    print(f"  Healthy:        {regime.is_healthy}")
    print(f"  5D Avg Range:   {regime.avg_daily_range_5d:.0f} pts")
    print(f"  Options Active: {regime.options_active}")

    candidates = scan_breakout_candidates(client, regime)
    if candidates:
        print(f"\n{'='*80}")
        print(f"BREAKOUT CANDIDATES ({len(candidates)})")
        print(f"{'='*80}")
        for i, c in enumerate(candidates, 1):
            print(f"  {i}. {c.symbol:<15} Close={c.close:>10,.2f} | "
                  f"RS={c.mansfield_rs:>6.2f} | Vol={c.vol_ratio:>5.2f} | "
                  f"Score={c.score:>8.2f}")
    else:
        print("\nNo breakout candidates found today.")
