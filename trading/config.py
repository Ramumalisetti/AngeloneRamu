"""Configuration module for the trading system.

Loads environment variables from a .env file (if present) and provides
typed configuration values used throughout the application. All secrets
are read from the environment; the .env file is intended for local
development only and is added to .gitignore.
"""

import os
from pathlib import Path
from typing import Dict, Tuple
from dotenv import load_dotenv

# Base paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOGS_DIR = PROJECT_ROOT / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Load .env from project root if it exists
env_path = PROJECT_ROOT / ".env"
if env_path.is_file():
    load_dotenv(dotenv_path=env_path)


def _get_bool(key: str, default: bool = False) -> bool:
    val = os.getenv(key)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(key: str, default: int = 0) -> int:
    try:
        return int(os.getenv(key, str(default)))
    except (ValueError, TypeError):
        return default


def _get_float(key: str, default: float = 0.0) -> float:
    try:
        return float(os.getenv(key, str(default)))
    except (ValueError, TypeError):
        return default


def _get_str(key: str, default: str = "") -> str:
    return os.getenv(key, default).strip()


# ==== Feature flags ====
PAPER_MODE: bool = _get_bool("PAPER_MODE", True)

# ==== Risk limits ====
DAILY_LOSS_CAP_RS: float = _get_float("DAILY_LOSS_CAP_RS", 5000.0)
MAX_OPEN_POSITIONS: int = _get_int("MAX_OPEN_POSITIONS", 3)
MAX_QTY_PER_ORDER: int = _get_int("MAX_QTY_PER_ORDER", 100)
MAX_ORDER_VALUE_RS: float = _get_float("MAX_ORDER_VALUE_RS", 200000.0)
MAX_SLIPPAGE_PCT: float = _get_float("MAX_SLIPPAGE_PCT", 0.5)  # 0.5%
MAX_SIGNAL_AGE_SECONDS: int = _get_int("MAX_SIGNAL_AGE_SECONDS", 300)

# Default order sizing if signal.qty is not specified
DEFAULT_ORDER_QTY: int = _get_int("DEFAULT_ORDER_QTY", 1)


# ==== Trading windows per exchange ====
def _parse_window(env_val: str, default: Tuple[str, str]) -> Tuple[str, str]:
    if not env_val or "-" not in env_val:
        return default
    parts = env_val.split("-")
    return (parts[0].strip(), parts[1].strip())


TRADING_WINDOWS: Dict[str, Tuple[str, str]] = {
    "NSE": _parse_window(os.getenv("TRADING_WINDOW_NSE", "09:15-15:30"), ("09:15", "15:30")),
    "NFO": _parse_window(os.getenv("TRADING_WINDOW_NFO", "09:15-15:30"), ("09:15", "15:30")),
    "BSE": _parse_window(os.getenv("TRADING_WINDOW_BSE", "09:15-15:30"), ("09:15", "15:30")),
    "MCX": _parse_window(os.getenv("TRADING_WINDOW_MCX", "09:15-23:30"), ("09:15", "23:30")),
}

# ==== API credentials ====
KITE_API_KEY: str = _get_str("KITE_API_KEY")
KITE_ACCESS_TOKEN: str = _get_str("KITE_ACCESS_TOKEN")
TELEGRAM_API_ID: int = _get_int("TELEGRAM_API_ID", 0)
TELEGRAM_API_HASH: str = _get_str("TELEGRAM_API_HASH")
TELEGRAM_BOT_TOKEN: str = _get_str("TELEGRAM_BOT_TOKEN")
MY_CHAT_ID: int = _get_int("MY_CHAT_ID", 0)
TELEGRAM_CHANNEL_ID: str = _get_str("TELEGRAM_CHANNEL_ID")

# Angel One credentials
ANGEL_API_KEY: str = _get_str("ANGEL_API_KEY", "pBYRQsp6")
ANGEL_CLIENT: str = _get_str("ANGEL_CLIENT")
ANGEL_PIN: str = _get_str("ANGEL_PIN")
ANGEL_TOTP_SECRET: str = _get_str("ANGEL_TOTP_SECRET")

# ==== Misc & Kill Switch ====
KILL_FILE = PROJECT_ROOT / "KILL"
STATE_DB_PATH = PROJECT_ROOT / "trading" / "state.db"
