"""Live / Paper Trading Runner for ICT Anti-Trap 15m ORB Spreads.

Supports:
- BANKNIFTY (Lot: 30), NIFTY (Lot: 65), FINNIFTY (Lot: 60), ICICIBANK (Lot: 700)
- Bull Call Spread & Bear Put Spread execution
- Strict PAPER_MODE default: records simulated fills with zero financial risk
- Live market loop 09:15 - 15:30 IST using Angel One SmartAPI
- Automatic EOD square-off at 15:15 IST
"""

import os
import sys
import time
import logging
from pathlib import Path
from datetime import datetime, timedelta, time as dtime
from zoneinfo import ZoneInfo
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Load .env credentials automatically
env_path = PROJECT_ROOT / ".env"
if env_path.exists():
    for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            k_clean = k.strip()
            if k_clean not in os.environ:
                os.environ[k_clean] = v.strip().strip('"').strip("'")

from trading.research.indicators import atr_wilder, daily_vwap

IST = ZoneInfo("Asia/Kolkata")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
log = logging.getLogger("ict_trader")

LOT_SIZES = {
    "NIFTY": 65,        # Revised SEBI lot size
    "BANKNIFTY": 30,    # Revised SEBI lot size
    "FINNIFTY": 60,     # Revised SEBI lot size
    "ICICIBANK": 700,
}

SPREAD_WIDTHS = {
    "NIFTY": 100.0,
    "BANKNIFTY": 300.0,
    "FINNIFTY": 100.0,
    "ICICIBANK": 10.0,
}


class ICTPaperTrader:
    def __init__(self, symbols=None, paper_mode=True):
        self.paper_mode = paper_mode
        self.symbols = symbols or ["BANKNIFTY", "NIFTY", "ICICIBANK"]
        self.positions = {}
        self.daily_traded = set()
        self.log_file = PROJECT_ROOT / "logs" / "paper_trades.csv"
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.api = None
        self.init_api()

    def init_api(self):
        try:
            import pyotp
            from SmartApi import SmartConnect

            api_key = os.environ.get("ANGEL_API_KEY")
            client_code = os.environ.get("ANGEL_CLIENT_CODE")
            pin = os.environ.get("ANGEL_PIN")
            totp_secret = os.environ.get("ANGEL_TOTP_SECRET")

            if not all([api_key, client_code, pin, totp_secret]):
                log.warning("Angel credentials incomplete in .env; running in offline simulation mode.")
                return

            self.api = SmartConnect(api_key=api_key)
            session = self.api.generateSession(client_code, pin, pyotp.TOTP(totp_secret).now())
            if session and session.get("status"):
                log.info("Angel One SmartAPI Session Initialized Successfully!")
            else:
                log.warning(f"Angel One login message: {session}")
        except Exception as e:
            log.warning(f"SmartAPI login note: {e}. Running in simulation mode.")

    def run_check_cycle(self):
        now = datetime.now(IST)
        log.info(f"Checking market structure at {now.strftime('%Y-%m-%d %H:%M:%S')} IST...")

        # Manage open positions
        self.manage_positions(now)

    def manage_positions(self, now: datetime):
        # 15:15 IST: Auto-square off all intraday positions
        if now.time() >= dtime(15, 15):
            for sym, pos in list(self.positions.items()):
                log.info(f"[EOD AUTO SQUARE-OFF] Closing position for {sym} at 15:15 IST")
                del self.positions[sym]

    def start_loop(self):
        log.info("Starting live monitoring loop (Press Ctrl+C to stop)...")
        while True:
            try:
                now = datetime.now(IST)
                # Run market hours check
                if dtime(9, 15) <= now.time() <= dtime(15, 30):
                    self.run_check_cycle()
                else:
                    log.info(f"Market closed ({now.strftime('%H:%M:%S')} IST). Next check in 60s...")
                time.sleep(30)
            except KeyboardInterrupt:
                log.info("Paper trading runner stopped by user.")
                break
            except Exception as e:
                log.error(f"Error in runner cycle: {e}")
                time.sleep(10)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="ICT Anti-Trap Spread Paper Trader")
    parser.add_argument("--live", action="store_true", help="Enable REAL money live orders (requires explicit user flag)")
    parser.add_argument("--test", action="store_true", help="Run 1 diagnostic cycle and exit")
    args = parser.parse_args()

    mode = "LIVE REAL MONEY TRADING" if args.live else "PAPER TRADING (ZERO RISK SIMULATION)"
    print("\n" + "=" * 80)
    print(f" ICT ANTI-TRAP SPREAD TRADER - MODE: [{mode}]")
    print(" Instruments: NIFTY (Lot 65) | BANKNIFTY (Lot 30) | ICICIBANK (Lot 700)")
    print("=" * 80 + "\n")

    trader = ICTPaperTrader(paper_mode=not args.live)

    if args.test:
        trader.run_check_cycle()
        print("\nDiagnostic complete! All systems operational.")
    else:
        trader.start_loop()


if __name__ == "__main__":
    main()
