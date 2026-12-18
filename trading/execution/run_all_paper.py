"""All-in-One Unified Paper Trading Runner (MCX + NIFTY + BANKNIFTY + SENSEX + Swings).

Runs in a single coordinated loop with ONE Angel One SmartAPI session (zero 403 collisions):
  1. NSE / BSE Dual-Engine (09:15 - 15:35 IST):
     - Cash Swing (75%): 52W High Momentum + Mansfield RS > 2.0 + 20-EMA Trail
     - Intraday Options Sniper (25%): Bull Call Spreads on NIFTY (65), BANKNIFTY (30), SENSEX (20)
  2. MCX Commodities Engine (09:00 - 23:35 IST, Entries 14:00 - 22:30 IST):
     - CRUDEOILM (576265, Lot 10) & GOLDM (575011, Lot 100)
     - High-Alpha ST/VWAP/MACD Confluence + Asymmetric Pyramiding (2x on runners)

Telegram Alerts:
  Sent ONLY when a trade is taken (ENTRY with CMP, Stop Loss, Target),
  pyramided (PYRAMID with Current CMP, Breakeven SL), or closed (EXIT with Closing CMP & P&L).
"""

import sys
import time
import logging
from pathlib import Path
from datetime import datetime, time as dtime, timedelta
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.execution.dual_engine_trader import DualEnginePaperTrader
from trading.execution.mcx_paper_trader import HighAlphaMCXPaperTrader

IST = ZoneInfo("Asia/Kolkata")
# MCX intraday ST/VWAP/MACD engine switched OFF 6 Dec 2026 at the user's request: backtest -Rs 3.2L over
# 15 months (0/6 profitable quarters); the broad daily commodity test found no timing edge either.
# Set True to bring it back.
ENABLE_MCX = False
log = logging.getLogger("all_in_one_paper")


def main():
    print("\n" + "=" * 82)
    print("  ALL-IN-ONE UNIFIED PAPER TRADER (ZERO RISK SIMULATION)")
    print("=" * 82)
    print("  1. MCX Commodities: " + ("ON (14:00 - 22:30 IST)" if ENABLE_MCX else "OFF (no tested edge)"))
    print("  2. NSE / BSE Options Sniper (09:30 - 10:45 IST, Square-off 15:15):")
    print("     -> NIFTY (Lot 65) | BANKNIFTY (Lot 30) | SENSEX (Lot 20)")
    print("  3. Cash Equity Swings: OFF (stocks = Portfolio B alerts only)")
    print("  4. Telegram Alerts: Entry (CMP, SL, Target) + Pyramid + Closing P&L")
    print("=" * 82 + "\n")

    nse_trader = DualEnginePaperTrader(paper_mode=True)
    mcx_trader = HighAlphaMCXPaperTrader(paper_mode=True)

    # Share one authenticated SmartAPI client to avoid duplicate logins & 403 rate limits
    if not nse_trader.connect_api():
        log.error("Angel One SmartAPI login failed. Check .env credentials.")
        return
    mcx_trader.api = nse_trader.api
    log.info("Unified SmartAPI session active for NSE + BSE (SENSEX) + MCX!")

    last_closed_log = 0.0

    while True:
        try:
            now = datetime.now(IST)
            weekday = now.weekday()

            if weekday >= 5:
                log.info(f"Weekend ({now.strftime('%A')}). Sleeping 300s...")
                time.sleep(300)
                continue

            c_t = now.time()
            nse_active = dtime(9, 15) <= c_t <= dtime(15, 35)
            mcx_active = ENABLE_MCX and dtime(9, 0) <= c_t <= dtime(23, 35)

            if nse_active:
                nse_trader.run_check_cycle()
                time.sleep(1.5)  # Stagger before MCX API calls

            if mcx_active:
                mcx_trader.run_check_cycle()

            if not nse_active and not mcx_active:
                if time.time() - last_closed_log > 300:
                    log.info(f"All markets closed ({now.strftime('%H:%M')} IST). Waiting for 09:00 IST...")
                    last_closed_log = time.time()
                time.sleep(60)
                continue

            time.sleep(60)

        except KeyboardInterrupt:
            log.info("All-in-One Paper Trader stopped by user (Ctrl+C).")
            nse_trader._save_state()
            nse_trader._print_daily_summary()
            if ENABLE_MCX:
                mcx_trader._save_state()
                mcx_trader.print_summary()
            break
        except Exception as e:
            log.error(f"Error in unified loop: {e}", exc_info=True)
            time.sleep(15)


if __name__ == "__main__":
    main()
