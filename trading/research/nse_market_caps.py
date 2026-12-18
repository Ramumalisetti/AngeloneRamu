"""Current market cap (Yahoo Finance fast_info) for every NSE EQ symbol outside the Nifty 500 data set.

Output: data/universe/nse_mcap.csv (symbol, mcap_cr). ETFs / test symbols are skipped.
Market caps are TODAY's values — using them to pick a historical universe adds look-ahead/survivorship bias.

Usage:
  python trading/research/nse_market_caps.py
"""

from __future__ import annotations

import json
import re
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT = PROJECT_ROOT / "data" / "universe" / "nse_mcap.csv"
SKIP = re.compile(r"(NSETEST|BEES$|ETF$|IETF$|^LIQUID|^GOLD|^SILVER|NIFTY|SENSEX|BOND|GILT|^MON\d|^MAFANG|^MAHKTECH)")


def mcap(sym: str):
    import yfinance as yf
    try:
        v = yf.Ticker(sym + ".NS").fast_info["marketCap"]
        return sym, (round(v / 1e7) if v else None)
    except Exception:
        return sym, None


def main():
    warnings.filterwarnings("ignore")
    s = json.loads((PROJECT_ROOT / "scrip_master.json").read_text(encoding="utf-8"))
    n500 = {p.stem for p in (PROJECT_ROOT / "data" / "stock_daily_n500").glob("*.csv")}
    syms = sorted({r["symbol"][:-3] for r in s if r.get("exch_seg") == "NSE" and r.get("symbol", "").endswith("-EQ")})
    syms = [x for x in syms if x not in n500 and not SKIP.search(x)]
    print(f"looking up {len(syms)} symbols", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(mcap, syms))
    df = pd.DataFrame(rows, columns=["symbol", "mcap_cr"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    ok = df["mcap_cr"].notna()
    print(f"saved {len(df)} rows, {ok.sum()} with a market cap | >= 3000 cr: {(df['mcap_cr'] >= 3000).sum()} "
          f"| 500-3000 cr: {((df['mcap_cr'] >= 500) & (df['mcap_cr'] < 3000)).sum()}")


if __name__ == "__main__":
    main()
