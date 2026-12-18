"""Record REAL intraday NIFTY option prices near the money, every 5 minutes, 09:16 -> 15:30.

Why: no historical intraday option prices exist, so the intraday short-straddle idea (09:30 / 10:15 entry,
15:15 exit, 1-hour ORB filter) can only be tested on prices we collect ourselves.
Each snapshot saves, for the nearest and the next NIFTY expiry, strikes ATM +-3 (re-centred every time):
  time, spot, expiry, strike, type, ltp, bid, ask, oi, volume
to data/straddle_intraday/NIFTY_<YYYYMMDD>.csv. No Telegram, no trades — data only.

Usage:
  python trading/research/straddle_recorder.py            # run the day (started by task StraddleRecorder)
  python trading/research/straddle_recorder.py --once     # one snapshot now
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from datetime import time as dtime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.execution.daily_scanner import _create_api_client  # noqa: E402
from trading.research.option_chain_snapshot import SPOT_TOKENS, STEP, quote  # noqa: E402

NAME, WIDTH, EVERY_SEC = "NIFTY", 3, 300
OUT_DIR = PROJECT_ROOT / "data" / "straddle_intraday"


def load_contracts() -> pd.DataFrame:
    scrips = json.loads((PROJECT_ROOT / "scrip_master.json").read_text(encoding="utf-8"))
    o = pd.DataFrame([x for x in scrips if x.get("exch_seg") == "NFO" and x.get("instrumenttype") == "OPTIDX"
                      and x.get("name") == NAME])
    o["exp"] = pd.to_datetime(o["expiry"], format="%d%b%Y")
    o["strike"] = o["strike"].astype(float) / 100
    o["type"] = o["symbol"].str[-2:]
    today = pd.Timestamp(datetime.now().date())
    exps = sorted(e for e in o["exp"].unique() if e >= today)[:2]
    return o[o["exp"].isin(exps)]


def best(depth, side):
    try:
        return float(depth[side][0]["price"])
    except Exception:
        return None


def snap(client, opts: pd.DataFrame) -> pd.DataFrame | None:
    sq = quote(client, "NSE", [SPOT_TOKENS[NAME]])
    if not sq:
        return None
    spot = float(sq[0]["ltp"])
    atm = round(spot / STEP[NAME]) * STEP[NAME]
    sel = opts[(opts["strike"] - atm).abs() <= WIDTH * STEP[NAME]]
    q = {x["symbolToken"]: x for x in quote(client, "NFO", sel["token"].tolist())}
    now = datetime.now().strftime("%H:%M:%S")
    rows = []
    for _, c in sel.iterrows():
        x = q.get(c["token"])
        if not x:
            continue
        rows.append({"time": now, "spot": spot, "atm": atm, "expiry": c["exp"].date().isoformat(),
                     "strike": c["strike"], "type": c["type"], "ltp": x.get("ltp"),
                     "bid": best(x.get("depth"), "buy"), "ask": best(x.get("depth"), "sell"),
                     "oi": x.get("opnInterest"), "volume": x.get("tradeVolume")})
    return pd.DataFrame(rows)


def save(df: pd.DataFrame):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / f"{NAME}_{datetime.now():%Y%m%d}.csv"
    df.to_csv(p, mode="a", header=not p.exists(), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    if datetime.now().weekday() >= 5:
        print("weekend"); return
    client = _create_api_client()
    if not client:
        sys.exit("Angel One login failed")
    opts = load_contracts()
    if args.once:
        df = snap(client, opts)
        if df is not None:
            save(df)
            print(df.to_string(index=False))
        return
    while datetime.now().time() < dtime(9, 16):
        time.sleep(20)
    while datetime.now().time() <= dtime(15, 30):
        t0 = time.time()
        try:
            df = snap(client, opts)
            if df is not None and not df.empty:
                save(df)
                print(f"{datetime.now():%H:%M:%S} saved {len(df)} rows (spot {df['spot'].iat[0]})", flush=True)
        except Exception as e:
            print(f"{datetime.now():%H:%M:%S} error: {e}", flush=True)
        time.sleep(max(EVERY_SEC - (time.time() - t0), 5))


if __name__ == "__main__":
    main()
