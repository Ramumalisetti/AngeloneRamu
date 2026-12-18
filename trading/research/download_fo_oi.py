"""Download NSE F&O bhavcopies and keep only STOCK FUTURES open interest, one compact row per symbol per day.

Sources (public NSE archives):
  up to 2024-07-05  https://archives.nseindia.com/content/historical/DERIVATIVES/<YYYY>/<MON>/fo<DD><MON><YYYY>bhav.csv.zip
  from 2024-07-08   https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_<YYYYMMDD>_F_0000.csv.zip
Output: data/nse_fo_oi/futstk_<YYYY>.csv with
  date, symbol, fut_close (nearest expiry), oi (all expiries), oi_chg, contracts (all expiries)
Resumable: dates already in the output are skipped. Holidays return 404 and are skipped.

Usage:
  python trading/research/download_fo_oi.py --start 2019-01-01
"""

from __future__ import annotations

import argparse
import io
import sys
import time
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT = PROJECT_ROOT / "data" / "nse_fo_oi"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124 Safari/537.36", "Accept": "*/*"}
SWITCH = date(2024, 7, 8)


def url(d: date) -> str:
    if d < SWITCH:
        mon = d.strftime("%b").upper()
        return (f"https://archives.nseindia.com/content/historical/DERIVATIVES/{d.year}/{mon}/"
                f"fo{d:%d}{mon}{d.year}bhav.csv.zip")
    return f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"


def parse(raw: bytes, d: date) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(raw))
    df = pd.read_csv(z.open(z.namelist()[0]), low_memory=False)
    if "INSTRUMENT" in df.columns:                       # old format
        f = df[df["INSTRUMENT"].str.strip() == "FUTSTK"].copy()
        f = f.rename(columns={"SYMBOL": "symbol", "EXPIRY_DT": "expiry", "CLOSE": "close",
                              "OPEN_INT": "oi", "CHG_IN_OI": "oi_chg", "CONTRACTS": "contracts"})
        f["expiry"] = pd.to_datetime(f["expiry"], format="%d-%b-%Y")
    else:                                                # UDiFF format
        f = df[df["FinInstrmTp"].str.strip() == "STF"].copy()
        f = f.rename(columns={"TckrSymb": "symbol", "XpryDt": "expiry", "ClsPric": "close",
                              "OpnIntrst": "oi", "ChngInOpnIntrst": "oi_chg", "TtlTradgVol": "contracts"})
        f["expiry"] = pd.to_datetime(f["expiry"])
    f["symbol"] = f["symbol"].str.strip()
    f = f.sort_values(["symbol", "expiry"])
    g = f.groupby("symbol")
    out = pd.DataFrame({"fut_close": g["close"].first(), "oi": g["oi"].sum(), "oi_chg": g["oi_chg"].sum(),
                        "contracts": g["contracts"].sum()}).reset_index()
    out.insert(0, "date", d.isoformat())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default=date.today().isoformat())
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    done = set()
    for p in OUT.glob("futstk_*.csv"):
        done |= set(pd.read_csv(p, usecols=["date"])["date"].unique())
    s = requests.Session()
    s.headers.update(UA)
    d, end = datetime.strptime(args.start, "%Y-%m-%d").date(), datetime.strptime(args.end, "%Y-%m-%d").date()
    n_ok = n_skip = 0
    while d <= end:
        if d.weekday() < 5 and d.isoformat() not in done:
            for attempt in range(3):
                try:
                    r = s.get(url(d), timeout=30)
                    if r.status_code == 404:
                        n_skip += 1
                        break
                    r.raise_for_status()
                    rows = parse(r.content, d)
                    p = OUT / f"futstk_{d.year}.csv"
                    rows.to_csv(p, mode="a", header=not p.exists(), index=False)
                    n_ok += 1
                    break
                except Exception as e:
                    if attempt == 2:
                        print(f"  {d} failed: {str(e)[:80]}", flush=True)
                    time.sleep(3 * (attempt + 1))
            time.sleep(0.35)
            if (n_ok + n_skip) % 50 == 0:
                print(f"  ...{d} | saved {n_ok} days, {n_skip} holidays", flush=True)
        d += timedelta(days=1)
    print(f"done: {n_ok} new days saved, {n_skip} holidays/missing")


if __name__ == "__main__":
    main()
