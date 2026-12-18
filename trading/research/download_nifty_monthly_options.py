"""Download REAL NIFTY monthly-expiry option prices from NSE F&O bhavcopies (2012 onward).

Old format (fo<DD><MON><YYYY>bhav.csv.zip) until 2024-07-05, UDiFF format from 2024-07-08.
Keeps the 2 nearest MONTHLY expiries per day (monthly = the last NIFTY expiry of its calendar month).
Output: data/nse_optidx_monthly/nifty_m_<YYYY>.csv
  date, expiry, strike, type, open, high, low, close, settle, contracts, oi
Resumable: days already saved are skipped.

    python trading/research/download_nifty_monthly_options.py --start 2012-01-01
"""
from __future__ import annotations

import argparse
import io
import time
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "nse_optidx_monthly"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124 Safari/537.36", "Accept": "*/*"}
UDIFF_FROM = date(2024, 7, 8)


def url(d: date) -> str:
    if d >= UDIFF_FROM:
        return f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    mon = d.strftime("%b").upper()
    return f"https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{d:%Y}/{mon}/fo{d:%d}{mon}{d:%Y}bhav.csv.zip"


def monthly_only(f: pd.DataFrame) -> pd.DataFrame:
    exps = pd.Series(sorted(f["expiry"].unique()))
    monthly = exps.groupby([exps.dt.year, exps.dt.month]).max().sort_values().tolist()[:2]
    return f[f["expiry"].isin(monthly)]


def parse(raw: bytes, d: date) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(raw))
    df = pd.read_csv(z.open(z.namelist()[0]), low_memory=False)
    if d >= UDIFF_FROM:
        f = df[(df["FinInstrmTp"].str.strip() == "IDO") & (df["TckrSymb"].str.strip() == "NIFTY")].copy()
        f = pd.DataFrame({"expiry": pd.to_datetime(f["XpryDt"]), "strike": f["StrkPric"], "type": f["OptnTp"].str.strip(),
                          "open": f["OpnPric"], "high": f["HghPric"], "low": f["LwPric"], "close": f["ClsPric"],
                          "settle": f["SttlmPric"], "contracts": f["TtlTradgVol"], "oi": f["OpnIntrst"]})
    else:
        f = df[(df["INSTRUMENT"].str.strip() == "OPTIDX") & (df["SYMBOL"].str.strip() == "NIFTY")].copy()
        f = pd.DataFrame({"expiry": pd.to_datetime(f["EXPIRY_DT"], format="%d-%b-%Y"), "strike": f["STRIKE_PR"],
                          "type": f["OPTION_TYP"].str.strip(), "open": f["OPEN"], "high": f["HIGH"], "low": f["LOW"],
                          "close": f["CLOSE"], "settle": f["SETTLE_PR"], "contracts": f["CONTRACTS"], "oi": f["OPEN_INT"]})
    f = monthly_only(f)
    f.insert(0, "date", d.isoformat())
    f["expiry"] = f["expiry"].dt.date.astype(str)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2012-01-01")
    ap.add_argument("--end", default=date.today().isoformat())
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    done = set()
    for p in OUT.glob("nifty_m_*.csv"):
        done |= set(pd.read_csv(p, usecols=["date"])["date"].unique())
    s = requests.Session(); s.headers.update(UA)
    d, end = datetime.strptime(a.start, "%Y-%m-%d").date(), datetime.strptime(a.end, "%Y-%m-%d").date()
    ok = skip = fail = 0
    while d <= end:
        if d.weekday() < 5 and d.isoformat() not in done:
            for attempt in range(3):
                try:
                    r = s.get(url(d), timeout=30)
                    if r.status_code == 404:
                        skip += 1; break
                    r.raise_for_status()
                    rows = parse(r.content, d)
                    p = OUT / f"nifty_m_{d.year}.csv"
                    rows.to_csv(p, mode="a", header=not p.exists(), index=False)
                    ok += 1; break
                except Exception as e:
                    if attempt == 2:
                        fail += 1
                        print(f"  {d} failed: {str(e)[:80]}", flush=True)
                    time.sleep(3 * (attempt + 1))
            time.sleep(0.35)
            if (ok + skip) % 100 == 0:
                print(f"  ...{d} saved {ok}, holidays {skip}, failed {fail}", flush=True)
        d += timedelta(days=1)
    print(f"done: {ok} days saved, {skip} holidays/missing, {fail} failed")


if __name__ == "__main__":
    main()
