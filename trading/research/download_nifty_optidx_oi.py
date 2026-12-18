"""Download NIFTY index-option strike-level OI from NSE F&O bhavcopies (UDiFF format, from 2024-07-08).

Keeps the nearest 2 expiries per day: date, expiry, strike, type, close, oi, oi_chg, und (underlying close).
Output: data/nse_optidx/nifty_<YYYY>.csv (resumable).

    python trading/research/download_nifty_optidx_oi.py --start 2024-11-01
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

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "nse_optidx"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124 Safari/537.36", "Accept": "*/*"}


def url(d: date) -> str:
    return f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"


def parse(raw: bytes, d: date) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(raw))
    df = pd.read_csv(z.open(z.namelist()[0]), low_memory=False)
    f = df[(df["FinInstrmTp"].str.strip() == "IDO") & (df["TckrSymb"].str.strip() == "NIFTY")].copy()
    f["expiry"] = pd.to_datetime(f["XpryDt"])
    exps = sorted(f["expiry"].unique())[:2]
    f = f[f["expiry"].isin(exps)]
    out = pd.DataFrame({"date": d.isoformat(), "expiry": f["expiry"].dt.date.astype(str), "strike": f["StrkPric"],
                        "type": f["OptnTp"].str.strip(), "close": f["ClsPric"], "oi": f["OpnIntrst"],
                        "oi_chg": f["ChngInOpnIntrst"], "und": f["UndrlygPric"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-11-01")
    ap.add_argument("--end", default=date.today().isoformat())
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    done = set()
    for p in OUT.glob("nifty_*.csv"):
        done |= set(pd.read_csv(p, usecols=["date"])["date"].unique())
    s = requests.Session(); s.headers.update(UA)
    d, end = datetime.strptime(a.start, "%Y-%m-%d").date(), datetime.strptime(a.end, "%Y-%m-%d").date()
    ok = skip = 0
    while d <= end:
        if d.weekday() < 5 and d.isoformat() not in done:
            for attempt in range(3):
                try:
                    r = s.get(url(d), timeout=30)
                    if r.status_code == 404:
                        skip += 1; break
                    r.raise_for_status()
                    rows = parse(r.content, d)
                    p = OUT / f"nifty_{d.year}.csv"
                    rows.to_csv(p, mode="a", header=not p.exists(), index=False)
                    ok += 1; break
                except Exception as e:
                    if attempt == 2:
                        print(f"  {d} failed: {str(e)[:80]}", flush=True)
                    time.sleep(3 * (attempt + 1))
            time.sleep(0.35)
            if (ok + skip) % 50 == 0:
                print(f"  ...{d} saved {ok}, holidays {skip}", flush=True)
        d += timedelta(days=1)
    print(f"done: {ok} days saved, {skip} holidays/missing")


if __name__ == "__main__":
    main()
