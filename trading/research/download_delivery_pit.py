"""Download NSE history for two footprint tests (8 Dec 2026).

  delivery : daily MTO files (security-wise delivery position), archives.nseindia.com, 2015 ->
             data/nse_delivery/YYYY.csv  (date, symbol, series, traded, deliv, deliv_pct)
  pit      : SEBI PIT insider-trading disclosures (promoters / KMP / directors), nseindia.com API, monthly ->
             data/nse_pit/YYYY-MM.json

    python trading/research/download_delivery_pit.py delivery
    python trading/research/download_delivery_pit.py pit
Re-runs skip what is already saved.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"}
START = date(2015, 1, 1)


def delivery():
    out = ROOT / "data" / "nse_delivery"
    out.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    end = date.today()
    for y in range(START.year, end.year + 1):
        f = out / f"{y}.csv"
        have = set()
        if f.exists():
            have = set(pd.read_csv(f, usecols=["date"])["date"].unique())
        rows = []
        d = date(y, 1, 1)
        while d.year == y and d <= end:
            if d.weekday() < 5 and str(d) not in have:
                url = f"https://archives.nseindia.com/archives/equities/mto/MTO_{d:%d%m%Y}.DAT"
                for attempt in range(3):
                    try:
                        r = s.get(url, headers=UA, timeout=20)
                        break
                    except Exception:
                        time.sleep(3)
                else:
                    r = None
                if r is not None and r.status_code == 200 and b"Security Wise" in r.content[:200]:
                    for line in r.text.splitlines():
                        p = line.split(",")
                        if len(p) >= 7 and p[0] == "20":
                            try:
                                rows.append((str(d), p[2], p[3], int(p[4]), int(p[5]), float(p[6])))
                            except ValueError:
                                pass
                time.sleep(0.25)
            d += timedelta(days=1)
        if rows:
            new = pd.DataFrame(rows, columns=["date", "symbol", "series", "traded", "deliv", "deliv_pct"])
            new = new[new.series == "EQ"]
            if f.exists():
                new = pd.concat([pd.read_csv(f), new])
            new.to_csv(f, index=False)
        print(y, "days:", pd.read_csv(f, usecols=["date"])["date"].nunique() if f.exists() else 0, flush=True)


def pit():
    out = ROOT / "data" / "nse_pit"
    out.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    h = dict(UA, Accept="application/json,text/plain,*/*",
             Referer="https://www.nseindia.com/companies-listing/corporate-filings-insider-trading")
    s.get(h["Referer"], headers=h, timeout=20)
    m = date(START.year, START.month, 1)
    while m <= date.today():
        nxt = (m.replace(day=28) + timedelta(days=4)).replace(day=1)
        f = out / f"{m:%Y-%m}.json"
        if not f.exists():
            q = f"index=equities&from_date={m:%d-%m-%Y}&to_date={nxt - timedelta(days=1):%d-%m-%Y}"
            data = None
            for attempt in range(4):
                try:
                    r = s.get("https://www.nseindia.com/api/corporates-pit?" + q, headers=h, timeout=90)
                    data = r.json().get("data", [])
                    break
                except Exception:
                    time.sleep(5)
                    s.get(h["Referer"], headers=h, timeout=20)
            if data is not None:
                f.write_text(json.dumps(data), encoding="utf-8")
                print(m, len(data), flush=True)
            time.sleep(1.5)
        m = nxt


if __name__ == "__main__":
    {"delivery": delivery, "pit": pit}[sys.argv[1]]()
