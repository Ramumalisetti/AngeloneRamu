"""Download NSE F&O bhavcopies and keep STOCK OPTIONS (OPTSTK) for the Nifty 50 names, near-the-money only.

Same public archives as download_fo_oi.py. Keeps the 2 nearest expiries and strikes within +-15% of the
nearest-month future. Output: data/nse_optstk/optstk_<YYYY>.csv with
  date, symbol, expiry, strike, opt (CE/PE), close, settle, contracts, oi, fut_close
Resumable (dates already saved are skipped).

Usage:
  python trading/research/download_optstk.py --start 2019-01-01
"""

from __future__ import annotations

import argparse
import io
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.research.download_fo_oi import UA, url  # noqa: E402

OUT = PROJECT_ROOT / "data" / "nse_optstk"
ALIASES = {"ZOMATO": "ETERNAL", "TATAMOTORS": "TMPV"}
N50 = {p.stem for p in (PROJECT_ROOT / "data" / "stock_daily").glob("*.csv")}


def parse(raw: bytes, d: date) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(raw))
    df = pd.read_csv(z.open(z.namelist()[0]), low_memory=False)
    if "INSTRUMENT" in df.columns:
        df["INSTRUMENT"] = df["INSTRUMENT"].str.strip()
        df = df.rename(columns={"SYMBOL": "symbol", "EXPIRY_DT": "expiry", "STRIKE_PR": "strike",
                                "OPTION_TYP": "opt", "CLOSE": "close", "SETTLE_PR": "settle",
                                "CONTRACTS": "contracts", "OPEN_INT": "oi"})
        df["expiry"] = pd.to_datetime(df["expiry"], format="%d-%b-%Y")
        fut, o = df[df["INSTRUMENT"] == "FUTSTK"].copy(), df[df["INSTRUMENT"] == "OPTSTK"].copy()
    else:
        df["FinInstrmTp"] = df["FinInstrmTp"].str.strip()
        df = df.rename(columns={"TckrSymb": "symbol", "XpryDt": "expiry", "StrkPric": "strike", "OptnTp": "opt",
                                "ClsPric": "close", "SttlmPric": "settle", "TtlTradgVol": "contracts",
                                "OpnIntrst": "oi"})
        df["expiry"] = pd.to_datetime(df["expiry"])
        fut, o = df[df["FinInstrmTp"] == "STF"].copy(), df[df["FinInstrmTp"] == "STO"].copy()
    for f in (fut, o):
        f["symbol"] = f["symbol"].str.strip().replace(ALIASES)
    fut = fut[fut["symbol"].isin(N50)].sort_values("expiry").groupby("symbol")["close"].first()
    o = o[o["symbol"].isin(N50)].copy()
    o["opt"] = o["opt"].str.strip()
    exps = o.groupby("symbol")["expiry"].apply(lambda s: set(sorted(s.unique())[:2]))
    o = o[[e in exps[s] for s, e in zip(o["symbol"], o["expiry"])]]
    o["fut_close"] = o["symbol"].map(fut)
    o = o[(o["strike"] - o["fut_close"]).abs() <= 0.15 * o["fut_close"]]
    o = o[["symbol", "expiry", "strike", "opt", "close", "settle", "contracts", "oi", "fut_close"]]
    o.insert(0, "date", d.isoformat())
    o["expiry"] = o["expiry"].dt.date.astype(str)
    return o


def fetch(d: date):
    s = requests.Session()
    s.headers.update(UA)
    for _ in range(3):
        try:
            r = s.get(url(d), timeout=30)
            if r.status_code == 404:
                return d, None
            if r.ok and r.content[:2] == b"PK":
                return d, parse(r.content, d)
        except Exception:
            pass
    return d, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default=date.today().isoformat())
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    done = set()
    for p in OUT.glob("optstk_*.csv"):
        done |= set(pd.read_csv(p, usecols=["date"])["date"].unique())
    d0, d1 = (datetime.strptime(x, "%Y-%m-%d").date() for x in (args.start, args.end))
    days = [d0 + timedelta(i) for i in range((d1 - d0).days + 1)]
    days = [d for d in days if d.weekday() < 5 and d.isoformat() not in done]
    ok = miss = 0
    for k in range(0, len(days), 40):
        chunk = days[k:k + 40]
        with ThreadPoolExecutor(4) as ex:
            res = list(ex.map(fetch, chunk))
        by_year = {}
        for d, df in res:
            if df is None or df.empty:
                miss += 1
                continue
            ok += 1
            by_year.setdefault(d.year, []).append(df)
        for y, parts in by_year.items():
            p = OUT / f"optstk_{y}.csv"
            pd.concat(parts).to_csv(p, mode="a", header=not p.exists(), index=False)
        print(f"  ...{chunk[-1]} | saved {ok} days, {miss} holidays/missing", flush=True)
    print(f"done: {ok} new days saved, {miss} holidays/missing")


if __name__ == "__main__":
    main()
