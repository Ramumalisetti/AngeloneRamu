"""Angel One SmartAPI data feed (READ-ONLY): login, 5-min candles, futures OI, option-chain OI/IV.

Re-logs in when the session expires, retries rate limits with backoff, and keeps a local copy of
every candle and chain snapshot under data/oiwall/ (Angel One keeps no option-chain history).
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

from trading.execution.daily_scanner import _create_api_client
from trading.research.option_chain_snapshot import implied_vol
from trading.research.smartapi_client import BASE_URL

log = logging.getLogger("oiwall.feed")
ROOT = Path(__file__).resolve().parents[2]
FMT = "%Y-%m-%d %H:%M"
RATE = 0.065


class FeedError(RuntimeError):
    pass


class AngelFeed:
    def __init__(self, data_dir: Path):
        self.client = None
        self.data_dir = Path(data_dir)
        self._scrips = None
        self._daily_cache: dict = {}

    # ── session ──
    def login(self) -> None:
        for attempt in range(3):
            self.client = _create_api_client()
            if self.client:
                return
            time.sleep(5 * (attempt + 1))
        raise FeedError("Angel One login failed")

    def _post(self, path: str, payload: dict) -> dict:
        """POST with re-login on expired session and backoff on rate limits."""
        if not self.client:
            self.login()
        for attempt in range(5):
            try:
                r = requests.post(f"{BASE_URL}{path}", json=payload, headers=self.client.headers, timeout=20)
            except requests.RequestException as e:
                time.sleep(2 * (attempt + 1)); last = str(e); continue
            body = (r.text or "").strip()
            if r.status_code in (403, 429) or "access rate" in body.lower():
                time.sleep(2 * (attempt + 1)); last = f"rate limit {r.status_code}"; continue
            if r.status_code == 401 or "invalid token" in body.lower() or '"AG8001"' in body or '"AG8002"' in body:
                log.warning("Angel session expired - logging in again")
                self.login(); last = "session expired"; continue
            if not body.startswith("{"):
                time.sleep(2); last = body[:100]; continue
            d = r.json()
            if d.get("errorcode") in ("AG8001", "AG8002", "AB1010"):
                self.login(); last = d.get("message"); continue
            return d
        raise FeedError(f"{path}: {last}")

    # ── scrip master ──
    def scrips(self) -> list:
        if self._scrips is None:
            self._scrips = json.loads((ROOT / "scrip_master.json").read_text(encoding="utf-8"))
        return self._scrips

    def contracts(self, ic: dict) -> dict:
        """Nearest live option expiry, its ladder, and the futures contract the options settle into."""
        s = self.scrips()
        today = pd.Timestamp(datetime.now().date())
        opts = pd.DataFrame([x for x in s if x.get("exch_seg") == ic["exchange"] and x.get("name") == ic["opt_name"]
                             and x.get("instrumenttype") == ic["opt_type"]])
        opts["exp"] = pd.to_datetime(opts["expiry"], format="%d%b%Y")
        opts["strike"] = opts["strike"].astype(float) / 100
        opts["type"] = opts["symbol"].str[-2:]
        opts = opts[opts["exp"] >= today]
        exp = opts["exp"].min()
        ladder = opts[opts["exp"] == exp].copy()
        futs = sorted((pd.to_datetime(x["expiry"], format="%d%b%Y"), x["token"], x["symbol"], float(x["lotsize"]))
                      for x in s if x.get("exch_seg") == ic["exchange"] and x.get("name") == ic["fut_name"]
                      and x.get("instrumenttype") == ic["fut_type"])
        live = [f for f in futs if f[0] >= today]
        fut = next((f for f in live if f[0] >= exp), live[0])   # MCX: the future the options settle into
        # "present future" = the live contract with the highest open interest (auto-rolls before expiry)
        act = fut
        try:
            q = self.quote(ic["exchange"], [f[1] for f in live[:3]])
            oi = {x["symbolToken"]: float(x.get("opnInterest") or 0) for x in q}
            best = max(live[:3], key=lambda f: oi.get(f[1], -1))
            if oi.get(best[1], 0) > 0:
                act = best
        except Exception as e:  # keep the settlement future if the quote fails
            log.warning(ic["name"] + ": active-future detection failed: " + str(e))
        ks = sorted(ladder["strike"].unique())
        step = min(b - a for a, b in zip(ks, ks[1:])) if len(ks) > 1 else 1
        return {"expiry": exp, "ladder": ladder, "fut_token": fut[1], "fut_symbol": fut[2],
                "active_token": act[1], "active_symbol": act[2],
                "opt_lot": float(ladder["lotsize"].astype(float).iloc[0]), "step": step}

    # ── candles ──
    def candles(self, exch: str, token: str, interval: str, start: datetime, end: datetime) -> pd.DataFrame:
        d = self._post("/rest/secure/angelbroking/historical/v1/getCandleData",
                       {"exchange": exch, "symboltoken": token, "interval": interval,
                        "fromdate": start.strftime(FMT), "todate": end.strftime(FMT)})
        rows = d.get("data") or []
        df = pd.DataFrame(rows, columns=["dt", "open", "high", "low", "close", "volume"])
        if df.empty:
            return df
        df["dt"] = pd.to_datetime(df["dt"]).dt.tz_localize(None)
        return df

    def futures_oi(self, exch: str, token: str, start: datetime, end: datetime) -> pd.DataFrame:
        d = self._post("/rest/secure/angelbroking/historical/v1/getOIData",
                       {"exchange": exch, "symboltoken": token, "interval": "FIVE_MINUTE",
                        "fromdate": start.strftime(FMT), "todate": end.strftime(FMT)})
        df = pd.DataFrame(d.get("data") or [])
        if df.empty:
            return pd.DataFrame(columns=["dt", "oi"])
        df = df.rename(columns={"time": "dt"})
        df["dt"] = pd.to_datetime(df["dt"]).dt.tz_localize(None)
        return df[["dt", "oi"]]

    def intraday_bars(self, ic: dict, con: dict, now: datetime) -> pd.DataFrame:
        """Today's (plus 1 previous day's, for the EMA) completed 5-min bars of the price source."""
        start = (now - timedelta(days=4)).replace(hour=0, minute=0)
        if ic["price_source"] == "spot":
            b = self.candles("NSE", ic["spot_token"], "FIVE_MINUTE", start, now)
        else:
            b = self.candles(ic["exchange"], con["active_token"], "FIVE_MINUTE", start, now)
        if b.empty:
            return b
        b = b[b["dt"] + pd.Timedelta(minutes=5) <= pd.Timestamp(now)]     # completed bars only
        days = sorted(b["dt"].dt.normalize().unique())[-2:]
        return b[b["dt"].dt.normalize().isin(days)].reset_index(drop=True)

    def adr(self, ic: dict, con: dict) -> float:
        """Average high-low range of the last N completed days (cached per day)."""
        key = (con["active_token"], datetime.now().date())
        if key in self._daily_cache:
            return self._daily_cache[key]
        end = datetime.now()
        if ic["price_source"] == "spot":
            d = self.candles("NSE", ic["spot_token"], "ONE_DAY", end - timedelta(days=60), end)
        else:
            d = self.candles(ic["exchange"], con["active_token"], "ONE_DAY", end - timedelta(days=60), end)
        d = d[d["dt"].dt.date < end.date()].tail(int(ic.get("adr_days", 20)))
        if d.empty:
            raise FeedError("no daily candles for ADR")
        v = float((d["high"] - d["low"]).mean())
        self._daily_cache[key] = v
        return v

    # ── quotes / option chain ──
    def quote(self, exch: str, tokens: list) -> list:
        out = []
        for k in range(0, len(tokens), 50):
            d = self._post("/rest/secure/angelbroking/market/v1/quote/",
                           {"mode": "FULL", "exchangeTokens": {exch: tokens[k:k + 50]}})
            out += (d.get("data") or {}).get("fetched", [])
            time.sleep(0.3)
        return out

    def chain(self, ic: dict, con: dict, price: float, n_each: int) -> pd.DataFrame:
        step = con["step"]
        atm = round(price / step) * step
        lad = con["ladder"]
        sel = lad[(lad["strike"] - atm).abs() <= n_each * step]
        q = {x["symbolToken"]: x for x in self.quote(ic["exchange"], sel["token"].tolist())}
        exp = con["expiry"]
        close_t = pd.Timedelta(hours=15, minutes=30) if ic["exchange"] == "NFO" else pd.Timedelta(hours=17)
        t_years = max((exp + close_t - pd.Timestamp.now()).total_seconds(), 0) / (365 * 86400)
        rows = []
        for o in sel.itertuples():
            x = q.get(o.token)
            if not x:
                continue
            dep = x.get("depth") or {}
            bid = max([float(b.get("price") or 0) for b in dep.get("buy", [])] or [0])
            asks = [float(a.get("price") or 0) for a in dep.get("sell", []) if float(a.get("price") or 0) > 0]
            ltp = float(x.get("ltp") or 0)
            rows.append({"strike": o.strike, "type": o.type, "ltp": ltp, "oi": float(x.get("opnInterest") or 0),
                         "volume": float(x.get("tradeVolume") or 0), "bid": bid, "ask": min(asks) if asks else 0.0,
                         "iv": implied_vol(ltp, price, o.strike, t_years, RATE, o.type == "CE")})
        ch = pd.DataFrame(rows)
        if ch.empty:
            raise FeedError("empty option chain")
        ch = ch.sort_values(["strike", "type"]).reset_index(drop=True)
        ch.attrs["dte"] = t_years * 365                                  # for IV
        ch.attrs["days_to_expiry"] = (exp.date() - datetime.now().date()).days   # 0 = expiry day
        return ch

    # ── local history (snapshots, OI baseline, IV) ──
    def _chain_dir(self, name: str) -> Path:
        p = self.data_dir / "chain" / name
        p.mkdir(parents=True, exist_ok=True)
        return p

    def save_chain(self, name: str, ch: pd.DataFrame, now: datetime, price: float) -> None:
        f = self._chain_dir(name) / f"{now:%Y%m%d}.csv"
        c = ch.copy()
        c.insert(0, "time", now.strftime(FMT)); c.insert(1, "price", price)
        c.to_csv(f, mode="a", header=not f.exists(), index=False, encoding="utf-8")

    def oi_baseline(self, name: str, now: datetime) -> Optional[pd.DataFrame]:
        """OI at the end of the previous recorded day (else the first snapshot today) -> for 'fresh OI today'."""
        files = sorted(self._chain_dir(name).glob("*.csv"))
        prev = [f for f in files if f.stem < f"{now:%Y%m%d}"]
        src, pick = (prev[-1], "last") if prev else ((self._chain_dir(name) / f"{now:%Y%m%d}.csv"), "first")
        if not src.exists():
            return None
        d = pd.read_csv(src)
        t = d["time"].max() if pick == "last" else d["time"].min()
        return d[d["time"] == t][["strike", "type", "oi"]].rename(columns={"oi": "oi_base"})

    def atm_iv(self, ch: pd.DataFrame, price: float, step: float) -> Optional[float]:
        atm = round(price / step) * step
        v = ch[(ch["strike"] == atm)]["iv"].dropna()
        return float(v.mean()) if len(v) else None

    def iv_history(self, name: str, now: datetime, iv: Optional[float], days: int) -> Optional[float]:
        """Append the ATM IV, return the mean of the last `days` daily averages before today."""
        f = self.data_dir / "iv_history.csv"
        if iv is not None:
            pd.DataFrame([{"time": now.strftime(FMT), "name": name, "iv": iv}]).to_csv(
                f, mode="a", header=not f.exists(), index=False, encoding="utf-8")
        if not f.exists():
            return None
        d = pd.read_csv(f)
        d = d[d["name"] == name]
        d["day"] = d["time"].str[:10]
        daily = d[d["day"] < now.strftime("%Y-%m-%d")].groupby("day")["iv"].mean().tail(days)
        return float(daily.mean()) if len(daily) >= 2 else None

    def save_bars(self, name: str, bars: pd.DataFrame) -> None:
        """Keep a growing 5m history for the random-entry baseline in evaluate.py."""
        f = self.data_dir / "candles" / f"{name}_5m.csv"
        f.parent.mkdir(parents=True, exist_ok=True)
        b = bars[["dt", "open", "high", "low", "close"]]
        if f.exists():
            old = pd.read_csv(f, parse_dates=["dt"])
            b = pd.concat([old, b]).drop_duplicates("dt", keep="last").sort_values("dt")
        b.to_csv(f, index=False, encoding="utf-8")
