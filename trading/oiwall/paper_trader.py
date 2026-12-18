"""Paper trades: E1/E2/E3 exit simulation on 5-minute bars, and the CSV log.

The simulation is stateless: every cycle it replays the trade from its entry bar over the bars
known so far, so a restart never loses or double-counts anything.
PAPER MODE: no order placement anywhere.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

LOG_COLUMNS = ["log_id", "date", "instrument", "regime", "bias", "support", "resistance", "trigger", "side",
               "signal_time", "entry_time", "entry", "stop", "t1", "t2", "iv", "dte", "confidence", "lots",
               "suggestion", "status",
               "exit_E1", "pts_E1", "why_E1", "exit_E2", "pts_E2", "why_E2", "exit_E3", "pts_E3", "why_E3",
               "charges", "followed_plan", "trend", "trend_filter"]   # trend: UP / SIDEWAYS / DOWN (daily 20/50-DMA, Trigger C, added 18 Dec 2026)


def tod(ts: pd.Timestamp) -> int:
    return ts.hour * 60 + ts.minute


def hhmm(s: str) -> int:
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def prepare_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """bars: dt (bar START, naive IST), open, high, low, close. Adds ema9 and is15 (bar closes a 15m candle)."""
    b = bars.sort_values("dt").reset_index(drop=True).copy()
    b["ema9"] = b["close"].ewm(span=9, adjust=False).mean()
    end = b["dt"] + pd.Timedelta(minutes=5)
    b["is15"] = (end.dt.minute % 15 == 0)
    return b


def _trail_hit(b: pd.DataFrame, j: int, sg: int, mode: str) -> bool:
    c = b["close"].iat[j]
    if mode == "prev_bar":
        ref = b["low"].iat[j - 1] if sg > 0 else b["high"].iat[j - 1]
    else:
        ref = b["ema9"].iat[j]
    return (c < ref) if sg > 0 else (c > ref)


def simulate(b: pd.DataFrame, entry_idx: int, side: str, stop: float, *, end_tod: int,
             trail_mode: str = "ema9", complete: bool = True) -> dict:
    """Replay one trade. Entry = open of bar entry_idx. Stop = a 15m CLOSE beyond `stop`.

    E1: exit all at 2R (touch).  E2: half at 2R, rest trails on a 5m close beyond ema9 / previous bar.
    E3: trail only.  All: time stop at the close of the last bar ending <= end_tod.
    Returns {"entry", "E1": (price, pts, why) or None while open, ...}.
    If complete=False an open exit stays None (live use); True closes everything at the last bar.
    """
    sg = 1 if side == "LONG" else -1
    e = float(b["open"].iat[entry_idx])
    risk = sg * (e - stop)
    res = {"entry": e, "E1": None, "E2": None, "E3": None}
    if risk <= 0:  # gapped through the stop before entry
        for k in ("E1", "E2", "E3"):
            res[k] = (e, 0.0, "gap past stop")
        return res
    tgt = e + sg * 2 * risk
    half = None              # E2 first-half exit price
    day = b["dt"].iat[entry_idx].normalize()
    last = entry_idx
    for j in range(entry_idx, len(b)):
        t = b["dt"].iat[j]
        if t.normalize() != day or tod(t) + 5 > end_tod:
            break
        last = j
        h, lo, c = b["high"].iat[j], b["low"].iat[j], b["close"].iat[j]
        stopped = bool(b["is15"].iat[j]) and ((c < stop) if sg > 0 else (c > stop))
        touched = (h >= tgt) if sg > 0 else (lo <= tgt)
        trail = j > entry_idx and _trail_hit(b, j, sg, trail_mode)
        # E1
        if res["E1"] is None:
            if stopped:
                res["E1"] = (c, sg * (c - e), "stop")
            elif touched:
                res["E1"] = (tgt, sg * (tgt - e), "2R")
        # E2
        if res["E2"] is None:
            if half is None:
                if stopped:
                    res["E2"] = (c, sg * (c - e), "stop")
                elif touched:
                    half = tgt
            elif stopped or trail:
                px = (half + c) / 2
                res["E2"] = (px, sg * (px - e), "2R+trail")
        # E3
        if res["E3"] is None and (stopped or trail):
            res["E3"] = (c, sg * (c - e), "stop" if stopped else "trail")
        if all(res[k] is not None for k in ("E1", "E2", "E3")):
            return res
    t_last = b["dt"].iat[last]
    day_over = tod(t_last) + 5 + 5 > end_tod or (last + 1 < len(b) and b["dt"].iat[last + 1].normalize() != day)
    if complete or day_over:
        c = float(b["close"].iat[last])
        if res["E1"] is None:
            res["E1"] = (c, sg * (c - e), "time")
        if res["E2"] is None:
            px = (half + c) / 2 if half is not None else c
            res["E2"] = (px, sg * (px - e), "2R+time" if half is not None else "time")
        if res["E3"] is None:
            res["E3"] = (c, sg * (c - e), "time")
    return res


def simulate_c(b: pd.DataFrame, entry_idx: int, side: str, *, hold_min: int, end_tod: int,
               opposite_after: Optional[pd.Timestamp] = None, complete: bool = True) -> dict:
    """Trigger C exits.  E1: open of the bar hold_min after entry.  E2: open of the 5m bar after the first
    opposite Stoch RSI cross (opposite_after = that hourly close time).  E3: hold to square-off.
    Any exit not reached by square-off closes at the last bar ending <= end_tod."""
    sg = 1 if side == "LONG" else -1
    e = float(b["open"].iat[entry_idx])
    t0 = b["dt"].iat[entry_idx]
    day = t0.normalize()
    res = {"entry": e, "E1": None, "E2": None, "E3": None}
    last = entry_idx
    for j in range(entry_idx, len(b)):
        t = b["dt"].iat[j]
        if t.normalize() != day or tod(t) + 5 > end_tod:
            break
        last = j
        o = float(b["open"].iat[j])
        if res["E1"] is None and t >= t0 + pd.Timedelta(minutes=hold_min):
            res["E1"] = (o, sg * (o - e), "4h")
        if res["E2"] is None and opposite_after is not None and t >= opposite_after:
            res["E2"] = (o, sg * (o - e), "opposite cross")
    t_last = b["dt"].iat[last]
    day_over = tod(t_last) + 10 > end_tod or (last + 1 < len(b) and b["dt"].iat[last + 1].normalize() != day)
    if complete or day_over:
        c = float(b["close"].iat[last])
        for k in ("E1", "E2", "E3"):
            if res[k] is None:
                res[k] = (c, sg * (c - e), "square-off")
    return res


# ─────────────────────────────── log ───────────────────────────────

class PaperLog:
    def __init__(self, path: Path):
        self.path = Path(path)

    def load(self) -> pd.DataFrame:
        if self.path.exists():
            d = pd.read_csv(self.path, dtype={"log_id": str})
            for c in LOG_COLUMNS:
                if c not in d:
                    d[c] = np.nan
            return d[LOG_COLUMNS]
        return pd.DataFrame(columns=LOG_COLUMNS)

    def save(self, d: pd.DataFrame) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        d[LOG_COLUMNS].to_csv(tmp, index=False, encoding="utf-8")
        tmp.replace(self.path)

    def next_id(self, d: pd.DataFrame, code: str, day: str) -> str:
        pre = f"{code}-{day.replace('-', '')}-"
        n = sum(str(x).startswith(pre) for x in d["log_id"])
        return f"{pre}{n + 1:02d}"

    def add(self, row: dict) -> None:
        d = self.load()
        new = pd.DataFrame([{c: row.get(c, np.nan) for c in LOG_COLUMNS}], dtype=object)
        d = new if d.empty else pd.concat([d.astype(object), new], ignore_index=True)
        self.save(d)

    def update(self, log_id: str, **vals) -> None:
        d = self.load()
        m = d["log_id"] == log_id
        for k, v in vals.items():
            if d[k].dtype != object and isinstance(v, str):
                d[k] = d[k].astype(object)
            d.loc[m, k] = v
        self.save(d)

    def open_trades(self, instrument: Optional[str] = None) -> pd.DataFrame:
        d = self.load()
        d = d[d["status"] == "OPEN"]
        return d[d["instrument"] == instrument] if instrument else d


def find_entry_idx(b: pd.DataFrame, entry_time: str) -> Optional[int]:
    t = pd.Timestamp(entry_time)
    k = np.flatnonzero(b["dt"].values == np.datetime64(t))
    return int(k[0]) if len(k) else None
