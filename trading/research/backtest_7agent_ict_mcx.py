"""7-Agent Day-Trader Workflow — Multi-Strategy Backtest for ICT (Index) and MCX.

Runs 5 strategies on both markets, each in two modes:
  RAW      : strategy signal + basic sanity checks + the same execution rules
  7-AGENT  : the signal must pass the 7-agent day-trader pipeline first

Strategies (signal on a COMPLETED bar, entry at the NEXT bar's open):
  1. ORB Breakout        — first close beyond the opening range, stop at range midpoint
  2. ICT Liquidity Sweep — wick through the range high/low, close back inside (Turtle Soup),
                           stop beyond the sweep extreme, target the opposite side of the range
  3. ICT FVG Retest      — displacement leaves a 3-bar Fair Value Gap; enter when price
                           retests the gap and closes back out of it in the trend direction
  4. VWAP Pullback       — trend continuation after a pullback that tags VWAP and holds
  5. ST+VWAP+MACD        — the live MCX trader's confluence entry (Supertrend flip /
                           MACD zero-cross / VWAP cross with all three aligned)

7-Agent pipeline (same structure as backtest_psbb_and_multiagent.py):
  1. Screener      — skip "dead" sessions: previous session's range < 60% of its 20-session median
  2. Technical     — trend alignment score: side vs EMA50, VWAP, EMA200 (higher-timeframe proxy)
  3. Bull Agent    — bullish evidence score (RSI, MACD, close location, momentum, VWAP)
  4. Bear Agent    — bearish evidence score, plus trap detector (opposing wick, chase, spike)
  5. Consensus     — debate margin >= 0.2 and confidence (tech + side score)/2 >= 0.6
  6. Risk Manager  — stop 0.5-3.0 ATR, reward:risk >= 1.5, enough time before EOD,
                     max 2 losing trades per symbol/strategy/day
  7. Execution     — next-bar-open fill with slippage, breakeven at +1R (from the next bar),
                     stop checked before target in the same bar, gap fills at the open, EOD exit

All thresholds are fixed in advance (not optimised on this data).
Results are split by session date into first 70% (in-sample) / last 30% (out-of-sample),
and the 2024 index data is an extra unseen period.

P&L model: index = futures-equivalent points x lot (NIFTY 65, BANKNIFTY 30), not option spreads.
MCX = points x 10 (CRUDEOILM 10 bbl, GOLDM 100 g quoted per 10 g). 1 lot, no pyramiding.

Usage:
  python trading/research/backtest_7agent_ict_mcx.py
"""

from __future__ import annotations

import sys
from collections import defaultdict
from dataclasses import dataclass, asdict
from datetime import time as dtime, datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.research.indicators import atr_wilder, daily_vwap, rsi_wilder, supertrend

DATA = PROJECT_ROOT / "data"
OUT_DIR = DATA / "backtests" / "7agent_ict_mcx"


# ─────────────────────────────── configuration ───────────────────────────────

@dataclass(frozen=True)
class Market:
    name: str
    range_end: dtime        # opening range = session start .. range_end
    entry_start: dtime
    entry_end: dtime        # last signal-bar start time allowed
    eod: dtime              # exit at the open of the first bar at/after this time
    min_bars_left: int      # Risk agent: bars needed between signal and EOD


INDEX = Market("ICT Index", dtime(9, 30), dtime(9, 30), dtime(14, 30), dtime(15, 15), 6)
MCX = Market("MCX", dtime(14, 0), dtime(14, 0), dtime(22, 30), dtime(23, 15), 4)


@dataclass(frozen=True)
class Instrument:
    symbol: str
    mult: float            # Rs per point for 1 lot
    slip_pts: float        # per side
    fixed_cost: float      # brokerage + exchange, round trip
    sell_tax: float        # STT / CTT rate on sell-side notional


INSTRUMENTS = {
    "NIFTY": Instrument("NIFTY", 65, 1.0, 60.0, 0.0002),
    "BANKNIFTY": Instrument("BANKNIFTY", 30, 3.0, 60.0, 0.0002),
    "CRUDEOILM": Instrument("CRUDEOILM", 10, 1.0, 60.0, 0.0001),
    "GOLDM": Instrument("GOLDM", 10, 5.0, 80.0, 0.0001),
}

MAX_ENTRIES_PER_DAY = 2
BE_AT_R = 1.0
DEFAULT_RR = 2.0
MIN_RR_AT_FILL = 1.0      # skip fills whose target is closer than this many R (set 0 to test small targets)


# ─────────────────────────────── data & indicators ───────────────────────────────

def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["datetime"] = pd.to_datetime(df["datetime"])
    if df["datetime"].dt.tz is not None:
        df["datetime"] = df["datetime"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    df = df.sort_values("datetime").drop_duplicates("datetime").reset_index(drop=True)
    if df["volume"].sum() == 0:
        df["volume"] = 1.0  # index files carry no volume -> VWAP becomes a time-weighted average
    return df


def add_indicators(df: pd.DataFrame, market: Market) -> pd.DataFrame:
    df = df.copy()
    df["date"] = df["datetime"].dt.date
    df["time"] = df["datetime"].dt.time
    df["atr"] = atr_wilder(df["high"], df["low"], df["close"], 14)
    df["vwap"] = daily_vwap(df["datetime"], df["high"], df["low"], df["close"], df["volume"].replace(0, 1))
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()
    df["rsi"] = rsi_wilder(df["close"], 14)
    macd = df["close"].ewm(span=12, adjust=False).mean() - df["close"].ewm(span=26, adjust=False).mean()
    df["macd_hist"] = macd - macd.ewm(span=9, adjust=False).mean()
    _, st_dir = supertrend(df["high"], df["low"], df["close"], 10, 3.0)
    df["st_dir"] = st_dir

    # Opening range per session (known only once range_end has passed)
    in_range = df["time"] < market.range_end
    rh = df[in_range].groupby("date")["high"].max()
    rl = df[in_range].groupby("date")["low"].min()
    df["range_high"] = df["date"].map(rh)
    df["range_low"] = df["date"].map(rl)

    # Screener input: previous session range vs median of the 20 sessions before it
    day_rng = (df.groupby("date")["high"].max() - df.groupby("date")["low"].min())
    prev_rng = day_rng.shift(1)
    med20 = day_rng.shift(1).rolling(20, min_periods=10).median()
    df["prev_range_ratio"] = df["date"].map(prev_rng / med20)
    return df


# ─────────────────────────────── strategies ───────────────────────────────
# Each returns a list (len = bars) of None or dict(side=+1/-1, stop=float, target=float|None)

Signal = Optional[dict]


def _in_window(t: dtime, m: Market) -> bool:
    return m.entry_start <= t <= m.entry_end


def strat_orb_breakout(df: pd.DataFrame, m: Market) -> List[Signal]:
    out: List[Signal] = [None] * len(df)
    c, rh, rl, t, d = df["close"].values, df["range_high"].values, df["range_low"].values, df["time"].values, df["date"].values
    for i in range(1, len(df)):
        if d[i] != d[i - 1] or not _in_window(t[i], m) or np.isnan(rh[i]):
            continue
        mid = (rh[i] + rl[i]) / 2
        if c[i] > rh[i] >= c[i - 1]:
            out[i] = dict(side=1, stop=mid, target=None)
        elif c[i] < rl[i] <= c[i - 1]:
            out[i] = dict(side=-1, stop=mid, target=None)
    return out


def strat_liquidity_sweep(df: pd.DataFrame, m: Market) -> List[Signal]:
    out: List[Signal] = [None] * len(df)
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    rh, rl, atr, t = df["range_high"].values, df["range_low"].values, df["atr"].values, df["time"].values
    for i in range(len(df)):
        if not _in_window(t[i], m) or np.isnan(rh[i]):
            continue
        rng = h[i] - l[i]
        if rng <= 0:
            continue
        lower_wick = min(o[i], c[i]) - l[i]
        upper_wick = h[i] - max(o[i], c[i])
        if l[i] < rl[i] < c[i] and lower_wick / rng >= 0.35:      # sell-side liquidity swept
            out[i] = dict(side=1, stop=l[i] - 0.1 * atr[i], target=rh[i])
        elif h[i] > rh[i] > c[i] and upper_wick / rng >= 0.35:    # buy-side liquidity swept
            out[i] = dict(side=-1, stop=h[i] + 0.1 * atr[i], target=rl[i])
    return out


def strat_fvg_retest(df: pd.DataFrame, m: Market, max_age: int = 12) -> List[Signal]:
    out: List[Signal] = [None] * len(df)
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    atr, t, d = df["atr"].values, df["time"].values, df["date"].values
    active: List[dict] = []
    for i in range(2, len(df)):
        if d[i] != d[i - 1]:
            active = []
        # Signal check on existing gaps (before registering a gap that ends on this bar)
        for g in list(active):
            if i - g["born"] > max_age:
                active.remove(g)
                continue
            if g["side"] == 1:
                if l[i] < g["bot"]:                       # gap fully filled -> invalid
                    active.remove(g); continue
                if l[i] <= g["top"] and c[i] > g["top"] and c[i] > o[i] and _in_window(t[i], m):
                    out[i] = dict(side=1, stop=g["bot"] - 0.25 * atr[i], target=None)
                    active.remove(g); break
            else:
                if h[i] > g["top"]:
                    active.remove(g); continue
                if h[i] >= g["bot"] and c[i] < g["bot"] and c[i] < o[i] and _in_window(t[i], m):
                    out[i] = dict(side=-1, stop=g["top"] + 0.25 * atr[i], target=None)
                    active.remove(g); break
        # Register a new gap formed by bars i-2, i-1 (displacement), i — same session only
        if d[i - 2] != d[i]:
            continue
        disp_rng = h[i - 1] - l[i - 1]
        disp_body = abs(c[i - 1] - o[i - 1])
        if disp_rng <= 0 or disp_body / disp_rng < 0.6 or disp_rng < 1.2 * atr[i - 1]:
            continue
        if l[i] > h[i - 2] and c[i - 1] > o[i - 1]:
            active.append(dict(side=1, bot=h[i - 2], top=l[i], born=i))
        elif h[i] < l[i - 2] and c[i - 1] < o[i - 1]:
            active.append(dict(side=-1, bot=h[i], top=l[i - 2], born=i))
    return out


def strat_vwap_pullback(df: pd.DataFrame, m: Market) -> List[Signal]:
    out: List[Signal] = [None] * len(df)
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    vw, e20, e50, atr, t = df["vwap"].values, df["ema20"].values, df["ema50"].values, df["atr"].values, df["time"].values
    for i in range(1, len(df)):
        if not _in_window(t[i], m):
            continue
        if e20[i] > e50[i] and c[i - 1] > vw[i - 1] and l[i] <= vw[i] + 0.1 * atr[i] and c[i] > vw[i] and c[i] > o[i]:
            out[i] = dict(side=1, stop=min(l[i], vw[i]) - 0.5 * atr[i], target=None)
        elif e20[i] < e50[i] and c[i - 1] < vw[i - 1] and h[i] >= vw[i] - 0.1 * atr[i] and c[i] < vw[i] and c[i] < o[i]:
            out[i] = dict(side=-1, stop=max(h[i], vw[i]) + 0.5 * atr[i], target=None)
    return out


def strat_st_confluence(df: pd.DataFrame, m: Market) -> List[Signal]:
    out: List[Signal] = [None] * len(df)
    c, vw, mh, st, atr, t = (df[k].values for k in ("close", "vwap", "macd_hist", "st_dir", "atr", "time"))
    for i in range(1, len(df)):
        if not _in_window(t[i], m):
            continue
        st_up, st_dn = st[i] == 1 and st[i - 1] == -1, st[i] == -1 and st[i - 1] == 1
        h_up, h_dn = mh[i] > 0 >= mh[i - 1], mh[i] < 0 <= mh[i - 1]
        v_up, v_dn = c[i] > vw[i] and c[i - 1] <= vw[i - 1], c[i] < vw[i] and c[i - 1] >= vw[i - 1]
        if st[i] == 1 and c[i] > vw[i] and mh[i] > 0 and (st_up or h_up or v_up):
            out[i] = dict(side=1, stop=c[i] - 1.3 * atr[i], target=c[i] + 2.7 * atr[i])
        elif st[i] == -1 and c[i] < vw[i] and mh[i] < 0 and (st_dn or h_dn or v_dn):
            out[i] = dict(side=-1, stop=c[i] + 1.3 * atr[i], target=c[i] - 2.7 * atr[i])
    return out


STRATEGIES: Dict[str, Callable[[pd.DataFrame, Market], List[Signal]]] = {
    "ORB Breakout": strat_orb_breakout,
    "ICT Liquidity Sweep": strat_liquidity_sweep,
    "ICT FVG Retest": strat_fvg_retest,
    "VWAP Pullback": strat_vwap_pullback,
    "ST+VWAP+MACD": strat_st_confluence,
}


# ─────────────────────────────── 7-agent pipeline ───────────────────────────────

AGENTS = ["1 Screener", "2 Technical", "3 Bull Agent", "4 Bear Agent/Trap", "5 Consensus", "6 Risk Manager", "7 Execution"]


def agent_pipeline(df: pd.DataFrame, i: int, sig: dict, m: Market, bars_left: int,
                   losses_today: int) -> Optional[str]:
    """Return None if the signal is approved, else the name of the agent that rejected it."""
    r = df.iloc[i]
    side = sig["side"]
    atr = r["atr"]

    # Agent 1 — Screener: avoid dead sessions (or missing history)
    ratio = r["prev_range_ratio"]
    if pd.isna(ratio) or ratio < 0.6:
        return AGENTS[0]

    # Agent 2 — Technical: trend alignment (side vs EMA50, VWAP, EMA200)
    aligned = [side * (r["close"] - r["ema50"]) > 0, side * (r["close"] - r["vwap"]) > 0,
               side * (r["close"] - r["ema200"]) > 0]
    tech = sum(aligned) / 3
    if tech < 2 / 3:
        return AGENTS[1]

    # Agents 3 & 4 — Bull vs Bear debate
    rng = r["high"] - r["low"]
    loc = (r["close"] - r["low"]) / rng if rng > 0 else 0.5     # 1 = closed at the high
    prev_c = df["close"].iat[i - 1]
    bull = np.mean([r["rsi"] > 55, r["macd_hist"] > 0, loc >= 0.7, r["close"] > prev_c, r["close"] > r["vwap"]])
    bear = np.mean([r["rsi"] < 45, r["macd_hist"] < 0, loc <= 0.3, r["close"] < prev_c, r["close"] < r["vwap"]])
    side_score, opp_score = (bull, bear) if side == 1 else (bear, bull)
    if side_score < 0.4:
        return AGENTS[2] if side == 1 else AGENTS[3]
    # Trap detector (part of the debate): opposing wick, chasing, news spike
    if rng > 0:
        opp_wick = (r["high"] - max(r["open"], r["close"])) if side == 1 else (min(r["open"], r["close"]) - r["low"])
        if opp_wick / rng >= 0.4:
            return AGENTS[3]
    if side * (r["close"] - r["vwap"]) > 2.0 * atr or rng > 3.0 * atr:
        return AGENTS[3]

    # Agent 5 — Consensus
    if (side_score - opp_score) < 0.2 or (tech + side_score) / 2 < 0.6:
        return AGENTS[4]

    # Agent 6 — Risk Manager (decision-time estimate using the signal close)
    risk = abs(r["close"] - sig["stop"])
    reward = abs((sig["target"] if sig["target"] is not None else r["close"] + side * DEFAULT_RR * risk) - r["close"])
    if risk < 0.5 * atr or risk > 3.0 * atr or reward < 1.5 * risk:
        return AGENTS[5]
    if bars_left < m.min_bars_left or losses_today >= 2:
        return AGENTS[5]
    return None


# ─────────────────────────────── execution simulator ───────────────────────────────

@dataclass
class Trade:
    market: str
    symbol: str
    strategy: str
    mode: str
    side: str
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    stop: float
    target: float
    r_multiple: float
    net_rs: float
    exit_reason: str
    session: str = ""


def simulate(df: pd.DataFrame, signals: List[Signal], m: Market, inst: Instrument,
             strategy: str, use_agents: bool, funnel: Dict[str, int]) -> List[Trade]:
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    t, d, dt = df["time"].values, df["date"].values, df["datetime"].values
    n = len(df)

    # bars remaining in each session after bar i (before EOD)
    eod_idx = {}
    for i in range(n - 1, -1, -1):
        if t[i] >= m.eod or i == n - 1 or d[i + 1] != d[i]:
            eod_idx[d[i]] = i
    trades: List[Trade] = []
    entries_today: Dict = defaultdict(int)
    losses_today: Dict = defaultdict(int)
    pos = None
    mode = "7-AGENT" if use_agents else "RAW"
    warmup_end = 200  # EMA200 warm-up

    def close_pos(i: int, raw_exit: float, reason: str):
        nonlocal pos
        s = pos["side"]
        fill = raw_exit - s * inst.slip_pts
        pts = s * (fill - pos["ep"])
        sell_notional = (fill if s == 1 else pos["ep"]) * inst.mult
        net = pts * inst.mult - inst.fixed_cost - inst.sell_tax * sell_notional
        trades.append(Trade(m.name, inst.symbol, strategy, mode, "LONG" if s == 1 else "SHORT",
                            pd.Timestamp(dt[pos["i"]]).to_pydatetime(), pd.Timestamp(dt[i]).to_pydatetime(),
                            round(pos["ep"], 2), round(fill, 2), round(pos["init_sl"], 2), round(pos["tp"], 2),
                            round(pts / pos["R"], 3), round(net, 2), reason))
        if net <= 0:
            losses_today[d[i]] += 1
        pos = None

    for i in range(n):
        # ── manage open position on bar i (all of bar i is after the entry at its open) ──
        if pos is not None and i >= pos["i"]:
            s, sl, tp = pos["side"], pos["sl"], pos["tp"]
            last_bar_of_day = i == n - 1 or d[i + 1] != d[i]
            if t[i] >= m.eod and i > pos["i"]:
                close_pos(i, o[i], "EOD")
            elif (s == 1 and o[i] <= sl) or (s == -1 and o[i] >= sl):
                close_pos(i, o[i], "Gap Stop")
            elif (s == 1 and l[i] <= sl) or (s == -1 and h[i] >= sl):
                close_pos(i, sl, "Breakeven" if pos["be"] else "Stop Loss")
            elif (s == 1 and h[i] >= tp) or (s == -1 and l[i] <= tp):
                close_pos(i, max(o[i], tp) if s == 1 else min(o[i], tp), "Target")
            elif last_bar_of_day:
                close_pos(i, c[i], "EOD")
            else:
                # breakeven move takes effect from the next bar (no same-bar ambiguity)
                if not pos["be"] and s * ((h[i] if s == 1 else l[i]) - pos["ep"]) >= BE_AT_R * pos["R"]:
                    pos["sl"], pos["be"] = pos["ep"], True

        # ── new signal on completed bar i, entry at bar i+1 open ──
        sig = signals[i]
        if sig is None or pos is not None or i < warmup_end or i + 1 >= n or d[i + 1] != d[i]:
            continue
        if entries_today[d[i]] >= MAX_ENTRIES_PER_DAY:
            continue
        side = sig["side"]
        if side * (c[i] - sig["stop"]) <= 0:
            continue  # stop on the wrong side: not a valid setup
        funnel["candidates"] += 1
        if use_agents:
            bars_left = eod_idx.get(d[i], i) - i
            rejected = agent_pipeline(df, i, sig, m, bars_left, losses_today[d[i]])
            if rejected:
                funnel[rejected] += 1
                continue
        ep = o[i + 1] + side * inst.slip_pts
        R = side * (ep - sig["stop"])
        if R <= 0:
            funnel["gap invalidated"] += 1
            continue
        tp = sig["target"] if sig["target"] is not None else ep + side * DEFAULT_RR * R
        if side * (tp - ep) < MIN_RR_AT_FILL * R:
            funnel["reward < 1R at fill"] += 1
            continue
        funnel["executed"] += 1
        entries_today[d[i]] += 1
        pos = dict(side=side, ep=ep, sl=sig["stop"], init_sl=sig["stop"], tp=tp, R=R, be=False, i=i + 1)

    if pos is not None:
        close_pos(n - 1, c[n - 1], "End of data")
    return trades


# ─────────────────────────────── metrics & runner ───────────────────────────────

def metrics(tr: pd.DataFrame) -> dict:
    if tr.empty:
        return dict(Trades=0, **{"Win%": 0.0, "PF": 0.0, "Net Rs": 0.0, "Avg R": 0.0, "Max DD Rs": 0.0})
    pnl = tr["net_rs"]
    gw, gl = pnl[pnl > 0].sum(), -pnl[pnl <= 0].sum()
    eq = pnl.cumsum()
    dd = (eq.cummax().clip(lower=0) - eq).max()
    return {"Trades": len(tr), "Win%": round((pnl > 0).mean() * 100, 1),
            "PF": round(gw / gl, 2) if gl > 0 else float("inf"),
            "Net Rs": round(pnl.sum(), 0), "Avg R": round(tr["r_multiple"].mean(), 2), "Max DD Rs": round(dd, 0)}


DATASETS = [
    # (session label, market, symbol, file)
    ("2026 Mar-Nov", INDEX, "NIFTY", DATA / "2026_mar_nov_intraday" / "NIFTY_5m.csv"),
    ("2026 Mar-Nov", INDEX, "BANKNIFTY", DATA / "2026_mar_nov_intraday" / "BANKNIFTY_5m.csv"),
    ("2024 Aug-Oct", INDEX, "NIFTY", DATA / "aug_oct_intraday" / "NIFTY_aug_oct_5m.csv"),
    ("2024 Aug-Oct", INDEX, "BANKNIFTY", DATA / "aug_oct_intraday" / "BANKNIFTY_aug_oct_5m.csv"),
    # Continuous front-month history (download_mcx_history.py); falls back to the 3-month files
    ("2025 Sep-2026 Dec", MCX, "CRUDEOILM", DATA / "mcx_history" / "CRUDEOILM_FIFTEEN_MINUTE.csv"),
    ("2025 Sep-2026 Dec", MCX, "GOLDM", DATA / "mcx_history" / "GOLDM_FIFTEEN_MINUTE.csv"),
]
if not (DATA / "mcx_history" / "CRUDEOILM_FIFTEEN_MINUTE.csv").exists():
    DATASETS[-2:] = [
        ("2026 Sep-Nov", MCX, "CRUDEOILM", DATA / "mcx" / "CRUDEOILM_FIFTEEN_MINUTE.csv"),
        ("2026 Sep-Nov", MCX, "GOLDM", DATA / "mcx" / "GOLDM_FIFTEEN_MINUTE.csv"),
    ]


def run() -> pd.DataFrame:
    all_trades: List[Trade] = []
    funnels = []
    split_dates: Dict[tuple, object] = {}

    for session, mkt, sym, path in DATASETS:
        if not path.exists():
            print(f"  missing {path}, skipped")
            continue
        df = add_indicators(load(path), mkt)
        days = sorted(df["date"].unique())
        split_dates[(session, sym)] = days[int(len(days) * 0.7)]
        for sname, fn in STRATEGIES.items():
            sigs = fn(df, mkt)
            for use_agents in (False, True):
                fun: Dict[str, int] = defaultdict(int)
                tr = simulate(df, sigs, mkt, INSTRUMENTS[sym], sname, use_agents, fun)
                for x in tr:
                    x.session = session
                all_trades += tr
                if use_agents:
                    funnels.append({"Session": session, "Symbol": sym, "Strategy": sname, **fun})

    trades = pd.DataFrame([asdict(t) for t in all_trades])
    trades["entry_date"] = pd.to_datetime(trades["entry_time"]).dt.date
    trades["period"] = [
        "OOS" if dte >= split_dates[(s, y)] else "IS"
        for dte, s, y in zip(trades["entry_date"], trades["session"], trades["symbol"])
    ]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    trades.to_csv(OUT_DIR / "trades.csv", index=False)

    rows = []
    for (market, session, strat, mode), g in trades.groupby(["market", "session", "strategy", "mode"], sort=False):
        mt = metrics(g)
        rows.append({"Market": market, "Data": session, "Strategy": strat, "Mode": mode, **mt,
                     "IS Net": metrics(g[g.period == "IS"])["Net Rs"],
                     "OOS Net": metrics(g[g.period == "OOS"])["Net Rs"],
                     "OOS PF": metrics(g[g.period == "OOS"])["PF"]})
    summary = pd.DataFrame(rows)
    order = {k: n for n, k in enumerate(STRATEGIES)}
    summary = summary.sort_values(
        ["Market", "Data", "Strategy", "Mode"],
        key=lambda s: s.map(order) if s.name == "Strategy" else (s.map({"RAW": 0, "7-AGENT": 1}) if s.name == "Mode" else s),
        ascending=[False, False, True, True],
    ).reset_index(drop=True)
    summary.to_csv(OUT_DIR / "summary.csv", index=False)

    fun_df = pd.DataFrame(funnels).fillna(0)
    agg = fun_df.drop(columns=["Symbol"]).groupby(["Session", "Strategy"], sort=False).sum().reset_index()
    cols = ["Session", "Strategy", "candidates"] + [a for a in AGENTS[:6] if a in agg.columns] + \
           [c for c in ("gap invalidated", "reward < 1R at fill", "executed") if c in agg.columns]
    agg = agg[cols]
    agg[cols[2:]] = agg[cols[2:]].astype(int)
    agg.to_csv(OUT_DIR / "agent_funnel.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n" + "=" * 120)
    print("  7-AGENT DAY-TRADER WORKFLOW — MULTI-STRATEGY BACKTEST (per-symbol results combined, 1 lot)")
    print("=" * 120)
    print(summary.to_string(index=False))
    print("\n  Per-symbol breakdown (7-AGENT vs RAW net Rs):")
    per_sym = trades.pivot_table(index=["session", "symbol", "strategy"], columns="mode", values="net_rs", aggfunc="sum").round(0)
    print(per_sym.to_string())
    print("\n  7-Agent rejection funnel (signals stopped at each agent, all symbols combined):")
    print(agg.to_string(index=False))
    print(f"\n  Files: {OUT_DIR}")
    return summary


if __name__ == "__main__":
    run()
