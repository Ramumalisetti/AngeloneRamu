"""Daily signal report from the VALIDATED strategies only (run after 15:30 IST).

What it reports (each was selected on older data and confirmed on unseen data):
  NIFTY  Turn-of-Month   hold from the open of the 3rd-last session to the open of the 4th
                         session of the next month                     (2020-26 PF 2.17)
  NIFTY  Aroon 25        long after Aroon-Up crosses above Aroon-Down with Up >= 70,
                         exit when Aroon-Down > Aroon-Up              (2020-26 PF 2.67)
  STOCKS Band+EFI+OBV    Nifty 50: lower-band touch, EFI(2) turns up, OBV not at its 20-day low,
                         above 200-DMA. Buy next open, stop = 3-day low - 0.5 ATR, exit at the
                         upper band or after 20 sessions                 (2021-26 PF 1.41)
  STOCKS Accumulation    institutional footprint: volume >= 2x 50-day avg, up >= 1%, close in the top
                         25% of the day's range, above 50-DMA. Buy next open, exit on a close below the
                         20-EMA (stop 3-day low - 0.5 ATR, max 40 days). Beat 20/20 random baselines in
                         2015-20 and 2021-26                              (2021-26 PF 1.32)
  INFO   Big-move watch  stocks most likely to have a large range tomorrow (volatility model).
                         Direction is NOT predictable from this — it is a watchlist, not a signal.
  OPTIONS Iron condor    NIFTY weekly, sold on each expiry day for the next expiry: short strikes 1 expected
                         move (India VIX based) away, long wings 2 expected moves away, held to expiry.
                         MODELLED ONLY (VIX as IV, Black-Scholes, no skew): ~Rs 34k/yr per lot 2010-19,
                         ~Rs 49k/yr 2020-26, worst week -Rs 30k. Not yet proven on real option prices.

Not included: MCX/GOLDM (only 15 months of evidence), intraday index ORB, option-chain rules
(no history yet). Paper-trade these signals first; this is research output, not advice.

Usage:
  python trading/execution/daily_signals.py               # refresh data from Angel One, then report
  python trading/execution/daily_signals.py --no-refresh  # use data already on disk
  python trading/execution/daily_signals.py --telegram    # also send the report to your Telegram bot
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import trading.research.nifty_swing_strategies as ns
import trading.research.nifty_ai_lab as lab
import trading.research.efi_obv_vp_strategy as st

SIGNAL_DIR = PROJECT_ROOT / "data" / "signals"
INDEX_DIR = PROJECT_ROOT / "data" / "index_daily"


# ─────────────────────────────── data refresh ───────────────────────────────

def _merge_save(path: Path, new_rows: list):
    if not new_rows:
        return 0
    new = pd.DataFrame(new_rows, columns=["datetime", "open", "high", "low", "close", "volume"])
    new["datetime"] = pd.to_datetime(new["datetime"])
    old = pd.read_csv(path, parse_dates=["datetime"]) if path.exists() else new.iloc[0:0]
    out = pd.concat([old, new]).drop_duplicates("datetime", keep="last").sort_values("datetime")
    out.to_csv(path, index=False)
    return len(out) - len(old)


def refresh_data():
    from trading.execution.daily_scanner import _create_api_client
    from trading.research.download_index_daily import TOKENS
    from trading.research.download_stock_daily import eq_tokens

    client = _create_api_client()
    if not client:
        print("  Angel One login failed — using data on disk")
        return None
    to = datetime.now()
    jobs = [(INDEX_DIR / f"{n}_1D.csv", TOKENS[n]) for n in ("NIFTY", "INDIAVIX")]
    toks = eq_tokens()
    jobs += [(f, toks[f.stem]) for f in sorted(st.DATA_DIR.glob("*.csv")) if f.stem in toks]
    # Nifty 500 universe used by model portfolio B (data/stock_daily_n500)
    n500 = PROJECT_ROOT / "data" / "stock_daily_n500"
    jobs += [(f, toks[f.stem]) for f in sorted(n500.glob("*.csv")) if f.stem in toks]
    added, failed = 0, []
    for path, tok in jobs:
        last = pd.read_csv(path, usecols=["datetime"])["datetime"].iloc[-1] if path.exists() else "2024-01-01"
        start = pd.to_datetime(last).tz_localize(None) - timedelta(days=5)
        res = {}
        for attempt in range(4):
            res = client.get_candle_data("NSE", tok, "ONE_DAY", start.strftime("%Y-%m-%d 09:15"), to.strftime("%Y-%m-%d 15:30"))
            if res.get("rate_limited"):
                time.sleep(4 * (attempt + 1)); continue
            break
        if not res.get("data"):
            failed.append(path.stem.replace("_1D", ""))
        added += _merge_save(path, res.get("data") or [])
        time.sleep(0.6)
    print(f"  data refreshed ({added} new daily bars)")
    STALE.clear()
    STALE.extend(failed)
    if failed:
        print(f"  WARNING: could not refresh {len(failed)} symbols (signals for them use older data): {', '.join(failed)}")
    return client


STALE: list = []   # symbols whose refresh failed this run (reported in the message)


# ─────────────────────────────── NIFTY signals ───────────────────────────────

def next_sessions(last_date: pd.Timestamp, n: int = 40) -> pd.DatetimeIndex:
    """Upcoming weekdays. NSE holidays are not known here, so dates are approximate."""
    return pd.bdate_range(last_date + pd.Timedelta(days=1), periods=n)


def turn_of_month(df: pd.DataFrame) -> dict:
    last = df["date"].iat[-1]
    hist = df["date"]
    fut = next_sessions(last)
    cal = pd.Series(list(hist) + list(fut))
    ym = cal.dt.to_period("M")
    tdom = cal.groupby(ym).cumcount() + 1
    dtme = cal.groupby(ym).cumcount(ascending=False) + 1
    in_win = (dtme <= 3) | (tdom <= 3)
    i_last, i_next = len(hist) - 1, len(hist)
    today_in, tomorrow_in = bool(in_win.iat[i_last]), bool(in_win.iat[i_next])
    day_after_in = bool(in_win.iat[i_next + 1])
    # Entry moved to ~15:15 of the session BEFORE the window (tested 2010-26: close entry +0.53% / +0.88%
    # per month vs +0.48% / +0.80% at the next open). The alert therefore comes one evening earlier.
    if not today_in and not tomorrow_in and day_after_in:
        action = f"BUY TOMORROW ({fut[0]:%d %b}) at ~15:15 — NIFTYBEES / NIFTY (window starts next day)"
    elif tomorrow_in and not today_in:
        action = "HOLD — should have bought today at ~15:15; if missed, buy at tomorrow's open"
    elif today_in and not tomorrow_in:
        action = "SELL at tomorrow's open (window ends)"
    elif today_in:
        action = "HOLD (inside window)"
    else:
        nxt = cal[(cal.index > i_last) & in_win].iloc[0]
        prev = cal.iloc[cal[cal == nxt].index[0] - 1]
        action = f"FLAT — next BUY ~15:15 on ~{prev.date()} (window starts {nxt.date()})"
    return {"strategy": "NIFTY Turn-of-Month", "action": action, "in_window_tomorrow": tomorrow_in,
            "note": "Session dates assume no exchange holidays; check the NSE calendar."}


def replay_state(df: pd.DataFrame, rule, warmup: int = 200):
    """Run a rule through history exactly like the backtest engine; return (position, action_for_tomorrow)."""
    pos, pending = None, None
    o, c = df["open"].values, df["close"].values
    for i in range(warmup, len(df)):
        if pending == "exit" and pos is not None:
            pos = None
        elif pending in (1, -1) and pos is None:
            pos = dict(side=pending, entry_i=i, entry_px=o[i], entry_atr=df["atr"].iat[i - 1], peak=c[i], trough=c[i])
        pending = None
        if pos is not None and i > pos["entry_i"]:
            pos["peak"], pos["trough"] = max(pos["peak"], c[i]), min(pos["trough"], c[i])
        act = rule(df, i, pos)
        if act == "exit" and pos is not None:
            pending = "exit"
        elif act in (1, -1) and pos is None:
            pending = act
    return pos, pending


def aroon_signal(df: pd.DataFrame) -> dict:
    pos, pending = replay_state(df, lab.make_aroon())
    r = df.iloc[-1]
    if pending == 1:
        action = "BUY at tomorrow's open (Aroon-Up crossed above Aroon-Down, Up >= 70)"
    elif pending == "exit":
        action = "SELL at tomorrow's open (Aroon-Down crossed above Aroon-Up)"
    elif pos is not None:
        ep = pos["entry_px"]
        action = f"HOLD since {df['date'].iat[pos['entry_i']].date()} @ {ep:.0f} ({(r['close']/ep-1)*100:+.1f}%)"
    else:
        action = "FLAT — wait for Aroon-Up to cross above Aroon-Down"
    extra = {}
    if pos is not None:
        extra = {"entry_date": str(df["date"].iat[pos["entry_i"]].date()), "entry_px": round(float(pos["entry_px"]), 1),
                 "pnl_%": round((r["close"] / pos["entry_px"] - 1) * 100, 1)}
    return {"strategy": "NIFTY Aroon 25 trend", "action": action, "pending": pending, **extra,
            "aroon_up": round(r["aroon_up"], 1), "aroon_down": round(r["aroon_dn"], 1), "nifty_close": round(r["close"], 1)}


# ─────────────────────────────── stock signals ───────────────────────────────

def stock_signals() -> tuple[list, list, list]:
    p = st.Params("BASE", use_vp=False)
    new, holding, watch = [], [], []
    for f in sorted(st.DATA_DIR.glob("*.csv")):
        d = st.load_stock(f)
        if len(d) < 300:
            continue
        d = st.indicators(d)
        i = len(d) - 1
        r = d.iloc[i]
        # open position from the same engine the backtest used
        trades = st.run_symbol(f.stem, d, p)
        if trades and trades[-1].reason == "Open at end":
            t = trades[-1]
            e = int(d.index[d["date"] == t.entry_date][0])
            stop = d["low"].iloc[e - 3:e].min() - 0.5 * d["atr"].iat[e - 1]
            held = i - e
            note = "EXIT at tomorrow's open (20 sessions)" if held >= p.max_hold else (
                "EXIT at tomorrow's open (closed below stop)" if r["close"] < stop else (
                    "EXIT at tomorrow's open (target: upper band)" if r["close"] >= r["bb_up"] else "HOLD"))
            holding.append({"symbol": f.stem, "entry_date": str(t.entry_date.date()), "entry": t.entry,
                            "close": round(r["close"], 2), "pnl_%": round((r["close"] / t.entry - 1) * 100, 2),
                            "stop": round(stop, 2), "target_upper_band": round(r["bb_up"], 2),
                            "sessions_held": held, "action": note})
            continue
        # fresh signal on today's close
        efi = d["efi2"]
        if (bool(r["touch_dn"]) and r["close"] > r["bb_dn"] and r["close"] > r["sma200"]
                and efi.iat[i] > 0 >= efi.iat[i - 1] and r["obv_rank"] >= p.obv_rank_min):
            stop = d["low"].iloc[i - 2:i + 1].min() - 0.5 * r["atr"]
            risk_pct = (r["close"] - stop) / r["close"] * 100
            reward_pct = (r["bb_up"] - r["close"]) / r["close"] * 100
            new.append({"symbol": f.stem, "close": round(r["close"], 2), "stop": round(stop, 2),
                        "risk_%": round(risk_pct, 2), "reward_%": round(reward_pct, 2),
                        "target_upper_band": round(r["bb_up"], 2),
                        "action": "BUY at tomorrow's open",
                        # informational only: the tested rules do not filter on this
                        "warning": "reward < risk (price already near the upper band)" if reward_pct < risk_pct else ""})
        # volatility watchlist input
        atr_pct = r["atr"] / r["close"]
        watch.append((f.stem, atr_pct, (d["high"].iat[i] - d["low"].iat[i]) / r["close"]))
    watch = sorted(watch, key=lambda x: -x[1])[:5]
    watch = [{"symbol": s, "atr_%": round(a * 100, 2), "today_range_%": round(rg * 100, 2)} for s, a, rg in watch]
    return new, holding, watch


def accumulation_signals() -> tuple[list, list]:
    """Institutional footprint: Accumulation Day (volume >= 2x 50-day avg, up >= 1%, close in the top
    25% of the range, above 50-DMA). Exit: close below 20-EMA, stop 3-day low - 0.5 ATR, max 40 days.
    Beat all 20 random-entry baselines in 2015-20 and 2021-26 (institutional_footprint_lab.py)."""
    import trading.research.institutional_footprint_lab as fp
    new, holding = [], []
    for f in sorted(st.DATA_DIR.glob("*.csv")):
        d = st.load_stock(f)
        if len(d) < 300:
            continue
        d = fp.prepare(d)
        i = len(d) - 1
        r = d.iloc[i]
        trades = fp.trade_series(f.stem, d, d["sig_Accumulation day"].values, "acc")
        if trades and trades[-1]["reason"] == "Open at end":
            t = trades[-1]
            e = int(d.index[d["date"] == t["entry_date"]][0])
            entry = float(d["open"].iat[e])
            stop = d["low"].iloc[e - 3:e].min() - 0.5 * d["atr"].iat[e - 1]
            held = i - e
            action = ("EXIT at tomorrow's open (closed below stop)" if r["close"] < stop else
                      "EXIT at tomorrow's open (closed below 20-EMA)" if held > 0 and r["close"] < r["ema20"] else
                      "EXIT at tomorrow's open (40 sessions)" if held >= 40 else "HOLD")
            holding.append({"symbol": f.stem, "entry_date": str(t["entry_date"].date()), "entry": round(entry, 2),
                            "close": round(r["close"], 2), "pnl_%": round((r["close"] / entry - 1) * 100, 2),
                            "stop": round(stop, 2), "ema20": round(r["ema20"], 2), "sessions_held": held,
                            "action": action})
            continue
        if bool(r["sig_Accumulation day"]):
            stop = d["low"].iloc[i - 2:i + 1].min() - 0.5 * r["atr"]
            new.append({"symbol": f.stem, "close": round(r["close"], 2),
                        "volume_x_avg": round(r["volume"] / r["vol50"], 1),
                        "day_chg_%": round((r["close"] / d["close"].iat[i - 1] - 1) * 100, 2),
                        "stop": round(stop, 2), "risk_%": round((r["close"] - stop) / r["close"] * 100, 2),
                        "action": "BUY at tomorrow's open; exit on a close below the 20-EMA"})
    return new, holding


def iron_condor(df: pd.DataFrame, client=None) -> dict:
    """Weekly NIFTY iron condor, as modelled in option_selling_lab.py.

    Entry: close of each weekly expiry day, for the NEXT weekly expiry. Short call/put one expected move
    (spot x VIX x sqrt(days/252)) away, long wings two expected moves away, strikes rounded outward to 50.
    Held to expiry. If an Angel One client is given, real option LTPs are fetched for the entry day.
    """
    import math
    from trading.research.option_selling_lab import bs
    LOT, STEP = 65, 50
    scr = json.loads((PROJECT_ROOT / "scrip_master.json").read_text(encoding="utf-8"))
    opts = pd.DataFrame([x for x in scr if x.get("exch_seg") == "NFO" and x.get("instrumenttype") == "OPTIDX"
                         and x.get("name") == "NIFTY"])
    opts["exp"] = pd.to_datetime(opts["expiry"], format="%d%b%Y")
    opts["strike"] = opts["strike"].astype(float) / 100
    as_of = df["date"].iat[-1]
    future = sorted(e for e in opts["exp"].unique() if e > as_of)
    if not future:
        return {"strategy": "NIFTY weekly iron condor", "action": "no future expiry in scrip_master.json — refresh it"}
    nxt = pd.Timestamp(future[0])
    # entry = last session on or before the previous weekly expiry (holidays move expiry earlier)
    entry_row = df[df["date"] <= nxt - pd.Timedelta(days=7)].iloc[-1]
    entering = entry_row["date"] == as_of
    s, vol = float(entry_row["close"]), float(entry_row["vix"]) / 100
    days = max(len(pd.bdate_range(entry_row["date"] + pd.Timedelta(days=1), nxt)), 1)
    t = days / 252
    em = s * vol * math.sqrt(t)
    sc, sp = math.ceil((s + em) / STEP) * STEP, math.floor((s - em) / STEP) * STEP
    lc, lp = math.ceil((s + 2 * em) / STEP) * STEP, math.floor((s - 2 * em) / STEP) * STEP
    model_credit = (bs(s, sc, t, vol, True) + bs(s, sp, t, vol, False)
                    - bs(s, lc, t, vol, True) - bs(s, lp, t, vol, False))
    width = max(lc - sc, sp - lp)
    out = {"strategy": "NIFTY weekly iron condor (MODELLED — paper only)", "expiry": str(nxt.date()),
           "entry_date": str(entry_row["date"].date()), "spot_at_entry": round(s, 1), "vix_at_entry": round(vol * 100, 2),
           "sell_call": sc, "sell_put": sp, "buy_call": lc, "buy_put": lp,
           "model_credit_pts": round(model_credit, 1), "model_credit_rs_lot": int(model_credit * LOT),
           "max_loss_rs_lot": int((width - model_credit) * LOT)}

    if client is not None and entering:
        try:
            from trading.research.option_chain_snapshot import quote
            sel = opts[(opts["exp"] == nxt) & (opts["strike"].isin([sc, sp, lc, lp]))]
            q = {x["tradingSymbol"]: float(x.get("ltp") or 0) for x in quote(client, "NFO", sel["token"].tolist())}
            def ltp(k, typ):
                sym = sel[(sel["strike"] == k) & sel["symbol"].str.endswith(typ)]["symbol"]
                return q.get(sym.iloc[0]) if len(sym) else None
            legs = [ltp(sc, "CE"), ltp(sp, "PE"), ltp(lc, "CE"), ltp(lp, "PE")]
            if all(v is not None for v in legs):
                real = legs[0] + legs[1] - legs[2] - legs[3]
                out.update(real_credit_pts=round(real, 1), real_credit_rs_lot=int(real * LOT),
                           real_max_loss_rs_lot=int((width - real) * LOT))
        except Exception as e:  # live quotes are a bonus, never block the report
            out["live_quote_error"] = str(e)[:120]

    close = float(df["close"].iat[-1])
    if entering:
        out["action"] = (f"SELL for {nxt.date()} expiry: sell {sc} CE + {sp} PE, buy {lc} CE + {lp} PE "
                         f"(entry at today's close / next open)")
    else:
        side = ("inside the short strikes" if sp < close < sc else
                f"BREACHED {'call' if close >= sc else 'put'} side — loss zone if it stays there at expiry")
        out["action"] = (f"HOLD condor from {entry_row['date'].date()} until {nxt.date()} expiry: "
                         f"short {sp} PE / {sc} CE, NIFTY {close:.0f} is {side}")
    return out


# ─────────────────────────────── report ───────────────────────────────

def build_report(client=None) -> dict:
    df = lab.add_trend_indicators(ns.add_indicators(ns.load_data()))
    new, holding, watch = stock_signals()
    acc_new, acc_hold = accumulation_signals()
    return {"as_of": str(df["date"].iat[-1].date()), "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "nifty": [turn_of_month(df), aroon_signal(df)], "iron_condor": iron_condor(df, client),
            "stock_buys": new, "stock_holdings": holding,
            "accumulation_buys": acc_new, "accumulation_holdings": acc_hold,
            "big_move_watchlist": watch}


def to_text(rep: dict, full: bool = False) -> str:
    """Telegram text. Default = only the validated signals the user follows (NIFTY index legs + iron
    condor); the stock side comes from Portfolio B alone. full=True adds the old research lists
    (Band+EFI+OBV, single accumulation days, big-move watchlist)."""
    L = [f"DAILY SIGNALS (data as of {rep['as_of']}) — paper-trade first, not advice", ""]
    for s in rep["nifty"]:
        L.append(f"{s['strategy']}: {s['action']}")
    ic = rep.get("iron_condor") or {}
    if ic:
        L.append("")
        L.append(f"{ic['strategy']}: {ic['action']}")
        if "sell_call" in ic:
            L.append(f"  entry {ic['entry_date']} NIFTY {ic['spot_at_entry']} VIX {ic['vix_at_entry']} | "
                     f"model credit {ic['model_credit_pts']} pts (Rs {ic['model_credit_rs_lot']}/lot), "
                     f"max loss Rs {ic['max_loss_rs_lot']}/lot")
        if "real_credit_pts" in ic:
            L.append(f"  LIVE premiums: credit {ic['real_credit_pts']} pts (Rs {ic['real_credit_rs_lot']}/lot), "
                     f"max loss Rs {ic['real_max_loss_rs_lot']}/lot")
    if not full:
        L.append("")
        L.append("Stocks: follow Portfolio B only (next message).")
        if STALE:
            L.append(f"WARNING: data refresh failed for {len(STALE)} symbols — their signals use older data.")
        return "\n".join(L)
    L.append("")
    L.append(f"Stock swing (Band+EFI+OBV+Trend) — new BUY signals: {len(rep['stock_buys'])}")
    for s in rep["stock_buys"]:
        L.append(f"  BUY {s['symbol']} next open | close {s['close']} | stop {s['stop']} ({s['risk_%']}% risk) "
                 f"| target ~{s['target_upper_band']} ({s['reward_%']}% reward)"
                 + (f"  ⚠ {s['warning']}" if s.get("warning") else ""))
    L.append(f"Open stock positions (as the strategy would hold them): {len(rep['stock_holdings'])}")
    for s in rep["stock_holdings"]:
        L.append(f"  {s['symbol']} since {s['entry_date']} @ {s['entry']} -> {s['close']} ({s['pnl_%']:+}%) "
                 f"stop {s['stop']} target ~{s['target_upper_band']} | {s['action']}")
    L.append("")
    L.append(f"Institutional footprint (Accumulation Day) — new BUY signals: {len(rep['accumulation_buys'])}")
    for s in rep["accumulation_buys"]:
        L.append(f"  BUY {s['symbol']} next open | close {s['close']} ({s['day_chg_%']:+}% on {s['volume_x_avg']}x volume) "
                 f"| stop {s['stop']} ({s['risk_%']}% risk) | exit on close below 20-EMA")
    L.append(f"Open accumulation positions: {len(rep['accumulation_holdings'])}")
    for s in rep["accumulation_holdings"]:
        L.append(f"  {s['symbol']} since {s['entry_date']} @ {s['entry']} -> {s['close']} ({s['pnl_%']:+}%) "
                 f"stop {s['stop']} 20-EMA {s['ema20']} | {s['action']}")
    L.append("")
    L.append("Big-move watchlist (likely large range tomorrow; direction unknown):")
    L.append("  " + ", ".join(f"{w['symbol']} (ATR {w['atr_%']}%)" for w in rep["big_move_watchlist"]))
    if STALE:
        L.append("")
        names = ", ".join(STALE[:15]) + (f" and {len(STALE) - 15} more" if len(STALE) > 15 else "")
        L.append(f"WARNING: data refresh failed for {names} — their signals use older data.")
    return "\n".join(L)


USER_START = "2026-12-04"     # the user began following the signals (paper) on this date


def _d(s) -> str:
    return pd.Timestamp(s).strftime("%d %b")


def to_text_te(rep: dict) -> str:
    """Telugu Telegram text: for each signal, what the STRATEGY holds and what YOU should do ('మీకు:').
    Positions the strategy opened before USER_START are the model's, not the user's."""
    L = [f"📋 రోజువారీ సిగ్నల్స్ — {_d(rep['as_of'])} (paper మాత్రమే, సలహా కాదు)", ""]
    tom = next((s for s in rep["nifty"] if "Turn-of-Month" in s["strategy"]), None)
    aro = next((s for s in rep["nifty"] if "Aroon" in s["strategy"]), None)

    if tom:
        a = tom["action"]
        L.append("1️⃣ TOM (నెల మారే సమయం)")
        if a.startswith("BUY TOMORROW"):
            L += ["   Strategy: రేపు కొనుగోలు రోజు", "   👉 మీకు: రేపు ~3:15 కి NIFTYBEES కొనండి"]
        elif a.startswith("HOLD — should have bought"):
            L += ["   Strategy: ఈ రోజు 3:15 కి కొన్నది", "   👉 మీకు: కొని ఉంటే ఉంచండి; మిస్ అయితే రేపు open లో కొనండి"]
        elif a.startswith("SELL"):
            L += ["   Strategy: window ముగిసింది", "   👉 మీకు: NIFTYBEES ఉంటే రేపు open లో అమ్మండి"]
        elif a.startswith("HOLD"):
            L += ["   Strategy: window లో ఉంది", "   👉 మీకు: కొని ఉంటే ఉంచండి"]
        else:
            nxt = a.split("on ~")[1].split(" ")[0] if "on ~" in a else ""
            L += ["   Strategy: ఏమీ లేదు",
                  f"   👉 మీకు: ఏమీ చేయక్కర్లేదు. తదుపరి కొనుగోలు ~{_d(nxt)} 3:15 కి" if nxt else "   👉 మీకు: ఏమీ చేయక్కర్లేదు"]
        L.append("")

    if aro:
        L.append("2️⃣ Aroon (Nifty trend)")
        old = aro.get("entry_date") and aro["entry_date"] < USER_START
        if aro.get("pending") == 1:
            L += ["   Strategy: కొత్త BUY సిగ్నల్ ✅", "   👉 మీకు: రేపు open లో NIFTYBEES కొనండి"]
        elif aro.get("pending") == "exit":
            L.append(f"   Strategy: EXIT — {_d(aro['entry_date'])} నుండి ఉన్నది అమ్ముతోంది ({aro['pnl_%']:+.1f}%)")
            L.append("   👉 మీకు: ఏమీ చేయక్కర్లేదు (మీరు కొనలేదు). తదుపరి BUY నుండి మొదలుపెట్టండి" if old
                     else "   👉 మీకు: కొని ఉంటే రేపు open లో అమ్మండి")
        elif aro.get("entry_date"):
            L.append(f"   Strategy: {_d(aro['entry_date'])} నుండి కొని ఉంది ({aro['pnl_%']:+.1f}%)")
            L.append("   👉 మీకు: ఏమీ లేదు — మధ్యలో కొనకండి, కొత్త BUY వచ్చే వరకు ఆగండి" if old
                     else "   👉 మీకు: BUY సిగ్నల్ పై కొని ఉంటే ఉంచండి")
        else:
            L += ["   Strategy: ఏమీ లేదు", "   👉 మీకు: ఏమీ చేయక్కర్లేదు, BUY సిగ్నల్ కోసం ఆగండి"]
        L.append("")

    ic = rep.get("iron_condor") or {}
    if "sell_call" in ic:
        L.append("3️⃣ Iron condor (వారానికి ఒకసారి)")
        exp = _d(ic["expiry"])
        if ic["action"].startswith("SELL"):
            L.append(f"   Strategy: కొత్త condor, {exp} expiry కి")
            L.append(f"   👉 మీకు (paper లో రాయండి): అమ్మండి {ic['sell_call']} CE + {ic['sell_put']} PE, "
                     f"కొనండి {ic['buy_call']} CE + {ic['buy_put']} PE")
            cr, ml = ic.get("real_credit_rs_lot", ic["model_credit_rs_lot"]), ic.get("real_max_loss_rs_lot", ic["max_loss_rs_lot"])
            L.append(f"   గరిష్ఠ లాభం ~₹{cr:,}/lot | గరిష్ఠ నష్టం ~₹{ml:,}/lot")
            L.append("   (entry: ఈ రోజు close ధరలతో — paper లో రాసుకోండి)")
        else:
            safe = "BREACHED" not in ic["action"]
            L.append(f"   Strategy: {_d(ic['entry_date'])} నుండి condor ({ic['sell_put']} PE / {ic['sell_call']} CE), {exp} expiry")
            L.append("   Nifty రెండు strikes మధ్యలో ఉంది ✅" if safe else "   ⚠️ Nifty ఒక strike దాటింది — నష్టం ప్రాంతం")
            L.append("   👉 మీకు: ఇది model ది, మీది కాదు — ఏమీ చేయక్కర్లేదు" if ic["entry_date"] < USER_START
                     else "   👉 మీకు: paper condor expiry వరకు ఉంచండి")
        L.append("")

    L.append("4️⃣ Stocks: Portfolio B మాత్రమే (తర్వాతి message)")
    if STALE:
        L.append(f"⚠️ {len(STALE)} stocks data update కాలేదు — వాటి సిగ్నల్స్ పాత data తో")
    return "\n".join(L)


def portfolio_b_te(s: dict, log: list, state_dir: Path) -> str:
    """Telugu Portfolio B message. Portfolio B started on the user's start date, so its positions are the user's."""
    h = s["history"]
    if not h:
        return "📈 Portfolio B: ఇంకా మొదలవలేదు"
    last, first = h[-1], h[0]
    ret = (last["equity"] / s["start_capital"] - 1) * 100
    nret = (last["nifty"] / first["nifty"] - 1) * 100 if first.get("nifty") else 0.0
    L = [f"📈 Portfolio B (Nifty 500 stocks, paper, {_d(s['start_date'])} నుండి ₹{s['start_capital']:,.0f})",
         f"   మొత్తం విలువ ₹{last['equity']:,.0f} ({ret:+.2f}%) | Nifty అదే కాలంలో {nret:+.2f}%", ""]
    if s["positions"]:
        L.append("   మీ దగ్గర ఉన్న stocks:")
        for p in s["positions"]:
            pr = (p["last_px"] / p["entry_px"] - 1) * 100
            stop = f", stop ₹{p['stop']:,.0f}" if p.get("stop") else ""
            L.append(f"   • {p['symbol']} {p['qty']:g} shares @ ₹{p['entry_px']:,.0f} → ₹{p['last_px']:,.0f} ({pr:+.1f}%){stop}")
    else:
        L.append("   మీ దగ్గర stocks: ఏమీ లేవు")
    acts = []
    for o in s["pending"]:
        verb = "కొనండి" if str(o["action"]).upper().startswith("BUY") else "అమ్మండి"
        acts.append(f"   👉 రేపు open లో {o['symbol']} {verb}")
    L.append("")
    L += acts or ["   👉 మీకు: రేపు ఏమీ చేయక్కర్లేదు (కొత్త BUY అయితే 3:15 alert వస్తుంది)"]
    lp = state_dir / "ledger.csv"
    if lp.exists():
        t = pd.read_csv(lp)
        if len(t):
            L.append(f"   ముగిసిన trades: {len(t)} | గెలుపు {(t['pnl_rs'] > 0).mean() * 100:.0f}% | లాభం ₹{t['pnl_rs'].sum():+,.0f}")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-refresh", action="store_true")
    ap.add_argument("--telegram", action="store_true", help="send the report to your Telegram bot")
    ap.add_argument("--full", action="store_true", help="include the research stock lists (not sent by default)")
    args = ap.parse_args()
    client = None
    if not args.no_refresh:
        client = refresh_data()
    rep = build_report(client)
    SIGNAL_DIR.mkdir(parents=True, exist_ok=True)
    (SIGNAL_DIR / f"{rep['as_of']}.json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    text = to_text(rep, full=True) if args.full else to_text_te(rep)
    print(text)
    if args.telegram:   # send the main report first, so a slow portfolio step can't swallow it
        from trading.execution.telegram_notifier import send_telegram_message
        send_telegram_message("```\n" + text + "\n```")

    # Paper model portfolio B (Nifty 500, FIRST 52w-high cross + accumulation cluster)
    mp_texts = []
    try:
        from trading.execution import model_portfolio as mp
        # Portfolio A (Nifty 50 mix) retired 4 Dec 2026 at the user's request: one stock strategy only.
        markets = {mp.DIR_B: None}
        for sd in (mp.DIR_B,):
            if sd == mp.DIR_B and not (sd / "state.json").exists():
                continue                      # B runs only once it has been started
            try:
                if markets[sd] is None:       # B trades the Nifty 500 universe
                    markets[sd] = mp.Market(mp.N500_DIR)
                state, log = mp.update(sd, m=markets[sd])
                mp_texts.append(mp.summary_text(state, log, sd) if args.full else portfolio_b_te(state, log, sd))
            except Exception as e:            # one portfolio failing must not block the other
                mp_texts.append(f"MODEL PORTFOLIO ({sd.name}): update failed ({str(e)[:150]})")
        # Momentum paper portfolio (started 2026-12-07 beside B): messages only on rebalance / fill days
        try:
            from trading.execution import momentum_portfolio as mom
            if markets[mp.DIR_B] is None:
                markets[mp.DIR_B] = mp.Market(mp.N500_DIR)
            ms, mev = mom.update(markets[mp.DIR_B])
            mp_texts += mom.text_te(ms, mev)
        except Exception as e:
            mp_texts.append(f"⚠️ Momentum portfolio update కాలేదు ({str(e)[:150]})")
    except Exception as e:  # never let the tracker block the signal report
        mp_texts.append(f"MODEL PORTFOLIO: update failed ({str(e)[:150]})")
    for t in mp_texts:
        print("\n" + t)

    if args.telegram:
        for t in mp_texts:                    # separate messages: Telegram caps length at 4096
            send_telegram_message("```\n" + t + "\n```")


if __name__ == "__main__":
    main()
