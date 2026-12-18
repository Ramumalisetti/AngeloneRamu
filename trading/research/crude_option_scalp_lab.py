"""10-point CRUDEOIL option scalp on 5-minute data — backtest with a random-entry baseline.

Rules (as specified)
  Range    high / low of the PRIOR 12 futures 5m candles (the signal candle is not part of its own range).
  Signal   futures 5m CLOSE above the range -> buy CE; below -> buy PE.  One trade per day (first signal).
  Entry    the option's OPEN on the NEXT 5m candle.
  Stop     the lower of the option's MA9 (closes) and its last CONFIRMED swing low, both computed only from
           candles that closed before the entry candle. Stop distance capped at 8 pts. If that level is at
           or above the entry price, the 8-pt cap is used.
  Target   entry + 10 pts.
  Exit     23:00 (close of the 22:55 candle) if neither is hit. Stop and target in the same candle -> STOP.
           A candle that OPENS beyond the stop/target fills at its open (gap), not at the level.
  Costs    1.5 pts per trade (brokerage + slippage), deducted from every trade.
  Strikes  re-picked daily from the first futures candle of the day: CE = lowest strike >= futures,
           PE = highest strike <= futures (e.g. futures 7,725 -> 7750 CE / 7700 PE).

Input CSVs (Angel One getCandleData output, any timezone; converted to IST)
  --fut   datetime,open,high,low,close[,volume,oi]            CRUDEOIL futures, 5m
  --opt   datetime,strike,type,open,high,low,close[,oi]       all option candles, long format, type = CE/PE

Outputs: summary table, splits by time bucket (entry time) and weekday, random-entry baseline,
lookahead-bias checklist; trades + equity curve CSV (and PNG if matplotlib is installed) in --out.

Usage
  python trading/research/crude_option_scalp_lab.py --fut fut.csv --opt opt.csv
  python trading/research/crude_option_scalp_lab.py --demo        # synthetic data, only to check it runs
Options: --session-start 17:00 (signals before this are ignored; use 09:00 for the whole day),
         --seeds 500 (random baseline runs), --lot 100 (Rs per point, CRUDEOIL = 100 bbl).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RANGE_N, MA_N, SWING_K = 12, 9, 2
TARGET, STOP_CAP, COST = 10.0, 8.0, 1.5
EXIT_BAR = "22:55"          # the candle that closes at 23:00
LAST_SIGNAL = "22:45"       # a signal on 22:50 would enter on 22:55 and exit 5 minutes later; skip it


# ─────────────────────────────── data ───────────────────────────────

def _ist(s: pd.Series) -> pd.Series:
    t = pd.to_datetime(s)
    if t.dt.tz is not None:
        t = t.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    return t


def load_fut(path) -> pd.DataFrame:
    d = pd.read_csv(path) if not isinstance(path, pd.DataFrame) else path.copy()
    d["dt"] = _ist(d["datetime"])
    d = d.sort_values("dt").drop_duplicates("dt").reset_index(drop=True)
    d["date"], d["tm"] = d["dt"].dt.normalize(), d["dt"].dt.strftime("%H:%M")
    return d[["dt", "date", "tm", "open", "high", "low", "close"]]


def load_opt(path) -> dict:
    d = pd.read_csv(path) if not isinstance(path, pd.DataFrame) else path.copy()
    d = d.rename(columns={"option_type": "type", "opt": "type"})
    d["dt"] = _ist(d["datetime"])
    d["type"] = d["type"].str.upper().str.strip()
    d["strike"] = d["strike"].astype(float)
    d["date"], d["tm"] = d["dt"].dt.normalize(), d["dt"].dt.strftime("%H:%M")
    if "oi" not in d.columns:
        d["oi"] = np.nan
    out = {}
    for (day, k, t), g in d.groupby(["date", "strike", "type"]):
        out[(day, k, t)] = g.sort_values("dt").drop_duplicates("dt").set_index("dt")[["tm", "open", "high", "low", "close", "oi"]]
    return out


def pick_strikes(day, fut_open: float, opts: dict) -> dict:
    """Strike choice uses only the day's FIRST futures open — known before any signal."""
    ce = sorted(k for (d, k, t) in opts if d == day and t == "CE" and k >= fut_open)
    pe = sorted(k for (d, k, t) in opts if d == day and t == "PE" and k <= fut_open)
    return {"CE": ce[0] if ce else None, "PE": pe[-1] if pe else None}


# ─────────────────────────────── trade engine ───────────────────────────────

def last_swing_low(low: np.ndarray, k: int = SWING_K) -> float:
    """Most recent pivot low that is CONFIRMED inside `low` (it needs k candles after it)."""
    for j in range(len(low) - 1 - k, k - 1, -1):
        if low[j] < low[j - k:j].min() and low[j] < low[j + 1:j + 1 + k].min():
            return float(low[j])
    return np.nan


def simulate(o: pd.DataFrame, entry_dt, entry_px: float | None = None) -> dict | None:
    """Buy option o in the candle starting at entry_dt (at its open, or at entry_px for a stop-entry fill)."""
    if entry_dt not in o.index:
        return None                                   # no option print at the entry candle -> no fill
    e = o.index.get_loc(entry_dt)
    hist = o.iloc[:e]                                 # candles that CLOSED before the entry candle
    if len(hist) < MA_N:
        return None
    ep = float(o["open"].iat[e]) if entry_px is None else float(entry_px)
    ma9 = float(hist["close"].tail(MA_N).mean())
    sw = last_swing_low(hist["low"].to_numpy())
    level = np.nanmin([ma9, sw])
    dist = ep - level
    stop_rule = "MA9/swing"
    if not np.isfinite(dist) or dist <= 0:
        dist, stop_rule = STOP_CAP, "cap (level >= entry)"
    elif dist > STOP_CAP:
        dist, stop_rule = STOP_CAP, "cap 8"
    stop, tgt = ep - dist, ep + TARGET
    xp, why, xdt = None, None, None
    for j in range(e, len(o)):
        op, hi, lo, cl = (float(o[c].iat[j]) for c in ("open", "high", "low", "close"))
        if j > e and op <= stop:
            xp, why = op, "stop (gap)"
        elif j > e and op >= tgt:
            xp, why = op, "target (gap)"
        elif lo <= stop:                               # stop checked first: same-candle tie = STOP
            xp, why = stop, "stop"
        elif hi >= tgt:
            xp, why = tgt, "target"
        elif o["tm"].iat[j] >= EXIT_BAR:
            xp, why = cl, "time 23:00"
        if xp is not None:
            xdt = o.index[j]
            break
    if xp is None:                                     # option data ended early: last close
        xp, why, xdt = float(o["close"].iat[-1]), "data end", o.index[-1]
    return {"entry_dt": entry_dt, "entry": ep, "stop": round(stop, 2), "stop_rule": stop_rule, "target": tgt,
            "exit_dt": xdt, "exit": xp, "exit_reason": why, "pnl_pts": xp - ep - COST}


def day_groups(fut: pd.DataFrame):
    for day, g in fut.groupby("date"):
        yield day, g.reset_index(drop=True)


def run_rule(fut, opts, session_start) -> tuple[pd.DataFrame, dict]:
    trades, skipped = [], {"no strike": 0, "no option candle at entry": 0, "no signal": 0}
    for day, g in day_groups(fut):
        k = pick_strikes(day, float(g["open"].iat[0]), opts)
        took = False
        for i in range(RANGE_N, len(g) - 1):
            tm = g["tm"].iat[i]
            if tm < session_start:
                continue
            if tm > LAST_SIGNAL:
                break
            hi, lo = g["high"].iloc[i - RANGE_N:i].max(), g["low"].iloc[i - RANGE_N:i].min()
            c = g["close"].iat[i]
            side = "CE" if c > hi else "PE" if c < lo else None
            if side is None:
                continue
            took = True
            if k[side] is None or (day, k[side], side) not in opts:
                skipped["no strike"] += 1
                break
            t = simulate(opts[(day, k[side], side)], g["dt"].iat[i + 1])
            if t is None:
                skipped["no option candle at entry"] += 1
                break
            assert t["entry_dt"] > g["dt"].iat[i], "lookahead: entry must be after the signal candle"
            trades.append({"date": day, "side": side, "strike": k[side], "signal_dt": g["dt"].iat[i], **t})
            break                                      # one trade per day
        if not took:
            skipped["no signal"] += 1
    return pd.DataFrame(trades), skipped


ENGINE_FILL_BARS = 3        # the trigger+1 buy-stop stays valid for the next 3 candles (15 min)


def run_engine(fut, opts, session_start) -> tuple[pd.DataFrame, dict]:
    """The 'signal engine' prompt, made exact. Evaluated on every 5m close, like the live engine would be:
      breakout   futures CLOSE beyond the prior-12-candle range (inside = NO_TRADE)
      option     at that close: option close > its MA9 AND > the previous candle's high
      OI         skip if the option's OI fell versus the previous candle
      entry      trigger = the option's signal-candle high; buy-stop at trigger + 1 over the next 3 candles
                 (filled at max(open, trigger + 1)); cancelled if a futures candle CLOSES back inside the
                 range before the fill ('fut re-enters range')
      stop/target/exit/cost as the base rule; max 1 trade per day (DONE after it)."""
    trades, why = [], {"no breakout": 0, "option below MA9/prev high": 0, "OI falling": 0,
                       "re-entered range": 0, "trigger not hit": 0, "no option data": 0}
    for day, g in day_groups(fut):
        k = pick_strikes(day, float(g["open"].iat[0]), opts)
        done, saw = False, False
        for i in range(RANGE_N, len(g) - 1):
            tm = g["tm"].iat[i]
            if tm < session_start:
                continue
            if tm > LAST_SIGNAL or done:
                break
            hi, lo = g["high"].iloc[i - RANGE_N:i].max(), g["low"].iloc[i - RANGE_N:i].min()
            c = g["close"].iat[i]
            side = "CE" if c > hi else "PE" if c < lo else None
            if side is None:
                continue
            saw = True
            if k[side] is None or (day, k[side], side) not in opts:
                why["no option data"] += 1; continue
            o = opts[(day, k[side], side)]
            sdt = g["dt"].iat[i]
            if sdt not in o.index:
                why["no option data"] += 1; continue
            s = o.index.get_loc(sdt)
            if s < MA_N:
                why["no option data"] += 1; continue
            oc = float(o["close"].iat[s])
            if not (oc > o["close"].iloc[s - MA_N + 1:s + 1].mean() and oc > float(o["high"].iat[s - 1])):
                why["option below MA9/prev high"] += 1; continue
            if np.isfinite(o["oi"].iat[s]) and np.isfinite(o["oi"].iat[s - 1]) and o["oi"].iat[s] < o["oi"].iat[s - 1]:
                why["OI falling"] += 1; continue
            trig = float(o["high"].iat[s]) + 1
            filled, reentered = None, False
            for j in range(i + 1, min(i + 1 + ENGINE_FILL_BARS, len(g))):
                bdt = g["dt"].iat[j]
                if bdt in o.index:
                    b = o.loc[bdt]
                    if float(b["high"]) >= trig:
                        filled = (bdt, max(float(b["open"]), trig))
                        break
                if lo <= g["close"].iat[j] <= hi:       # this candle's close is known only after it
                    reentered = True
                    break
            if filled is None:
                why["re-entered range" if reentered else "trigger not hit"] += 1
                continue
            t = simulate(o, *filled)
            if t is None:
                why["no option data"] += 1; continue
            assert t["entry_dt"] > sdt
            trades.append({"date": day, "side": side, "strike": k[side], "signal_dt": sdt, **t})
            done = True
        if not saw:
            why["no breakout"] += 1
    return pd.DataFrame(trades), why


def run_random(fut, opts, session_start, rng) -> pd.DataFrame:
    """Same days, same option/stop/target/exit rules — random signal candle and random side."""
    trades = []
    for day, g in day_groups(fut):
        k = pick_strikes(day, float(g["open"].iat[0]), opts)
        idx = [i for i in range(RANGE_N, len(g) - 1) if session_start <= g["tm"].iat[i] <= LAST_SIGNAL]
        if not idx:
            continue
        i, side = rng.choice(idx), rng.choice(["CE", "PE"])
        if k[side] is None or (day, k[side], side) not in opts:
            continue
        t = simulate(opts[(day, k[side], side)], g["dt"].iat[i + 1])
        if t is not None:
            trades.append(t)
    return pd.DataFrame(trades)


# ─────────────────────────────── report ───────────────────────────────

def stats(t: pd.DataFrame, n_days: int) -> dict:
    if t.empty:
        return {"trades": 0}
    p = t["pnl_pts"]
    eq = p.cumsum()
    win, loss = p[p > 0], p[p <= 0]
    return {"trades": len(t), "win %": round(len(win) / len(p) * 100, 1),
            "avg win pts": round(win.mean(), 2) if len(win) else 0.0,
            "avg loss pts": round(loss.mean(), 2) if len(loss) else 0.0,
            "expectancy pts": round(p.mean(), 2), "total pts": round(p.sum(), 1),
            "max DD pts": round((eq - eq.cummax().clip(lower=0)).min(), 1),
            "trades/day": round(len(t) / max(n_days, 1), 2)}


def bucket(ts) -> str:
    h = ts.hour
    return "17-19" if 17 <= h < 19 else "19-21" if 19 <= h < 21 else "21-23" if 21 <= h < 23 else "before 17"


LOOKAHEAD_CHECKS = """LOOKAHEAD-BIAS CHECKLIST
  [handled] Range uses the 12 candles BEFORE the signal candle; the signal uses that candle's CLOSE.
  [handled] Entry is the NEXT candle's OPEN (asserted: entry time > signal time).
  [handled] MA9 and swing low use only option candles that closed before the entry candle; a swing low
            counts only once 2 later candles confirm it (an unconfirmed pivot would peek ahead).
  [handled] Strike choice uses the day's first futures open, not a later price or the day's close.
  [handled] Same-candle stop+target -> stop; candles opening through a level fill at the open (gap).
  [handled] No option print on the entry candle -> trade skipped (no fill at a later, known price).
  [RISK] 5m OHLC cannot tell the order of high/low inside a candle beyond the stop-first rule.
  [RISK] Candle prices are last trades, not bid/ask; MCX crude option spreads can exceed 1.5 pts.
  [RISK] Strikes re-picked daily need candles for EVERY strike you might pick; if the CSV only holds
         strikes known in hindsight (e.g. 7700/7750 chosen today), early days are biased -> download a
         strike ladder around each day's price.
  [RISK] 60 days ~ at most 60 trades: one regime, no out-of-sample half. Treat any result as a hint."""


def section(name, t, why, n_days, lot, rnd):
    print(f"\n=== {name} ===")
    print("Signals not taken / days:", why)
    if t.empty:
        print("No trades."); return t
    s = stats(t, n_days)
    print(pd.Series(s).to_string())
    print(f"  expectancy Rs/trade/lot: {s['expectancy pts'] * lot:,.0f}")
    t["bucket"] = t["entry_dt"].map(bucket)
    t["weekday"] = t["entry_dt"].dt.day_name()
    print("BY TIME BUCKET (entry time)")
    print(pd.DataFrame({b: stats(g, n_days) for b, g in t.groupby("bucket")}).T.to_string())
    print("BY WEEKDAY")
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    wk = {d: stats(g, n_days) for d, g in t.groupby("weekday")}
    print(pd.DataFrame({d: wk[d] for d in order if d in wk}).T.to_string())
    print("Exit reasons:", t["exit_reason"].value_counts().to_dict(), "| stop rule:", t["stop_rule"].value_counts().to_dict())
    if len(rnd):
        pct = (rnd < s["expectancy pts"]).mean() * 100
        print(f"vs RANDOM: beats {pct:.0f}% of random runs -> "
              + ("ABOVE the 95th percentile" if pct >= 95 else "NOT distinguishable from random"))
    t["equity_pts"] = t["pnl_pts"].cumsum()
    t["equity_rs"] = t["equity_pts"] * lot
    return t


def report(fut, opts, session_start, seeds, lot, out: Path):
    n_days = fut["date"].nunique()
    print(f"\nCRUDE OPTION 10-pt SCALP | {n_days} days {fut['date'].min():%d %b}-{fut['date'].max():%d %b %Y} | "
          f"signals from {session_start} | cost {COST} pts | Rs = pts x {lot:g}")
    rng = np.random.default_rng(42)
    rnd = []
    for _ in range(seeds):
        r = run_random(fut, opts, session_start, rng)
        if len(r):
            rnd.append(r["pnl_pts"].mean())
    rnd = np.array(rnd)
    if len(rnd):
        print(f"RANDOM-ENTRY BASELINE ({len(rnd)} runs: random candle + random CE/PE, same stop/target/exit/cost): "
              f"expectancy pts mean {rnd.mean():.2f} | 5th pct {np.percentile(rnd, 5):.2f} | 95th pct {np.percentile(rnd, 95):.2f}")
    out.mkdir(parents=True, exist_ok=True)
    curves = {}
    for name, fn, fname in (("A. BASE rule (breakout, buy next open)", run_rule, "base"),
                            ("B. ENGINE rule (MA9/prev-high, OI, trigger+1, re-entry cancel)", run_engine, "engine")):
        t, why = fn(fut, opts, session_start)
        t = section(name, t, why, n_days, lot, rnd)
        if not t.empty:
            t.to_csv(out / f"crude_option_scalp_{fname}_trades.csv", index=False)
            curves[name] = t
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        if curves:
            fig, ax = plt.subplots(figsize=(9, 4))
            for name, t in curves.items():
                ax.plot(t["entry_dt"], t["equity_rs"], marker=".", label=name.split(" (")[0])
            ax.axhline(0, color="grey", lw=0.8); ax.legend()
            ax.set_title("Crude option 10-pt scalp: equity (Rs, 1 lot, after costs)"); ax.set_ylabel("Rs")
            fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(out / "crude_option_scalp_equity.png", dpi=110)
    except ImportError:
        pass
    print(f"\nSaved trades + equity curve in {out}")
    print("\n" + LOOKAHEAD_CHECKS)


# ─────────────────────────────── demo data ───────────────────────────────

def demo_data(days: int = 60, seed: int = 7):
    """Random-walk futures + Black-Scholes-ish option candles. Only to check the code runs — no edge inside."""
    from scipy.stats import norm
    rng = np.random.default_rng(seed)
    fut_rows, opt_rows = [], []
    px = 7700.0
    for day in pd.bdate_range("2026-09-01", periods=days):
        times = pd.date_range(day + pd.Timedelta(hours=9), day + pd.Timedelta(hours=23), freq="5min", inclusive="left")
        path = px + np.cumsum(rng.normal(0, 6, len(times) + 1))
        strikes = [round(px / 50) * 50 + 50 * j for j in range(-3, 4)]
        for n, ts in enumerate(times):
            o, c = path[n], path[n + 1]
            h, l = max(o, c) + abs(rng.normal(0, 3)), min(o, c) - abs(rng.normal(0, 3))
            fut_rows.append({"datetime": ts, "open": o, "high": h, "low": l, "close": c})
            tt = max((len(times) - n) / len(times) * 10 / 252, 1e-4)
            for k in strikes:
                for typ in ("CE", "PE"):
                    def prem(s):
                        d1 = (np.log(s / k) + 0.5 * 0.35 ** 2 * tt) / (0.35 * np.sqrt(tt))
                        d2 = d1 - 0.35 * np.sqrt(tt)
                        cval = s * norm.cdf(d1) - k * norm.cdf(d2)
                        return cval if typ == "CE" else cval - s + k
                    po, pc, ph, pl = prem(o), prem(c), prem(h), prem(l)
                    opt_rows.append({"datetime": ts, "strike": k, "type": typ, "open": po, "close": pc,
                                     "high": max(po, pc, ph, pl), "low": min(po, pc, ph, pl)})
        px = path[-1]
    return pd.DataFrame(fut_rows), pd.DataFrame(opt_rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fut"); ap.add_argument("--opt")
    ap.add_argument("--demo", action="store_true", help="run on synthetic data (checks the code, no edge)")
    ap.add_argument("--session-start", default="17:00")
    ap.add_argument("--from-date", help="ignore days before this (e.g. when the option month became liquid)")
    ap.add_argument("--seeds", type=int, default=500)
    ap.add_argument("--lot", type=float, default=100)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "data" / "backtests" / "crude_option_scalp"))
    a = ap.parse_args()
    if a.demo:
        f, o = demo_data()
        fut, opts = load_fut(f), load_opt(o)
    elif a.fut and a.opt:
        fut, opts = load_fut(a.fut), load_opt(a.opt)
    else:
        ap.error("give --fut and --opt CSVs, or --demo")
    if a.from_date:
        fut = fut[fut["date"] >= pd.Timestamp(a.from_date)].reset_index(drop=True)
    report(fut, opts, a.session_start, a.seeds, a.lot, Path(a.out))


if __name__ == "__main__":
    main()
