"""WATCH-LIST paper forward test (started 14 Dec 2026, review ~Mar 2027). NO real orders.

Every setup here passed only part of the validation protocol. Rules are imported from / copied verbatim from the
backtest labs, and trades are simulated after the close on real Angel One candles (next-bar fills, same costs):

  KAZI     Rashed Kazi first-15m momentum (trading/research/upsurge2_lab.py): 50 NIFTY stocks, 5m. First 15-min candle
           close >= +3% vs prev close -> buy on break of its high during 09:30-09:44 (fill max(high, bar open)),
           SL = its low, exit on 5m close below 9-EMA (next open) or 15:10. Mirror short for <= -3%. Cost 0.10%.
  CPR      NIFTY narrow-CPR breakout (youtube_nifty_ideas_lab.py, CPR width < 0.2%): first 5m close above TC / below BC
           before 14:30, fill next 1m open, stop = other CPR edge, target 2R, else exit at close. Option P&L
           0.5 x spot - 2.3 pts, x65.
  WEIN     Weinstein Stage-2 weekly breakout on Nifty 500 (book_strategies_stocks_lab.py), Fridays only: list of new
           signals (buy next week's first open), open positions exit at next open after weekly close < 30w SMA.
  CRUDE    CRUDEOILM day direction (watch, 15 looks): sign(17:45 price - 09:00 open) held 17:45 -> 23:00 close,
           evaluated the next weekday for the previous MCX session. Cost 0.06%.

Runs Mon-Fri 16:20 (after DailySignals refreshes data/stock_daily_n500). Logs: data/paper_trades/watchlist_*.csv.
Telegram: one summary when anything happened. Kill rules: KAZI/CPR after 25 trades avg <= 0 -> STOP; WEIN after
20 closed trades avg <= 0; CRUDE after 40 sessions avg <= 0.

    python trading/execution/watchlist_paper.py [--telegram] [--dry] [--date YYYY-MM-DD] [--only KAZI,CPR,WEIN,CRUDE]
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

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "trading" / "research"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

DIR = ROOT / "data" / "paper_trades"
T = lambda s: pd.Timestamp(s).time()
STOCKS = sorted(p.stem for p in (ROOT / "data" / "stock_5m").glob("*.csv"))


def candles(client, exch, token, interval, start, end) -> pd.DataFrame:
    res = {}
    for attempt in range(5):
        res = client.get_candle_data(exch, token, interval, start.strftime("%Y-%m-%d %H:%M"), end.strftime("%Y-%m-%d %H:%M"))
        if res.get("data"):
            break
        time.sleep(4 * (attempt + 1))
    time.sleep(0.6)
    d = pd.DataFrame(res.get("data") or [], columns=["datetime", "open", "high", "low", "close", "volume"])
    if d.empty:
        return d
    d["dt"] = pd.to_datetime(d["datetime"].astype(str).str[:19])
    return d.drop_duplicates("dt").sort_values("dt").set_index("dt")[["open", "high", "low", "close", "volume"]].astype(float)


def append(name: str, rows: list[dict], day: pd.Timestamp, dry: bool, key="date") -> pd.DataFrame:
    f = DIR / f"watchlist_{name}.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    if not old.empty and key in old.columns:
        old = old[old[key] != str(day.date())]
    log = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    if not dry:
        DIR.mkdir(parents=True, exist_ok=True)
        log.to_csv(f, index=False)
    return log


def status(log: pd.DataFrame, col: str, kill_n: int, unit: str) -> str:
    if log.empty or col not in log.columns:
        return "ఇంకా trades లేవు"
    x = log[col].dropna()
    if x.empty:
        return "ఇంకా trades లేవు"
    st = ("STOP (kill rule)" if x.mean() <= 0 else "కొనసాగు") if len(x) >= kill_n else f"{len(x)}/{kill_n}"
    return f"{len(x)} trades, సగటు {x.mean():+.2f}{unit}, win {100*(x > 0).mean():.0f}% | {st}"


# ----------------------------------------------------------------------------------------------- KAZI
def kazi(client, day, tok):
    from upsurge2_lab import kazi as kazi_sig, sim, ema
    rows = []
    for sym in STOCKS:
        token = tok(sym)
        if not token:
            continue
        d = candles(client, "NSE", token, "FIVE_MINUTE", day - timedelta(days=7), day + timedelta(hours=15, minutes=30))
        if d.empty or (d.index.normalize() == day).sum() < 70:
            continue
        d = d[(d.index.time >= T("09:15")) & (d.index.time < T("15:30"))]
        o, h, l, c, v = (d[k].values for k in ("open", "high", "low", "close", "volume"))
        S = dict(dt=d.index, o=o, h=h, l=l, c=c, day=d.index.normalize().values, tm=np.array(d.index.time),
                 e9=ema(c, 9), n=len(o))
        dc = pd.Series(c).groupby(S["day"]).last()
        prevclose = dict(zip(dc.index[1:], dc.values[:-1]))
        for j, side, sl, _, trig in kazi_sig(S, prevclose):
            if S["day"][j] != np.datetime64(day):
                continue
            e = max(trig, o[j]) if side == 1 else min(trig, o[j])
            if side * (e - sl) <= 0:
                continue
            r = sim(S, j, side, e, sl, None, trail=True)
            rows.append(dict(date=str(day.date()), sym=sym, side="BUY" if side == 1 else "SELL",
                             entry_time=S["dt"][j].strftime("%H:%M"), entry=round(float(e), 2), sl=round(float(sl), 2),
                             ret_pct=round(100 * r, 3), rs_per_lakh=int(round(1e5 * r))))
    return rows


# ----------------------------------------------------------------------------------------------- CPR
def cpr(client, day):
    from youtube_nifty_ideas_lab import gen_cpr, sim, DELTA, COST, LOT
    d = candles(client, "NSE", "99926000", "ONE_MINUTE", day - timedelta(days=6), day + timedelta(hours=15, minutes=30))
    if d.empty:
        return None
    d = d[(d.index.time >= T("09:15")) & (d.index.time <= T("15:29"))]
    days = sorted(set(d.index.normalize()))
    if day not in days or days.index(day) == 0:
        return None
    g = d[d.index.normalize() == day]
    if len(g) < 300:
        return None
    pv = d[d.index.normalize() == days[days.index(day) - 1]]
    pl = (pv.high.max(), pv.low.min(), pv.close.iloc[-1])
    D = dict(m=(g.index.hour * 60 + g.index.minute).to_numpy(), o=g.open.to_numpy(float), h=g.high.to_numpy(float),
             l=g.low.to_numpy(float), c=g.close.to_numpy(float), dt=g.index.to_numpy())
    pp = sum(pl) / 3; bc = (pl[0] + pl[1]) / 2; tc = 2 * pp - bc
    width = abs(tc - bc) / pp * 100
    rows = []
    for s in gen_cpr(day, D, pl, True):
        if s["S"] <= 0:
            continue
        r = sim(D, s["i0"], s["sg"], s["S"], s["T"], s["exit"])
        if r is None:
            continue
        pnl, ix, why = r
        opt = DELTA * pnl - COST
        rows.append(dict(date=str(day.date()), side="CE" if s["sg"] == 1 else "PE", cpr_width_pct=round(width, 3),
                         entry_time=str(D["dt"][s["i0"]])[11:16], entry=round(float(D["o"][s["i0"]]), 2),
                         exit=why, spot_pts=round(float(pnl), 2), rs_lot=int(round(LOT * opt))))
    return rows, width


# ----------------------------------------------------------------------------------------------- WEINSTEIN
def weinstein(day):
    """Signals on the week ending `day` (Friday) from data/stock_daily_n500 (refreshed daily by DailySignals)."""
    syms, frames = [], []
    for f in sorted((ROOT / "data" / "stock_daily_n500").glob("*.csv")):
        x = pd.read_csv(f, usecols=["datetime", "open", "high", "low", "close", "volume"])
        x["dt"] = pd.to_datetime(x.datetime.str[:10])
        x = x[x.dt >= day - pd.Timedelta(days=500)].set_index("dt")
        if len(x) < 200 or x.index[-1] != day:
            continue
        syms.append(f.stem); frames.append(x)
    if not frames:
        return None
    rows = []
    for sym, x in zip(syms, frames):
        wk = x.index.to_period("W-FRI")
        Cw, Hw, Vw = x.close.groupby(wk).last(), x.high.groupby(wk).max(), x.volume.groupby(wk).sum()
        ma = Cw.rolling(30).mean(); res = Hw.shift(1).rolling(10).max()
        sig = ((Cw > res) & (Cw > ma) & (ma > ma.shift(1)) & ((ma.shift(1) / ma.shift(11) - 1).abs() < 0.05)
               & (Vw >= 2 * Vw.shift(1).rolling(10).mean()) & (Cw.shift(1) <= res))
        rows.append(dict(sym=sym, close=float(Cw.iloc[-1]), ma30=float(ma.iloc[-1]), signal=bool(sig.iloc[-1])))
    return pd.DataFrame(rows)


def weinstein_update(day, dry):
    """Maintain open positions in watchlist_wein_state.json; fills at next session open are filled on the next run."""
    w = weinstein(day)
    if w is None:
        return None
    stf = DIR / "watchlist_wein_state.json"
    st = json.loads(stf.read_text(encoding="utf-8")) if stf.exists() else {"open": {}, "pending_buy": [], "pending_exit": []}
    new = sorted(w[w.signal].sym)
    exits = [s for s in st["open"] if not w[(w.sym == s) & (w.close < w.ma30)].empty]
    st["pending_buy"] = [s for s in new if s not in st["open"]]
    st["pending_exit"] = exits
    st["week"] = str(day.date())
    if not dry:
        stf.write_text(json.dumps(st, indent=1), encoding="utf-8")
    return new, exits, st


def weinstein_fill(day, dry):
    """On the first session of a week: fill pending buys/exits at today's open from stock_daily_n500."""
    stf = DIR / "watchlist_wein_state.json"
    if not stf.exists():
        return []
    st = json.loads(stf.read_text(encoding="utf-8"))
    if not st.get("pending_buy") and not st.get("pending_exit"):
        return []
    done = []
    def op(sym):
        f = ROOT / "data" / "stock_daily_n500" / f"{sym}.csv"
        x = pd.read_csv(f); x["d"] = x.datetime.str[:10]; y = x[x.d == str(day.date())]
        return float(y.open.iloc[0]) if len(y) else None
    for s in list(st.get("pending_exit", [])):
        px = op(s)
        if px is None or s not in st["open"]:
            continue
        e = st["open"].pop(s); r = px / e["entry"] - 1 - 0.003
        done.append(dict(date=str(day.date()), sym=s, entry_date=e["date"], entry=e["entry"], exit=px, ret_pct=round(100 * r, 2)))
        st["pending_exit"].remove(s)
    for s in list(st.get("pending_buy", [])):
        px = op(s)
        if px is None:
            continue
        st["open"][s] = dict(date=str(day.date()), entry=px); st["pending_buy"].remove(s)
    if not dry:
        stf.write_text(json.dumps(st, indent=1), encoding="utf-8")
    return done


# ----------------------------------------------------------------------------------------------- CRUDE
def crude(client, day):
    """Evaluate the previous weekday's MCX session."""
    prev = day - pd.offsets.BDay(1)
    scrips = json.loads((ROOT / "scrip_master.json").read_text(encoding="utf-8"))
    fut = []
    for x in scrips:
        if x.get("exch_seg") == "MCX" and x.get("instrumenttype") == "FUTCOM" and x.get("name") == "CRUDEOILM":
            e = datetime.strptime(x["expiry"], "%d%b%Y")
            if e.date() > (prev + timedelta(days=3)).date():
                fut.append((e, x["token"]))
    if not fut:
        return None
    token = sorted(fut)[0][1]
    d = candles(client, "MCX", token, "FIFTEEN_MINUTE", prev + timedelta(hours=9), prev + timedelta(hours=23, minutes=30))
    if d.empty or d.index.normalize()[0] != prev:
        return None
    try:
        o9 = d.at[prev + timedelta(hours=9), "open"]; p1745 = d.at[prev + timedelta(hours=17, minutes=45), "open"]
        c23 = d.at[prev + timedelta(hours=22, minutes=45), "close"]
    except KeyError:
        return None
    side = 1 if p1745 > o9 else -1
    r = side * (c23 / p1745 - 1) - 0.0006
    return dict(date=str(prev.date()), side="LONG" if side == 1 else "SHORT", open_0900=o9, px_1745=p1745,
                close_2300=c23, ret_pct=round(100 * r, 3))


# ----------------------------------------------------------------------------------------------- GOLDM ORB + 7-agent
def front_fut(name, after):
    scrips = json.loads((ROOT / "scrip_master.json").read_text(encoding="utf-8"))
    fut = sorted((datetime.strptime(x["expiry"], "%d%b%Y"), x["token"]) for x in scrips
                 if x.get("exch_seg") == "MCX" and x.get("instrumenttype") == "FUTCOM" and x.get("name") == name
                 and datetime.strptime(x["expiry"], "%d%b%Y").date() > (after + timedelta(days=3)).date())
    return fut[0][1] if fut else None


def goldm_orb(client, day):
    """backtest_7agent_ict_mcx.py ORB Breakout, 7-AGENT mode, MCX market (range 09:00-14:00, entries 14:00-22:30,
    EOD 23:15), 15m candles, 1 lot GOLDM (Rs 10/pt, slippage+costs as in the backtest). Previous MCX session."""
    import backtest_7agent_ict_mcx as A
    prev = day - pd.offsets.BDay(1)
    token = front_fut("GOLDM", prev)
    if not token:
        return None
    d = candles(client, "MCX", token, "FIFTEEN_MINUTE", prev - timedelta(days=45), prev + timedelta(hours=23, minutes=59))
    if d.empty or (d.index.normalize() == prev).sum() < 40:
        return None
    df = d.reset_index().rename(columns={"dt": "datetime"})
    df = A.add_indicators(df.sort_values("datetime").reset_index(drop=True), A.MCX)
    tr = A.simulate(df, A.strat_orb_breakout(df, A.MCX), A.MCX, A.INSTRUMENTS["GOLDM"], "ORB Breakout", True, __import__("collections").defaultdict(int))
    rows = []
    for t in tr:
        if pd.Timestamp(t.entry_time).normalize() != prev:
            continue
        rows.append(dict(date=str(prev.date()), side=t.side, entry_time=str(t.entry_time)[11:16], exit_time=str(t.exit_time)[11:16],
                         entry=t.entry_price, exit=t.exit_price, exit_reason=t.exit_reason, r=t.r_multiple, rs_lot=round(t.net_rs)))
    return prev, rows


# ----------------------------------------------------------------------------------------------- crude option scalp (engine)
def crude_scalp(client, day):
    """crude_option_scalp_lab.run_engine (variant B), session 17:00-22:45, CRUDEOIL options, Rs 100/pt.
    Fetches the previous session's futures + the 2 strikes picked from the first futures open; raw candles are
    saved under data/paper_trades/crude_opt_raw/ so the dataset keeps growing for a later re-test."""
    import crude_option_scalp_lab as C
    from download_crude_options import with_oi
    prev = day - pd.offsets.BDay(1)
    scr = json.loads((ROOT / "scrip_master.json").read_text(encoding="utf-8"))
    cr = [x for x in scr if x.get("exch_seg") == "MCX" and x.get("name") == "CRUDEOIL"]
    opts = pd.DataFrame([x for x in cr if x["instrumenttype"] == "OPTFUT"])
    opts["exp"] = pd.to_datetime(opts["expiry"], format="%d%b%Y"); opts["strike"] = opts["strike"].astype(float) / 100
    opts["type"] = opts["symbol"].str[-2:]
    exp = opts["exp"][opts["exp"] > prev].min()
    futs = sorted((pd.to_datetime(x["expiry"], format="%d%b%Y"), x["token"]) for x in cr if x["instrumenttype"] == "FUTCOM")
    ftok = next(t for e, t in futs if e >= exp)
    s, e = prev + timedelta(hours=9), prev + timedelta(hours=23, minutes=30)
    f = with_oi(client, ftok, s, e)
    if f.empty:
        return None
    fut = C.load_fut(f)
    fut = fut[fut["date"] == prev].reset_index(drop=True)
    if len(fut) < 100:
        return None
    o0 = float(fut["open"].iat[0]); lad = opts[opts["exp"] == exp]
    ce = lad[(lad.type == "CE") & (lad.strike >= o0)].sort_values("strike").head(1)
    pe = lad[(lad.type == "PE") & (lad.strike <= o0)].sort_values("strike").tail(1)
    rows = []
    for r in pd.concat([ce, pe]).itertuples():
        x = with_oi(client, r.token, s, e)
        if not x.empty:
            x.insert(1, "strike", r.strike); x.insert(2, "type", r.type); rows.append(x)
    if not rows:
        return None
    o = pd.concat(rows, ignore_index=True)
    raw = DIR / "crude_opt_raw"; raw.mkdir(parents=True, exist_ok=True)
    f.to_csv(raw / f"fut_{prev.date()}.csv", index=False); o.to_csv(raw / f"opt_{prev.date()}.csv", index=False)
    t, why = C.run_engine(fut, C.load_opt(o), "17:00")
    out = []
    for x in t.to_dict("records"):
        out.append(dict(date=str(prev.date()), side=x["side"], strike=x["strike"], signal=str(x["signal_dt"])[11:16],
                        **{k: (str(v)[11:16] if "dt" in k else v) for k, v in x.items() if k not in ("date", "side", "strike", "signal_dt")}))
    return prev, out, why


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--telegram", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--date")
    ap.add_argument("--only", default="KAZI,CPR,WEIN,CRUDE,GOLDM,SCALP")
    a = ap.parse_args()
    day = pd.Timestamp(a.date) if a.date else pd.Timestamp(datetime.now().date())
    only = set(a.only.upper().split(","))
    if day.weekday() >= 5:
        print("weekend"); return
    from trading.execution.daily_scanner import _create_api_client, _get_token
    client = _create_api_client()
    if not client:
        sys.exit("Angel One login failed")
    msg, activity = [f"📒 Watch-list paper test ({day.date()}) — real orders కాదు"], False

    if "KAZI" in only:
        rows = kazi(client, day, _get_token)
        log = append("kazi", rows, day, a.dry)
        for r in rows:
            msg.append(f"Kazi {r['side']} {r['sym']} {r['entry_time']} @ {r['entry']}: {r['ret_pct']:+.2f}% (₹{r['rs_per_lakh']:+,}/₹1L)")
        msg.append("Kazi: " + status(log, "ret_pct", 25, "%")); activity |= bool(rows)
        print("KAZI", rows)
    if "CPR" in only:
        res = cpr(client, day)
        if res is not None:
            rows, width = res
            log = append("cpr", rows, day, a.dry)
            for r in rows:
                msg.append(f"CPR {r['side']} {r['entry_time']}: {r['spot_pts']:+.1f} pts ({r['exit']}) → ₹{r['rs_lot']:+,}/lot")
            msg.append(f"CPR (ఈ రోజు width {width:.2f}%{' narrow' if width < 0.2 else ''}): " + status(log, "rs_lot", 25, " ₹/lot"))
            activity |= bool(rows)
            print("CPR", width, rows)
    if "WEIN" in only:
        fills = weinstein_fill(day, a.dry)
        if fills:
            log = append("wein", fills, day, a.dry)
            for r in fills:
                msg.append(f"Weinstein EXIT {r['sym']}: {r['ret_pct']:+.2f}%")
            activity = True
        if day.weekday() == 4:
            res = weinstein_update(day, a.dry)
            if res is not None:
                new, exits, st = res
                msg.append(f"Weinstein వారం: కొత్త signals {len(new)} {', '.join(new[:15])} | exit signals {', '.join(exits) or '-'} | open {len(st['open'])}")
                activity |= bool(new or exits)
                print("WEIN", new, exits)
        f = DIR / "watchlist_wein.csv"
        msg.append("Weinstein: " + status(pd.read_csv(f) if f.exists() else pd.DataFrame(), "ret_pct", 20, "%"))
    if "CRUDE" in only:
        r = crude(client, day)
        if r is not None:
            log = append("crude", [r], pd.Timestamp(r["date"]), a.dry)
            msg.append(f"Crude {r['date']} {r['side']} 17:45→23:00: {r['ret_pct']:+.2f}% | " + status(log, "ret_pct", 40, "%"))
            activity = True
            print("CRUDE", r)
    if "GOLDM" in only:
        res = goldm_orb(client, day)
        if res is not None:
            prev, rows = res
            log = append("goldm_orb", rows, prev, a.dry)
            for r in rows:
                msg.append(f"GOLDM ORB {r['date']} {r['side']} {r['entry_time']}→{r['exit_time']} ({r['exit_reason']}): ₹{r['rs_lot']:+,}/lot")
            msg.append("GOLDM ORB: " + status(log, "rs_lot", 25, " ₹/lot")); activity |= bool(rows)
            print("GOLDM", rows)
    if "SCALP" in only:
        res = crude_scalp(client, day)
        if res is not None:
            prev, rows, why = res
            log = append("crude_scalp", rows, prev, a.dry)
            for r in rows:
                msg.append(f"Crude option scalp {r['date']} {r['side']} {r['strike']:.0f}: {r['pnl_pts']:+.1f} pts")
            msg.append("Crude scalp: " + status(log, "pnl_pts", 25, " pts")); activity |= bool(rows)
            print("SCALP", rows, why)
    print("\n".join(msg))
    if activity and a.telegram and not a.dry:
        from trading.execution.telegram_notifier import send_telegram_message
        send_telegram_message("\n".join(msg))


if __name__ == "__main__":
    main()
