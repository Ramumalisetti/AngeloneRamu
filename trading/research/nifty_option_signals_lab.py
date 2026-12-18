"""Backtest two intraday NIFTY option-buying signals on 1-minute data.

Signal A - opening momentum, evaluated once on the close of the 09:25 candle.
Signal B - breakout of the opening range at a new day high/low, 10:30-14:00.
Rules are copied from the user's spec (Dec 2026, patterned on a Telegram advisor's calls).

Data: data/index_1m/NIFTY_1m.csv and INDIAVIX_1m.csv (download_index_1m.py).
Option prices are MODELLED with Black-Scholes (r = 6.5%); no historical option candles exist
for expired NIFTY weeklies on Angel One. Two IV modes:
  vix - IV = India VIX at that minute (the spec's rule)
  cal - VIX x a multiplier that rises toward expiry, fitted to real NIFTY quotes recorded on
        7-8 Dec 2026 (VIX-priced 1-OTM options were ~1/4 of the real price on expiry day)

Look-ahead rules: a signal uses only closed candles; the limit order can fill from the next
candle; stops and targets are checked only on candles that start after the fill / after the stop
was moved; if a stop and a target fall inside one candle, the stop is assumed first.

Usage:
  python trading/research/nifty_option_signals_lab.py
Output: data/backtests/nifty_option_signals/
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA = PROJECT_ROOT / "data" / "index_1m"
OUT = PROJECT_ROOT / "data" / "backtests" / "nifty_option_signals"

LOT = 65
COST_PER_LOT = 60.0
R = 0.065
TUESDAY_FROM = date(2025, 9, 1)          # NIFTY weekly expiry moved Thursday -> Tuesday
ADVISOR_WINDOW = (date(2026, 11, 11), date(2026, 12, 8))


@dataclass(frozen=True)
class Cfg:
    a_time: str = "09:25"
    move: float = 0.0010
    sl: float = 0.22
    t1: float = 0.20
    t2: float = 0.40
    t3: float = 0.70
    strike_off: int = 1            # 0 = ATM, 1 = 1 strike OTM, 2 = 2 strikes OTM
    bounce_ban: bool = True
    ema_filter: bool = True
    iv_mode: str = "vix"
    use_a: bool = True
    use_b: bool = True
    day_loss_limit: float = -4000.0


# ----------------------------------------------------------------------------- data
def load() -> dict[date, dict]:
    n = pd.read_csv(DATA / "NIFTY_1m.csv")
    v = pd.read_csv(DATA / "INDIAVIX_1m.csv")
    for d in (n, v):
        d["ts"] = pd.to_datetime(d["datetime"].str[:19])
    v = v.set_index("ts")["close"]
    n = n.sort_values("ts")
    n["vix"] = v.reindex(n["ts"]).ffill().bfill().values
    days = {}
    for day, g in n.groupby(n["ts"].dt.date):
        if len(g) < 300 or g["ts"].iloc[0].strftime("%H:%M") != "09:15":
            continue                                     # muhurat / broken sessions
        mins = (g["ts"].dt.hour * 60 + g["ts"].dt.minute).to_numpy()
        days[day] = dict(ts=g["ts"].to_numpy(), m=mins, o=g["open"].to_numpy(float),
                         h=g["high"].to_numpy(float), l=g["low"].to_numpy(float),
                         c=g["close"].to_numpy(float), vix=g["vix"].to_numpy(float))
    return days


def expiry_map(trading_days: list[date]) -> dict[date, date]:
    """Nearest weekly expiry in force for each trading day (holiday -> previous trading day)."""
    tset = set(trading_days)
    last = trading_days[-1]
    nominal, d = [], trading_days[0]
    while d <= last + timedelta(days=14):
        wd = 1 if d >= TUESDAY_FROM else 3
        if d.weekday() == wd:
            nominal.append(d)
        d += timedelta(days=1)
    adjusted = []
    for e in nominal:
        x = e
        while x <= last and x not in tset:        # exchange holiday -> previous trading day
            x -= timedelta(days=1)
        adjusted.append(x)
    adjusted = sorted(set(adjusted))
    out = {}
    for td in trading_days:
        out[td] = next(e for e in adjusted if e >= td)
    return out


# ----------------------------------------------------------------------------- pricing
def iv_mult(hours_left: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vix":
        return np.ones_like(hours_left)
    # fitted to 7-8 Dec 2026 real quotes (1-2 strikes OTM, nearest expiry):
    # >6.5h ~1.07x VIX, 3-6.5h ~1.67x, 1-3h ~1.77x, <1h ~1.9x
    return np.interp(hours_left, [0.0, 1.0, 3.0, 6.5, 7.5, 1000.0], [1.9, 1.85, 1.75, 1.65, 1.07, 1.05])


def bs(S, K, T, sig, cp):
    S = np.asarray(S, float)
    T = np.maximum(T, 1e-7)
    sq = sig * np.sqrt(T)
    d1 = (np.log(S / K) + (R + 0.5 * sig * sig) * T) / sq
    d2 = d1 - sq
    if cp == "CE":
        return S * ndtr(d1) - K * np.exp(-R * T) * ndtr(d2)
    return K * np.exp(-R * T) * ndtr(-d2) - S * ndtr(-d1)


def option_bars(D, K, cp, expiry: date, cfg: Cfg):
    """Modelled option O/H/L/C for every minute of the day."""
    exp_ts = np.datetime64(datetime.combine(expiry, datetime.min.time()) + timedelta(hours=15, minutes=30))
    secs = (exp_ts - D["ts"]).astype("timedelta64[s]").astype(float)
    T = np.maximum(secs, 60.0) / (365 * 86400)
    sig = D["vix"] / 100 * iv_mult(secs / 3600, cfg.iv_mode)
    po, pc = bs(D["o"], K, T, sig, cp), bs(D["c"], K, T, sig, cp)
    ph, pl = bs(D["h"], K, T, sig, cp), bs(D["l"], K, T, sig, cp)
    if cp == "PE":
        ph, pl = pl, ph
    return po, ph, pl, pc


def strike_for(spot, cp, off):
    if off == 0:
        return round(spot / 50) * 50
    gap = 50 * off
    return float(np.ceil((spot + gap) / 50) * 50) if cp == "CE" else float(np.floor((spot - gap) / 50) * 50)


def ema(x, n):
    a, out = 2 / (n + 1), np.empty_like(x)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def hhmm(m):
    return f"{m // 60:02d}:{m % 60:02d}"


# ----------------------------------------------------------------------------- trade
def simulate(D, i, cp, lots, expiry, cfg: Cfg, signal, fill_cutoff_min):
    """Place the limit at the close of candle i; manage until exit. Returns (trade dict, last idx)."""
    spot = D["c"][i]
    K = strike_for(spot, cp, cfg.strike_off)
    po, ph, pl, pc = option_bars(D, K, cp, expiry, cfg)
    m = D["m"]
    n = len(m)
    sig_px = pc[i]
    limit = 0.97 * sig_px
    rec = dict(date=str(D["ts"][0])[:10], signal=signal, direction=cp, signal_time=hhmm(m[i]),
               spot=round(spot, 2), strike=K, expiry=str(expiry), option_at_signal=round(sig_px, 2),
               limit=round(limit, 2), lots=lots, data="modelled (BS, IV=%s)" % cfg.iv_mode)
    sq_idx = max(k for k in range(n) if m[k] <= 15 * 60 + 14)      # square off at 15:15 = close of 15:14 bar
    j = None
    for k in range(i + 1, min(i + 11, n)):
        if m[k] >= fill_cutoff_min or k > sq_idx:
            break
        if pl[k] <= limit:
            j = k
            break
    if j is None:
        rec.update(filled=False, pnl=0.0)
        return rec, min(i + 10, n - 1)
    fill = min(po[j], limit)
    T1, T2, T3 = fill * (1 + cfg.t1), fill * (1 + cfg.t2), fill * (1 + cfg.t3)
    T1c = T1 - max(2.0, 0.04 * T1)
    stop = fill * (1 - cfg.sl)
    stop2 = stop
    peak = fill
    t1hit = t2hit = t3hit = False
    open_lots = [1] + ([2] if lots == 2 else [])
    exits = {}
    rec.update(filled=True, fill_time=hhmm(m[j]), fill=round(fill, 2), SL=round(stop, 2),
               T1=round(T1, 2), T1_cushion=round(T1c, 2), T2=round(T2, 2), T3=round(T3, 2))
    ts_min = m[j] + 30
    last = j
    # The stop is live right after the fill: if the fill candle itself trades through it, assume the
    # worst order (filled, then stopped) and exit at the stop. Targets inside the fill candle get no credit.
    if pl[j] <= stop:
        for lot in open_lots:
            exits[lot] = (hhmm(m[j]), stop, "SL")
        open_lots = []
    for k in range(j + 1, sq_idx + 1):
        if not open_lots:
            break
        last = k
        O, H, L, C = po[k], ph[k], pl[k], pc[k]
        # 1) stops first (set before this candle)
        for lot in list(open_lots):
            s = stop2 if (lot == 2 and t1hit) else stop
            if L <= s:
                px = min(O, s)
                why = "SL" if px < fill - 1e-9 else ("BE stop" if abs(px - fill) < 1e-6 else "trail stop")
                exits[lot] = (hhmm(m[k]), px, why)
                open_lots.remove(lot)
        # 2) targets
        if 1 in open_lots and H >= T1c:
            exits[1] = (hhmm(m[k]), max(O, T1c), "T1")
            open_lots.remove(1)
        if not open_lots:
            break
        # 3) peak + stop updates (take effect from next candle)
        peak = max(peak, H)
        t1hit |= peak >= T1
        t2hit |= peak >= T2
        t3hit |= peak >= T3
        if not t1hit:
            if peak >= fill + 0.5 * (T1 - fill):
                stop = max(stop, fill)
            if peak >= fill + 0.75 * (T1 - fill):
                stop = max(stop, max(fill, min(fill + 0.5 * (peak - fill), peak * 0.85)))
            if m[k] == ts_min and C > fill:
                stop = max(stop, fill)
        else:
            stop2 = max(stop2, stop, fill)
            if t2hit:
                stop2 = max(stop2, T1, peak * 0.85)
            if t3hit:
                stop2 = max(stop2, T2, peak * 0.88)
    for lot in open_lots:
        exits[lot] = (hhmm(m[sq_idx]) if last >= sq_idx else hhmm(m[last]), pc[sq_idx], "15:15 square-off")
        last = sq_idx
    pnl = 0.0
    for lot in sorted(exits):
        t, px, why = exits[lot]
        rec[f"lot{lot}_exit_time"], rec[f"lot{lot}_exit"], rec[f"lot{lot}_reason"] = t, round(px, 2), why
        pnl += (px - fill) * LOT - COST_PER_LOT
    rec["peak"] = round(peak, 2)
    rec["hit_T1"] = bool(t1hit or exits.get(1, ("", 0, ""))[2] == "T1")
    rec["pnl"] = round(pnl, 2)
    last_exit_idx = max(k for k in range(n) if hhmm(m[k]) <= max(e[0] for e in exits.values()))
    return rec, max(last_exit_idx, j)


# ----------------------------------------------------------------------------- day loop
def run_day(D, expiry, cfg: Cfg, force_dir=None):
    m, o, h, l, c = D["m"], D["o"], D["h"], D["l"], D["c"]
    n = len(m)
    e9, e21 = ema(c, 9), ema(c, 21)
    dh, dl = np.maximum.accumulate(h), np.minimum.accumulate(l)
    OPEN = o[0]
    orb = m <= 9 * 60 + 29
    ORH, ORL = h[orb].max(), l[orb].min()
    trades, day_pnl = [], 0.0
    busy_until = -1

    def rpos(i, cp):
        rng = dh[i] - dl[i]
        if rng <= 0:
            return 0.5
        p = (c[i] - dl[i]) / rng
        return p if cp == "CE" else 1 - p

    def pick(cp):
        return force_dir() if force_dir else cp

    # Signal A
    a_min = int(cfg.a_time[:2]) * 60 + int(cfg.a_time[3:])
    if cfg.use_a:
        ia = np.where(m == a_min)[0]
        if len(ia):
            i = ia[0]
            mv = (c[i] - OPEN) / OPEN
            cp = None
            if mv >= cfg.move and (e9[i] > e21[i] or not cfg.ema_filter):
                cp = "CE"
            elif mv <= -cfg.move and (e9[i] < e21[i] or not cfg.ema_filter):
                cp = "PE"
            if cp and rpos(i, cp) >= 0.5:
                lots = 2 if m[i] < 11 * 60 else 1
                rec, end = simulate(D, i, pick(cp), lots, expiry, cfg, "A", 14 * 60)
                trades.append(rec)
                day_pnl += rec["pnl"]
                busy_until = end
    # Signal B
    if cfg.use_b:
        b_count, level = 0, {"CE": None, "PE": None}
        for i in range(n):
            if m[i] < 10 * 60 + 30 or m[i] > 13 * 60 + 59:
                continue
            if i <= busy_until or b_count >= 2 or day_pnl <= cfg.day_loss_limit:
                continue
            ema_ok_ce = e9[i] > e21[i] or not cfg.ema_filter
            ema_ok_pe = e9[i] < e21[i] or not cfg.ema_filter
            cp = None
            if c[i] > ORH and c[i] >= dh[i - 1] and ema_ok_ce and (level["CE"] is None or c[i] > level["CE"]):
                cp = "CE"
            elif c[i] < ORL and c[i] <= dl[i - 1] and ema_ok_pe and (level["PE"] is None or c[i] < level["PE"]):
                cp = "PE"
            if cp is None:
                continue
            if cfg.bounce_ban and rpos(i, cp) < 0.4:
                continue
            lots = 2 if m[i] < 11 * 60 else 1
            rec, end = simulate(D, i, pick(cp), lots, expiry, cfg, "B", 14 * 60)
            trades.append(rec)
            busy_until = end
            if rec["filled"]:
                b_count += 1
                day_pnl += rec["pnl"]
                level[cp] = c[i]
    return trades


def run(days, exp, cfg: Cfg, dates=None, force_dir=None):
    out = []
    for d in (dates or sorted(days)):
        for t in run_day(days[d], exp[d], cfg, force_dir):
            t["is_expiry_day"] = exp[d] == d
            t["weekday"] = d.strftime("%a")
            t["month"] = d.strftime("%Y-%m")
            out.append(t)
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- stats
def stats(t: pd.DataFrame, all_dates) -> dict:
    if t is None or len(t) == 0:
        return dict(signals=0, fills=0)
    f = t[t["filled"]]
    if len(f) == 0:
        return dict(signals=len(t), fills=0)
    p = f["pnl"]
    daily = f.groupby("date")["pnl"].sum().reindex([str(d) for d in all_dates], fill_value=0.0)
    eq = daily.cumsum()
    dd = (eq - eq.cummax().clip(lower=0)).min()
    streak = best = 0
    for x in p:
        streak = streak + 1 if x <= 0 else 0
        best = max(best, streak)
    gw, gl = p[p > 0].sum(), -p[p <= 0].sum()
    return dict(signals=len(t), fills=len(f), win_pct=round(100 * (p > 0).mean(), 1),
                T1_hit_pct=round(100 * f["hit_T1"].mean(), 1), total_pnl=round(p.sum()),
                avg_trade=round(p.mean()), best=round(p.max()), worst=round(p.min()),
                max_dd=round(dd), lose_streak=best, PF=round(gw / gl, 2) if gl > 0 else np.inf)


def table(t, all_dates, by):
    rows = []
    f = t.copy()
    for key, g in f.groupby(by):
        dts = [d for d in all_dates if str(d) in set(g["date"])] if by != "month" else \
            [d for d in all_dates if d.strftime("%Y-%m") == key]
        rows.append(dict({by: key}, **stats(g, dts or all_dates)))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    days = load()
    tds = sorted(days)
    exp = expiry_map(tds)
    half = tds[len(tds) // 2]
    first, second = [d for d in tds if d < half], [d for d in tds if d >= half]
    results = {"period": f"{tds[0]} to {tds[-1]}", "days": len(tds), "half_split": str(half)}
    print(results)

    for mode in ("vix", "cal"):
        base = Cfg(iv_mode=mode)
        t = run(days, exp, base)
        t.to_csv(OUT / f"trades_{mode}.csv", index=False)
        R_ = results[mode] = {}
        R_["summary"] = stats(t, tds)
        t["lots_label"] = t["lots"].map({1: "1-lot", 2: "2-lot"})
        for by in ("signal", "direction", "month", "weekday", "is_expiry_day", "lots_label"):
            R_["by_" + by] = table(t, tds, by).to_dict("records")
        R_["first_half"] = stats(t[t["date"] < str(half)], first)
        R_["second_half"] = stats(t[t["date"] >= str(half)], second)
        R_["last_12m"] = stats(t[t["date"] >= str(tds[-1] - timedelta(days=365))],
                               [d for d in tds if d >= tds[-1] - timedelta(days=365)])
        R_["excl_advisor_window"] = stats(t[(t["date"] < str(ADVISOR_WINDOW[0]))],
                                          [d for d in tds if d < ADVISOR_WINDOW[0]])
        for sig in ("A", "B"):
            g = t[t["signal"] == sig]
            R_[f"halves_{sig}"] = [stats(g[g["date"] < str(half)], first), stats(g[g["date"] >= str(half)], second)]

        # sensitivity: one change at a time
        variants = {
            "A at 09:20": dict(a_time="09:20"), "A at 09:30": dict(a_time="09:30"),
            "MOVE 0.05%": dict(move=0.0005), "MOVE 0.20%": dict(move=0.0020),
            "SL 18%": dict(sl=0.18), "SL 26%": dict(sl=0.26),
            "T1 +15%": dict(t1=0.15), "T1 +25%": dict(t1=0.25),
            "ATM strike": dict(strike_off=0), "2 strikes OTM": dict(strike_off=2),
            "no bounce ban": dict(bounce_ban=False), "no EMA filter": dict(ema_filter=False),
        }
        sens = [dict(variant="BASE", **{k: R_["summary"][k] for k in ("fills", "total_pnl", "max_dd", "PF")},
                     first_half=R_["first_half"]["total_pnl"], second_half=R_["second_half"]["total_pnl"])]
        for name, kw in variants.items():
            tv = run(days, exp, replace(base, **kw))
            s = stats(tv, tds)
            sens.append(dict(variant=name, fills=s["fills"], total_pnl=s["total_pnl"], max_dd=s["max_dd"], PF=s["PF"],
                             first_half=stats(tv[tv["date"] < str(half)], first).get("total_pnl"),
                             second_half=stats(tv[tv["date"] >= str(half)], second).get("total_pnl")))
            print(mode, name, s.get("total_pnl"), flush=True)
        R_["sensitivity"] = sens

        # random-direction baseline: same rules and exits, but the direction is a coin flip
        rnd = []
        for seed in range(20):
            rng = np.random.default_rng(seed)
            tr = run(days, exp, base, force_dir=lambda: "CE" if rng.random() < 0.5 else "PE")
            rnd.append(stats(tr, tds).get("total_pnl", 0))
        R_["random_direction"] = dict(mean=round(float(np.mean(rnd))), min=round(min(rnd)), max=round(max(rnd)),
                                      beats=int(sum(R_["summary"]["total_pnl"] > x for x in rnd)))
        print(mode, json.dumps(R_["summary"]), flush=True)

    (OUT / "results.json").write_text(json.dumps(results, indent=1, default=str))
    print("saved", OUT)


if __name__ == "__main__":
    main()
