"""Backtest four NIFTY intraday ideas from research_notes/youtube_strategy_ideas.md.

  1  Camarilla H3/L3 fade (5m, and 15m as confirmation)
  2  Narrow CPR breakout (narrow <0.2% and all days; both sides)
  3  RSI(14) divergence on 5m and 15m
  4  Weekly-expiry PDH/PDL fade

Protocol: signal on a closed candle, fill at the NEXT 1m bar open; stop/target checked only on 1m bars
after the fill bar; stop and target in one bar -> stop. Stop gaps fill at the bar open.
Results in spot points, ATM option points (spot x 0.5 - 2.3) and Rs/lot (x65).
Baseline: same side, same stop/target distances, same clock minute, random other day, 20 draws.
IS = before 2025-12-01, OOS = after. PASS = edge>0, t>=2 and net option P&L>0 in BOTH halves.

Usage: python trading/research/youtube_nifty_ideas_lab.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "trading" / "research"))
from nifty_double_resistance_lab import load                  # noqa: E402
from nifty_option_signals_lab import expiry_map               # noqa: E402

DELTA, COST, LOT = 0.5, 2.3, 65
SPLIT = pd.Timestamp("2025-12-01")
DRAWS = 20
OPEN_M = 9 * 60 + 15          # 555
EXIT_1515, EXIT_CLOSE = 15 * 60 + 15, 15 * 60 + 30
rng = np.random.default_rng(11)


# ----------------------------------------------------------------------------- data
def build_days():
    d = load()
    days = {}
    for day, g in d.groupby("day"):
        if len(g) < 300 or g.dt.iloc[0].strftime("%H:%M") != "09:15":
            continue
        m = (g.dt.dt.hour * 60 + g.dt.dt.minute).to_numpy()
        days[day] = dict(m=m, o=g.open.to_numpy(float), h=g.high.to_numpy(float),
                         l=g.low.to_numpy(float), c=g.close.to_numpy(float), dt=g.dt.to_numpy())
    return days


def bars(D, tf):
    """Aggregate a day's 1m bars to tf-minute bars. Returns dict with o,h,l,c, start minute, last 1m idx."""
    g = (D["m"] - OPEN_M) // tf
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    ends = np.r_[starts[1:], len(g)] - 1
    return dict(o=D["o"][starts], h=np.maximum.reduceat(D["h"], starts), l=np.minimum.reduceat(D["l"], starts),
                c=D["c"][ends], t0=D["m"][starts], last=ends)


def sim(D, i0, sg, S, T, exit_min):
    """Fill at 1m open i0; check bars i0+1.. ; return (pnl spot pts, exit idx, reason)."""
    ent = D["o"][i0]
    n = int(np.searchsorted(D["m"], exit_min, side="left"))       # bars with m < exit_min
    ie = n - 1
    if ie <= i0:
        return None
    h, l, o = D["h"][i0 + 1:ie + 1], D["l"][i0 + 1:ie + 1], D["o"][i0 + 1:ie + 1]
    if sg == 1:
        sh, th = l <= ent - S, h >= ent + T
    else:
        sh, th = h >= ent + S, l <= ent - T
    si = np.argmax(sh) if sh.any() else 10**9
    ti = np.argmax(th) if th.any() else 10**9
    if si == 10**9 and ti == 10**9:
        return sg * (D["c"][ie] - ent), ie, "time"
    if si <= ti:
        px = min(ent - S, o[si]) if sg == 1 else max(ent + S, o[si])
        return sg * (px - ent), i0 + 1 + si, "stop"
    return float(T), i0 + 1 + ti, "target"


# ----------------------------------------------------------------------------- signal generators
# each returns list of dict(sg, i0 (fill 1m idx), stop (abs level or None), S, T) ; engine fills pnl
def prior_levels(days):
    keys = sorted(days)
    out = {}
    for a, b in zip(keys[:-1], keys[1:]):
        D = days[a]
        out[b] = (D["h"].max(), D["l"].min(), D["c"][-1])
    return out


def gen_camarilla(day, D, pl, tf):
    H, L, C = pl
    rg = (H - L) * 1.1
    h3, l3, h4, l4 = C + rg / 4, C - rg / 4, C + rg / 2, C - rg / 2
    B = bars(D, tf)
    armed_h = armed_l = False
    for k in range(len(B["c"])):
        end_min = B["t0"][k] + tf
        if end_min > 11 * 60 + 30:
            break
        armed_h |= B["h"][k] >= h3
        armed_l |= B["l"][k] <= l3
        sg = 0
        if armed_h and B["c"][k] < h3:
            sg = -1
        elif armed_l and B["c"][k] > l3:
            sg = 1
        if sg == 0:
            continue
        i0 = B["last"][k] + 1
        if i0 >= len(D["m"]):
            return []
        ent = D["o"][i0]
        S = (h4 - ent) if sg == -1 else (ent - l4)
        return [dict(sg=sg, i0=i0, S=S, T=0.005 * ent, exit=EXIT_1515)]
    return []


def gen_cpr(day, D, pl, narrow_only, tf=5):
    H, L, C = pl
    pp = (H + L + C) / 3
    bc = (H + L) / 2
    tc = 2 * pp - bc
    hi, lo = max(tc, bc), min(tc, bc)
    if narrow_only and (hi - lo) / pp >= 0.002:
        return []
    B = bars(D, tf)
    out, got = [], set()
    for k in range(len(B["c"])):
        if B["t0"][k] + tf > 14 * 60 + 30:
            break
        sg = 1 if B["c"][k] > hi else (-1 if B["c"][k] < lo else 0)
        if sg == 0 or sg in got:
            continue
        got.add(sg)
        i0 = B["last"][k] + 1
        ent = D["o"][i0]
        S = (ent - lo) if sg == 1 else (hi - ent)
        out.append(dict(sg=sg, i0=i0, S=S, T=2 * S, exit=EXIT_CLOSE))
    return out


def gen_expiry_fade(day, D, pl):
    H, L, C = pl
    B = bars(D, 5)
    for k in range(len(B["c"])):
        if B["t0"][k] + 5 > 10 * 60:
            break
        sg = 0
        if B["h"][k] > H and B["c"][k] <= H:
            sg, lvl = -1, H
        elif B["l"][k] < L and B["c"][k] >= L:
            sg, lvl = 1, L
        if sg == 0:
            continue
        i0 = B["last"][k] + 1
        ent = D["o"][i0]
        S = (lvl * 1.003 - ent) if sg == -1 else (ent - lvl * 0.997)
        T = min(0.005 * ent, (ent - L) if sg == -1 else (H - ent))   # nearer of 0.5% and opposite PD level
        if T <= 0:
            return []
        return [dict(sg=sg, i0=i0, S=S, T=T, exit=EXIT_1515)]
    return []


def rsi_series(close, n=14):
    s = pd.Series(close)
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).fillna(50).to_numpy()


SWING_N, MIN_SEP, MAX_SEP, VALID = 2, 3, 40, 12      # (proposed) swing lookback, bar separation, setup life


def gen_rsi_div(day, D, B, rsi, tf):
    """B: this day's tf bars; rsi: aligned RSI array. Sequential trades (no overlap)."""
    c, h, l = B["c"], B["h"], B["l"]
    nb = len(c)
    out, busy = [], -1
    for sg in (1, -1):
        ext = l if sg == 1 else h
        lows, setups = [], []
        for t in range(nb):
            j = t - SWING_N
            if j >= SWING_N:
                w = np.r_[ext[j - SWING_N:j], ext[j + 1:j + SWING_N + 1]]
                is_sw = ext[j] < w.min() if sg == 1 else ext[j] > w.max()
                if is_sw:
                    if lows:
                        k = lows[-1]
                        sep = j - k
                        if MIN_SEP <= sep <= MAX_SEP:
                            if sg == 1 and l[j] < l[k] and rsi[j] > rsi[k] and rsi[k] < 30:
                                setups.append(dict(t=t, ref=h[k:j + 1].max(), ex=l[j]))
                            if sg == -1 and h[j] > h[k] and rsi[j] < rsi[k] and rsi[k] > 70:
                                setups.append(dict(t=t, ref=l[k:j + 1].min(), ex=h[j]))
                    lows.append(j)
            if B["t0"][t] + tf > 14 * 60 + 30:
                continue
            for s in list(setups):
                if t < s["t"]:
                    continue
                if t > s["t"] + VALID or (sg == 1 and c[t] < s["ex"]) or (sg == -1 and c[t] > s["ex"]):
                    setups.remove(s)
                    continue
                if sg == 1:
                    trig = c[t] > s["ref"] or (rsi[t - 1] <= 30 < rsi[t])
                else:
                    trig = c[t] < s["ref"] or (rsi[t - 1] >= 70 > rsi[t])
                if not trig:
                    continue
                setups.remove(s)
                i0 = B["last"][t] + 1
                if i0 >= len(D["m"]) or i0 <= busy:
                    continue
                ent = D["o"][i0]
                S = (ent - s["ex"]) if sg == 1 else (s["ex"] - ent)
                if S <= 0:
                    continue
                out.append(dict(sg=sg, i0=i0, S=S, T=1.5 * S, exit=EXIT_1515))
                r = sim(D, i0, sg, S, 1.5 * S, EXIT_1515)
                if r:
                    busy = max(busy, r[1])
    return sorted(out, key=lambda x: x["i0"])


# ----------------------------------------------------------------------------- engine
def run_trades(name, day, D, sigs, days, daykeys, rows):
    for s in sigs:
        if s["S"] <= 0 or s["T"] <= 0:
            continue
        r = sim(D, s["i0"], s["sg"], s["S"], s["T"], s["exit"])
        if r is None:
            continue
        pnl, ix, why = r
        mm = D["m"][s["i0"]]
        bl = []
        for _ in range(DRAWS):
            od = daykeys[rng.integers(len(daykeys))]
            while od == day:
                od = daykeys[rng.integers(len(daykeys))]
            OD = days[od]
            ii = int(np.searchsorted(OD["m"], mm))
            if ii >= len(OD["m"]) or OD["m"][ii] != mm:
                continue
            rb = sim(OD, ii, s["sg"], s["S"], s["T"], s["exit"])
            if rb:
                bl.append(rb[0])
        rows.append(dict(variant=name, day=day, side=s["sg"], entry_time=str(D["dt"][s["i0"]])[:19],
                         entry=D["o"][s["i0"]], S=s["S"], T=s["T"], reason=why, pnl_spot=pnl,
                         base_spot=np.mean(bl) if bl else np.nan))


def main():
    days = build_days()
    daykeys = sorted(days)
    pls = prior_levels(days)
    exp = expiry_map([pd.Timestamp(d).date() for d in daykeys])
    exp_days = {pd.Timestamp(d) for d in daykeys if exp[pd.Timestamp(d).date()] == pd.Timestamp(d).date()}
    rows = []

    # RSI continuous over all bars
    rsi_cache = {}
    for tf in (5, 15):
        allB = {d: bars(days[d], tf) for d in daykeys}
        cl = np.concatenate([allB[d]["c"] for d in daykeys])
        rs = rsi_series(cl)
        pos = 0
        for d in daykeys:
            n = len(allB[d]["c"])
            rsi_cache[(tf, d)] = (allB[d], rs[pos:pos + n])
            pos += n

    for day in daykeys:
        D = days[day]
        if day not in pls:
            continue
        pl = pls[day]
        for tf in (5, 15):
            run_trades(f"1 Camarilla fade {tf}m", day, D, gen_camarilla(day, D, pl, tf), days, daykeys, rows)
        run_trades("2 CPR narrow (<0.2%) both sides", day, D, gen_cpr(day, D, pl, True), days, daykeys, rows)
        run_trades("2 CPR all days both sides", day, D, gen_cpr(day, D, pl, False), days, daykeys, rows)
        for tf in (5, 15):
            B, rs = rsi_cache[(tf, day)]
            run_trades(f"3 RSI divergence {tf}m", day, D, gen_rsi_div(day, D, B, rs, tf), days, daykeys, rows)
        if day in exp_days:
            run_trades("4 Expiry PDH/PDL fade", day, D, gen_expiry_fade(day, D, pl), days, daykeys, rows)

    t = pd.DataFrame(rows)
    t["half"] = np.where(t.day < SPLIT, "IS", "OOS")
    t["opt_pts"] = t.pnl_spot * DELTA - COST
    t["rs_lot"] = t.opt_pts * LOT
    t["edge_spot"] = t.pnl_spot - t.base_spot
    out = ROOT / "data" / "backtests" / "youtube_nifty_ideas.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out, index=False)

    def stats(g):
        e = g.edge_spot.dropna()
        tt = e.mean() / (e.std(ddof=1) / np.sqrt(len(e))) if len(e) > 2 and e.std() > 0 else np.nan
        return dict(n=len(g), win=100 * (g.opt_pts > 0).mean(), opt=g.opt_pts.mean(), rs=g.rs_lot.mean(),
                    spot=g.pnl_spot.mean(), base=g.base_spot.mean(), edge_opt=e.mean() * DELTA, t=tt)

    summary = []
    for v, gv in t.groupby("variant"):
        res = {h: stats(gv[gv.half == h]) if (gv.half == h).any() else None for h in ("IS", "OOS")}
        ok = all(res[h] and res[h]["edge_opt"] > 0 and res[h]["t"] >= 2 and res[h]["opt"] > 0 for h in res)
        print(f"\n== {v}  -> {'PASS' if ok else 'FAIL'}  (total n={len(gv)}, sides L/S="
              f"{(gv.side == 1).sum()}/{(gv.side == -1).sum()})")
        for h in ("IS", "OOS"):
            r = res[h]
            if r:
                print(f"  {h:3s} n={r['n']:4d} win={r['win']:5.1f}% spot={r['spot']:+7.2f} opt={r['opt']:+7.2f} "
                      f"Rs/lot={r['rs']:+8.0f} base_spot={r['base']:+6.2f} edge_opt={r['edge_opt']:+6.2f} t={r['t']:+5.2f}")
        for sgn, nm in ((1, "long"), (-1, "short")):
            gs = gv[gv.side == sgn]
            if len(gs):
                parts = []
                for h in ("IS", "OOS"):
                    q = gs[gs.half == h]
                    if len(q):
                        s = stats(q)
                        parts.append(f"{h} n={s['n']} opt={s['opt']:+.1f} edge={s['edge_opt']:+.1f} t={s['t']:+.1f}")
                print(f"     {nm}: " + " | ".join(parts))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
