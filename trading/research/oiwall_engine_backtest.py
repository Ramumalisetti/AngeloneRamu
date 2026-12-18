"""Backtest of the LIVE OI-Wall engine logic (trading/oiwall) on all history we have.

Re-uses the engine's own code: signals.find_walls / trigger_a / trigger_b and paper_trader.simulate (E1/E2/E3),
with the same config thresholds. Next-bar-open fills, first ENTRY per instrument per day, costs from config.
  NIFTY   : 5m index bars (from 1m), walls from PREVIOUS-DAY bhavcopy OI (fresh OI = prev day's oi_chg),
            nearest expiry, Dec 2024 - Dec 2026. No bid/ask history -> spread check skipped.
  CRUDEOIL/GOLD: 5m futures + live 5m option OI (only weeks of data). Fresh OI = OI now - prev day's last OI.
Baseline: same side, same clock time, random other day, same stop distance, same exits (20 draws/trade).

    python -m trading.research.oiwall_engine_backtest
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from trading.oiwall import signals as sg
from trading.oiwall.paper_trader import hhmm, prepare_bars, simulate, tod

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load((ROOT / "trading/oiwall/config.yaml").read_text(encoding="utf-8"))
rng = np.random.default_rng(11)


def icfg(name):
    d = dict(CFG["defaults"]); d.update(CFG["instruments"][name]); return d


def ist(s):
    return pd.to_datetime(s, utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)


def to5(df):
    return (df.set_index("dt").resample("5min", label="left", closed="left")
            .agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index())


def adr_series(b5, n):
    d = b5.groupby(b5["dt"].dt.normalize()).agg(high=("high", "max"), low=("low", "min"))
    return (d["high"] - d["low"]).rolling(n).mean().shift(1)          # known before the day starts


# ─────────────────────────── data loaders: yield (bars5, day -> function(t) -> chain) ───────────────────────────

def nifty():
    m = pd.read_csv(ROOT / "data/index_1m/NIFTY_1m.csv"); m["dt"] = ist(m["datetime"])
    b = to5(m)
    o = pd.concat([pd.read_csv(ROOT / f"data/nse_optidx/nifty_{y}.csv") for y in (2024, 2025, 2026)])
    o["date"] = pd.to_datetime(o["date"]); o["expiry"] = pd.to_datetime(o["expiry"])
    days = sorted(o["date"].unique())
    nxt = {d: days[i + 1] for i, d in enumerate(days[:-1])}            # bhavcopy of d is used on the next day
    chains = {}
    for d, g in o.groupby("date"):
        if d not in nxt:
            continue
        use = nxt[d]
        g = g[g["expiry"] >= use]
        if g.empty:
            continue
        g = g[g["expiry"] == g["expiry"].min()]
        chains[use] = (g[["strike", "type", "oi", "oi_chg"]].assign(bid=np.nan, ask=np.nan).reset_index(drop=True),
                       (g["expiry"].iat[0] - use).days)
    return b, (lambda day, t: chains.get(day, (None, None))), 65


def mcx(folder):
    f = pd.read_csv(ROOT / folder / "fut_5m.csv"); f["dt"] = ist(f["datetime"])
    b = f[["dt", "open", "high", "low", "close"]].drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
    o = pd.read_csv(ROOT / folder / "opt_5m.csv"); o["dt"] = ist(o["datetime"])
    piv = o.pivot_table(index="dt", columns=["type", "strike"], values="oi", aggfunc="last").sort_index().ffill()
    pdays = piv.index.normalize()
    last_of_day = piv.groupby(pdays).tail(1)
    last_of_day.index = last_of_day.index.normalize()

    def chain(day, t):
        k = piv.index.searchsorted(t, side="right") - 1
        if k < 0 or piv.index[k].normalize() != day:
            return None, None
        snap = piv.iloc[k]
        prev = last_of_day[last_of_day.index < day]
        base = prev.iloc[-1] if len(prev) else None
        rows = []
        for (typ, strike), v in snap.dropna().items():
            chg = v - base[(typ, strike)] if base is not None and pd.notna(base.get((typ, strike))) else np.nan
            rows.append((strike, typ, v, chg))
        ch = pd.DataFrame(rows, columns=["strike", "type", "oi", "oi_chg"]).assign(bid=np.nan, ask=np.nan)
        return ch, 5
    return b, chain, 1


# ─────────────────────────── engine replay ───────────────────────────

def replay(name, b5, chain_at, lot):
    ic = icfg(name)
    b = prepare_bars(b5)
    adr = adr_series(b, int(ic["adr_days"]))
    s0, s1 = hhmm(ic["session"][0]), hhmm(ic["session"][1])
    end_default = hhmm(ic["square_off"])
    trades, stats = [], {"bars": 0, "unreliable": 0}
    day_idx = b.groupby(b["dt"].dt.normalize()).indices
    for day, idx in day_idx.items():
        a = adr.get(day)
        if pd.isna(a):
            continue
        prev15w = prev15c = None
        taken = False
        for j in idx:
            t_end = b["dt"].iat[j] + pd.Timedelta(minutes=5)
            te = tod(t_end)
            if te < s0 + 5 or te > s1:
                continue
            ch, dte = chain_at(day, t_end)
            if ch is None:
                continue
            end_tod = min(end_default, hhmm(ic["expiry_time_stop"])) if dte == 0 else end_default
            price = b["close"].iat[j]
            w = sg.find_walls(ch, price, a, adr_mult=ic["wall_adr_mult"], lot_size=lot,
                              min_oi_lots=ic["min_oi_lots"], max_spread_pct=ic["max_spread_pct"])
            stats["bars"] += 1; stats["unreliable"] += (not w.reliable)
            near, buf = price * ic["near_wall_pct"] / 100, price * ic["stop_buffer_pct"] / 100
            setups = []
            if te <= end_tod - 15:
                setups += sg.trigger_a(price, w, near, buf, ic["min_rr"])
                if b["is15"].iat[j] and prev15w is not None and prev15w.reliable:
                    setups += sg.trigger_b(price, prev15c, prev15w, buf, ic["min_rr"])
            if b["is15"].iat[j]:
                prev15w, prev15c = w, price
            ent = [s for s in setups if s.status == "ENTRY"]
            if ent and not taken and j + 1 < len(b) and b["dt"].iat[j + 1].normalize() == day:
                s = ent[0]
                r = simulate(b, j + 1, s.side, s.stop, end_tod=end_tod, trail_mode=ic["trail_mode"], complete=True)
                cost = r["entry"] * ic["charges_pct"] / 100
                trades.append({"day": day, "j": j + 1, "trigger": s.trigger, "side": s.side, "entry": r["entry"],
                               "risk": abs(r["entry"] - s.stop), "end_tod": end_tod, "cost": cost,
                               **{e: r[e][1] - cost for e in ("E1", "E2", "E3")}})
                taken = True
    t = pd.DataFrame(trades)
    if t.empty:
        return t, stats
    # random baseline
    tods = (b["dt"].dt.hour * 60 + b["dt"].dt.minute).values
    days_arr = b["dt"].dt.normalize().values
    for e in ("E1", "E2", "E3"):
        t["r" + e] = np.nan
    for i, r in t.iterrows():
        cand = np.flatnonzero((tods == tods[r.j]) & (days_arr != np.datetime64(r.day)))
        if len(cand) == 0:
            continue
        acc = {e: [] for e in ("E1", "E2", "E3")}
        for k in rng.choice(cand, size=min(20, len(cand)), replace=False):
            sgn = 1 if r.side == "LONG" else -1
            rr = simulate(b, int(k), r.side, b["open"].iat[k] - sgn * r.risk, end_tod=int(r.end_tod),
                          trail_mode=ic["trail_mode"], complete=True)
            for e in acc:
                acc[e].append(rr[e][1] - b["open"].iat[k] * ic["charges_pct"] / 100)
        for e in acc:
            t.at[i, "r" + e] = np.mean(acc[e])
    return t, stats


def tst(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 and x.std(ddof=1) > 0 else np.nan


def report(name, t, stats, pv):
    print(f"\n=== {name}: {len(t)} trades | bars checked {stats['bars']}, chain unreliable {stats['unreliable']} "
          f"({100 * stats['unreliable'] / max(stats['bars'], 1):.0f}%)")
    if t.empty:
        return []
    days = sorted(t["day"].unique())
    mid = days[len(days) // 2]
    out = []
    for lab, g in [("ALL", t), ("half1", t[t["day"] < mid]), ("half2", t[t["day"] >= mid]),
                   ("trig A", t[t["trigger"] == "A"]), ("trig B", t[t["trigger"] == "B"])]:
        if g.empty:
            continue
        for e in ("E1", "E2", "E3"):
            row = {"inst": name, "set": lab, "exit": e, "n": len(g), "win%": round(100 * (g[e] > 0).mean()),
                   "pts": round(g[e].mean(), 1), "rs_lot": round(g[e].mean() * pv), "t": round(tst(g[e]), 2),
                   "rand_pts": round(g["r" + e].mean(), 1), "t_vs_rand": round(tst(g[e] - g["r" + e]), 2)}
            out.append(row)
    print(pd.DataFrame(out).to_string(index=False))
    return out


def main():
    rows = []
    b, ch, lot = nifty()
    t, s = replay("NIFTY", b, ch, lot); rows += report("NIFTY", t, s, 65)
    t.to_csv(ROOT / "data/backtests/oiwall_engine_nifty.csv", index=False)
    for name, folder in (("CRUDEOIL", "data/crude_options"), ("GOLD", "data/gold_options")):
        b, ch, lot = mcx(folder)
        t, s = replay(name, b, ch, lot); rows += report(name, t, s, CFG["instruments"][name]["point_value"])
        t.to_csv(ROOT / f"data/backtests/oiwall_engine_{name.lower()}.csv", index=False)
    pd.DataFrame(rows).to_csv(ROOT / "data/backtests/oiwall_engine_summary.csv", index=False)


if __name__ == "__main__":
    main()
