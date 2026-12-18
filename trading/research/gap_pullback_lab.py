"""Gap-up pullback continuation, intraday, Nifty 50 stocks, 5m (8 Dec 2026).

Spec came from a prompt the user pasted. Differences from that spec:
  - data: our Angel One 5m candles (data/stock_5m, Jun 2025 - Dec 2026, ~18 months), not Kite 2 years.
    Split: first 12 months = TUNE, the rest (~6 months) = OUT-OF-SAMPLE.
  - entry fills at the NEXT candle's open after the signal close (no lookahead); stop-first if a candle hits SL and target.
  - added our protocol's random baseline: same gap-up days, random entry candle before the cutoff, same R and exits.

Rules (long only), decided on CLOSED candles:
  1 gap: day open >= prev day high * (1 + GAP)
  2 push: first PUSH_BARS candles (09:15-09:30); push range = push high - day open
  3 dip: after the push, price pulls back; retrace = (push high - dip low) / push range must stay < MAX_RETRACE;
    no 5m close below VWAP from 09:15 until entry (else the day is skipped)
  4 entry: first close above the high of the dip-low candle (dip must exist: low < push high), signal before CUTOFF
  5 SL = dip low   6 T1 = T1_R (book 50%, SL to cost), T2 = T2_R   7 square-off at 15:15 open
  8 skip if the average dip-candle volume > the average push-candle volume
Costs: 0.05% per side on notional (brokerage + STT + slippage). Risk Rs 1,000 per trade for the Rs P&L.

    python trading/research/gap_pullback_lab.py
Outputs: data/backtests/gap_pullback/{trades.csv, equity.csv, sweep.csv}
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "backtests" / "gap_pullback"

# ---------------- config ----------------
TICKERS = sorted(p.stem for p in (ROOT / "data" / "stock_5m").glob("*.csv"))   # Nifty 50 (current list)
GAP = 0.005
PUSH_BARS = 3
MAX_RETRACE = 0.50
CUTOFF = "11:00"
T1_R, T2_R = 1.0, 2.0
COST = 0.0005            # per side
RISK_RS = 1000
TUNE_END = "2026-06-01"
SWEEP = dict(GAP=[0.003, 0.005, 0.01], MAX_RETRACE=[0.382, 0.5, 0.618], CUTOFF=["10:30", "11:00", "12:00"],
             T2_R=[1.5, 2.0, 3.0])
RNG = np.random.default_rng(7)
# ----------------------------------------


def load(sym):
    d = pd.read_csv(ROOT / "data" / "stock_5m" / f"{sym}.csv")
    d["dt"] = pd.to_datetime(d["datetime"].str[:19])
    d["day"] = d.dt.dt.date
    d["hm"] = d.dt.dt.strftime("%H:%M")
    d = d[(d.hm >= "09:15") & (d.hm <= "15:15")]
    days = []
    for day, x in d.groupby("day"):
        x = x.reset_index(drop=True)
        if len(x) < 60:
            continue
        tp = (x.high + x.low + x.close) / 3
        x["vwap"] = (tp * x.volume).cumsum() / x.volume.cumsum().replace(0, np.nan)
        x["vwap"] = x["vwap"].fillna(tp)
        days.append((day, x))
    return days


def manage(x, e, entry, sl, t1r, t2r):
    """walk from candle e (entry candle, filled at its open). returns gross R (position-weighted) and exit px."""
    R = entry - sl
    t1, t2 = entry + t1r * R, entry + t2r * R
    half_done, booked = False, 0.0
    stop = sl
    o, h, l, hm = x.open.to_numpy(), x.high.to_numpy(), x.low.to_numpy(), x.hm.to_numpy()
    for j in range(e, len(x)):
        if hm[j] >= "15:15":
            px = o[j]
            return booked + (0.5 if half_done else 1.0) * (px - entry) / R, px
        if l[j] <= stop:                                         # stop first (pessimistic)
            return booked + (0.5 if half_done else 1.0) * (stop - entry) / R, stop
        if not half_done and h[j] >= t1:
            booked += 0.5 * t1r; half_done = True; stop = entry
            if h[j] >= t2:
                return booked + 0.5 * t2r, t2
            continue
        if half_done and h[j] >= t2:
            return booked + 0.5 * t2r, t2
    px = x.close.iat[-1]
    return booked + (0.5 if half_done else 1.0) * (px - entry) / R, px


def day_signal(x, prev_high, p):
    o0 = x.open.iat[0]
    if o0 < prev_high * (1 + p["GAP"]):
        return None
    nb = PUSH_BARS
    push_hi = x.high.iloc[:nb].max(); rng_ = push_hi - o0
    if rng_ <= 0:
        return None
    if (x.close.iloc[:nb] < x.vwap.iloc[:nb]).any():
        return None
    push_vol = x.volume.iloc[:nb].mean()
    dip_low, dip_idx = np.inf, None
    for i in range(nb, len(x) - 1):
        if x.hm.iat[i] > p["CUTOFF"]:
            return None
        if x.close.iat[i] < x.vwap.iat[i]:
            return None
        if x.low.iat[i] < dip_low:
            dip_low, dip_idx = x.low.iat[i], i
            if (push_hi - dip_low) / rng_ >= p["MAX_RETRACE"]:
                return None
            continue
        if dip_low < push_hi and x.close.iat[i] > x.high.iat[dip_idx]:
            if x.volume.iloc[nb:i].mean() > push_vol:
                return None
            e = i + 1
            entry = x.open.iat[e]
            if entry <= dip_low:
                return None
            return e, entry, dip_low
    return None


def run(data, p, with_random=False):
    rows, rand = [], []
    for sym, days in data.items():
        for k in range(1, len(days)):
            day, x = days[k]
            s = day_signal(x, days[k - 1][1].high.max(), p)
            if s is None:
                continue
            e, entry, sl = s
            gr, px = manage(x, e, entry, sl, T1_R, p["T2_R"])
            R = entry - sl
            cost_r = COST * (entry + px) / R
            rows.append({"date": day, "stock": sym, "entry_time": x.hm.iat[e], "entry": round(entry, 2), "SL": round(sl, 2),
                         "exit": round(px, 2), "risk_pct": round(100 * R / entry, 2), "R": round(gr - cost_r, 3),
                         "pnl_rs": round((gr - cost_r) * RISK_RS)})
            if with_random:                      # same day, random entry candle before cutoff, same % risk
                cand = np.where((x.hm.to_numpy() > "09:30") & (x.hm.to_numpy() <= p["CUTOFF"]))[0]
                for _ in range(20):
                    ee = int(RNG.choice(cand)); en = x.open.iat[ee]; sl2 = en * (1 - R / entry)
                    g2, px2 = manage(x, ee, en, sl2, T1_R, p["T2_R"])
                    rand.append((day, g2 - COST * (en + px2) / (en - sl2)))
    return pd.DataFrame(rows), pd.DataFrame(rand, columns=["date", "R"])


def metrics(t):
    if t.empty:
        return {"trades": 0}
    r = t.R
    eq = t.sort_values("date").pnl_rs.cumsum()
    return {"trades": len(t), "win %": round(100 * (r > 0).mean()), "avg win R": round(r[r > 0].mean(), 2),
            "avg loss R": round(r[r <= 0].mean(), 2), "expectancy R": round(r.mean(), 3),
            "PF": round(r[r > 0].sum() / max(-r[r <= 0].sum(), 1e-9), 2), "P&L Rs": int(t.pnl_rs.sum()),
            "max DD Rs": int((eq.cummax().clip(lower=0) - eq).max())}


def split(t):
    d = pd.to_datetime(t.date)
    return t[d < TUNE_END], t[d >= TUNE_END]


def main():
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
    OUT.mkdir(parents=True, exist_ok=True)
    data = {s: load(s) for s in TICKERS}
    base = dict(GAP=GAP, MAX_RETRACE=MAX_RETRACE, CUTOFF=CUTOFF, T2_R=T2_R)
    t, rnd = run(data, base, with_random=True)
    t.to_csv(OUT / "trades.csv", index=False)
    t.sort_values("date").assign(equity_rs=lambda z: z.pnl_rs.cumsum())[["date", "stock", "pnl_rs", "equity_rs"]] \
        .to_csv(OUT / "equity.csv", index=False)
    print(f"stocks {len(data)} | base params {base}")
    for lab, (a, ra) in (("TUNE (Jun25-May26)", (split(t)[0], split(rnd)[0])), ("OOS (Jun26-Dec26)", (split(t)[1], split(rnd)[1]))):
        m = metrics(a)
        # random baseline: 1000 draws of the same number of random-entry trades
        sims = np.array([ra.R.sample(len(a), replace=True, random_state=i).mean() for i in range(1000)]) if len(a) else []
        m["random exp R"] = round(np.mean(sims), 3) if len(a) else None
        m["beats random %"] = round(100 * (sims < a.R.mean()).mean()) if len(a) else None
        print(lab, m)
    rows = []
    for g, rr, c, t2 in itertools.product(*SWEEP.values()):
        p = dict(GAP=g, MAX_RETRACE=rr, CUTOFF=c, T2_R=t2)
        tt, _ = run(data, p)
        a, b = split(tt)
        ma, mb = metrics(a), metrics(b)
        rows.append({**p, "tune n": ma["trades"], "tune expR": ma.get("expectancy R"), "tune PF": ma.get("PF"),
                     "oos n": mb["trades"], "oos expR": mb.get("expectancy R"), "oos PF": mb.get("PF")})
    sw = pd.DataFrame(rows); sw.to_csv(OUT / "sweep.csv", index=False)
    print(f"\nsweep: {len(sw)} combos | tune expR>0: {(sw['tune expR']>0).sum()} | oos expR>0: {(sw['oos expR']>0).sum()} "
          f"| both>0: {((sw['tune expR']>0)&(sw['oos expR']>0)).sum()}")
    best = sw.sort_values("tune expR", ascending=False).head(8)
    print("best 8 by TUNE expectancy -> how they did OOS:\n" + best.to_string(index=False))
    print("\nmedian across all combos: tune expR", round(sw["tune expR"].median(), 3), "| oos expR", round(sw["oos expR"].median(), 3))


if __name__ == "__main__":
    main()
