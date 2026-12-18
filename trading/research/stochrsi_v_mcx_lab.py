"""Honest backtest of the user's Stoch RSI V-reversal scanner (Downloads/stochrsi_v_detector.py + mcx_v_scanner.py).

Uses the user's own indicator + find_v code. Fixes the detector's look-ahead: VALID is decided only from bars
that exist at decision time (as the live scanner does): first bar t in [cross, cross+BRK_WINDOW] where EFI and OBV
breakouts are both seen; entry = NEXT bar open. Exits:
  - fixed 3 / 6 / 12 bars
  - scanner's stop (V swing low/high) and 1.5R / 2R target, max 24 bars
Cost 0.04% round trip. Baseline: random bar, same symbol and side, same exit (20 draws). IS/OOS split by date.
Data: MCX 15m (Sep 2025-Dec 2026) for 5 commodities; 10m built from 5m where available.

    python -m trading.research.stochrsi_v_mcx_lab
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path.home() / "Downloads"))
from stochrsi_v_detector import CONFIG, stoch_rsi, efi, obv, breakout_flags, find_v  # noqa: E402

COST = 0.0004
rng = np.random.default_rng(11)


def load(path, resample=None):
    d = pd.read_csv(path)
    d["datetime"] = pd.to_datetime(d["datetime"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    d = d[d.volume > 0].sort_values("datetime").drop_duplicates("datetime")
    if resample:
        d = (d.set_index("datetime").resample(resample, origin="start_day")
             .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
             .dropna().reset_index())
    return d.reset_index(drop=True)


def signals(df, cfg):
    k, d = stoch_rsi(df.close, cfg)
    e = efi(df, cfg["EFI_LEN"]); o = obv(df)
    eu, ed = breakout_flags(e, cfg["BRK_LOOKBACK"]); ou, od = breakout_flags(o, cfg["BRK_LOOKBACK"])
    e, eu, ed, ou, od = (np.asarray(x) for x in (e, eu, ed, ou, od))
    w, n, out = cfg["BRK_WINDOW"], len(df), []
    for side, sg in (("long", 1), ("short", -1)):
        for s in find_v(k, d, cfg, side):
            j = s["signal_bar"]
            valid_t = None
            for t in range(j, min(n - 1, j + w + 1)):
                lo = max(0, j - w)
                ok_e = (sg * e[t] > 0) and (eu if sg > 0 else ed)[lo:t + 1].any()
                ok_o = (ou if sg > 0 else od)[lo:t + 1].any()
                if ok_e and ok_o:
                    valid_t = t
                    break
            lb = max(0, s["low_bar"] - 2)
            out.append(dict(sg=sg, cross=j, low_bar=s["low_bar"], valid_t=valid_t, lb=lb))
    return out


def trade(df, i, sg, mode, stop=None):
    """Enter at open of bar i. Returns net return."""
    op, hi, lo, cl = (df[c].values for c in ("open", "high", "low", "close"))
    n = len(op)
    if i >= n:
        return None
    e = op[i]
    if mode in (3, 6, 12):
        x = min(n - 1, i + mode - 1)
        return sg * (cl[x] / e - 1) - COST
    risk = abs(e - stop)
    if risk <= 0 or sg * (e - stop) <= 0:
        return None
    tgt = e + sg * mode * risk
    for j in range(i, min(n, i + 24)):
        if (lo[j] <= stop) if sg > 0 else (hi[j] >= stop):
            return sg * (stop / e - 1) - COST
        if (hi[j] >= tgt) if sg > 0 else (lo[j] <= tgt):
            return sg * (tgt / e - 1) - COST
    return sg * (cl[min(n - 1, i + 23)] / e - 1) - COST


def main():
    cfg = dict(CONFIG)
    sets = [(s, ROOT / f"data/mcx_history/{s}_FIFTEEN_MINUTE.csv", None, "15m")
            for s in ("CRUDEOILM", "GOLDM", "SILVERM", "NATURALGAS", "COPPER")]
    sets += [(s, ROOT / f"data/mcx/{s}_FIVE_MINUTE.csv", "10min", "10m") for s in ("CRUDEOILM", "GOLDM")]
    rows = []
    for sym, path, rs, tf in sets:
        df = load(path, rs)
        split = df.datetime.iloc[len(df) // 2]
        op, hi, lo = df.open.values, df.high.values, df.low.values
        sigs = signals(df, cfg)
        for kind in ("all V (cross)", "VALID V"):
            for mode in (3, 6, 12, 1.5, 2.0):
                for s in sigs:
                    t = s["cross"] if kind.startswith("all") else s["valid_t"]
                    if t is None:
                        continue
                    i = t + 1
                    stop = None
                    if mode in (1.5, 2.0):
                        stop = (lo if s["sg"] > 0 else hi)[s["lb"]:i].min() if s["sg"] > 0 else hi[s["lb"]:i].max()
                    r = trade(df, i, s["sg"], mode, stop)
                    if r is None:
                        continue
                    b = []
                    for _ in range(20):
                        ii = int(rng.integers(30, len(df) - 30))
                        bs = None
                        if stop is not None:  # same % risk from random entry
                            bs = op[ii] * (1 - s["sg"] * abs(op[i] - stop) / op[i])
                        rb = trade(df, ii, s["sg"], mode, bs)
                        if rb is not None:
                            b.append(rb)
                    rows.append(dict(sym=sym, tf=tf, kind=kind, exit=mode, side=s["sg"],
                                     per="IS" if df.datetime.iloc[i] < split else "OOS", r=r, base=np.mean(b)))
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "data/backtests/stochrsi_v_mcx_trades.csv", index=False)

    def agg(g):
        ed = g.r - g.base
        return pd.Series(dict(n=len(g), avg=round(100 * g.r.mean(), 3), win=round(100 * (g.r > 0).mean()),
                              base=round(100 * g.base.mean(), 3), edge=round(100 * ed.mean(), 3),
                              t=round(ed.mean() / (ed.std(ddof=1) / np.sqrt(len(g))), 2) if len(g) > 2 else 0))
    pd.set_option("display.width", 220)
    print("=== pooled, by timeframe ===")
    print(t.groupby(["tf", "kind", "exit", "per"]).apply(agg, include_groups=False).to_string())
    print("\n=== VALID V, 2R exit, by symbol ===")
    print(t[(t.kind == "VALID V") & (t.exit == 2.0)].groupby(["tf", "sym", "per"]).apply(agg, include_groups=False).to_string())


if __name__ == "__main__":
    main()
