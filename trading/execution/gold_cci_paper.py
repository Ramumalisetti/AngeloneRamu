"""PAPER track: GOLDM 15m short when CCI(20) crosses below -100 (user approved 17 Dec 2026).

Rule = the backtest cell in trading/research/cci_cross_mcx_lab.py (DN_MOM, level 100, no ADX, hold 4 bars):
  signal : closed 15m candle where CCI goes from >= -100 to < -100
  entry  : SHORT 1 GOLDM lot at the NEXT candle's open
  exit   : close of the 4th candle (entry candle included, ~60 min), or the session's last candle
  cost   : 18 points (slippage 10 + Rs 80) + 0.01% CTT;  Rs = points x 10
Backtest (Sep 2025-Dec 2026): ~Rs +120 per lot per trade, PF ~1.1-1.4, 4 of 6 quarters positive. Borderline, NOT validated.
Called from stochrsi_alerts.py on every 15m GOLDM check; trades are rebuilt from the candles with the backtest
engine itself, so paper fills match the backtest exactly. Never places orders.
Second exit logged for the same entries (user, 16 Dec 2026): stop when CCI closes back above -100 -> next open.
Backtest of that exit: IS Rs -156 / OOS Rs +107 per trade (PF 0.91 / 1.08) = worse than the 1-hour hold; tracked to compare.
Review ~Mar 2027:  python trading/execution/gold_cci_paper.py --report
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LOG = ROOT / "data" / "paper_trades" / "gold_cci_short.csv"
START = pd.Timestamp("2026-12-17")
HOLD, COST, RS, LEVEL = 4, 18.0, 10, 100.0
THRUST_HOLD = 8


def cci_exit_trades(d: pd.DataFrame, c: np.ndarray, idx: np.ndarray) -> pd.DataFrame:
    """User's exit (16 Dec 2026): out when CCI CLOSES back above -100 (filled at the next candle's open), or at the
    session's last candle. Only trades whose exit is already known are returned."""
    o, cl, day = d.open.values, d.close.values, d.day.values
    n = len(d)
    last = np.r_[day[1:] != day[:-1], False]                # last candle of a day that is already over
    rows = []
    for i in idx:
        e = i + 1
        if e >= n or day[e] != day[i]:
            continue
        j, px, x = e, None, None
        while j < n:
            if c[j] > -LEVEL and j + 1 < n and day[j + 1] == day[j]:
                px, x = o[j + 1], j + 1
                break
            if last[j]:
                px, x = cl[j], j
                break
            j += 1
        if px is None:
            continue                                        # still open
        g = -(px - o[e])
        rows.append((i, e, x, o[e], px, g, g - COST - 0.0001 * px))
    return pd.DataFrame(rows, columns=["sig", "ent", "ext", "px_in", "px_out", "gross_pts", "net_pts"])


def update(d: pd.DataFrame, symbol: str) -> list[str]:
    """d = completed GOLDM 15m candles. Logs two exits for the SAME entries:
       1H  = hold 4 candles (the backtest rule, ~Rs +120/trade)
       CCI = user's stop: CCI back above -100 (backtest IS -156 / OOS +107 Rs per trade, i.e. worse)
    Returns Telegram lines for newly closed trades."""
    from trading.execution.stochrsi_alerts import cci
    from trading.research.stochrsi_angle_adx_mcx_lab import trades_for
    d = d[["ts", "open", "high", "low", "close"]].copy().reset_index(drop=True)
    d["day"] = d.ts.dt.date
    c = cci(d).values
    prev = np.r_[np.nan, c[:-1]]
    not_last = np.r_[d.day.values[1:] == d.day.values[:-1], False]
    idx = np.flatnonzero((prev >= -LEVEL) & (c < -LEVEL) & not_last)
    t1 = trades_for(d, idx, HOLD, -1, COST)
    if not t1.empty:   # final only when the hold-th candle is done, or a later candle exists (day ended)
        t1 = t1[(t1.ext < len(d) - 1) | (t1.ext - t1.ent + 1 == HOLD)].assign(exit_rule="1H", exit_px_time=lambda x: 15)
    if not t1.empty:
        t1 = t1.assign(side=-1)
    t2 = cci_exit_trades(d, c, idx)
    if not t2.empty:
        t2 = t2.assign(exit_rule="CCI", exit_px_time=lambda x: 0, side=-1)   # CCI exit fills at the exit candle's OPEN
    # THRUST2H (16 Dec 2026 night): fast CCI thrust, BOTH sides, hold 8 candles (~2 h). Backtest GOLDM 15m:
    # 192 trades / 15 months, ~Rs +880 per lot per trade, all 6 quarters positive combined, worst trade Rs -35.7k.
    from trading.research.cci_thrust_mcx_lab import thrust
    up, dn = thrust(c, 90.0, 80.0, 3)
    t3 = []
    for m, sd in ((up, 1), (dn, -1)):
        x = trades_for(d, np.flatnonzero(m & not_last), THRUST_HOLD, sd, COST)
        if not x.empty:
            x = x[(x.ext < len(d) - 1) | (x.ext - x.ent + 1 == THRUST_HOLD)]
            t3.append(x.assign(exit_rule="THRUST2H", exit_px_time=15, side=sd))
    first = np.r_[True, d.day.values[1:] != d.day.values[:-1]]   # morning (first) candle flag, user 16 Dec 2026
    parts = [x for x in [t1, t2, *t3] if len(x)]
    t = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if t.empty:
        return []
    t["ts_in"], t["ts_out"] = d.ts.values[t.ent], d.ts.values[t.ext]
    t = t[pd.to_datetime(t.ts_in) >= START]
    if t.empty:
        return []
    old = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame(columns=["entry_time", "exit_rule"])
    if "exit_rule" not in old.columns:
        old["exit_rule"] = "1H"
    done = set(zip(old["entry_time"].astype(str), old["exit_rule"].astype(str)))
    new = []
    for r in t.itertuples():
        key = str(pd.Timestamp(r.ts_in))
        if (key, r.exit_rule) in done:
            continue
        new.append(dict(entry_time=key, exit_time=str(pd.Timestamp(r.ts_out) + pd.Timedelta(minutes=int(r.exit_px_time))),
                        symbol=symbol, side="LONG" if r.side > 0 else "SHORT", exit_rule=r.exit_rule, entry=r.px_in, exit=r.px_out,
                        gross_pts=round(r.gross_pts, 1), net_pts=round(r.net_pts, 1), rs_net=round(r.net_pts * RS),
                        morning=bool(first[r.sig])))
    if not new:
        return []
    nd = pd.DataFrame(new)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    allt = pd.concat([old, nd], ignore_index=True) if len(old) else nd
    allt.to_csv(LOG, index=False)
    lab = {"1H": "-100 short, 1 గంట exit", "CCI": "-100 short, CCI -100 పైకి exit (మీ stop)",
           "THRUST2H": "fast CCI thrust, 2 గంటల exit"}
    lines = []
    for r in nd.itertuples():
        a, b = ("Buy", "Sell") if r.side == "LONG" else ("Sell", "Buy")
        lines.append(f"🧪 *Gold CCI paper* — {lab[r.exit_rule]}\n"
                     f"   {a} {r.entry_time[11:16]} @ {r.entry:,.0f} → {b} {r.exit_time[11:16]} @ {r.exit:,.0f} | "
                     f"₹{r.rs_net:+,.0f}/lot (ఖర్చు తీసేసి)")
    for k in ("THRUST2H", "1H", "CCI"):
        a = allt[allt.exit_rule == k]
        if len(a):
            lines.append(f"   మొత్తం {lab[k]}: {len(a)} trades | గెలుపు {(a.rs_net > 0).mean() * 100:.0f}% | ₹{a.rs_net.sum():+,.0f}")
            if k == "THRUST2H" and "morning" in a:
                nm = a[a.morning.astype(str).str.lower() != "true"]
                lines.append(f"      ఉదయం candle వదిలేస్తే: {len(nm)} trades | ₹{nm.rs_net.sum():+,.0f}")
    return lines


def report():
    if not LOG.exists():
        print("no trades yet")
        return
    t = pd.read_csv(LOG)
    print(t.tail(20).to_string(index=False))
    for k, a in t.groupby(t.get("exit_rule", pd.Series("1H", index=t.index))):
        print(f"{k}: {len(a)} trades | win {(a.rs_net > 0).mean() * 100:.0f}% | avg Rs {a.rs_net.mean():+.0f} | total Rs {a.rs_net.sum():+,.0f}")


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
