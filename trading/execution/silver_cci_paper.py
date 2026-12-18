"""PAPER track: SILVERM 1-hour FAST CCI THRUST, both sides (user approved 16 Dec 2026 night).

Rule = trading/research/cci_thrust_mcx_lab.py, user setting L90 / P80 / N3, MOM, hold 2 hourly candles:
  BUY  : closed 1h candle where CCI(20) crosses above +90 and CCI was <= -80 in one of the previous 3 candles
  SELL : CCI crosses below -90 and CCI was >= +80 in one of the previous 3 candles
  entry: next 1h candle's open | exit: close of the 2nd candle (entry candle included) or the session's last candle
  cost : 22 points + 0.01% CTT; Rs = points x 5 (SILVERM lot = 5 kg)
1h candles = 15m candles grouped by clock hour (09:00-10:00, ...), the same as the backtest loader.
Backtest Sep 2025-Dec 2026: 39 trades, ~Rs +3.2k per lot per trade, all quarters positive, but too few trades
to pass the protocol (26 in-sample) -> WATCH item, not validated.
Column `morning` = the signal candle was the session's first candle (09:00). User asked to ignore those (16 Dec);
backtest says they carry a large part of the profit (39 -> 26 trades, total Rs 1.25L -> 0.71L), so both are tracked.
Review ~Mar 2027:  python trading/execution/silver_cci_paper.py --report
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LOG = ROOT / "data" / "paper_trades" / "silver_cci_1h.csv"
START = pd.Timestamp("2026-12-17")
HOLD, COST, RS = 2, 22.0, 5


def to_1h(d15: pd.DataFrame) -> pd.DataFrame:
    """Completed 15m candles -> completed 1h candles (an hour is complete when its last 15m candle has closed)."""
    d = (d15.set_index("ts").groupby(pd.Grouper(freq="1h"))
         .agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
              n=("close", "size")).dropna().reset_index())
    last15 = d15.ts.iat[-1]
    # drop the current hour if its 4th quarter (or the day's last candle) has not closed yet
    if len(d) and d.ts.iat[-1] + pd.Timedelta(minutes=45) > last15 and d.ts.iat[-1].date() == pd.Timestamp.now().date():
        d = d.iloc[:-1]
    d["day"] = d.ts.dt.date
    return d.reset_index(drop=True)


def update(d1h: pd.DataFrame, symbol: str) -> list[str]:
    from trading.execution.stochrsi_alerts import cci
    from trading.research.cci_thrust_mcx_lab import thrust
    from trading.research.stochrsi_angle_adx_mcx_lab import trades_for
    d = d1h[["ts", "open", "high", "low", "close", "day"]].reset_index(drop=True)
    c = cci(d).values
    up, dn = thrust(c, 90.0, 80.0, 3)
    not_last = np.r_[d.day.values[1:] == d.day.values[:-1], False]
    first = np.r_[True, d.day.values[1:] != d.day.values[:-1]]
    parts = []
    for m, sd in ((up, 1), (dn, -1)):
        x = trades_for(d, np.flatnonzero(m & not_last), HOLD, sd, COST)
        if len(x):
            x = x[(x.ext < len(d) - 1) | (x.ext - x.ent + 1 == HOLD)]
            parts.append(x.assign(side=sd))
    if not parts:
        return []
    t = pd.concat(parts, ignore_index=True)
    t["ts_in"], t["ts_out"] = d.ts.values[t.ent], d.ts.values[t.ext]
    t = t[pd.to_datetime(t.ts_in) >= START]
    if t.empty:
        return []
    old = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame(columns=["entry_time"])
    done = set(old["entry_time"].astype(str))
    new = []
    for r in t.itertuples():
        key = str(pd.Timestamp(r.ts_in))
        if key in done:
            continue
        new.append(dict(entry_time=key, exit_time=str(pd.Timestamp(r.ts_out) + pd.Timedelta(hours=1)), symbol=symbol,
                        side="LONG" if r.side > 0 else "SHORT", morning=bool(first[r.sig]), entry=r.px_in, exit=r.px_out,
                        gross_pts=round(r.gross_pts, 1), net_pts=round(r.net_pts, 1), rs_net=round(r.net_pts * RS)))
    if not new:
        return []
    nd = pd.DataFrame(new)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    allt = pd.concat([old, nd], ignore_index=True) if len(old) else nd
    allt.to_csv(LOG, index=False)
    lines = []
    for r in nd.itertuples():
        a, b = ("Buy", "Sell") if r.side == "LONG" else ("Sell", "Buy")
        tag = " (ఉదయం 9 గంటల candle signal)" if r.morning else ""
        lines.append(f"🧪 *Silver 1h CCI paper*{tag}\n   {a} {r.entry_time[11:16]} @ {r.entry:,.0f} → {b} "
                     f"{r.exit_time[11:16]} @ {r.exit:,.0f} | ₹{r.rs_net:+,.0f}/lot (ఖర్చు తీసేసి)")
    m = allt.morning.astype(str).str.lower() == "true"
    lines.append(f"   మొత్తం: {len(allt)} trades | ₹{allt.rs_net.sum():+,.0f} | ఉదయం candle వదిలేస్తే: "
                 f"{int((~m).sum())} trades | ₹{allt.rs_net[~m].sum():+,.0f}")
    return lines


def report():
    if not LOG.exists():
        print("no trades yet")
        return
    t = pd.read_csv(LOG)
    print(t.tail(20).to_string(index=False))
    m = t.morning.astype(str).str.lower() == "true"
    for lab, a in (("all", t), ("skip morning", t[~m])):
        if len(a):
            print(f"{lab}: {len(a)} trades | win {(a.rs_net > 0).mean() * 100:.0f}% | avg Rs {a.rs_net.mean():+.0f} | total Rs {a.rs_net.sum():+,.0f}")


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
