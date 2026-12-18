"""Pushkar Raj Thakur style "ETF strategy for regular income" (YouTube, 3M+ views), tested on real ETF prices.

Rules as commonly taught:
  * Capital split into 40 units. Every trading day after the close, rank ETFs by close / SMA20 - 1.
  * BUY one unit of the ETF that is furthest BELOW its 20-DMA and not yet held.
    If every below-20DMA ETF is already held, AVERAGE: buy one more unit of the held ETF whose price is most below
    its average buy price, but only if it is >= AVG_DROP below that average.
  * SELL the whole position of any ETF whose price is >= TARGET above its average buy price. No stop-loss.
  Fills at the NEXT day's open. Cost 0.10% per side (brokerage, STT, spread). Idle cash earns CASH_RATE/yr.
Universe: data/etf_daily (Angel One daily), excluding LIQUIDBEES; an ETF joins after 60 days of history.
Compared with: NIFTYBEES lump sum bought on day 1 and held (same capital, same cash rule not needed).
Periods run separately: 2016-2020 and 2021-2026 (fresh Rs10L each).

    python -m trading.research.etf_shopping_lab
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CAP, UNITS, COST, CASH_RATE = 1_000_000, 40, 0.001, 0.06


def load():
    px = {}
    for f in (ROOT / "data/etf_daily").glob("*.csv"):
        if f.stem == "LIQUIDBEES":
            continue
        d = pd.read_csv(f, parse_dates=["dt"])
        d["dt"] = d["dt"].dt.tz_localize(None).dt.normalize()
        s = d.set_index("dt")
        r = s["close"].pct_change().abs()
        if (r > 0.25).any():             # unit splits / bad ticks -> drop the ETF
            print("skip (split/bad tick):", f.stem)
            continue
        px[f.stem] = s[["open", "close"]]
    o = pd.DataFrame({k: v["open"] for k, v in px.items()}).sort_index()
    c = pd.DataFrame({k: v["close"] for k, v in px.items()}).sort_index()
    return o, c


def run(o, c, start, end, target=0.06, avg_drop=0.03):
    o, c = o.loc[start:end], c.loc[start:end]
    full_c = c
    cv = c.ffill()                      # last known price for valuation / sell checks on missing days
    sma = full_c.rolling(20).mean()
    age = full_c.notna().cumsum()
    unit = CAP / UNITS
    cash, pos = CAP, {}                 # pos[sym] = [qty, cost]
    realized, rows = [], []
    days = c.index
    pending = []
    for i, t in enumerate(days):
        # execute yesterday's orders at today's open
        for side, sym in pending:
            p = o.at[t, sym]
            if np.isnan(p):
                continue
            if side == "S" and sym in pos:
                q, cost = pos.pop(sym)
                proceeds = q * p * (1 - COST)
                cash += proceeds
                realized.append((t, proceeds - cost))
            elif side == "B" and cash >= unit:
                q = unit * (1 - COST) / p
                cash -= unit
                pos.setdefault(sym, [0.0, 0.0])
                pos[sym][0] += q; pos[sym][1] += unit
        pending = []
        cash *= 1 + CASH_RATE / 252
        row_c = cv.loc[t]
        # decide at the close
        for sym, (q, cost) in pos.items():
            if q * row_c[sym] >= cost * (1 + target):
                pending.append(("S", sym))
        live = c.loc[t].notna()
        dist = (row_c / sma.loc[t] - 1)[(age.loc[t] >= 60) & live].dropna().sort_values()
        below = dist[dist < 0]
        fresh = [s for s in below.index if s not in pos]
        if fresh:
            pending.append(("B", fresh[0]))
        elif pos:
            dd = {s: row_c[s] * q / cost - 1 for s, (q, cost) in pos.items() if not np.isnan(row_c[s])}
            worst = min(dd, key=dd.get) if dd else None
            if worst and dd[worst] <= -avg_drop:
                pending.append(("B", worst))
        value = cash + sum(q * row_c[s] for s, (q, _) in pos.items() if not np.isnan(row_c[s]))
        rows.append((t, value, cash, len(pos)))
    eq = pd.DataFrame(rows, columns=["dt", "value", "cash", "n_pos"]).set_index("dt")
    rz = pd.DataFrame(realized, columns=["dt", "pnl"])
    return eq, rz, pos


def stats(eq, rz, nb, label):
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq["value"].iat[-1] / CAP) ** (1 / yrs) - 1
    dd = (eq["value"] / eq["value"].cummax() - 1).min()
    m = rz.groupby(rz["dt"].dt.to_period("M"))["pnl"].sum().reindex(
        pd.period_range(eq.index[0], eq.index[-1], freq="M"), fill_value=0)
    nb = nb.loc[eq.index[0]:eq.index[-1]].dropna()
    nb_cagr = (nb.iat[-1] / nb.iat[0]) ** (1 / yrs) - 1
    nb_dd = (nb / nb.cummax() - 1).min()
    return {"period": label, "final_L": round(eq["value"].iat[-1] / 1e5, 2), "CAGR%": round(100 * cagr, 1),
            "maxDD%": round(100 * dd, 1), "sells": len(rz),
            "avg_month_booked_rs": round(m.mean()), "months_with_booking%": round(100 * (m > 0).mean()),
            "avg_cash_idle%": round(100 * (eq["cash"] / eq["value"]).mean()),
            "NIFTYBEES_CAGR%": round(100 * nb_cagr, 1), "NIFTYBEES_maxDD%": round(100 * nb_dd, 1)}


def main():
    o, c = load()
    print("ETFs:", list(c.columns))
    nb = c["NIFTYBEES"]
    out = []
    for a, b, lab in (("2016-01-01", "2020-12-31", "2016-20"), ("2021-01-01", "2026-12-31", "2021-26")):
        for tg, ad in ((0.06, 0.03), (0.05, 0.025), (0.03, 0.02), (0.10, 0.05)):
            eq, rz, pos = run(o, c, a, b, tg, ad)
            s = stats(eq, rz, nb, lab)
            s.update({"target": tg, "avg_drop": ad, "open_at_end": len(pos)})
            out.append(s)
    d = pd.DataFrame(out)
    d.to_csv(ROOT / "data/backtests/etf_shopping.csv", index=False)
    pd.set_option("display.width", 220)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
