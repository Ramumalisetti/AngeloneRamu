"""ETF 'average down' strategies vs a plain SIP — NIFTY index (NIFTYBEES proxy) and BANKNIFTY, 2010-2026.

Same money for everyone: Rs 10,000 arrives on the first session of every month. Price index only (ETF
dividends ~1.2%/yr would add to every strategy alike). Cost 0.1% per trade.

  SIP              invest the Rs 10,000 at the first session's close every month
  DIP_5 / DIP_10   keep the cash; invest ALL accumulated cash whenever the index closes >= 5% / 10% below its
                   52-week high (then wait until it makes a new high before the next 'dip' buy); cash earns 6%
  LADDER           average down: each month's cash split into 4 parts, bought at -2%, -4%, -6%, -8% from the
                   month's first close; parts not filled by month end are bought at the last close
  ETF_SHOP         trading style (popular YouTube 'ETF strategy'): buy Rs 10k lot when close < 20-DMA; average
                   down with another lot every further -2.5% from the last buy; sell each lot (LIFO) at +6%.
                   Capital is whatever has arrived; unused cash earns 6%.
Reported: final value, money invested, XIRR, worst fall of the portfolio, cash left idle.

Usage:
  python trading/research/etf_average_down_lab.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MONTHLY, COST, CASH_RATE = 10_000.0, 0.001, 0.06


def load(name: str) -> pd.Series:
    n = pd.read_csv(PROJECT_ROOT / "data" / "index_daily" / f"{name}_1D.csv")
    n["date"] = pd.to_datetime(n["datetime"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
    return n.set_index("date")["close"]


def xirr(flows: list[tuple[pd.Timestamp, float]]) -> float:
    t0 = flows[0][0]
    yrs = np.array([(d - t0).days / 365.25 for d, _ in flows])
    cf = np.array([v for _, v in flows])
    lo, hi = -0.9, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if (cf / (1 + mid) ** yrs).sum() > 0:
            lo = mid
        else:
            hi = mid
    return mid * 100


def simulate(c: pd.Series, strat: str) -> dict:
    dates = c.index
    first = ~pd.Series(dates.to_period("M"), index=dates).duplicated().values
    last_of_month = np.r_[dates.to_period("M")[1:] != dates.to_period("M")[:-1], True]
    hi52 = c.rolling(252, min_periods=60).max().values
    sma20 = c.rolling(20).mean().values
    cash = units = 0.0
    invested, flows, values = 0.0, [], []
    lots, last_buy = [], None          # ETF_SHOP: list of (units, price)
    dip_armed = True
    ladder = []                        # pending (price_level, amount)
    month_open = None
    for i, d in enumerate(dates):
        px = c.iat[i]
        cash *= (1 + CASH_RATE) ** (1 / 252)
        if first[i]:
            cash += MONTHLY
            invested += MONTHLY
            flows.append((d, -MONTHLY))
            month_open = px
            if strat == "LADDER":
                ladder += [(px * (1 - k / 100), MONTHLY / 4) for k in (2, 4, 6, 8)]

        def buy(amount):
            nonlocal cash, units
            amount = min(amount, cash)
            if amount <= 0:
                return 0.0
            u = amount * (1 - COST) / px
            units += u
            cash -= amount
            return u

        if strat == "SIP" and first[i]:
            buy(MONTHLY)
        elif strat.startswith("DIP"):
            lvl = int(strat.split("_")[1])
            if px >= hi52[i] * 0.999:
                dip_armed = True
            if dip_armed and np.isfinite(hi52[i]) and px <= hi52[i] * (1 - lvl / 100):
                buy(cash)
                dip_armed = False
            elif not dip_armed and cash > 0 and px <= hi52[i] * (1 - 2 * lvl / 100):
                buy(cash)                                   # deeper fall: put new cash to work too
        elif strat == "LADDER":
            keep = []
            for lv, amt in ladder:
                if px <= lv:
                    buy(amt)
                else:
                    keep.append((lv, amt))
            ladder = keep
            if last_of_month[i] and ladder:
                buy(sum(a for _, a in ladder))
                ladder = []
        elif strat == "ETF_SHOP":
            # sell lots that reached +6% (LIFO: newest first)
            for u, p in sorted(lots, key=lambda x: -x[1]):
                pass
            keep = []
            for u, p in lots:
                if px >= p * 1.06:
                    cash += u * px * (1 - COST)
                    units -= u
                else:
                    keep.append((u, p))
            lots = keep
            last_buy = lots[-1][1] if lots else None
            if np.isfinite(sma20[i]) and px < sma20[i] and cash >= MONTHLY:
                if last_buy is None or px <= last_buy * 0.975:
                    u = buy(MONTHLY)
                    if u:
                        lots.append((u, px))
        values.append(cash + units * px)
    v = pd.Series(values, index=dates)
    final = v.iat[-1]
    flows.append((dates[-1], final))
    held = (v - pd.Series(np.nan, index=dates))
    dd = ((v / v.cummax()) - 1).min() * 100
    return {"Final Rs": round(final), "Invested Rs": round(invested), "Profit Rs": round(final - invested),
            "XIRR %": round(xirr(flows), 2), "Worst fall %": round(dd, 1), "Cash idle at end Rs": round(cash)}


def main():
    pd.set_option("display.width", 220)
    for name in ("NIFTY", "BANKNIFTY"):
        c = load(name)
        for lab, s, e in (("2010-2026", "2010-01-01", "2026-12-31"), ("2010-2019", "2010-01-01", "2019-12-31"),
                          ("2020-2026", "2020-01-01", "2026-12-31")):
            cc = c[(c.index >= s) & (c.index <= e)]
            rows = [{"Strategy": k, **simulate(cc, k)} for k in ("SIP", "DIP_5", "DIP_10", "LADDER", "ETF_SHOP")]
            print(f"\n{name} {lab}  (Rs 10,000 every month)")
            print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
