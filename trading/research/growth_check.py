"""Growth check — is the business behind a technical signal still growing?

For each NSE symbol, pulls CURRENT fundamentals from Yahoo Finance (yfinance):
  - revenue growth and earnings growth (latest quarter, year on year, as Yahoo reports them)
  - the last 4-5 quarters of revenue and net income (to see whether growth is accelerating)
  - ROE, debt/equity, profit margin, trailing P/E, market cap
and labels it:
  GROWING   revenue growth >= 10% AND earnings growth >= 15%
  MIXED     one of the two
  WEAK      neither (or both negative)

Limitation: these are TODAY's numbers. Historical point-in-time fundamentals are not available here,
so whether "52w-high breakout + growth" beat the breakout alone cannot be backtested — treat the label
as information next to a tested technical signal, not as a tested rule. Yahoo data can be missing or
stale for smaller Indian companies.

Usage:
  python trading/research/growth_check.py PNB CIPLA FLUOROCHEM
"""

from __future__ import annotations

import sys
import time

import pandas as pd


def _pct(x):
    try:
        return None if x is None else round(float(x) * 100, 1)
    except (TypeError, ValueError):
        return None


def quarterly_trend(t) -> str:
    """Revenue / net income for the last few quarters, oldest -> newest, in Rs crore."""
    try:
        q = t.quarterly_income_stmt
        if q is None or q.empty:
            return ""
        rev = q.loc["Total Revenue"] if "Total Revenue" in q.index else None
        ni = q.loc["Net Income"] if "Net Income" in q.index else None
        cols = list(q.columns)[:5][::-1]
        parts = []
        for c in cols:
            r = rev[c] / 1e7 if rev is not None and pd.notna(rev[c]) else None
            n = ni[c] / 1e7 if ni is not None and pd.notna(ni[c]) else None
            parts.append(f"{pd.Timestamp(c):%b%y}: rev {r:,.0f} / NI {n:,.0f}" if r is not None and n is not None else "")
        return " | ".join(p for p in parts if p)
    except Exception:
        return ""


def check(symbols: list[str], pause: float = 0.6) -> pd.DataFrame:
    import yfinance as yf
    rows = []
    for sym in symbols:
        t = yf.Ticker(f"{sym}.NS")
        try:
            info = t.info or {}
        except Exception as e:
            rows.append({"symbol": sym, "label": "NO DATA", "note": str(e)[:80]})
            continue
        rg, eg = _pct(info.get("revenueGrowth")), _pct(info.get("earningsGrowth"))
        good_r, good_e = (rg is not None and rg >= 10), (eg is not None and eg >= 15)
        label = "GROWING" if good_r and good_e else ("MIXED" if good_r or good_e else
                                                      ("NO DATA" if rg is None and eg is None else "WEAK"))
        de = info.get("debtToEquity")
        rows.append({
            "symbol": sym, "label": label, "name": info.get("longName") or info.get("shortName") or sym,
            "revenue_growth_%": rg, "earnings_growth_%": eg,
            "roe_%": _pct(info.get("returnOnEquity")),
            "profit_margin_%": _pct(info.get("profitMargins")),
            "debt_to_equity": round(de / 100, 2) if isinstance(de, (int, float)) else None,
            "pe": round(info["trailingPE"], 1) if isinstance(info.get("trailingPE"), (int, float)) else None,
            "mcap_cr": round(info["marketCap"] / 1e7) if isinstance(info.get("marketCap"), (int, float)) else None,
            "quarters": quarterly_trend(t),
        })
        time.sleep(pause)
    return pd.DataFrame(rows)


def main():
    syms = sys.argv[1:] or ["PNB"]
    df = check(syms)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 120)
    print(df.drop(columns=["quarters"]).to_string(index=False))
    for _, r in df.iterrows():
        if r.get("quarters"):
            print(f"\n{r['symbol']} quarters (Rs cr): {r['quarters']}")


if __name__ == "__main__":
    main()
