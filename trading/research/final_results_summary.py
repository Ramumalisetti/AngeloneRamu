"""Consolidated results of every tested strategy: trades, win rate, money, drawdown.

Reads the trade logs written by:
  - nifty_swing_strategies.py      (NIFTY index swing, 2010-2026)
  - efi_obv_vp_strategy.py         (Nifty 50 stock swing, 2015-2026)
  - backtest_7agent_ict_mcx.py     (MCX 15 months, BANKNIFTY/NIFTY intraday)

Money basis:
  - Index / MCX: Rs per 1 lot (NIFTY 65, BANKNIFTY 30, GOLDM/CRUDEOILM 10 x price points), net of costs
  - Stocks: Rs 10 lakh capital, 10 slots of Rs 1 lakh, signals taken first-come (max 10 open)
Drawdown = largest fall of cumulative realised P&L (by exit date).

Usage:
  python trading/research/final_results_summary.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BT = PROJECT_ROOT / "data" / "backtests"


def money_stats(pnl: pd.Series, exit_dates: pd.Series, years: float) -> dict:
    order = np.argsort(pd.to_datetime(exit_dates).values)
    cum = pnl.values[order].cumsum()
    dd = (np.maximum.accumulate(np.maximum(cum, 0)) - cum).max() if len(cum) else 0
    return {"Trades": len(pnl), "Trades/yr": round(len(pnl) / years, 1), "Win %": round((pnl > 0).mean() * 100, 1),
            "Net Rs": int(pnl.sum()), "Rs/yr": int(pnl.sum() / years), "Max DD Rs": int(dd),
            "Avg win Rs": int(pnl[pnl > 0].mean()) if (pnl > 0).any() else 0,
            "Avg loss Rs": int(pnl[pnl <= 0].mean()) if (pnl <= 0).any() else 0}


def years_between(a, b) -> float:
    return max((pd.Timestamp(b) - pd.Timestamp(a)).days / 365.25, 0.1)


def main():
    rows = []

    # 1) NIFTY index swing (per 1 lot of 65)
    ns = pd.read_csv(BT / "nifty_swing" / "trades.csv", parse_dates=["entry_date", "exit_date"])
    yrs = years_between("2010-10-25", "2026-12-03")
    for strat, label, verdict in (("S8 Turn-of-Month", "NIFTY swing: Turn-of-Month", "PASSED all rules"),
                                  ("S5 EMA 20/50 Swing", "NIFTY swing: EMA 20/50 trend", "Near-miss (few trades)"),
                                  ("S1 Trend Pullback (RSI-2)", "NIFTY swing: RSI-2 pullback", "Watchlist only")):
        t = ns[ns["strategy"] == strat]
        oos = t[t["entry_date"] >= "2020-01-01"]
        rows.append({"Segment": "Index swing", "Strategy": label, "Basis": "1 lot (65)", "Period": "2010-26",
                     **money_stats(t["rs_per_lot"], t["exit_date"], yrs),
                     "Since 2020 Rs/yr": int(oos["rs_per_lot"].sum() / years_between("2020-01-01", "2026-12-03")),
                     "Verdict": verdict})

    # 2) Nifty 50 stock swing (Rs 10 lakh, 10 x Rs 1 lakh)
    sys.path.insert(0, str(PROJECT_ROOT))
    st = pd.read_csv(BT / "efi_obv_vp" / "trades.csv", parse_dates=["entry_date", "exit_date"])
    for variant, label, verdict in (("BASE: Band+EFI+OBV+Trend", "Stocks: Band+EFI+OBV+Trend", "PASSED both periods"),
                                    ("BASE + LVN entry", "Stocks: + Volume Profile LVN entry", "Failed 2021-26")):
        t = st[st["variant"] == variant].sort_values(["entry_date", "symbol"])
        taken, open_until = [], []
        for _, r in t.iterrows():                       # 10 slots, first-come
            open_until = [x for x in open_until if x > r["entry_date"]]
            if len(open_until) < 10:
                open_until.append(r["exit_date"]); taken.append(r)
        tk = pd.DataFrame(taken)
        pnl = tk["ret_pct"] / 100 * 100_000
        yrs_s = years_between(tk["entry_date"].min(), "2026-12-03")
        oos = tk[tk["entry_date"] > "2020-12-31"]
        rows.append({"Segment": "Stock swing", "Strategy": label, "Basis": "Rs 10L, 10 slots", "Period": "2015-26",
                     **money_stats(pnl, tk["exit_date"], yrs_s),
                     "Since 2020 Rs/yr": int((oos["ret_pct"] / 100 * 100_000).sum() / years_between("2021-01-01", "2026-12-03")),
                     "Verdict": verdict})

    # 3) MCX + index intraday (per 1 lot)
    mx = pd.read_csv(BT / "7agent_ict_mcx" / "trades.csv", parse_dates=["entry_time", "exit_time"])
    picks = [
        ("MCX", "GOLDM", "ORB Breakout", "7-AGENT", "Commodity: GOLDM ORB + 7-agent", "Best MCX, 1 strong quarter"),
        ("MCX", "GOLDM", "ICT FVG Retest", "7-AGENT", "Commodity: GOLDM FVG + 7-agent", "Most consistent MCX"),
        ("MCX", "CRUDEOILM", "ORB Breakout", "RAW", "Commodity: CRUDEOILM ORB", "Weak (PF 1.15)"),
        ("MCX", "GOLDM", "ST+VWAP+MACD", "RAW", "Commodity: GOLDM live ST strategy", "AVOID"),
        ("MCX", "CRUDEOILM", "ST+VWAP+MACD", "RAW", "Commodity: CRUDEOILM live ST strategy", "AVOID"),
        ("ICT Index", "BANKNIFTY", "ORB Breakout", "7-AGENT", "Intraday: BANKNIFTY ORB + 7-agent", "Positive both periods"),
        ("ICT Index", "NIFTY", "ORB Breakout", "7-AGENT", "Intraday: NIFTY ORB + 7-agent", "AVOID"),
        ("ICT Index", "NIFTY", "ICT Liquidity Sweep", "RAW", "Intraday: NIFTY ICT sweep", "AVOID"),
    ]
    spans = {"MCX": ("2025-09-01", "2026-12-03")}
    for mkt, sym, strat, mode, label, verdict in picks:
        t = mx[(mx["market"] == mkt) & (mx["symbol"] == sym) & (mx["strategy"] == strat) & (mx["mode"] == mode)]
        if t.empty:
            continue
        if mkt == "MCX":
            yrs_m = years_between(*spans["MCX"]); period = "Sep25-Dec26"
        else:
            yrs_m = years_between("2026-03-02", "2026-11-27") + years_between("2024-08-01", "2024-10-31")
            period = "2026 + 2024 tests"
        lot = {"GOLDM": "1 lot (100g)", "CRUDEOILM": "1 lot (10 bbl)", "BANKNIFTY": "1 lot (30)", "NIFTY": "1 lot (65)"}[sym]
        rows.append({"Segment": "Commodity" if mkt == "MCX" else "Index intraday", "Strategy": label, "Basis": lot,
                     "Period": period, **money_stats(t["net_rs"], t["exit_time"], yrs_m), "Since 2020 Rs/yr": None,
                     "Verdict": verdict})

    res = pd.DataFrame(rows)
    out = BT / "final_results_summary.csv"
    res.to_csv(out, index=False)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 30)
    print(res.to_string(index=False))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
