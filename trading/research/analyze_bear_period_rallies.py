"""Scan all 48 stocks to find which bucked the trend and rallied during bear periods.
1. March 2026 Crash (NIFTY fell -10.19%)
2. August-September 2026 Correction (NIFTY fell -8.6%)
3. November 2026 Monster Rally (NIFTY +9.24%)
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DAILY_DIR = PROJECT_ROOT / "data" / "2026_mar_nov_daily"

df_nifty = pd.read_csv(DAILY_DIR / "NIFTY.csv")
df_nifty["datetime"] = pd.to_datetime(df_nifty["datetime"])
df_nifty.sort_values("datetime", inplace=True)
df_nifty.reset_index(drop=True, inplace=True)

files = [f for f in DAILY_DIR.glob("*.csv") if f.name not in ["NIFTY.csv", "BANKNIFTY.csv"]]

periods = [
    ("March 2026 Plunge", "2026-03-01", "2026-03-31"),
    ("Aug-Sep 2026 Correction", "2026-08-01", "2026-09-30"),
    ("Nov 2026 Mega Rally", "2026-11-01", "2026-11-29"),
    ("Full 9-Month Period (Mar-Nov 2026)", "2026-03-01", "2026-11-29")
]

print("=" * 110)
print("IDENTIFYING COUNTER-TREND RUNNERS & BIG RALLIES DURING BEAR PHASES IN 2026")
print("=" * 110)

for pname, s_date, e_date in periods:
    n_sub = df_nifty[(df_nifty["datetime"] >= s_date) & (df_nifty["datetime"] <= e_date)]
    n_ret = ((n_sub.iloc[-1]["close"] / n_sub.iloc[0]["open"]) - 1.0) * 100.0

    stock_results = []
    for f in files:
        sym = f.stem
        df = pd.read_csv(f)
        df["datetime"] = pd.to_datetime(df["datetime"])
        sub = df[(df["datetime"] >= s_date) & (df["datetime"] <= e_date)]
        if len(sub) < 5:
            continue
        p_start = sub.iloc[0]["open"]
        p_end = sub.iloc[-1]["close"]
        p_max = sub["high"].max()
        p_min = sub["low"].min()
        ret = ((p_end / p_start) - 1.0) * 100.0
        max_run = ((p_max / p_start) - 1.0) * 100.0
        rs_alpha = ret - n_ret  # Alpha over Nifty

        stock_results.append({
            "symbol": sym,
            "start_p": p_start,
            "end_p": p_end,
            "return_pct": ret,
            "max_rally_pct": max_run,
            "alpha_vs_nifty": rs_alpha
        })

    df_res = pd.DataFrame(stock_results)
    print(f"\n--- {pname} (NIFTY Return: {n_ret:+.2f}%) ---")
    print(f"Top 10 Stocks that Rallied / Beat NIFTY:")
    top_stocks = df_res.sort_values("return_pct", ascending=False).head(10)
    print(top_stocks[["symbol", "return_pct", "max_rally_pct", "alpha_vs_nifty"]].to_string(index=False))
