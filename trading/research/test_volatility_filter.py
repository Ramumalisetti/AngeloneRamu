"""Test Volatility / Range Filter on Intraday Options Spreads.
Hypothesis:
When Average Daily Range < 220 pts (compressed range/dead volatility), do NOT trade breakout spreads.
When Daily Range/ATR is expanding (> 220 pts), trade the ICT displacement.
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from trading.research.backtest_2026_options import backtest_intraday_options, LOT_SIZES

df_nifty_all = backtest_intraday_options("NIFTY")
df_bn_all = backtest_intraday_options("BANKNIFTY")

# Calculate daily range for each day from 5m data
df_n_raw = pd.read_csv(PROJECT_ROOT / "data" / "2026_mar_nov_intraday" / "NIFTY_5m.csv")
df_n_raw["datetime"] = pd.to_datetime(df_n_raw["datetime"])
df_n_raw["date"] = df_n_raw["datetime"].dt.date
d_range = df_n_raw.groupby("date").agg({"high": "max", "low": "min"})
d_range["day_range"] = d_range["high"] - d_range["low"]
# 5-day rolling average range
d_range["range_ma5"] = d_range["day_range"].rolling(5).mean()

# Merge with trades
for df in [df_nifty_all, df_bn_all]:
    df["date"] = pd.to_datetime(df["entry_time"]).dt.date
    df["day_range"] = df["date"].map(d_range["day_range"])
    df["range_ma5"] = df["date"].map(d_range["range_ma5"])

print("=" * 100)
print("ANALYSIS: WHAT HAPPENS WHEN WE FILTER BY VOLATILITY (DAY RANGE MA5 >= 220 PTS)?")
print("=" * 100)

for sym, df in [("NIFTY", df_nifty_all), ("BANKNIFTY", df_bn_all)]:
    # Unfiltered
    u_win = df[df["spread_pnl"] > 0]
    u_loss = df[df["spread_pnl"] < 0]
    u_net = df["spread_pnl"].sum()
    u_pf = u_win["spread_pnl"].sum() / abs(u_loss["spread_pnl"].sum()) if len(u_loss) > 0 else 99

    # Filtered: Only trade when 5-day average range >= 220 pts
    filtered = df[df["range_ma5"] >= 220]
    f_win = filtered[filtered["spread_pnl"] > 0]
    f_loss = filtered[filtered["spread_pnl"] < 0]
    f_net = filtered["spread_pnl"].sum()
    f_wr = len(f_win) / len(filtered) * 100 if len(filtered) > 0 else 0
    f_pf = f_win["spread_pnl"].sum() / abs(f_loss["spread_pnl"].sum()) if len(f_loss) > 0 else 99

    print(f"\n--- {sym} ---")
    print(f"RAW (UNFILTERED) : Trades={len(df)} | Net P&L=Rs {u_net:+,.2f} | PF={u_pf:.2f}")
    print(f"VOLATILITY FILTER: Trades={len(filtered)} | Win Rate={f_wr:.1f}% | Net P&L=Rs {f_net:+,.2f} | PF={f_pf:.2f}")

    print("\nFiltered Monthly Breakdown:")
    for m in sorted(filtered["month"].unique()):
        sub = filtered[filtered["month"] == m]
        m_net = sub["spread_pnl"].sum()
        m_w = sub[sub["spread_pnl"] > 0]
        m_wr = len(m_w) / len(sub) * 100 if len(sub) > 0 else 0
        print(f"  {m:<16}: Trades={len(sub):<2} | WinRate={m_wr:<5.1f}% | Net=Rs {m_net:+12,.2f}")
