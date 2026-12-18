"""Script to evaluate strategy baseline and requested variants matrix."""

import sys
from pathlib import Path
from datetime import time as dtime
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.research.angel_backtest import generate_synthetic_data, run_crudeoil_backtest, BacktestConfig

def evaluate_variants():
    df = generate_synthetic_data(days=90)

    configs = [
        ("Baseline (SL 1.5, Tgt 3.0, ST 10/3, Chop<50)", BacktestConfig(sl_atr_mult=1.5, tgt_atr_mult=3.0, st_period=10, st_multiplier=3.0, chop_threshold=50.0)),
        ("SL 1.0, Tgt 2.0", BacktestConfig(sl_atr_mult=1.0, tgt_atr_mult=2.0)),
        ("SL 2.0, Tgt 3.0", BacktestConfig(sl_atr_mult=2.0, tgt_atr_mult=3.0)),
        ("Supertrend (7, 3)", BacktestConfig(st_period=7, st_multiplier=3.0)),
        ("Supertrend (10, 2)", BacktestConfig(st_period=10, st_multiplier=2.0)),
        ("Chop < 45", BacktestConfig(chop_threshold=45.0)),
        ("No Chop Filter", BacktestConfig(chop_threshold=None)),
        ("Longs Only", BacktestConfig(trade_side="LONG_ONLY")),
        ("Shorts Only", BacktestConfig(trade_side="SHORT_ONLY")),
        ("Window 09:00 - 14:00", BacktestConfig(entry_start_time=dtime(9, 0), entry_end_time=dtime(14, 0))),
        ("Window 14:00 - 19:00", BacktestConfig(entry_start_time=dtime(14, 0), entry_end_time=dtime(19, 0))),
        ("Window 19:00 - 22:30", BacktestConfig(entry_start_time=dtime(19, 0), entry_end_time=dtime(22, 30))),
    ]

    print(f"{'Variant Name':<42} | {'Trades':>6} | {'Win%':>6} | {'PF':>6} | {'Net Rs':>10} | {'Expectancy':>10} | {'Max DD':>9}")
    print("-" * 105)
    for name, cfg in configs:
        trades, summary = run_crudeoil_backtest(df, cfg)
        print(f"{name:<42} | {summary['Total Trades']:>6} | {summary['Win Rate (%)']:>6.1f} | {str(summary['Profit Factor']):>6} | {summary['Net P&L (Rs)']:>10.2f} | {summary['Expectancy (Rs/trade)']:>10.2f} | {summary['Max Drawdown (Rs)']:>9.2f}")

if __name__ == "__main__":
    evaluate_variants()
