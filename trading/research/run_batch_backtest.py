"""Automated Batch Backtest Runner for Base Breakout Strategy.

Fetches 30-45 days of 5m historical candles across 50+ symbols from Angel One SmartAPI,
sanitizes the data, runs the Base Breakout backtest with the new entry filters,
evaluates 70/30 walk-forward split and ML classification, and generates trades.csv.
"""

import sys
import time
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.research.smartapi_client import SmartConnectClient
from trading.research.app import _load_env_creds, load_scrip_master, fetch_5m_candles
from trading.research.validate import clean_candle_data, validate_multi_symbols
from trading.research.base_breakout_backtest import (
    backtest_single_symbol,
    StrategyConfig,
    generate_summary,
    run_walk_forward_backtest,
)
from trading.research.ml_evaluator import evaluate_ml_models

DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def run_pipeline(target_symbols_count: int = 40, lookback_days: int = 35):
    print("=" * 75)
    print("      ANGEL ONE BASE BREAKOUT RESEARCH & WALK-FORWARD PIPELINE       ")
    print("=" * 75)

    # 1. Login
    creds = _load_env_creds()
    print("[1/5] Authenticating with Angel One SmartAPI...")
    client = SmartConnectClient(api_key=creds["ANGEL_API_KEY"])
    res = client.generate_session(
        client_code=creds["ANGEL_CLIENT"],
        pin=creds["ANGEL_PIN"],
        totp_secret=creds["ANGEL_TOTP_SECRET"],
    )
    if not res.get("status"):
        print("✗ Authentication failed:", res.get("message"))
        return

    print("✓ Successfully authenticated.")

    # 2. Load Universe
    print("\n[2/5] Loading Scrip Master universe...")
    universe = load_scrip_master(client)
    print(f"✓ Master loaded with {len(universe)} symbols.")

    # Prioritize: Index Futures, MCX Commodities, and top liquid NSE F&O
    priority_symbols = [
        "CRUDEOIL", "CRUDEOILM", "GOLDM", "SILVERM", "NATURALGAS", "COPPER",
        "NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY",
        "RELIANCE", "HDFCBANK", "INFY", "ICICIBANK", "SBIN", "TCS", "LT",
        "AXISBANK", "KOTAKBANK", "TATAMOTORS", "MARUTI", "BAJFINANCE", "BHARTIARTL",
        "HINDUNILVR", "ITC", "SUNPHARMA", "TITAN", "WIPRO", "TATASTEEL", "JSWSTEEL",
        "ADANIENT", "ADANIPORTS", "COALINDIA", "NTPC", "POWERGRID", "ONGC", "BPCL",
        "VEDL", "HINDALCO", "GRASIM", "TECHM", "EICHERMOT", "DIVISLAB", "CIPLA",
        "DRREDDY", "HEROMOTOCO", "BAJAJ-AUTO", "APOLLOHOSP", "INDUSINDBK", "SBILIFE",
    ]

    selected_instruments = []
    seen = set()

    # Match priority symbols first
    uni_dict = {u["name"]: u for u in universe}
    for sym in priority_symbols:
        if sym in uni_dict and sym not in seen:
            selected_instruments.append(uni_dict[sym])
            seen.add(sym)

    # Fill remaining from universe up to target_symbols_count
    for u in universe:
        if len(selected_instruments) >= target_symbols_count:
            break
        if u["name"] not in seen:
            selected_instruments.append(u)
            seen.add(u["name"])

    print(f"Selected {len(selected_instruments)} target instruments for backtesting.")

    # 3. Fetch Historical Data
    print(f"\n[3/5] Fetching {lookback_days} days of 5m candles in chunks...")
    symbol_dfs: Dict[str, pd.DataFrame] = {}
    symbol_exchanges: Dict[str, str] = {}

    for i, inst in enumerate(selected_instruments):
        name = inst["name"]
        token = inst["token"]
        exch = inst.get("exchange", "NSE")
        csv_file = DATA_DIR / f"bb_{name}.csv"

        # Check if local CSV is already fetched and fresh (> 500 rows)
        if csv_file.exists():
            try:
                cached_df = pd.read_csv(csv_file)
                cached_df["datetime"] = pd.to_datetime(cached_df["datetime"])
                cached_df = clean_candle_data(cached_df, exchange=exch)
                if len(cached_df) >= 300:
                    symbol_dfs[name] = cached_df
                    symbol_exchanges[name] = exch
                    print(f"  [{i+1}/{len(selected_instruments)}] {name} ({exch}): Reusing cached {len(cached_df)} clean bars")
                    continue
            except Exception:
                pass

        print(f"  [{i+1}/{len(selected_instruments)}] Fetching {name} ({exch}) token {token}...", end="", flush=True)
        try:
            df = fetch_5m_candles(client, token=token, exchange=exch, days=lookback_days)
            if df is not None and len(df) > 50:
                df.to_csv(csv_file, index=False)
                symbol_dfs[name] = df
                symbol_exchanges[name] = exch
                print(f" Done ({len(df)} bars)")
            else:
                print(" No data")
        except Exception as e:
            print(f" Error: {e}")
        time.sleep(0.4)

    print(f"✓ Data collection finished: {len(symbol_dfs)} symbols loaded with clean historical candles.")

    # 4. Data Validation
    print("\n[4/5] Running Data Validation & Integrity Checks...")
    val_report = validate_multi_symbols(symbol_dfs, exchanges=symbol_exchanges)
    for chk in val_report["checks"]:
        status = "✓ PASS" if chk["passed"] else "✗ FAIL"
        print(f"  {status}: {chk['check']} - {chk['detail']}")

    s = val_report.get("summary", {})
    print(f"  Summary: {s.get('symbols_count')} symbols | Total Clean Rows: {s.get('rows')} | Price Range: ₹{s.get('min_close')} - ₹{s.get('max_close')}")

    # 5. Run Backtest
    print("\n[5/5] Running Base Breakout Engine & Walk-Forward Split...")
    
    # Run with Entry Filter
    cfg_filter = StrategyConfig(
        base_bars=20,
        base_range_atr=6.0,
        vol_mult=3.0,
        body_min=0.60,
        min_chg_pct=1.0,
        ext_max_pct=2.5,
        sl_atr_mult=2.5,
        target_r_multiple=2.0,
        cost_per_trade_rs=40.0,
        filter_close_inside_base=True,
        early_exit_on_reentry=True,
    )

    all_trades = []
    for name, df in symbol_dfs.items():
        try:
            trades, _ = backtest_single_symbol(df, symbol=name, cfg=cfg_filter)
            all_trades.extend(trades)
        except Exception as e:
            pass

    all_trades.sort(key=lambda t: t.entry_time)
    summary = generate_summary(all_trades)
    wf_result = run_walk_forward_backtest(all_trades, train_ratio=0.70)

    # ML Classifier Evaluation
    first_df = next(iter(symbol_dfs.values())) if symbol_dfs else pd.DataFrame()
    ml_result = evaluate_ml_models(first_df, all_trades, train_ratio=0.70)

    # Save trades.csv
    trades_out = PROJECT_ROOT / "trades.csv"
    if all_trades:
        cols = [
            "symbol", "entry_time", "side", "entry_price", "exit_time",
            "exit_price", "sl_price", "target_price", "gross_r", "net_r",
            "slippage_pts", "cost_rs", "gross_pnl_rs", "net_pnl_rs", "exit_reason"
        ]
        rows = []
        for t in all_trades:
            rows.append({
                "symbol": t.symbol,
                "entry_time": t.entry_time.strftime("%Y-%m-%d %H:%M"),
                "side": t.side,
                "entry_price": t.entry_price,
                "exit_time": t.exit_time.strftime("%Y-%m-%d %H:%M"),
                "exit_price": t.exit_price,
                "sl_price": t.sl_price,
                "target_price": t.target_price,
                "gross_r": getattr(t, "gross_r", t.r_multiple),
                "net_r": getattr(t, "net_r", t.r_multiple),
                "slippage_pts": getattr(t, "slippage_pts", 0.0),
                "cost_rs": getattr(t, "cost_rs", 40.0),
                "gross_pnl_rs": getattr(t, "gross_pnl_rs", t.net_pnl_rs),
                "net_pnl_rs": t.net_pnl_rs,
                "exit_reason": t.exit_reason,
            })
        pd.DataFrame(rows).to_csv(trades_out, index=False)
        print(f"✓ Saved {len(all_trades)} trades to {trades_out}")

    # Output Full Report
    print("\n" + "=" * 75)
    print("                    BACKTEST PERFORMANCE SUMMARY                     ")
    print("=" * 75)
    for k, v in summary.items():
        print(f"  {k:<28}: {v}")
    print("=" * 75)

    print("\n" + "=" * 75)
    print("            WALK-FORWARD ANALYSIS (70% Train / 30% Untouched)        ")
    print("=" * 75)
    s_in = wf_result.get("in_sample", {})
    s_out = wf_result.get("out_of_sample", {})
    robust_str = "✓ ROBUST (Both Halves Profitable)" if wf_result.get("robust") else "✗ NOT ROBUST"
    print(f"  Overall Robustness Verdict: {robust_str}\n")
    print(f"  {'Metric':<25} | {'In-Sample (70%)':<20} | {'Out-of-Sample (30%)':<20}")
    print("  " + "-" * 70)
    print(f"  {'Trades':<25} | {s_in.get('Total Trades', 0):<20} | {s_out.get('Total Trades', 0):<20}")
    print(f"  {'Win Rate':<25} | {str(s_in.get('Win Rate (%)', 0)) + '%' :<20} | {str(s_out.get('Win Rate (%)', 0)) + '%' :<20}")
    print(f"  {'Profit Factor':<25} | {str(s_in.get('Profit Factor', 'N/A')):<20} | {str(s_out.get('Profit Factor', 'N/A')):<20}")
    print(f"  {'Net P&L (₹)':<25} | {str(s_in.get('Net P&L (Rs)', 0)):<20} | {str(s_out.get('Net P&L (Rs)', 0)):<20}")
    print("=" * 75)

    print("\n" + "=" * 75)
    print("                MACHINE LEARNING TRADE CLASSIFICATION                ")
    print("=" * 75)
    if ml_result.get("status") == "SUCCESS":
        print(f"  Samples Used       : {ml_result.get('total_samples')} (Train: {ml_result.get('train_samples')}, Test: {ml_result.get('test_samples')})")
        print(f"  Random Forest Acc  : {ml_result.get('rf_accuracy_pct')}%")
        print(f"  RF Win Precision   : {ml_result.get('rf_precision_pct')}%")
        print(f"  Gradient Boost Acc : {ml_result.get('gb_accuracy_pct')}%")
        print("  Top Predictive Features:")
        for feat in ml_result.get("feature_importances", []):
            print(f"    - {feat['feature']:<20}: {feat['importance_pct']}%")
    else:
        print("  ML Status:", ml_result.get("status"))
    print("=" * 75)

    # Print first 20 and last 10 trades
    if all_trades:
        print(f"\nEXECUTED TRADES LOG ({len(all_trades)} total):")
        print(f"{'Symbol':<12} {'Entry Time':<17} {'Side':<5} {'Entry':<8} {'Exit Time':<17} {'Exit':<8} {'Gross R':<8} {'Net R':<8} {'Slip':<6} {'Net ₹':<10} {'Reason':<15}")
        print("-" * 120)
        display_trades = all_trades if len(all_trades) <= 30 else (all_trades[:15] + all_trades[-15:])
        for t in display_trades:
            gross_r_str = f"{getattr(t, 'gross_r', 0):>5.2f}R"
            net_r_str = f"{getattr(t, 'net_r', 0):>5.2f}R"
            slip_str = f"{getattr(t, 'slippage_pts', 0):>5.2f}"
            net_rs_str = f"{t.net_pnl_rs:>9.2f}"
            print(f"{t.symbol:<12} {t.entry_time.strftime('%Y-%m-%d %H:%M'):<17} {t.side:<5} {t.entry_price:<8.2f} {t.exit_time.strftime('%Y-%m-%d %H:%M'):<17} {t.exit_price:<8.2f} {gross_r_str:<8} {net_r_str:<8} {slip_str:<6} {net_rs_str:<10} {t.exit_reason:<15}")


if __name__ == "__main__":
    run_pipeline(target_symbols_count=35, lookback_days=30)
