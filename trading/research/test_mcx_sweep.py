"""High-Alpha MCX Strategy Research:
Test:
1. 15m Trend + 5m Micro-Structure Sniper (Tighter SL, 3.5R TP)
2. Daily VWAP Deviation Band Mean-Reversion / Expansion
3. London Session High/Low Liquidity Sweep
4. Pyramiding (Adding to winners)
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.research.indicators import atr_wilder, daily_vwap, supertrend, rsi_wilder

df_crude_5m = pd.read_csv("data/mcx/CRUDEOILM_FIVE_MINUTE.csv")
df_crude_5m["datetime"] = pd.to_datetime(df_crude_5m["datetime"])
df_crude_5m["date"] = df_crude_5m["datetime"].dt.date
df_crude_5m["time"] = df_crude_5m["datetime"].dt.time
df_crude_5m["vwap"] = daily_vwap(df_crude_5m["datetime"], df_crude_5m["high"], df_crude_5m["low"], df_crude_5m["close"], df_crude_5m["volume"].replace(0, 100))
df_crude_5m["ema20"] = df_crude_5m["close"].ewm(span=20).mean()
df_crude_5m["ema50"] = df_crude_5m["close"].ewm(span=50).mean()
df_crude_5m["atr"] = atr_wilder(df_crude_5m["high"], df_crude_5m["low"], df_crude_5m["close"], 14)
df_crude_5m["rsi"] = rsi_wilder(df_crude_5m["close"], 14)
_, st_dir = supertrend(df_crude_5m["high"], df_crude_5m["low"], df_crude_5m["close"], 10, 3.0)
df_crude_5m["st_dir"] = st_dir

# Strategy: London High/Low Liquidity Sweep into US Session (17:00 - 22:30 IST)
# 1. London session = 14:00 to 17:00 IST
# 2. When price sweeps London High and closes back below VWAP -> Sell
# 3. When price sweeps London Low and closes back above VWAP -> Buy
trades = []
for d, g in df_crude_5m.groupby("date"):
    if len(g) < 60: continue
    
    london = g[(g["time"] >= pd.to_datetime("14:00").time()) & (g["time"] < pd.to_datetime("17:00").time())]
    if len(london) < 10: continue
    lon_h = london["high"].max()
    lon_l = london["low"].min()
    
    us = g[(g["time"] >= pd.to_datetime("17:00").time()) & (g["time"] <= pd.to_datetime("22:45").time())]
    in_pos = False
    side = ""
    ep = sl = tp = 0.0
    
    for idx, row in us.iterrows():
        if not in_pos:
            # Bullish Sweep: Price went below London Low, but closes BACK ABOVE VWAP and 20-EMA
            if row["low"] < lon_l and row["close"] > row["vwap"] and row["close"] > row["ema20"]:
                in_pos, side = True, "BUY"
                ep = row["close"] + 1.0
                sl = row["low"] - 2.0  # Tight structural SL under the sweep wick!
                risk = max(10.0, ep - sl)
                tp = ep + (3.0 * risk)  # 3.0R target
                
            # Bearish Sweep: Price went above London High, but closes BACK BELOW VWAP and 20-EMA
            elif row["high"] > lon_h and row["close"] < row["vwap"] and row["close"] < row["ema20"]:
                in_pos, side = True, "SELL"
                ep = row["close"] - 1.0
                sl = row["high"] + 2.0  # Tight structural SL above the sweep wick!
                risk = max(10.0, sl - ep)
                tp = ep - (3.0 * risk)  # 3.0R target
        else:
            exit_flag = False; xp = 0.0; reason = ""
            if row["time"] >= pd.to_datetime("23:15").time():
                exit_flag, xp, reason = True, row["close"], "EOD"
            elif side == "BUY" and row["low"] <= sl:
                exit_flag, xp, reason = True, sl, "SL"
            elif side == "SELL" and row["high"] >= sl:
                exit_flag, xp, reason = True, sl, "SL"
            elif side == "BUY" and row["high"] >= tp:
                exit_flag, xp, reason = True, tp, "Target"
            elif side == "SELL" and row["low"] <= tp:
                exit_flag, xp, reason = True, tp, "Target"
                
            if exit_flag:
                pts = (xp - ep) if side == "BUY" else (ep - xp)
                trades.append({"net": pts * 10 - 60, "pts": pts, "side": side, "reason": reason})
                in_pos = False
                break  # Max 1 sweep trade per day

df_sw = pd.DataFrame(trades)
wins = df_sw[df_sw["net"] > 0]
losses = df_sw[df_sw["net"] < 0]
wr = len(wins) / len(df_sw) * 100 if len(df_sw) > 0 else 0
pf = wins["net"].sum() / abs(losses["net"].sum()) if len(losses) > 0 and losses["net"].sum() != 0 else 0
net = df_sw["net"].sum() if len(df_sw) > 0 else 0
print("=" * 75)
print("CRUDEOILM LONDON LIQUIDITY SWEEP REVERSAL (5M CHART):")
print("=" * 75)
print(f"Trades: {len(df_sw)} | Win Rate: {wr:.1f}% | Profit Factor: {pf:.2f} | Net P&L: Rs {net:+,.2f}")
if len(wins) > 0 and len(losses) > 0:
    print(f"Avg Win: Rs {wins['net'].mean():+,.0f} | Avg Loss: Rs {losses['net'].mean():+,.0f} | Payoff: {abs(wins['net'].mean()/losses['net'].mean()):.2f}x")
