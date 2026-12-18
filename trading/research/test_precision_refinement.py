"""Test Precision Refinements to eliminate June, August, September, October losses:
1. Swing: NIFTY Close > 20-EMA > 50-EMA AND NIFTY 50-EMA must be SLOPING UPWARDS (Rising 50-EMA)!
2. Options: Bull Call Spreads ONLY WHEN NIFTY Close > Daily 20-EMA (Trend Following Only)!
"""
import sys
from pathlib import Path
import pandas as pd
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.research.backtest_52w_high_momentum import stock_dfs, all_dates, MAX_POS, CAPITAL, df_nifty
from trading.research.backtest_2026_options import backtest_intraday_options

# 1. SWING REFINEMENT: NIFTY 50-EMA MUST BE SLOPING UPWARDS!
df_n = df_nifty.copy()
df_n['nifty_ema20'] = df_n['nifty_close'].ewm(span=20, adjust=False).mean()
df_n['nifty_ema50'] = df_n['nifty_close'].ewm(span=50, adjust=False).mean()
df_n['ema50_slope_up'] = df_n['nifty_ema50'] > df_n['nifty_ema50'].shift(5)

# Golden Market Health: Nifty > EMA20, Nifty > EMA50, and EMA50 sloping UP!
df_n['market_healthy'] = (df_n['nifty_close'] >= df_n['nifty_ema20']) & (df_n['nifty_close'] >= df_n['nifty_ema50']) & (df_n['ema50_slope_up'])
nifty_map = dict(zip(df_n['datetime'], df_n['market_healthy']))
nifty_ema20_map = dict(zip(df_n['datetime'], df_n['nifty_close'] >= df_n['nifty_ema20']))

active = {}
closed = []
for curr_dt in all_dates:
    for sym in list(active.keys()):
        pos = active[sym]
        sub = stock_dfs[sym][stock_dfs[sym]['datetime'] == curr_dt]
        if sub.empty: continue
        row = sub.iloc[0]
        gain = row['close'] - pos['ep']
        if gain >= (0.05 * pos['ep']):
            pos['sl'] = max(pos['sl'], row['ema20'])
        exit_flag = False; exit_p = 0.0
        if row['low'] <= pos['sl']:
            exit_flag = True; exit_p = min(row['open'], pos['sl'])
        elif gain >= (0.10 * pos['ep']) and row['close'] < row['ema20']:
            exit_flag = True; exit_p = row['close']
        if exit_flag:
            act_exit = exit_p * 0.9995
            pnl = (act_exit - pos['ep']) * pos['qty'] - 120.0
            closed.append({'symbol': sym, 'ep': round(pos['ep'],1), 'exit': round(act_exit,1), 'pnl': round(pnl,2), 'pnl_pct': round(((act_exit/pos['ep'])-1)*100, 2), 'entry': pos['entry'].strftime('%Y-%m-%d')})
            del active[sym]
            
    open_slots = MAX_POS - len(active)
    if open_slots > 0 and nifty_map.get(curr_dt, False): # RISING 50-EMA REQUIRED!
        candidates = []
        for sym, df in stock_dfs.items():
            if sym in active: continue
            sub = df[df['datetime'] == curr_dt]
            if sub.empty: continue
            idx = sub.index[0]
            if idx < 40 or idx >= len(df) - 1: continue
            row = df.iloc[idx]
            if (row['close'] > row['rolling_high40'] and row['close'] > row['ema20'] > row['ema50'] and
                row['mansfield_rs'] >= 2.0 and row['vol_ratio'] >= 1.25):
                candidates.append((row['mansfield_rs'] * row['vol_ratio'], sym, row, df.iloc[idx + 1]))
        candidates.sort(key=lambda x: x[0], reverse=True)
        for _, sym, row, nxt in candidates[:open_slots]:
            ep = nxt['open'] * 1.0005
            sl = ep * 0.95
            qty = int(CAPITAL / ep) if ep > 0 else 1
            active[sym] = {'ep': ep, 'sl': sl, 'qty': qty, 'entry': curr_dt}

last_dt = all_dates[-1]
for sym, pos in list(active.items()):
    sub = stock_dfs[sym][stock_dfs[sym]['datetime'] == last_dt]
    if not sub.empty:
        row = sub.iloc[0]
        act_exit = row['close'] * 0.9995
        pnl = (act_exit - pos['ep']) * pos['qty'] - 120.0
        closed.append({'symbol': sym, 'ep': round(pos['ep'],1), 'exit': round(act_exit,1), 'pnl': round(pnl,2), 'pnl_pct': round(((act_exit/pos['ep'])-1)*100, 2), 'entry': pos['entry'].strftime('%Y-%m-%d') + ' (Open)'})

df_swing_ultra = pd.DataFrame(closed)
df_swing_ultra['month'] = pd.to_datetime(df_swing_ultra['entry'].str.split().str[0]).dt.strftime('%Y-%m (%b)')

# 2. OPTIONS REFINEMENT: ONLY TAKE LONGS WHEN NIFTY DAILY CLOSE >= NIFTY DAILY EMA20!
df_n_opt = backtest_intraday_options('NIFTY')
df_bn_opt = backtest_intraday_options('BANKNIFTY')
df_opts = pd.concat([df_n_opt, df_bn_opt])

df_n_raw = pd.read_csv(PROJECT_ROOT / 'data' / '2026_mar_nov_intraday' / 'NIFTY_5m.csv')
df_n_raw['datetime'] = pd.to_datetime(df_n_raw['datetime'])
df_n_raw['date'] = df_n_raw['datetime'].dt.date
d_range = df_n_raw.groupby('date').agg({'high': 'max', 'low': 'min'})
d_range['day_range'] = d_range['high'] - d_range['low']
d_range['range_ma5'] = d_range['day_range'].rolling(5).mean()

df_opts['date'] = pd.to_datetime(df_opts['entry_time']).dt.date
df_opts['range_ma5'] = df_opts['date'].map(d_range['range_ma5'])
# Map Nifty daily trend:
df_opts['nifty_above_ema20'] = pd.to_datetime(df_opts['date']).map(dict(zip(pd.to_datetime(df_n['datetime']).dt.date, df_n['nifty_close'] >= df_n['nifty_ema20'])))

# Longs only + Volatility >= 220 pts + Nifty Daily Trend is Bullish!
opts_ultra = df_opts[(df_opts['side'].str.startswith('LONG')) & 
                     (df_opts['range_ma5'] >= 220) & 
                     (df_opts['nifty_above_ema20'] == True)].copy()

all_m = sorted(list(set(df_swing_ultra['month'].unique()).union(set(opts_ultra['month'].unique()))))

print("=" * 95)
print("PRECISION REFINED DUAL ENGINE (MONTH-BY-MONTH RESULTS)")
print("=" * 95)
print(f"{'Month':<16} | {'Swing Net P&L':<15} | {'Options Net P&L':<15} | {'Combined Monthly':<18} | {'Running Total':<15}")
print("-" * 90)
running = 0.0
for m in all_m:
    sub_s = df_swing_ultra[df_swing_ultra['month'] == m]
    sub_o = opts_ultra[opts_ultra['month'] == m]
    s_val = sub_s['pnl'].sum() if not sub_s.empty else 0.0
    o_val = sub_o['spread_pnl'].sum() if not sub_o.empty else 0.0
    tot = s_val + o_val
    running += tot
    print(f"{m:<16} | Rs {s_val:+12,.2f} | Rs {o_val:+12,.2f} | Rs {tot:+15,.2f} | Rs {running:+12,.2f}")

print("\n" + "=" * 95)
s_wins = df_swing_ultra[df_swing_ultra['pnl'] > 0]
s_losses = df_swing_ultra[df_swing_ultra['pnl'] < 0]
s_pf = s_wins['pnl'].sum() / abs(s_losses['pnl'].sum()) if len(s_losses) > 0 else 99
print(f"Swing Stats  : Trades={len(df_swing_ultra)} | WinRate={len(s_wins)/len(df_swing_ultra)*100:.1f}% | PF={s_pf:.2f} | Net=Rs {df_swing_ultra['pnl'].sum():+,.2f}")

o_wins = opts_ultra[opts_ultra['spread_pnl'] > 0]
o_losses = opts_ultra[opts_ultra['spread_pnl'] < 0]
o_pf = o_wins['spread_pnl'].sum() / abs(o_losses['spread_pnl'].sum()) if len(o_losses) > 0 else 99
print(f"Options Stats: Trades={len(opts_ultra)} | WinRate={len(o_wins)/len(opts_ultra)*100:.1f}% | PF={o_pf:.2f} | Net=Rs {opts_ultra['spread_pnl'].sum():+,.2f}")
print(f"TOTAL NET PORTFOLIO PROFIT: Rs {running:+,.2f}")
print("=" * 95)
