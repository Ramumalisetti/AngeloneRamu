import sys
from pathlib import Path
import pandas as pd
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.research.backtest_52w_high_momentum import stock_dfs, all_dates, MAX_POS, CAPITAL, df_nifty
from trading.research.backtest_2026_options import backtest_intraday_options

df_n = df_nifty.copy()
df_n['nifty_ema20'] = df_n['nifty_close'].ewm(span=20, adjust=False).mean()
df_n['nifty_ema50'] = df_n['nifty_close'].ewm(span=50, adjust=False).mean()
df_n['dist_ema20'] = (df_n['nifty_close'] - df_n['nifty_ema20']) / df_n['nifty_ema20']

# Institutional Follow-Through Day (FTD) Rule:
# 1. Nifty must close above EMA50 for at least 3 consecutive sessions
df_n['above_ema50'] = df_n['nifty_close'] >= df_n['nifty_ema50']
df_n['ftd_3days'] = df_n['above_ema50'].rolling(3).sum() == 3

# 2. Never chase an overextended market: Nifty price must be within 1.5% of its 20-EMA (not stretched vertically)
df_n['not_overextended'] = df_n['dist_ema20'] <= 0.015

df_n['institutional_safe'] = (df_n['nifty_close'] >= df_n['nifty_ema20']) & (df_n['ftd_3days']) & (df_n['not_overextended'])
nifty_safe_map = dict(zip(df_n['datetime'], df_n['institutional_safe']))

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
    if open_slots > 0 and nifty_safe_map.get(curr_dt, False):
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

df_res = pd.DataFrame(closed)
df_res['month'] = pd.to_datetime(df_res['entry'].str.split().str[0]).dt.strftime('%Y-%m (%b)')

print("=" * 80)
print("CASH SWING WITH INSTITUTIONAL FOLLOW-THROUGH (NO OVEREXTENSION):")
print("=" * 80)
for m in sorted(df_res['month'].unique()):
    sub = df_res[df_res['month'] == m]
    m_net = sub['pnl'].sum()
    print(f"  {m:<16}: Trades={len(sub):<2} | Net P&L=Rs {m_net:+12,.2f}")

print("\nAll Trades:")
print(df_res[['symbol', 'entry', 'exit', 'pnl_pct', 'pnl']].to_string(index=False))
