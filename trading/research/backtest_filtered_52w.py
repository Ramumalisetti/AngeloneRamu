import sys
from pathlib import Path
import pandas as pd
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.research.backtest_52w_high_momentum import stock_dfs, all_dates, MAX_POS, CAPITAL, df_nifty

df_n = df_nifty.copy()
df_n['nifty_ema20'] = df_n['nifty_close'].ewm(span=20, adjust=False).mean()
nifty_map = dict(zip(df_n['datetime'], df_n['nifty_close'] >= df_n['nifty_ema20']))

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
    if open_slots > 0 and nifty_map.get(curr_dt, False):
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
wins = df_res[df_res['pnl'] > 0]
losses = df_res[df_res['pnl'] < 0]
wr = len(wins)/len(df_res)*100
pf = wins['pnl'].sum()/abs(losses['pnl'].sum()) if len(losses) > 0 else 99
net_pnl = df_res['pnl'].sum()

print("=" * 100)
print("52-WEEK HIGH MOMENTUM + NIFTY MARKET REGIME FILTER")
print("=" * 100)
print(f"Total Trades: {len(df_res)} | Win Rate: {wr:.1f}% | Profit Factor: {pf:.2f} | Net Profit: Rs {net_pnl:+,.2f}")
print(f"Avg Win: {wins['pnl_pct'].mean():+.2f}% (+Rs {wins['pnl'].mean():,.0f}) | Avg Loss: {losses['pnl_pct'].mean():+.2f}% (-Rs {abs(losses['pnl'].mean()):,.0f})")
print("\nAll Filtered Trades:")
print(df_res.to_string(index=False))
