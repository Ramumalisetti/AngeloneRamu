import sys
from pathlib import Path
import pandas as pd
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.research.backtest_52w_high_momentum import stock_dfs, all_dates, MAX_POS, CAPITAL, df_nifty
from trading.research.backtest_2026_options import backtest_intraday_options

# 1. CASH SWING WITH NIFTY CLOSE >= EMA50 (True Bull Market Filter)
df_n = df_nifty.copy()
df_n['nifty_ema20'] = df_n['nifty_close'].ewm(span=20, adjust=False).mean()
df_n['nifty_ema50'] = df_n['nifty_close'].ewm(span=50, adjust=False).mean()
nifty_map = dict(zip(df_n['datetime'], (df_n['nifty_close'] >= df_n['nifty_ema20']) & (df_n['nifty_close'] >= df_n['nifty_ema50'])))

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

df_swing_filt = pd.DataFrame(closed)
df_swing_filt['month'] = pd.to_datetime(df_swing_filt['entry'].str.split().str[0]).dt.strftime('%Y-%m (%b)')

print("=" * 90)
print("CASH SWING (NIFTY > EMA20 & NIFTY > EMA50):")
print("=" * 90)
s_wins = df_swing_filt[df_swing_filt['pnl'] > 0]
s_losses = df_swing_filt[df_swing_filt['pnl'] < 0]
s_wr = len(s_wins) / len(df_swing_filt) * 100
s_pf = s_wins['pnl'].sum() / abs(s_losses['pnl'].sum()) if len(s_losses) > 0 else 99
s_net = df_swing_filt['pnl'].sum()
print(f"Trades: {len(df_swing_filt)} | Win Rate: {s_wr:.1f}% | Profit Factor: {s_pf:.2f} | Net Profit: Rs {s_net:+,.2f}")
print(f"Avg Win: {s_wins['pnl_pct'].mean():+.2f}% (+Rs {s_wins['pnl'].mean():,.0f}) | Avg Loss: {s_losses['pnl_pct'].mean():+.2f}% (-Rs {abs(s_losses['pnl'].mean()):,.0f})")

print("\nSwing Monthly Breakdown:")
for m in sorted(df_swing_filt['month'].unique()):
    sub = df_swing_filt[df_swing_filt['month'] == m]
    m_net = sub['pnl'].sum()
    m_w = sub[sub['pnl'] > 0]
    m_wr = len(m_w) / len(sub) * 100 if len(sub) > 0 else 0
    print(f"  {m:<16}: Trades={len(sub):<2} | WinRate={m_wr:<5.1f}% | Net=Rs {m_net:+12,.2f}")

# 2. OPTIONS: LONG ONLY (BULL CALL SPREADS) + VOLATILITY >= 220 PTS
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

opts_long = df_opts[(df_opts['side'].str.startswith('LONG')) & (df_opts['range_ma5'] >= 220)].copy()

print("\n" + "=" * 90)
print("OPTIONS: BULL CALL SPREADS ONLY (NO MORNING SHORT TRAPS) + RANGE MA5 >= 220 PTS:")
print("=" * 90)
o_wins = opts_long[opts_long['spread_pnl'] > 0]
o_losses = opts_long[opts_long['spread_pnl'] < 0]
o_wr = len(o_wins) / len(opts_long) * 100
o_pf = o_wins['spread_pnl'].sum() / abs(o_losses['spread_pnl'].sum()) if len(o_losses) > 0 else 99
o_net = opts_long['spread_pnl'].sum()
print(f"Trades: {len(opts_long)} | Win Rate: {o_wr:.1f}% | Profit Factor: {o_pf:.2f} | Net Profit: Rs {o_net:+,.2f}")

print("\nOptions Monthly Breakdown:")
for m in sorted(opts_long['month'].unique()):
    sub = opts_long[opts_long['month'] == m]
    m_net = sub['spread_pnl'].sum()
    m_w = sub[sub['spread_pnl'] > 0]
    m_wr = len(m_w) / len(sub) * 100 if len(sub) > 0 else 0
    print(f"  {m:<16}: Trades={len(sub):<2} | WinRate={m_wr:<5.1f}% | Net=Rs {m_net:+12,.2f}")

# 3. COMBINED PORTFOLIO
all_m = sorted(list(set(df_swing_filt['month'].unique()).union(set(opts_long['month'].unique()))))
print("\n" + "=" * 90)
print("FINAL REFINED COMBINED PORTFOLIO (MONTH-BY-MONTH NET PROFIT):")
print("=" * 90)
print(f"{'Month':<16} | {'Swing P&L':<14} | {'Options P&L':<14} | {'Combined Net P&L':<18} | {'Running Total':<15}")
print("-" * 85)
running = 0.0
for m in all_m:
    sub_s = df_swing_filt[df_swing_filt['month'] == m]
    sub_o = opts_long[opts_long['month'] == m]
    s_val = sub_s['pnl'].sum() if not sub_s.empty else 0.0
    o_val = sub_o['spread_pnl'].sum() if not sub_o.empty else 0.0
    tot = s_val + o_val
    running += tot
    print(f"{m:<16} | Rs {s_val:+11,.2f} | Rs {o_val:+11,.2f} | Rs {tot:+15,.2f} | Rs {running:+12,.2f}")
