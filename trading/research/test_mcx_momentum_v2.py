"""Backtest enhanced MCX entry triggers (90 days + today 2026-12-02)."""
import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.research.indicators import atr_wilder, daily_vwap, supertrend


def test_variant(sym, df, start_t, mode, sl_m, pyr_m, fee, slip):
    trades = []
    in_p = False
    side = ""
    ep = sl = 0.0
    lot = 1
    added = False
    t_start = pd.to_datetime(start_t).time()
    t_end = pd.to_datetime("22:30").time()
    t_eod = pd.to_datetime("23:15").time()

    for i in range(25, len(df) - 1):
        row = df.iloc[i]
        prev = df.iloc[i - 1]
        nxt = df.iloc[i + 1]
        c_t = row["time"]

        if not in_p:
            if t_start <= c_t <= t_end:
                st_up = row["st_dir"] == 1 and prev["st_dir"] == -1
                st_dn = row["st_dir"] == -1 and prev["st_dir"] == 1
                hist_up = row["hist"] > 0 and prev["hist"] <= 0
                hist_dn = row["hist"] < 0 and prev["hist"] >= 0
                vwap_up = row["close"] > row["vwap"] and prev["close"] <= prev["vwap"]
                vwap_dn = row["close"] < row["vwap"] and prev["close"] >= prev["vwap"]

                buy_trig = False
                sell_trig = False

                if mode == "ST_OR_HIST_VWAP":
                    buy_trig = row["st_dir"] == 1 and row["close"] > row["vwap"] and row["hist"] > 0 and (st_up or hist_up or vwap_up)
                    sell_trig = row["st_dir"] == -1 and row["close"] < row["vwap"] and row["hist"] < 0 and (st_dn or hist_dn or vwap_dn)
                elif mode == "EMA20_PULLBACK":
                    buy_trig = row["st_dir"] == 1 and row["close"] > row["vwap"] and row["close"] > row["ema20"] and prev["close"] <= prev["ema20"] and row["hist"] > 0
                    sell_trig = row["st_dir"] == -1 and row["close"] < row["vwap"] and row["close"] < row["ema20"] and prev["close"] >= prev["ema20"] and row["hist"] < 0
                elif mode == "BREAKOUT_5BAR":
                    buy_trig = row["st_dir"] == 1 and row["close"] > row["vwap"] and row["close"] > row["high5"] and row["hist"] > 0
                    sell_trig = row["st_dir"] == -1 and row["close"] < row["vwap"] and row["close"] < row["low5"] and row["hist"] < 0

                if buy_trig:
                    in_p, side = True, "BUY"
                    ep = nxt["open"] + slip
                    sl = ep - sl_m * row["atr"]
                    lot, added = 1, False
                elif sell_trig:
                    in_p, side = True, "SELL"
                    ep = nxt["open"] - slip
                    sl = ep + sl_m * row["atr"]
                    lot, added = 1, False
        else:
            # CONSERVATIVE FILL ORDER: check SL & Supertrend flip BEFORE pyramiding
            exit_flag = False
            xp = 0.0
            if c_t >= t_eod:
                exit_flag, xp = True, nxt["open"]
            elif side == "BUY" and (row["low"] <= sl or row["st_dir"] == -1):
                exit_flag = True
                xp = min(row["open"], sl) if row["low"] <= sl else row["close"]
            elif side == "SELL" and (row["high"] >= sl or row["st_dir"] == 1):
                exit_flag = True
                xp = max(row["open"], sl) if row["high"] >= sl else row["close"]

            if exit_flag:
                act_x = xp - slip if side == "BUY" else xp + slip
                pts = (act_x - ep) if side == "BUY" else (ep - act_x)
                net = (pts * 10 * lot) - (fee * lot)
                trades.append({"dt": row["datetime"], "side": side, "net": net})
                in_p = False
                continue

            gain = (row["close"] - ep) if side == "BUY" else (ep - row["close"])
            if not added and gain >= pyr_m * row["atr"]:
                sl = ep
                lot = 2
                added = True

    df_r = pd.DataFrame(trades)
    if df_r.empty:
        return 0, 0.0, 0.0, 0.0
    w = df_r[df_r["net"] > 0]
    l = df_r[df_r["net"] < 0]
    wr = len(w) / len(df_r) * 100
    pf = w["net"].sum() / abs(l["net"].sum()) if len(l) > 0 and l["net"].sum() != 0 else 99.0
    return len(df_r), wr, pf, df_r["net"].sum()


for sym, sl_m, pyr_m, fee, slip in [("CRUDEOILM", 1.2, 1.2, 60, 1.0), ("GOLDM", 1.5, 1.5, 80, 5.0)]:
    df = pd.read_csv(f"data/mcx/{sym}_FIFTEEN_MINUTE.csv")
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["vwap"] = daily_vwap(df["datetime"], df["high"], df["low"], df["close"], df["volume"].replace(0, 100))
    df["ema20"] = df["close"].ewm(span=20).mean()
    df["ema50"] = df["close"].ewm(span=50).mean()
    df["atr"] = atr_wilder(df["high"], df["low"], df["close"], 14)
    _, df["st_dir"] = supertrend(df["high"], df["low"], df["close"], 10, 3.0)
    ema12 = df["close"].ewm(span=12).mean()
    ema26 = df["close"].ewm(span=26).mean()
    macd = ema12 - ema26
    df["hist"] = macd - macd.ewm(span=9).mean()
    df["high5"] = df["high"].rolling(5).max().shift(1)
    df["low5"] = df["low"].rolling(5).min().shift(1)
    df["time"] = df["datetime"].dt.time

    print(f"\n=== {sym} (90-Day Real MCX Data) ===")
    for start_t in ["14:00", "17:00"]:
        for mode in ["ST_OR_HIST_VWAP", "EMA20_PULLBACK", "BREAKOUT_5BAR"]:
            n, wr, pf, net = test_variant(sym, df, start_t, mode, sl_m, pyr_m, fee, slip)
            print(f"  {start_t}-22:30 | {mode:<18} | Trades={n:<3} | Win%={wr:<5.1f}% | PF={pf:<5.2f} | Net=Rs {net:+10,.2f}")
