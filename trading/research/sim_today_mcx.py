"""Simulate today's (2026-12-02) live MCX signals under the upgraded v2 strategy."""
import sys, time
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.execution.daily_scanner import _create_api_client
from trading.research.indicators import atr_wilder, daily_vwap, supertrend

client = _create_api_client()
for sym, tok, sl_m, pyr_m, fee, slip in [
    ("CRUDEOILM", "576265", 1.2, 1.2, 60, 1.0),
    ("GOLDM", "575011", 1.5, 1.5, 80, 5.0),
]:
    r = client.get_candle_data("MCX", tok, "FIFTEEN_MINUTE", "2026-11-30 09:00", "2026-12-02 22:55")
    df = pd.DataFrame(r.get("data") or [], columns=["datetime", "open", "high", "low", "close", "volume"])
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["vwap"] = daily_vwap(df["datetime"], df["high"], df["low"], df["close"], df["volume"].replace(0, 100))
    df["atr"] = atr_wilder(df["high"], df["low"], df["close"], 14)
    _, df["st_dir"] = supertrend(df["high"], df["low"], df["close"], 10, 3.0)
    ema12 = df["close"].ewm(span=12).mean()
    ema26 = df["close"].ewm(span=26).mean()
    macd = ema12 - ema26
    df["hist"] = macd - macd.ewm(span=9).mean()
    df["time"] = df["datetime"].dt.time

    print(f"\n=== {sym} ON 2026-12-02 (14:00-22:30 ST_OR_HIST_VWAP) ===")
    in_p = False
    side = ""
    ep = sl = 0.0
    lot = 1
    added = False
    t_s = pd.to_datetime("14:00").time()
    t_e = pd.to_datetime("22:30").time()
    t_eod = pd.to_datetime("23:15").time()
    day_net = 0.0

    for i in range(25, len(df) - 1):
        row = df.iloc[i]
        prev = df.iloc[i - 1]
        nxt = df.iloc[i + 1]
        c_t = row["time"]
        if not in_p:
            if row["datetime"].strftime("%Y-%m-%d") == "2026-12-02" and t_s <= c_t <= t_e:
                st_up = row["st_dir"] == 1 and prev["st_dir"] == -1
                st_dn = row["st_dir"] == -1 and prev["st_dir"] == 1
                hist_up = row["hist"] > 0 and prev["hist"] <= 0
                hist_dn = row["hist"] < 0 and prev["hist"] >= 0
                vwap_up = row["close"] > row["vwap"] and prev["close"] <= prev["vwap"]
                vwap_dn = row["close"] < row["vwap"] and prev["close"] >= prev["vwap"]
                if row["st_dir"] == 1 and row["close"] > row["vwap"] and row["hist"] > 0 and (st_up or hist_up or vwap_up):
                    in_p, side = True, "BUY"
                    ep = nxt["open"] + slip
                    sl = ep - sl_m * row["atr"]
                    lot, added = 1, False
                    print(f"  ENTRY BUY  @ {nxt['datetime']} | ep={ep:.1f} SL={sl:.1f}")
                elif row["st_dir"] == -1 and row["close"] < row["vwap"] and row["hist"] < 0 and (st_dn or hist_dn or vwap_dn):
                    in_p, side = True, "SELL"
                    ep = nxt["open"] - slip
                    sl = ep + sl_m * row["atr"]
                    lot, added = 1, False
                    print(f"  ENTRY SELL @ {nxt['datetime']} | ep={ep:.1f} SL={sl:.1f}")
        else:
            exit_flag = False
            xp = 0.0
            reason = ""
            if c_t >= t_eod:
                exit_flag, xp, reason = True, nxt["open"], "EOD"
            elif side == "BUY" and (row["low"] <= sl or row["st_dir"] == -1):
                exit_flag = True
                xp = min(row["open"], sl) if row["low"] <= sl else row["close"]
                reason = "SL" if row["low"] <= sl else "ST Flip"
            elif side == "SELL" and (row["high"] >= sl or row["st_dir"] == 1):
                exit_flag = True
                xp = max(row["open"], sl) if row["high"] >= sl else row["close"]
                reason = "SL" if row["high"] >= sl else "ST Flip"
            if exit_flag:
                act_x = xp - slip if side == "BUY" else xp + slip
                pts = (act_x - ep) if side == "BUY" else (ep - act_x)
                net = (pts * 10 * lot) - (fee * lot)
                day_net += net
                print(f"  EXIT  {side} @ {row['datetime']} | xp={act_x:.1f} lots={lot} pts={pts:+.1f} net=Rs {net:+,.0f} ({reason})")
                in_p = False
                continue
            gain = (row["close"] - ep) if side == "BUY" else (ep - row["close"])
            if not added and gain >= pyr_m * row["atr"]:
                sl = ep
                lot = 2
                added = True
                print(f"  PYRAMID 2x @ {row['datetime']} | SL locked at BE={sl:.1f}")
    if in_p:
        curr_p = df.iloc[-1]["close"]
        pts = (curr_p - ep) if side == "BUY" else (ep - curr_p)
        print(f"  OPEN  {side} @ last close {curr_p:.1f} | float pts={pts:+.1f} (Rs {pts*10*lot:+,.0f})")
    print(f"  Day Closed Net: Rs {day_net:+,.0f}")
    time.sleep(2.5)
