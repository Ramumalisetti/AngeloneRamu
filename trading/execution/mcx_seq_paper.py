"""MCX daily paper-track: Stoch-RSI %K cross 60 -> EFI(2) cross 0 (10 Dec 2026 - ~Mar 2027).

Research: trading/research/stochrsi_efi_adx_mcx_lab.py (SEQ=1, EFI2). OOS 2021-26 edge +0.51%/trade (t 2.4) but
IS 2015-20 weak -> NOT validated; this is a 3-month forward paper test only. No real orders.

Rule (daily candles, continuous front-month future):
  BUY  : %K crosses above 60, then EFI(2) crosses above 0 within 5 candles (same candle allowed), %K still > 60.
         Paper entry = next session open (09:00).
  EXIT : EFI(2) crosses below 0 on a daily close -> paper exit at the next session open.

Runs Mon-Fri 08:15 (the previous daily candle closes at 23:30/23:55). Fills the previous session's open for
entries/exits flagged on the run before, then checks the latest completed candle for new BUY/EXIT.
Telegram only when there is a new BUY or EXIT. Log: data/paper_trades/mcx_seq_trades.csv, state: mcx_seq_state.json.

    python trading/execution/mcx_seq_paper.py [--telegram] [--dry]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trading.research.stochrsi_efi_adx_lab import ind, seq_signal  # noqa: E402

NAMES = ["GOLDM", "SILVERM", "CRUDEOIL", "NATURALGAS", "COPPER", "ZINC", "ALUMINIUM", "LEAD"]
DIR = ROOT / "data" / "paper_trades"
STATE = DIR / "mcx_seq_state.json"
LOG = DIR / "mcx_seq_trades.csv"
COST = 0.0006


def front_month(scrips, name, today):
    m = []
    for x in scrips:
        if x.get("exch_seg") == "MCX" and x.get("instrumenttype") == "FUTCOM" and x.get("name") == name:
            try:
                e = datetime.strptime(x["expiry"], "%d%b%Y").date()
            except Exception:
                continue
            if e > today + timedelta(days=3):
                m.append((e, x))
    return sorted(m, key=lambda t: t[0])[0][1] if m else None


def fetch(client, token):
    end = datetime.now(); start = end - timedelta(days=330)
    for attempt in range(5):   # retry on rate limit OR empty answer (Angel One 403 bursts)
        res = client.get_candle_data("MCX", token, "ONE_DAY", start.strftime("%Y-%m-%d 09:00"), end.strftime("%Y-%m-%d 23:59"))
        if res.get("data"):
            break
        time.sleep(6 * (attempt + 1))
    d = pd.DataFrame(res.get("data") or [], columns=["datetime", "open", "high", "low", "close", "volume"])
    if d.empty:
        return d
    d["date"] = pd.to_datetime(d["datetime"].astype(str).str[:10])
    d = d.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    return d[d.date < pd.Timestamp(datetime.now().date())].reset_index(drop=True)   # completed sessions only


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--telegram", action="store_true")
    ap.add_argument("--dry", action="store_true", help="do not save state/log")
    a = ap.parse_args()

    from trading.execution.daily_scanner import _create_api_client
    client = _create_api_client()
    if not client:
        sys.exit("Angel One login failed")
    scrips = json.loads((ROOT / "scrip_master.json").read_text(encoding="utf-8"))
    st = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"open": {}, "pending_exit": {}}
    DIR.mkdir(parents=True, exist_ok=True)
    today = datetime.now().date()
    buys, exits, closed, opens = [], [], [], []

    for name in NAMES:
        fm = front_month(scrips, name, today)
        if not fm:
            print(f"{name}: no contract"); continue
        d = fetch(client, str(fm["token"])); time.sleep(2.0)
        if len(d) < 80:
            print(f"{name}: only {len(d)} candles"); continue
        d = ind(d)
        sig = seq_signal(d, "efi2", 1, 60, 5)
        e = d.efi2.values
        last = len(d) - 1
        pos = st["open"].get(name)
        # 1) fill a pending entry: the open of the first session after the signal date
        if pos and pos.get("entry") is None:
            after = d[d.date > pd.Timestamp(pos["signal_date"])]
            if len(after):
                pos["entry"] = float(after.open.iat[0]); pos["entry_date"] = str(after.date.iat[0].date())
        # 2) fill a pending exit
        pe = st["pending_exit"].get(name)
        if pos and pe and pos.get("entry") is not None:
            after = d[d.date > pd.Timestamp(pe)]
            if len(after):
                px = float(after.open.iat[0]); r = px / pos["entry"] - 1 - COST
                closed.append({"name": name, "contract": pos["contract"], "signal_date": pos["signal_date"],
                               "entry_date": pos["entry_date"], "entry": pos["entry"], "exit_date": str(after.date.iat[0].date()),
                               "exit": px, "ret_pct": round(100 * r, 2)})
                st["open"].pop(name); st["pending_exit"].pop(name); pos = None
        # 3) new exit signal on the latest completed candle
        if pos and name not in st["pending_exit"] and pos.get("entry") is not None:
            if e[last] < 0 and e[last - 1] >= 0:
                st["pending_exit"][name] = str(d.date.iat[last].date())
                exits.append(f"🔴 *{name}* EXIT — sell at today's 09:00 open (bought {pos['entry']:.0f} on {pos['entry_date']}, last close {d.close.iat[last]:.0f}, {100*(d.close.iat[last]/pos['entry']-1):+.1f}%)")
        # 4) new buy signal
        if not pos and sig[last]:
            st["open"][name] = {"signal_date": str(d.date.iat[last].date()), "contract": fm["symbol"], "entry": None, "entry_date": None}
            buys.append(f"🟢 *{name}* BUY — paper buy at today's 09:00 open ({fm['symbol']}, last close {d.close.iat[last]:.0f}, StochRSI {d.k.iat[last]:.0f})")
        p = st["open"].get(name)
        if p and p.get("entry") is not None and name not in st["pending_exit"]:
            opens.append(f"{name} {100*(d.close.iat[last]/p['entry']-1):+.1f}%")
        print(f"{name:10s} {fm['symbol']:22s} last {d.date.iat[last].date()} close {d.close.iat[last]:>9.1f} K {d.k.iat[last]:5.1f} "
              f"EFI2 {'+' if e[last] > 0 else '-'} signal {bool(sig[last])} pos {'Y' if st['open'].get(name) else '-'}")

    if closed:
        df = pd.DataFrame(closed)
        print("closed:", df.to_dict("records"))
        if not a.dry:
            df.to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
    if not a.dry:
        STATE.write_text(json.dumps(st, indent=2), encoding="utf-8")

    if buys or exits:
        msg = "🧪 *MCX daily paper test* (StochRSI60 → EFI cross) — paper only, not validated\n\n" + "\n".join(buys + exits)
        if opens:
            msg += "\n\nOpen: " + ", ".join(opens)
        if LOG.exists() and not a.dry:
            t = pd.read_csv(LOG)
            msg += f"\nClosed so far: {len(t)} trades, avg {t.ret_pct.mean():+.2f}%, win {100*(t.ret_pct > 0).mean():.0f}%"
        print(msg)
        if a.telegram and not a.dry:
            from trading.execution.telegram_notifier import send_telegram_message
            send_telegram_message(msg)
    else:
        print("no new BUY/EXIT today")


if __name__ == "__main__":
    main()
