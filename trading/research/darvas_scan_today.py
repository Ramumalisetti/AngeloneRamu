"""Daily Darvas-box alert + PAPER tracker on Nifty 500 (information only, rule output — not a recommendation).

WHEN TO BUY (the tested rule):
  1. Stock makes a confirmed Darvas box whose top is the 52-week high (3 days no new high = top; then 3 days no new low = bottom).
  2. SIGNAL = a daily CLOSE above the box top.  BUY = next trading day's OPEN (paper).
  3. STOP = box bottom (closing basis). As new higher boxes form, raise the stop to each new box bottom; never lower it.
  4. EXIT = first daily close below the stop -> sell next open.
  Filter shown (not enforced): NIFTY above its 200-DMA.
Validation: NOT validated (did not beat random entries with the same exit in both halves) -> watch-list / paper only.

LIVE 15:00 check (task DarvasAlert, 14:50 start): live Angel quotes for stocks inside a box; LTP above box top
  -> alert "buy before 15:25 close", paper entry at the 15:00 price. 16:15 run (DarvasEOD) only updates paper stops/exits.
    python -m trading.research.darvas_scan_today              # print
    python -m trading.research.darvas_scan_today --telegram   # EOD: print + paper update (Telegram only if updates)
    python -m trading.research.darvas_scan_today --live --telegram [--now]   # 15:00 live check
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from trading.research.darvas_daily_book_lab import boxes
from trading.research.multibagger_study import PROJECT_ROOT, load_all, nifty_close

PAPER = PROJECT_ROOT / "data" / "paper_trades" / "darvas_paper.csv"
COLS = ["symbol", "signal_date", "box_top", "box_bottom", "entry_date", "entry_px", "stop", "status",
        "exit_date", "exit_px", "ret_pct", "last_close"]


def scan(stocks):
    brk, inside, info = [], [], {}
    for sym, d in stocks.items():
        d = d.tail(400).reset_index(drop=True)
        h, l, c = d.high.values, d.low.values, d.close.values
        hi52 = pd.Series(h).rolling(250, min_periods=200).max().values
        top_at, bot_at, last_bot = boxes(h, l, hi52)
        info[sym] = (d, last_bot)
        t, b = top_at[-2], bot_at[-2]
        if np.isfinite(t) and c[-1] > t:
            brk.append(dict(symbol=sym, close=c[-1], box_top=round(t, 2), box_bottom=round(b, 2),
                            vol_x=round(d.volume.iat[-1] / d.vol50.iat[-1], 1), risk_pct=round(100 * (1 - b / c[-1]), 1)))
        elif np.isfinite(top_at[-1]):
            inside.append(dict(symbol=sym, close=c[-1], box_top=round(top_at[-1], 2), box_bottom=round(bot_at[-1], 2),
                               to_top_pct=round(100 * (top_at[-1] / c[-1] - 1), 1)))
    return brk, inside, info


def update_paper(brk, info, today):
    p = pd.read_csv(PAPER) if PAPER.exists() else pd.DataFrame(columns=COLS)
    p = p.astype(object)
    msgs = []
    for i, r in p.iterrows():
        if r.status not in ("PENDING", "OPEN") or r.symbol not in info:
            continue
        d, last_bot = info[r.symbol]
        dates = d.date.dt.strftime("%Y-%m-%d").values
        if r.status == "PENDING":
            k = np.flatnonzero(dates > r.signal_date)
            if not len(k):
                continue
            p.at[i, "entry_date"], p.at[i, "entry_px"], p.at[i, "status"] = dates[k[0]], float(d.open.iat[k[0]]), "OPEN"
            r = p.loc[i]
        k0 = int(np.flatnonzero(dates == r.entry_date)[0])
        stop = float(r.stop)
        for j in range(k0, len(d)):
            lb = last_bot[j]
            if np.isfinite(lb) and stop < lb < d.close.iat[j]:
                stop = float(lb)
            if d.close.iat[j] < stop:
                if j + 1 < len(d):
                    px = float(d.open.iat[j + 1])
                    p.loc[i, ["status", "exit_date", "exit_px", "ret_pct"]] = ["CLOSED", dates[j + 1], px,
                                                                               round((px / float(r.entry_px) - 1) * 100 - 0.3, 2)]
                    msgs.append(f"🔴 {r.symbol} paper EXIT {dates[j+1]} @ {px:.2f} ({p.at[i,'ret_pct']}%)")
                else:
                    p.at[i, "status"] = "OPEN"
                    msgs.append(f"⚠️ {r.symbol}: close {d.close.iat[j]:.2f} < stop {stop:.2f} → రేపు open కి paper EXIT")
                break
        p.at[i, "stop"], p.at[i, "last_close"] = round(stop, 2), float(d.close.iat[-1])
    held = set(p.loc[p.status.isin(["PENDING", "OPEN"]), "symbol"])
    for b in brk:
        if b["symbol"] in held:
            continue
        p.loc[len(p)] = dict(symbol=b["symbol"], signal_date=today, box_top=b["box_top"], box_bottom=b["box_bottom"],
                             entry_date="", entry_px=np.nan, stop=b["box_bottom"], status="PENDING", exit_date="",
                             exit_px=np.nan, ret_pct=np.nan, last_close=b["close"])
    PAPER.parent.mkdir(parents=True, exist_ok=True)
    p.to_csv(PAPER, index=False)
    return p, msgs


def live(send: bool, wait: bool):
    import time
    from datetime import datetime, time as dtime
    from zoneinfo import ZoneInfo
    from trading.execution.portfolio_b_preclose import tokens
    IST = ZoneInfo("Asia/Kolkata")
    stocks = load_all()
    today = pd.Timestamp(datetime.now(IST).date())
    stocks = {k: v[v.date < today] for k, v in stocks.items()}
    _, inside, info = scan(stocks)
    if wait:
        tgt = datetime.combine(datetime.now(IST).date(), dtime(14, 58), IST)
        if datetime.now(IST) < tgt:
            time.sleep((tgt - datetime.now(IST)).total_seconds())
    from trading.execution.daily_scanner import _create_api_client
    from trading.research.option_chain_snapshot import quote
    client = _create_api_client()
    if not client:
        msg = "⚠️ Darvas 3:00 check: Angel One login కాలేదు."
        print(msg)
        if send:
            from trading.execution.telegram_notifier import send_telegram_message
            send_telegram_message(msg)
        return
    box = {x["symbol"]: x for x in inside}
    tok = tokens(list(box))
    q = quote(client, "NSE", list(tok)) if tok else []
    nif = nifty_close()
    mkt = bool(nif.iat[-1] > nif.rolling(200).mean().iat[-1])
    brk, near = [], []
    for r in q:
        sym = tok.get(str(r.get("symbolToken")))
        if not sym or not r.get("ltp"):
            continue
        x, ltp = box[sym], float(r["ltp"])
        if ltp > x["box_top"] and ltp > x["box_bottom"]:
            d = info[sym][0]
            vx = float(r.get("tradeVolume", 0)) / 0.88 / d.vol50.iat[-1]
            brk.append(dict(symbol=sym, close=ltp, box_top=x["box_top"], box_bottom=x["box_bottom"],
                            vol_x=round(vx, 1), risk_pct=round(100 * (1 - x["box_bottom"] / ltp), 1)))
        else:
            near.append((round(100 * (x["box_top"] / ltp - 1), 1), sym, ltp, x["box_top"], x["box_bottom"]))
    near.sort()
    tstr = today.strftime("%Y-%m-%d")
    lines = [f"📦 Darvas — 3:00 live check ({today:%d %b}) | paper / watch-list, validate కాలేదు",
             f"{len(box)} stocks box లో ఉన్నాయి | NIFTY 200-DMA {'పైన ✅' if mkt else 'కింద ❌ (Darvas: బయట ఉండాలి)'}"]
    if brk:
        lines.append("\n🟢 Box top దాటింది → rule: 3:25 లోపు buy, stop = box bottom (close basis):")
        lines += [f"• {b['symbol']} ~₹{b['close']:.2f} | top {b['box_top']} | stop {b['box_bottom']} | risk {b['risk_pct']}% | vol ~{b['vol_x']}x"
                  for b in brk]
        lines.append("   Size = (capital × 1%) ÷ (entry − stop). Exit: close stop కిందకి వస్తే మరుసటి open.")
    else:
        lines.append("\nఈ రోజు 3:00 కి breakout లేదు. ఏమీ చేయక్కర్లేదు.")
    if near:
        lines.append("👀 Top కి దగ్గర: " + ", ".join(f"{s_} {p_:.0f}→{t_} ({g}%)" for g, s_, p_, t_, _ in near[:6]))
    lines.append("Rules output మాత్రమే. నేను licensed advisor ని కాదు.")
    text = "\n".join(lines)
    print(text)
    if send:
        p = pd.read_csv(PAPER) if PAPER.exists() else pd.DataFrame(columns=COLS)
        p = p.astype(object)
        held = set(p.loc[p.status.isin(["PENDING", "OPEN"]), "symbol"])
        for b in brk:
            if b["symbol"] not in held:
                p.loc[len(p)] = dict(symbol=b["symbol"], signal_date=tstr, box_top=b["box_top"], box_bottom=b["box_bottom"],
                                     entry_date=tstr, entry_px=b["close"], stop=b["box_bottom"], status="OPEN",
                                     exit_date="", exit_px=np.nan, ret_pct=np.nan, last_close=b["close"])
        PAPER.parent.mkdir(parents=True, exist_ok=True)
        p.to_csv(PAPER, index=False)
        from trading.execution.telegram_notifier import send_telegram_message
        send_telegram_message(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--telegram", action="store_true")
    ap.add_argument("--live", action="store_true", help="15:00 live-quote check")
    ap.add_argument("--now", action="store_true", help="with --live: do not wait for 14:58")
    a = ap.parse_args()
    if a.live:
        return live(a.telegram, not a.now)
    nif = nifty_close()
    mkt = bool(nif.iat[-1] > nif.rolling(200).mean().iat[-1])
    stocks = load_all()
    brk, inside, info = scan(stocks)
    today = max(d.date.iat[-1] for d, _ in info.values()).strftime("%Y-%m-%d")
    print(f"date {today} | NIFTY > 200-DMA: {mkt}")
    print("\nBREAKOUTS today:"); print(pd.DataFrame(brk).to_string(index=False) if brk else "  none")
    near = sorted(inside, key=lambda x: x["to_top_pct"])[:10]
    print("\nINSIDE a box (nearest to top):"); print(pd.DataFrame(near).to_string(index=False) if near else "  none")
    if not a.telegram:
        return
    p, msgs = update_paper(brk, info, today)
    if not msgs and not brk:
        print("EOD: no paper updates, no Telegram")
        return
    lines = [f"📦 Darvas box — {today} (paper / watch-list, validate కాలేదు)",
             f"NIFTY 200-DMA {'పైన ✅' if mkt else 'కింద ❌ (Darvas: బయట ఉండాలి)'}"]
    if brk:
        lines.append("\n🟢 Close లో box top దాటినవి (3:00 కి దాటలేదు) → paper: రేపు OPEN కి entry, stop = box bottom:")
        lines += [f"• {b['symbol']} close {b['close']:.2f} | top {b['box_top']} | stop {b['box_bottom']} | risk {b['risk_pct']}% | vol {b['vol_x']}x"
                  for b in brk]
    else:
        lines.append("\nఈ రోజు breakout లేదు.")
    if near:
        lines.append("\n👀 Box top దగ్గర (close పైన వస్తేనే signal):")
        lines += [f"• {x['symbol']} {x['close']:.2f} → top {x['box_top']} ({x['to_top_pct']}%) | bottom {x['box_bottom']}" for x in near[:6]]
    if msgs:
        lines.append("\n📒 Paper updates:"); lines += msgs
    op = p[p.status.isin(["PENDING", "OPEN"])]
    if len(op):
        lines.append(f"\nPaper open: {len(op)} — " + ", ".join(f"{r.symbol}(stop {r.stop})" for r in op.itertuples()))
    lines.append("\nRules output మాత్రమే. నేను licensed advisor ని కాదు.")
    text = "\n".join(lines)
    print(text)
    from trading.execution.telegram_notifier import send_telegram_message
    send_telegram_message(text)


if __name__ == "__main__":
    main()
