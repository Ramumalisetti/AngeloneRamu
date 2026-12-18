"""10 AM news + promoter-buy PAPER watch (started 17 Dec 2026, user request: "10 o'clock choodadam").

Question: after a news day, is it better to buy at the OPEN or wait until 10:00 (gap settled)? And do
stocks with a promoter market purchase in the news do better than the rest?

Every trading day at 10:00 IST (task News10AM):
  1. Watch list = previous evening's news-agent file (data/news_agent/<date>.json):
       NEWS+  : score >= +3      NEWS-  : score <= -3
       PROMO  : headline in the last 3 news files says a promoter / promoter group BOUGHT shares
                (warrants, gifts, inter-se and 'from promoters' deals are skipped)
  2. Angel One FULL quote: prev close, open, high, low, 10:00 price -> data/paper_trades/news_10am.csv
  3. One Telugu Telegram message (info only).
Evaluate (~Mar 2027):  python trading/execution/news_10am_paper.py --eval
  open entry vs 10:00 entry -> same-day close, +5 / +20 sessions, vs the Nifty 500 average on the same days.
NOT validated. Paper only. Never places orders.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import time
from datetime import datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

IST = ZoneInfo("Asia/Kolkata")
CHECK_AT = dtime(10, 0)
LOG = ROOT / "data" / "paper_trades" / "news_10am.csv"
NEWS_DIR = ROOT / "data" / "news_agent"
N500 = ROOT / "data" / "stock_daily_n500"

BUY_RX = re.compile(r"promoter", re.I)
BUY_VERB = re.compile(r"\b(buys?|bought|acquires?|acquired|purchases?|purchased|raises? stake|stake rises|hikes? stake|increases? stake|creeping)\b", re.I)
SKIP_RX = re.compile(r"sell|sold|offload|pledge|block deal|warrant|gift|from promoter|inter.?se|apartment|flat|property|bungalow|plans?|propos|to acquire|Dalmia Bharat Sugar", re.I)


def news_files(today: str) -> list[Path]:
    return [Path(f) for f in sorted(glob.glob(str(NEWS_DIR / "*.json"))) if Path(f).stem < today]


def watch_list(today: str) -> dict[str, tuple[str, str]]:
    """symbol -> (group, one headline)."""
    files = news_files(today)
    if not files:
        return {}
    out: dict[str, tuple[str, str]] = {}
    for f in files[-3:]:                                   # promoter buys: last 3 evenings
        d = json.loads(f.read_text(encoding="utf-8"))
        st = d["stocks"] if isinstance(d["stocks"], list) else list(d["stocks"].values())
        for x in st:
            for h in x["headlines"]:
                t = h["title"]
                if BUY_RX.search(t) and BUY_VERB.search(t) and not SKIP_RX.search(t):
                    out[x["symbol"]] = ("PROMO", t[:110])
    d = json.loads(files[-1].read_text(encoding="utf-8"))     # news score: last evening only
    st = d["stocks"] if isinstance(d["stocks"], list) else list(d["stocks"].values())
    for x in st:
        if x["symbol"] in out:
            continue
        hl = next((h["title"] for h in x["headlines"] if h.get("s")), x["headlines"][0]["title"] if x["headlines"] else "")
        if x["score"] >= 3:
            out[x["symbol"]] = ("NEWS+", hl[:110])
        elif x["score"] <= -3:
            out[x["symbol"]] = ("NEWS-", hl[:110])
    return out


def tokens(symbols) -> dict:
    s = json.loads((ROOT / "scrip_master.json").read_text(encoding="utf-8"))
    want = {f"{x}-EQ": x for x in symbols}
    return {r["token"]: want[r["symbol"]] for r in s if r.get("exch_seg") == "NSE" and r.get("symbol") in want}


RALLY_5D = 5.0      # % move over the 5 sessions before today -> already priced in
RALLY_TODAY = 3.0   # % move from yesterday's close to 10:00 -> already priced in
CLOSE_LOG = ROOT / "data" / "paper_trades" / "news_10am_close.csv"
MIS_LOG = ROOT / "data" / "paper_trades" / "news_10am_mis.csv"
# Liquidity rule (user 18 Dec 2026): buy the option only if it is liquid at 10:00, else paper-trade the STOCK intraday (MIS)
MAX_OPT_SPREAD = 3.0     # bid-ask spread as % of mid
MIN_OPT_OI_LOTS = 200    # open interest in lots
MIS_CAPITAL = 100000.0   # Rs exposure per MIS stock trade
MIS_COST_PCT = 0.10      # round trip (brokerage + STT + slippage, rough)


def append_log(df: pd.DataFrame, path: Path) -> None:
    """Append rows; if new columns appear, rewrite the file with the union of columns (keeps the CSV parseable)."""
    if path.exists():
        old = pd.read_csv(path, dtype=str, keep_default_na=False)
        if set(old.columns) != set(df.columns):
            pd.concat([old, df.astype(object)], ignore_index=True).to_csv(path, index=False, encoding="utf-8")
            return
        df = df[list(old.columns)]
    df.to_csv(path, mode="a", header=not path.exists(), index=False, encoding="utf-8")


def ret_5d(sym: str, today: str) -> float | None:
    p = N500 / f"{sym}.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    d = d[d["datetime"].astype(str).str[:10] < today]
    if len(d) < 6:
        return None
    return round(100 * (d.close.iat[-1] / d.close.iat[-6] - 1), 2)


SPREAD_OTM = 3.0    # bull call / bear put spread: SELL the strike nearest 3% OTM (user idea 17 Dec 2026)
NIFTY_LOG = ROOT / "data" / "paper_trades" / "news_10am_nifty.csv"


def atm_option(scrips: list, sym: str, spot: float, kind: str, today: str, target: float | None = None):
    """Nearest-month stock option nearest `target` (default ATM = spot); skip an expiry within 3 days. kind = 'CE'/'PE'."""
    t = pd.Timestamp(today)
    rows = [r for r in scrips if r.get("exch_seg") == "NFO" and r.get("instrumenttype") == "OPTSTK"
            and r.get("name") == sym and r.get("symbol", "").endswith(kind)]
    if not rows:
        return None
    exps = sorted({pd.Timestamp(datetime.strptime(r["expiry"], "%d%b%Y")) for r in rows})
    exps = [e for e in exps if (e - t).days > 3]
    if not exps:
        return None
    e = exps[0].strftime("%d%b%Y").upper()
    same = [r for r in rows if r["expiry"].upper() == e]
    k = spot if target is None else target
    return min(same, key=lambda r: abs(float(r["strike"]) / 100 - k))


def run(send: bool, wait: bool, dry: bool = False) -> str:
    now = datetime.now(IST)
    today = now.strftime("%Y-%m-%d")
    wl = watch_list(today)
    if not wl:
        return "10 AM watch: news file లేదు"
    if wait:
        target = datetime.combine(now.date(), CHECK_AT, IST)
        if now < target:
            time.sleep((target - now).total_seconds())
        elif now.time() > dtime(10, 15):          # laptop was off at 10:00 -> a late price would spoil the test
            return f"10 AM watch: {now:%H:%M} కి మొదలైంది (10:15 దాటింది) — ఈరోజు record చేయలేదు"
    from trading.execution.daily_scanner import _create_api_client
    from trading.research.option_chain_snapshot import quote
    client = _create_api_client()
    if not client:
        return "⚠️ 10 AM watch: Angel One login కాలేదు"
    scrips = json.loads((ROOT / "scrip_master.json").read_text(encoding="utf-8"))
    want = {f"{x}-EQ": x for x in wl}
    tok = {r["token"]: want[r["symbol"]] for r in scrips if r.get("exch_seg") == "NSE" and r.get("symbol") in want}
    q = quote(client, "NSE", list(tok)) if tok else []
    rows = []
    for r in q:
        sym = tok.get(str(r.get("symbolToken")))
        if not sym or not r.get("ltp") or not r.get("close"):
            continue
        pc, op, lt = float(r["close"]), float(r["open"]), float(r["ltp"])
        grp, hl = wl[sym]
        r5 = ret_5d(sym, today)
        today_mv = 100 * (lt / pc - 1)
        bear = grp == "NEWS-"
        sgn = -1 if bear else 1
        priced = (r5 is not None and sgn * r5 > RALLY_5D) or sgn * today_mv > RALLY_TODAY
        row = dict(date=today, time=datetime.now(IST).strftime("%H:%M:%S"), symbol=sym, group=grp,
                   prev_close=pc, open=op, high=float(r["high"]), low=float(r["low"]), px_10=lt,
                   gap_pct=round(100 * (op / pc - 1), 2), since_open_pct=round(100 * (lt / op - 1), 2),
                   ret5d_pct=r5, priced_in=priced, opt_symbol="", opt_token="", opt_lot=0, opt_px_10=None,
                   headline=hl, opt2_symbol="", opt2_token="", opt2_px_10=None)
        if not priced:
            o = atm_option(scrips, sym, lt, "PE" if bear else "CE", today)
            if o:
                row.update(opt_symbol=o["symbol"], opt_token=o["token"], opt_lot=int(o["lotsize"]))
                o2 = atm_option(scrips, sym, lt, "PE" if bear else "CE", today,
                                target=lt * (1 - SPREAD_OTM / 100 if bear else 1 + SPREAD_OTM / 100))
                if o2 and o2["token"] != o["token"]:            # spread: SELL this ~3% OTM leg
                    row.update(opt2_symbol=o2["symbol"], opt2_token=o2["token"])
        rows.append(row)
    if not rows:
        return "10 AM watch: quotes రాలేదు"
    df = pd.DataFrame(rows)
    otok = [t for t in df.opt_token if t]
    otok += [t for t in df.opt2_token if t]
    if otok:
        oq = {}
        for i in range(0, len(otok), 50):
            oq.update({str(x.get("symbolToken")): x for x in quote(client, "NFO", otok[i:i + 50])})
        df["opt_px_10"] = [float(oq[t]["ltp"]) if t in oq and oq[t].get("ltp") else None for t in df.opt_token]

        def _spread(t):
            x = oq.get(t) or {}
            dp = x.get("depth") or {}
            b = float(((dp.get("buy") or [{}])[0]).get("price") or 0)
            a = float(((dp.get("sell") or [{}])[0]).get("price") or 0)
            return round(200 * (a - b) / (a + b), 1) if a > 0 and b > 0 else None
        df["opt_spread_pct"] = [_spread(t) if t else None for t in df.opt_token]
        df["opt_oi_lots"] = [round(float((oq.get(t) or {}).get("opnInterest") or 0) / l) if t and l else None
                             for t, l in zip(df.opt_token, df.opt_lot)]
    else:
        df["opt_spread_pct"], df["opt_oi_lots"] = None, None
    df["route"] = ["OPT" if (o and sp is not None and sp <= MAX_OPT_SPREAD and (oi or 0) >= MIN_OPT_OI_LOTS) else "MIS"
                   for o, sp, oi in zip(df.opt_token, df.opt_spread_pct, df.opt_oi_lots)]
    if otok:
        df["opt2_px_10"] = [float(oq[t]["ltp"]) if t in oq and oq[t].get("ltp") else None for t in df.opt2_token]
    try:                                            # Nifty at 10:00, for the 3:20 comparison
        nq = quote(client, "NSE", ["99926000"])
        if nq and not dry:
            pd.DataFrame([dict(date=today, nifty_10=float(nq[0]["ltp"]))]).to_csv(
                NIFTY_LOG, mode="a", header=not NIFTY_LOG.exists(), index=False)
    except Exception as e:
        print("nifty quote error:", e)
    if dry:
        send = False
    else:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        append_log(df, LOG)

    L = [f"🕙 10 AM news watch — {now:%d %b} (paper మాత్రమే, సలహా కాదు)",
         f"ఇప్పటికే పరిగెత్తినవి (5 రోజుల్లో >{RALLY_5D:g}% లేదా ఈరోజు >{RALLY_TODAY:g}%) తీసేశాను", ""]
    heads = {"PROMO": "🟣 Promoter కొనుగోలు → CALL (CE) వైపు", "NEWS+": "🟢 మంచి news → CALL (CE) వైపు",
             "NEWS-": "🔴 చెడు news → PUT (PE) వైపు"}
    fresh = df[~df.priced_in]
    for g in ("PROMO", "NEWS+", "NEWS-"):
        sub = fresh[fresh.group == g]
        if sub.empty:
            continue
        sub = sub.sort_values("since_open_pct", ascending=(g == "NEWS-"))   # strongest move in the news direction first
        fo = sub[(sub.opt_symbol != "") & sub.opt_px_10.notna()]
        L.append(heads[g])
        for r in fo.head(8).itertuples():
            liq = (f" | spread {r.opt_spread_pct:g}% OI {r.opt_oi_lots:g} lots → " + ("✅ option" if r.route == "OPT" else "⚠️ illiquid → stock MIS")
                   if pd.notna(r.opt_spread_pct) else " | ⚠️ no bid/ask → stock MIS")
            L.append(f"  {r.symbol} ₹{r.px_10:g} | gap {r.gap_pct:+.1f}% | 10am {r.since_open_pct:+.1f}% | {r.opt_symbol} ₹{r.opt_px_10:g} (lot {r.opt_lot}){liq}")
            if r.opt2_symbol and pd.notna(r.opt2_px_10):
                L.append(f"      spread: పైది కొని {r.opt2_symbol} ₹{r.opt2_px_10:g} అమ్మితే → ఖర్చు ₹{(r.opt_px_10 - r.opt2_px_10) * r.opt_lot:,.0f}/lot")
        cash = sub[~sub.index.isin(fo.index)]
        if not cash.empty:
            L.append("  (F&O లేనివి: " + ", ".join(f"{r.symbol} {r.since_open_pct:+.1f}%" for r in cash.head(8).itertuples()) + ")")
        L.append("")
    skipped = df[df.priced_in].symbol.tolist()
    if skipped:
        L.append("⏭️ ఇప్పటికే పరిగెత్తాయి (వదిలేశాను): " + ", ".join(skipped[:15]))
        L.append("")
    if fresh.empty:
        L.append("ఈరోజు fresh news stock ఏదీ లేదు.")
    L.append("👉 మీకు: paper లో మాత్రమే చూడండి. 3:20 కి ఈ options ఎలా ముగిశాయో message వస్తుంది. ఇది ఇంకా test కాలేదు.")
    text = "\n".join(L)
    if send:
        from trading.execution.telegram_notifier import send_telegram_message
        send_telegram_message(text)
    return text


def close_check(send: bool) -> str:
    """15:20: price today's 10 AM option legs again -> intraday paper P&L (10:00 buy, 15:20 exit)."""
    today = datetime.now(IST).strftime("%Y-%m-%d")
    if not LOG.exists():
        return "no 10 AM log"
    allw = pd.read_csv(LOG, dtype={"opt_token": str, "opt2_token": str})
    allw = allw[allw.date == today].drop_duplicates("symbol")
    if "opt2_token" not in allw:
        allw["opt2_token"], allw["opt2_px_10"], allw["opt2_symbol"] = None, None, None
    t = allw[allw.opt_token.notna() & (allw.opt_token != "") & allw.opt_px_10.notna()]
    if allw.empty:
        return "ఈరోజు 10 AM list లేదు"
    from trading.execution.daily_scanner import _create_api_client
    from trading.research.option_chain_snapshot import quote
    client = _create_api_client()
    if not client:
        return "⚠️ 3:20 check: Angel One login కాలేదు"
    toks = [x for x in t.opt_token.tolist() + t.opt2_token.dropna().astype(str).tolist() if x and x != "nan"]
    oq = {}
    for i in range(0, len(toks), 50):
        oq.update({str(x.get("symbolToken")): x for x in quote(client, "NFO", toks[i:i + 50])})
    COST = 60.0                                   # Rs per lot per leg round trip (brokerage + STT + slippage, rough)
    # ---- stock price table (all news names) + Nifty, like the 17 Dec table the user asked for
    scr = json.loads((ROOT / "scrip_master.json").read_text(encoding="utf-8"))
    want = {f"{x}-EQ": x for x in allw.symbol}
    etok = {r["token"]: want[r["symbol"]] for r in scr if r.get("exch_seg") == "NSE" and r.get("symbol") in want}
    sq = {}
    for i in range(0, len(etok), 50):
        for x in quote(client, "NSE", list(etok)[i:i + 50]) or []:
            if etok.get(str(x.get("symbolToken"))):
                sq[etok[str(x.get("symbolToken"))]] = float(x["ltp"])
    n10 = None
    if NIFTY_LOG.exists():
        nl = pd.read_csv(NIFTY_LOG)
        nl = nl[nl.date == today]
        n10 = float(nl.nifty_10.iat[-1]) if len(nl) else None
    nq = quote(client, "NSE", ["99926000"]) or []
    n_now = float(nq[0]["ltp"]) if nq else None
    nifty_mv = 100 * (n_now / n10 - 1) if (n10 and n_now) else None
    news_mv = []
    T = [f"📋 News stocks ధరలు — {datetime.now(IST):%d %b} 3:20 (paper)",
         "Stock      నిన్న   10:00   3:20   10→3:20  రోజు"]
    for g, emo in (("NEWS+", "🟢"), ("PROMO", "🟣"), ("NEWS-", "🔴")):
        sub = allw[allw.group == g].copy()
        if sub.empty:
            continue
        sub["now"] = sub.symbol.map(sq)
        sub["mv"] = 100 * (sub.now / sub.px_10 - 1)
        sub["day"] = 100 * (sub.now / sub.prev_close - 1)
        T.append(f"{emo} {g}")
        for r in sub.sort_values("mv", ascending=(g == "NEWS-")).itertuples():
            if pd.isna(r.now):
                continue
            T.append(f"{r.symbol[:10]:<10} {r.prev_close:>7.1f} {r.px_10:>7.1f} {r.now:>7.1f} {r.mv:+6.2f}% {r.day:+6.2f}%"
                     + (" ⏭" if str(r.priced_in) == "True" else ""))
        up = sub[sub.group != "NEWS-"]
        if len(up) and up.mv.notna().any():
            T.append(f"   సగటు 10→3:20: {up.mv.mean():+.2f}%")
            news_mv += up.mv.dropna().tolist()
    if nifty_mv is not None:
        T.append(f"📊 Nifty అదే సమయంలో: {n10:,.0f} → {n_now:,.0f} ({nifty_mv:+.2f}%)")
    T.append("⏭ = ఇప్పటికే పరిగెత్తింది (option కొనలేదు)")
    table = "```\n" + "\n".join(T) + "\n```"
    out, L = [], [f"🕞 10 AM news options — 3:20 ఫలితం ({datetime.now(IST):%d %b}, paper)", ""]
    for r in t.itertuples():
        x = oq.get(r.opt_token)
        if not x or not x.get("ltp"):
            continue
        px = float(x["ltp"])
        pnl = (px - r.opt_px_10) * r.opt_lot - COST
        sp_pnl, px2 = None, None
        y = oq.get(str(r.opt2_token)) if isinstance(r.opt2_token, str) and r.opt2_token not in ("", "nan") else None
        if y and y.get("ltp") and pd.notna(r.opt2_px_10):
            px2 = float(y["ltp"])
            sp_pnl = ((px - r.opt_px_10) - (px2 - r.opt2_px_10)) * r.opt_lot - 2 * COST    # buy ATM, sell 3% OTM
        out.append(dict(date=today, symbol=r.symbol, group=r.group, opt_symbol=r.opt_symbol, lot=r.opt_lot,
                        px_10=r.opt_px_10, px_1520=px, pnl_rs=round(pnl), opt2_symbol=r.opt2_symbol,
                        opt2_px_10=r.opt2_px_10, opt2_px_1520=px2,
                        spread_pnl_rs=None if sp_pnl is None else round(sp_pnl)))
        L.append(f"  {r.opt_symbol}: {r.opt_px_10:g} → {px:g} | ₹{pnl:+,.0f}/lot"
                 + ("" if sp_pnl is None else f" | spread ₹{sp_pnl:+,.0f}"))
    # ---- stock MIS paper: fresh names whose option was illiquid / missing (route MIS) + all names for comparison
    mis = []
    for r in allw.itertuples():
        if str(r.priced_in) == "True" or r.symbol not in sq:
            continue
        side = -1 if r.group == "NEWS-" else 1
        qty = int(MIS_CAPITAL // float(r.px_10))
        if qty < 1:
            continue
        pnl = side * (sq[r.symbol] - float(r.px_10)) * qty - MIS_COST_PCT / 100 * MIS_CAPITAL
        mis.append(dict(date=today, symbol=r.symbol, group=r.group, route=getattr(r, "route", "MIS") or "MIS",
                        side="BUY" if side > 0 else "SELL", qty=qty, px_10=float(r.px_10), px_1520=sq[r.symbol], pnl_rs=round(pnl)))
    if mis:
        m = pd.DataFrame(mis)
        append_log(m, MIS_LOG)
    if not out:
        return "3:20 quotes రాలేదు"
    o = pd.DataFrame(out)
    old = pd.read_csv(CLOSE_LOG) if CLOSE_LOG.exists() else pd.DataFrame()
    pd.concat([old, o], ignore_index=True).to_csv(CLOSE_LOG, index=False, encoding="utf-8")
    L += ["", f"ఈరోజు మొత్తం (1 lot each): CE/PE కొనుగోలు ₹{o.pnl_rs.sum():+,.0f}"]
    if nifty_mv is not None and news_mv:
        L.append(f"   News stocks (stock ధర) సగటు 10→3:20: {sum(news_mv) / len(news_mv):+.2f}% | Nifty: {nifty_mv:+.2f}%")
    if mis:
        mm = m[m.route != "OPT"]
        if len(mm):
            L.append(f"   Stock MIS (option illiquid / F&O లేదు, ₹{MIS_CAPITAL/1e5:g}L each), {len(mm)} trades: ₹{mm.pnl_rs.sum():+,.0f}"
                     + " (" + ", ".join(f"{x.symbol} {x.pnl_rs:+,.0f}" for x in mm.itertuples()) + ")")
        L.append(f"   (పోలిక: అన్ని fresh news stocks MIS అయితే ₹{m.pnl_rs.sum():+,.0f}, {len(m)} trades)")
    sp = o.spread_pnl_rs.dropna()
    if len(sp):
        L.append(f"   Bull call / bear put spread (ATM కొని ~{SPREAD_OTM:g}% OTM అమ్మి), {len(sp)} trades: ₹{sp.sum():+,.0f}")
    allc = pd.read_csv(CLOSE_LOG)
    if allc.date.nunique() > 1:
        L.append(f"మొదటి నుండి: {allc.date.nunique()} రోజులు, {len(allc)} trades, గెలుపు {(allc.pnl_rs > 0).mean() * 100:.0f}%, ₹{allc.pnl_rs.sum():+,.0f}")
    L.append("👉 మీకు: paper ఫలితం మాత్రమే. కనీసం 2-3 నెలల data వచ్చాక నిర్ణయిద్దాం.")
    text = "\n".join(L)
    if send:
        from trading.execution.telegram_notifier import send_telegram_message
        send_telegram_message(text)          # price table NOT sent (user 17 Dec: chat only); printed + returned
    return table + "\n" + text


def evaluate() -> None:
    if not LOG.exists():
        print("no log yet")
        return
    t = pd.read_csv(LOG)
    res = []
    for r in t.itertuples():
        p = N500 / f"{r.symbol}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        d["day"] = d["datetime"].astype(str).str[:10]
        i = d.index[d.day == r.date]
        if len(i) == 0:
            continue
        i = i[0]
        c = d.close.values
        row = dict(group=r.group, day_open=c[i] / r.open - 1, day_10=c[i] / r.px_10 - 1)
        for n in (5, 20):
            if i + n < len(c):
                row[f"d{n}_open"] = c[i + n] / r.open - 1
                row[f"d{n}_10"] = c[i + n] / r.px_10 - 1
        res.append(row)
    if not res:
        print("no matched rows yet")
        return
    x = pd.DataFrame(res)
    print((x.groupby("group").agg(["mean", "count"]) * 100).round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--telegram", action="store_true")
    ap.add_argument("--now", action="store_true", help="don't wait for 10:00")
    ap.add_argument("--list", action="store_true", help="only print tomorrow's watch list")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--dry", action="store_true", help="test: no log, no Telegram")
    ap.add_argument("--close", action="store_true", help="15:20 option P&L check")
    a = ap.parse_args()
    if a.eval:
        evaluate()
    elif a.close:
        print(close_check(a.telegram))
    elif a.list:
        tmr = (pd.Timestamp.now(tz=IST) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        for s, (g, h) in sorted(watch_list(tmr).items(), key=lambda kv: kv[1][0]):
            print(f"{g:6} {s:12} {h}")
    else:
        print(run(a.telegram, wait=not a.now, dry=a.dry))
