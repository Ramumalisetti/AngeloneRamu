"""OI-Wall Signal Engine - scheduler entry point.  PAPER MODE ONLY: alerts + paper log, never orders.

    python -m trading.oiwall.main                      # run the APScheduler loop (NSE + MCX sessions)
    python -m trading.oiwall.main --once --dry-run     # one cycle now, print alerts instead of sending
    python -m trading.oiwall.main --once --only NIFTY --force
    python -m trading.oiwall.main --eod nse|mcx        # end-of-day summary now
    python -m trading.oiwall.main --evaluate           # weekly paper-vs-random report now
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trading.oiwall import signals as sg  # noqa: E402
from trading.oiwall import telegram_alert as tg  # noqa: E402
from trading.oiwall.data_feed import AngelFeed  # noqa: E402
from trading.oiwall.paper_trader import (PaperLog, hhmm, prepare_bars, simulate, simulate_c, tod,  # noqa: E402
                                         find_entry_idx)

CFG_PATH = Path(__file__).with_name("config.yaml")
PAPER_MODE = True   # hard rule: this engine has no order-placement code at all

log = logging.getLogger("oiwall")


def load_cfg(path: Path = CFG_PATH) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if cfg.get("paper_mode") is not True or not PAPER_MODE:
        raise SystemExit("paper_mode must be true - this engine never places orders")
    return cfg


def inst_cfg(cfg: dict, name: str) -> dict:
    d = dict(cfg["defaults"])
    d.update(cfg["instruments"][name])
    d["name"] = name
    return d


class Engine:
    def __init__(self, cfg: dict, dry_run: bool = False):
        self.cfg = cfg
        self.dry = dry_run
        self.dir = ROOT / (cfg["data_dir"] + ("_dryrun" if dry_run else ""))   # dry runs never touch the real log
        self.dir.mkdir(parents=True, exist_ok=True)
        self.feed = AngelFeed(self.dir)
        self.plog = PaperLog(self.dir / "paper_log.csv")
        self.state_path = self.dir / "state.json"
        self._con: dict = {}
        self.fail: dict = {}

    # ── state ──
    def state(self) -> dict:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        return {}

    def save_state(self, st: dict) -> None:
        cut = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")
        st = {k: v for k, v in st.items() if k[:10] >= cut}
        self.state_path.write_text(json.dumps(st, indent=1, default=str), encoding="utf-8")

    def contracts(self, ic: dict, day: str) -> dict:
        key = ic["name"] + day
        if key not in self._con:
            self._con[key] = self.feed.contracts(ic)
        return self._con[key]

    def in_session(self, ic: dict, now: datetime) -> bool:
        if now.weekday() >= 5:
            return False
        t = tod(now)
        return hhmm(ic["session"][0]) + 5 <= t <= hhmm(ic["session"][1]) + 5

    # ── one 5-minute cycle for one instrument ──
    def cycle(self, name: str, now: datetime | None = None, force: bool = False) -> None:
        now = now or datetime.now()
        ic = inst_cfg(self.cfg, name)
        if not force and not self.in_session(ic, now):
            return
        day = now.strftime("%Y-%m-%d")
        st_all = self.state()
        st = st_all.setdefault(day + "|" + name, {"sent": [], "walls": None, "walls_t": None,
                                                 "trade": None, "notified": [], "unreliable_sent": False})
        try:
            self._cycle(ic, now, day, st)
            self.fail[name] = 0
        except Exception as e:
            log.exception(name + " cycle failed")
            self.fail[name] = self.fail.get(name, 0) + 1
            last = st.get("warn_t")
            if self.fail[name] >= 2 and (not last or (now - pd.Timestamp(last)).total_seconds() > 1800):
                tg.send("WARNING " + name + ": data feed failing (" + str(e)[:200] + ")", self.dry)
                st["warn_t"] = now.isoformat()
        finally:
            self.save_state(st_all)

    def _cycle(self, ic: dict, now: datetime, day: str, st: dict) -> None:
        name = ic["name"]
        con = self.contracts(ic, day)
        bars = self.feed.intraday_bars(ic, con, now)
        if bars.empty or bars["dt"].iat[-1].strftime("%Y-%m-%d") != day:
            log.info(name + ": no bars today (holiday / not open yet)")
            return
        self.feed.save_bars(name, bars)
        b = prepare_bars(bars)
        today = b[b["dt"].dt.strftime("%Y-%m-%d") == day]
        prev = b[b["dt"].dt.strftime("%Y-%m-%d") != day]
        price = float(today["close"].iat[-1])

        adr = self.feed.adr(ic, con)
        # walls are read against the future the options settle into (MCX); price/candles use the active future
        wall_px = price
        if ic["price_source"] == "futures" and con["active_token"] != con["fut_token"]:
            q = self.feed.quote(ic["exchange"], [con["fut_token"]])
            if q and float(q[0].get("ltp") or 0) > 0:
                wall_px = float(q[0]["ltp"])
        ch = self.feed.chain(ic, con, wall_px, int(ic["strikes_each_side"]))
        dte = ch.attrs.get("days_to_expiry", 99)
        base = self.feed.oi_baseline(name, now)
        ch = ch.merge(base, on=["strike", "type"], how="left") if base is not None else ch.assign(oi_base=float("nan"))
        ch["oi_chg"] = ch["oi"] - ch["oi_base"]
        self.feed.save_chain(name, ch.drop(columns=["oi_base", "oi_chg"]), now, wall_px)

        # futures buildup vs previous session close
        foi = self.feed.futures_oi(ic["exchange"], con["active_token"], now - timedelta(days=4), now)
        fdays = sorted(foi["dt"].dt.strftime("%Y-%m-%d").unique()) if not foi.empty else []
        if len(fdays) >= 2 and fdays[-1] == day and not prev.empty:
            oi_chg = float(foi["oi"].iat[-1]) - float(foi[foi["dt"].dt.strftime("%Y-%m-%d") == fdays[-2]]["oi"].iat[-1])
            buildup = sg.classify_buildup(price - float(prev["close"].iat[-1]), oi_chg)
        else:
            buildup = "n/a"
        bias = sg.bias_from(buildup)

        w = sg.find_walls(ch, wall_px, adr, adr_mult=ic["wall_adr_mult"], lot_size=con["opt_lot"],
                          min_oi_lots=ic["min_oi_lots"], max_spread_pct=ic["max_spread_pct"])
        near = price * ic["near_wall_pct"] / 100
        buf = price * ic["stop_buffer_pct"] / 100
        headline = sg.is_headline(adr, price, ic["headline_adr_pct"])
        regime = ("headline" if headline else "normal") + (" | expiry day" if dte == 0 else "")
        step = con["step"]
        iv = self.feed.atm_iv(ch, price, step)
        iv_avg = self.feed.iv_history(name, now, iv, int(ic["iv_avg_days"]))

        # thin options for the suggestion = ATM quote too wide
        atm = round(price / step) * step
        a = ch[ch["strike"] == atm]
        spr = ((a["ask"] - a["bid"]) / ((a["ask"] + a["bid"]) / 2) * 100).where(a["bid"] > 0)
        thin_atm = a.empty or spr.isna().all() or spr.max() > ic["max_spread_pct"]

        end_tod = hhmm(ic["square_off"])
        if dte == 0:
            end_tod = min(end_tod, hhmm(ic["expiry_time_stop"]))
        last = today.iloc[-1]
        last_end = tod(last["dt"]) + 5
        entries_open = last_end <= end_tod - 15

        trig = set(ic.get("entry_triggers", ["A", "B"]))
        setups = []
        if w.reliable and entries_open and "A" in trig:
            setups += sg.trigger_a(price, w, near, buf, ic["min_rr"])
        if bool(last["is15"]):
            # breakout = this 15m close beyond a wall that stood at the PREVIOUS 15m close
            pw = st.get("walls15")
            c15 = today[today["is15"]]["close"]
            prev15 = float(c15.iat[-2]) if len(c15) >= 2 else None
            if pw and pw["reliable"] and entries_open and prev15 is not None and "B" in trig:
                setups += sg.trigger_b(price, prev15, sg.Walls(pw["r"], pw["s"], pw["rn"], pw["sn"]), buf, ic["min_rr"])
            st["walls15"] = {"r": w.resistance, "s": w.support, "rn": w.res_next, "sn": w.sup_next,
                             "reliable": w.reliable}

        # ---- Trigger C (1h Stoch RSI) ----
        if "C" in trig:
            self._trigger_c(ic, con, now, day, st, b, price, regime, headline, buildup, bias, w, end_tod)

        # ---- paper-trade updates first ----
        self._update_trades(ic, b, st, end_tod)
        if not ({"A", "B"} & trig):
            return                     # C-only instrument: walls are context inside the C message

        # ---- alerts ----
        hm = now.strftime("%H:%M")
        if not w.reliable:
            if not st["unreliable_sent"]:
                tg.send(tg.plan_message({"instrument": name, "expiry": con["expiry"].strftime("%d-%b").upper(),
                                         "time": hm, "price_label": "Spot" if ic["price_source"] == "spot" else "Futures",
                                         "price": price, "regime": regime, "headline": headline, "reliable": False,
                                         "reasons": w.reasons, "buildup": buildup, "bias": bias}), self.dry)
                st["unreliable_sent"] = True
            return
        st["unreliable_sent"] = False

        new = [s for s in setups if f"{s.trigger}{s.side}{s.status}{s.wall:g}" not in st["sent"]]
        walls_now = [w.support, w.resistance]
        walls_changed = st["walls"] != walls_now and (
            st["walls_t"] is None or (now - pd.Timestamp(st["walls_t"])).total_seconds() >= 1800)
        if not new and not walls_changed:
            return

        log_id = None
        lead = next((s for s in new if s.status == "ENTRY"), None) or (new[0] if new else None)
        size_line = sugg = inval = ""
        if lead:
            lots, loss = sg.position_size(self.cfg["capital"], self.cfg["risk_pct"], abs(lead.entry - lead.stop),
                                          ic["point_value"])
            size_line = (f"{lots} lots (max loss Rs{loss:,.0f} = {self.cfg['risk_pct']:g}% of capital)" if lots
                         else "0 lots - stop too wide for 1% risk")
            if headline and lots:
                size_line += " - HEADLINE: consider half"
            sugg = sg.suggest_instrument(lead.side, lead.wall, step, iv=iv, iv_avg=iv_avg, thin=thin_atm, dte=dte,
                                         mini=ic["mini"], iv_high_ratio=ic["iv_high_ratio"],
                                         iv_low_ratio=ic["iv_low_ratio"], trigger=lead.trigger)
            inval = "15m close " + ("<" if lead.side == "LONG" else ">") + " " + tg.f0(lead.stop)
            if lead.status == "ENTRY" and not st["trade"]:
                log_id = self._open_trade(ic, lead, day, now, last, regime, bias, w, iv, dte, lots, sugg)
                st["trade"] = log_id

        tg.send(tg.plan_message({
            "instrument": name, "expiry": con["expiry"].strftime("%d-%b").upper(), "time": hm,
            "price_label": "Spot" if ic["price_source"] == "spot" else "Futures", "price": price, "regime": regime,
            "headline": headline, "reliable": True, "support": w.support, "resistance": w.resistance,
            "sup_src": w.sup_src, "res_src": w.res_src, "bias": bias, "buildup": buildup,
            "position": sg.range_position(price, w, near), "setups": new if new else [], "suggestion": sugg,
            "size_line": size_line, "invalidation": inval, "log_id": log_id}), self.dry)
        st["sent"] += [f"{s.trigger}{s.side}{s.status}{s.wall:g}" for s in new]
        st["walls"], st["walls_t"] = walls_now, now.isoformat()

    def _trend(self, ic, con, day) -> str:
        """Yesterday's daily trend of the active future: UP if close>20DMA>50DMA, DOWN if close<20DMA<50DMA, else SIDEWAYS."""
        key = ("trend", con["active_token"], day)
        if key in self.feed._daily_cache:
            return self.feed._daily_cache[key]
        end = datetime.now()
        d = self.feed.candles(ic["exchange"], con["active_token"], "ONE_DAY", end - timedelta(days=120), end)
        out = "NA"
        if not d.empty:
            c = d[d["dt"].dt.strftime("%Y-%m-%d") < day]["close"].astype(float)
            if len(c) >= 50:
                m20, m50 = c.rolling(20).mean().iat[-1], c.rolling(50).mean().iat[-1]
                out = "UP" if c.iat[-1] > m20 > m50 else "DOWN" if c.iat[-1] < m20 < m50 else "SIDEWAYS"
            else:
                out = f"NA({len(c)}d)"
        self.feed._daily_cache[key] = out
        return out

    def _trigger_c(self, ic, con, now, day, st, b, price, regime, headline, buildup, bias, w, end_tod) -> None:
        h = self.feed.candles(ic["exchange"], con["active_token"], "ONE_HOUR", now - timedelta(days=12), now)
        if h.empty:
            return
        h = h[h["dt"] + pd.Timedelta(hours=1) <= pd.Timestamp(now)].reset_index(drop=True)   # completed hours only
        if len(h) < 40:
            return
        K, _ = sg.stoch_rsi(h["close"], int(ic["stochrsi_n"]))
        sig = sg.stochrsi_cross(K, ic["stochrsi_hi"], ic["stochrsi_lo"])
        close_t = h["dt"].iat[-1] + pd.Timedelta(hours=1)
        key = close_t.strftime("%Y-%m-%d %H:%M")
        if st.get("c_last") == key:
            return
        st["c_last"] = key
        s = int(sig.iat[-1])
        if s == 0 or close_t.strftime("%Y-%m-%d") != day:
            return
        st.setdefault("c_signals", []).append([key, s])
        side = "LONG" if s > 0 else "SHORT"
        try:
            trend = self._trend(ic, con, day)
        except Exception as e:                                           # never block the alert
            log.warning("trend lookup failed: %s", e)
            trend = "NA"
        # trend filter (paper variant, 18 Dec 2026): skip trades AGAINST the daily trend (UP+SHORT, DOWN+LONG)
        against = (trend == "UP" and s < 0) or (trend == "DOWN" and s > 0)
        tfilt = "SKIP" if against else "TAKE"
        tr = (h["high"] - h["low"]).rolling(14).mean().iat[-1]           # 1h ATR (simple range)
        lots, loss = sg.position_size(self.cfg["capital"], self.cfg["risk_pct"], 2 * tr, ic["point_value"])
        can_enter = tod(close_t) <= hhmm(ic["c_last_entry"]) and tod(close_t) + 15 <= end_tod
        open_c = self.plog.open_trades(ic["name"])
        open_c = open_c[open_c["trigger"] == "C"]
        log_id = None
        if can_enter and open_c.empty:
            d = self.plog.load()
            code = {"NIFTY": "NF", "CRUDEOIL": "CR", "GOLD": "GD", "GOLDM": "GM"}.get(ic["name"], ic["name"][:2])
            log_id = self.plog.next_id(d, code, day)
            conf = "M (backtest gold t3.1)" if ic["name"].startswith("GOLD") else "L (no edge in backtest)"
            self.plog.add({"log_id": log_id, "date": day, "instrument": ic["name"], "regime": regime, "bias": bias,
                           "support": w.support, "resistance": w.resistance, "trigger": "C", "side": side,
                           "signal_time": now.strftime("%Y-%m-%d %H:%M"), "entry_time": key, "entry": None,
                           "stop": None, "t1": None, "t2": None, "iv": None, "dte": None, "confidence": conf,
                           "lots": lots, "suggestion": "futures / " + ic["mini"], "status": "OPEN", "followed_plan": "",
                           "trend": trend, "trend_filter": tfilt})
        exit_t = (close_t + pd.Timedelta(minutes=int(ic["c_hold_min"]))).strftime("%H:%M")
        L = [ic["name"] + " | " + con["active_symbol"] + " | " + now.strftime("%H:%M") + " IST",
             "Futures: " + tg.f0(price) + " | Regime: " + regime + " | Trend (20/50 DMA): " + trend]
        if headline:
            L.append("HEADLINE REGIME - reduce size, no weekend holds")
        L += ["", "TRIGGER C - 1h Stoch RSI %K " + ("crossed ABOVE " + str(ic["stochrsi_hi"]) if s > 0 else
                                                     "crossed BELOW " + str(ic["stochrsi_lo"]))
              + " (K " + ("%.1f" % K.iat[-1]) + ") -> " + side,
              ("Trend filter: SKIP - trend " + trend + " కి వ్యతిరేకం (filtered paper లో తీసుకోదు)" if against else
               "Trend filter: TAKE - trend " + trend + " ✅"),
              ("⭐ ప్రధాన commodity signal (gold 1h, backtest రెండు halves +)" if (not against and "GOLD" in str(ic.get("name", ic.get("symbol", ""))).upper())
               else "ℹ️ Watch మాత్రమే"),
              "Entry: next bar open (~" + tg.f0(price) + ")",
              "Exit: E1 4h (" + exit_t + ") | E2 opposite cross | E3 square-off " + ic["square_off"],
              "Walls (context): PE " + tg.f0(w.support) + " - CE " + tg.f0(w.resistance) + " | Buildup: " + buildup,
              "Size: " + (str(lots) + " lots approx (risk = 2x 1h range " + tg.f0(2 * tr) + " pts, Rs" + f"{loss:,.0f}" + ")"
                          if lots else "0 big lots - use " + ic["mini"]),
              "[PAPER]" + (" Log ID: " + log_id if log_id else
                           (" (alert only - a C trade is already open)" if not open_c.empty else " (alert only - too late for entry)"))]
        tg.send("\n".join(L), self.dry)

    def _open_trade(self, ic, s, day, now, last_bar, regime, bias, w, iv, dte, lots, sugg) -> str:
        d = self.plog.load()
        code = {"NIFTY": "NF", "CRUDEOIL": "CR", "GOLD": "GD", "GOLDM": "GM"}.get(ic["name"], ic["name"][:2])
        lid = self.plog.next_id(d, code, day)
        entry_bar = last_bar["dt"] + pd.Timedelta(minutes=5)       # next-bar fill
        self.plog.add({"log_id": lid, "date": day, "instrument": ic["name"], "regime": regime, "bias": bias,
                       "support": w.support, "resistance": w.resistance, "trigger": s.trigger, "side": s.side,
                       "signal_time": now.strftime("%Y-%m-%d %H:%M"), "entry_time": entry_bar.strftime("%Y-%m-%d %H:%M"),
                       "entry": None, "stop": round(s.stop, 2), "t1": round(s.t1, 2), "t2": s.t2,
                       "iv": iv, "dte": round(dte, 2), "confidence": "low (framework untested live)", "lots": lots,
                       "suggestion": sugg, "status": "OPEN", "followed_plan": ""})
        return lid

    def _update_trades(self, ic, b, st, end_tod, complete=False) -> None:
        for r in self.plog.open_trades(ic["name"]).itertuples():
            k = find_entry_idx(b, r.entry_time)
            if k is None:
                if complete:
                    self.plog.update(r.log_id, status="CANCELLED")
                continue
            if r.trigger == "C":
                sgn = 1 if r.side == "LONG" else -1
                opp = [pd.Timestamp(t) for t, x in st.get("c_signals", []) if x == -sgn and pd.Timestamp(t) > pd.Timestamp(r.entry_time)]
                res = simulate_c(b, k, r.side, hold_min=int(ic["c_hold_min"]), end_tod=end_tod,
                                 opposite_after=min(opp) if opp else None, complete=complete)
            else:
                res = simulate(b, k, r.side, float(r.stop), end_tod=end_tod, trail_mode=ic["trail_mode"],
                               complete=complete)
            upd = {"entry": round(res["entry"], 2)}
            for e in ("E1", "E2", "E3"):
                if res[e] is not None:
                    upd["exit_" + e], upd["pts_" + e], upd["why_" + e] = round(res[e][0], 2), round(res[e][1], 2), res[e][2]
                    key = r.log_id + e
                    if key not in st["notified"]:
                        st["notified"].append(key)
                        tg.send(tg.update_message(ic["name"], r.log_id, e + " exit: " + res[e][2],
                                                  "Entry " + tg.f0(res["entry"]) + " -> exit " + tg.f0(res[e][0])
                                                  + " (" + ("%+.1f" % res[e][1]) + " pts gross)"), self.dry)
            if all(res[e] is not None for e in ("E1", "E2", "E3")):
                upd["status"] = "CLOSED"
                upd["charges"] = round(res["entry"] * ic["charges_pct"] / 100, 2)
            self.plog.update(r.log_id, **upd)

    # ── end of day ──
    def eod(self, group: str, now: datetime | None = None) -> None:
        now = now or datetime.now()
        day = now.strftime("%Y-%m-%d")
        names = [n for n, v in self.cfg["instruments"].items() if v.get("enabled")
                 and ((v["exchange"] == "MCX") == (group == "mcx"))]
        st_all = self.state()
        for n in names:
            ic = inst_cfg(self.cfg, n)
            if self.plog.open_trades(n).empty:
                continue
            try:
                con = self.contracts(ic, day)
                b = prepare_bars(self.feed.intraday_bars(ic, con, now))
                st = st_all.setdefault(day + "|" + n, {"sent": [], "notified": []})
                self._update_trades(ic, b, st, hhmm(ic["square_off"]), complete=True)
            except Exception:
                log.exception(n + " EOD close failed")
        self.save_state(st_all)
        d = self.plog.load()
        d = d[(d["date"] == day) & d["instrument"].isin(names)]
        rows = []
        for r in d.itertuples():
            if r.status != "CLOSED":
                continue
            pv = self.cfg["instruments"][r.instrument]["point_value"]
            x = {"log_id": r.log_id, "instrument": r.instrument, "trigger_side": f"{r.trigger}-{r.side}", "entry": r.entry}
            for e in ("E1", "E2", "E3"):
                net = float(getattr(r, "pts_" + e)) - float(r.charges)
                x.update({"exit_" + e: getattr(r, "exit_" + e), "net_" + e: net, "rs_" + e: net * pv,
                          "why_" + e: getattr(r, "why_" + e)})
            rows.append(x)
        tg.send(tg.eod_message(day + " (" + group.upper() + ")", rows), self.dry)


def run_scheduler(eng: Engine) -> None:
    from apscheduler.schedulers.blocking import BlockingScheduler
    from trading.oiwall.evaluate import weekly_report
    cfg = eng.cfg
    names = [n for n, v in cfg["instruments"].items() if v.get("enabled")]
    sch = BlockingScheduler(timezone="Asia/Kolkata")

    def tick():
        now = datetime.now()
        for n in names:
            eng.cycle(n, now)
            time.sleep(1)

    sch.add_job(tick, "cron", day_of_week="mon-fri", hour="9-23", minute=f"*/{cfg['poll_minutes']}", second=25,
                max_instances=1, coalesce=True, misfire_grace_time=120)
    for grp, key in (("nse", "eod_nse"), ("mcx", "eod_mcx")):
        h, m = cfg["schedule"][key].split(":")
        sch.add_job(eng.eod, "cron", args=[grp], day_of_week="mon-fri", hour=int(h), minute=int(m))
    dow, hm = cfg["schedule"]["weekly_eval"].split()
    h, m = hm.split(":")
    sch.add_job(lambda: weekly_report(eng.cfg, send=not eng.dry), "cron", day_of_week=dow, hour=int(h), minute=int(m))
    tg.send("OI-Wall engine started (PAPER MODE) - watching " + ", ".join(names), eng.dry)
    log.info("scheduler started for " + ", ".join(names))
    sch.start()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--only")
    ap.add_argument("--force", action="store_true", help="ignore session hours (testing)")
    ap.add_argument("--dry-run", action="store_true", help="print alerts instead of sending")
    ap.add_argument("--eod", choices=["nse", "mcx"])
    ap.add_argument("--evaluate", action="store_true")
    a = ap.parse_args()
    (ROOT / "logs").mkdir(exist_ok=True)
    if sys.stdout is None or sys.stderr is None:          # pythonw (no console window): send prints to a file
        f = open(ROOT / "logs" / "oiwall_console.log", "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stdout or f
        sys.stderr = sys.stderr or f
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(ROOT / "logs" / "oiwall.log", encoding="utf-8")])
    cfg = load_cfg()
    eng = Engine(cfg, dry_run=a.dry_run)
    if a.evaluate:
        from trading.oiwall.evaluate import weekly_report
        print(weekly_report(cfg, send=not a.dry_run))
    elif a.eod:
        eng.eod(a.eod)
    elif a.once:
        names = a.only.split(",") if a.only else [n for n, v in cfg["instruments"].items() if v.get("enabled")]
        for n in names:
            eng.cycle(n, force=a.force)
    else:
        run_scheduler(eng)


if __name__ == "__main__":
    main()
