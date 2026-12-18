"""Heikin-Ashi REVERSAL (counter-trend) test — 8 Dec 2026.

HA: ha_close=(O+H+L+C)/4, ha_open=(prev ha_open + prev ha_close)/2, ha_high=max(H,ha_open,ha_close),
ha_low=min(L,ha_open,ha_close). Green = ha_close > ha_open.

Rules (signal on the bar's close, fill at the NEXT bar's open; LONG mirror = SHORT):
  FLIP-N    after >= N red HA bars (N = 3, 5), the first green bar -> long
  STRONG-N  same, but the green bar has NO lower wick (ha_low == ha_open): the textbook "strong reversal"
  DOJI-N    >= N reds, then a doji (body <= 25% of the HA range), then a green bar -> long
  +EMA200   long only when close > EMA200 (buy the dip in an up-trend); short only below
Exit: the first opposite-colour HA bar (fill next open), max 20 bars; intraday flat at 15:15.
Markets: NIFTY & BANKNIFTY daily (2010-26) and 15m (2016-26); Nifty 500 stocks daily, LONG only (2015-26);
MCX daily GOLDM, SILVERM, CRUDEOIL, NATURALGAS, COPPER.
Costs: index 0.03%, stock 0.3%, MCX 0.06% round trip; 15m index 0.03%.
Pass: in BOTH halves the average trade > 0, profit factor >= 1.1, and above the 95th percentile of 200
random-timing runs (same number of trades, same holding lengths, same side).

    python trading/research/ha_reversal_lab.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RNG = np.random.default_rng(5)
MAXH = 20


def ha(d):
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    hc = (o + h + l + c) / 4
    ho = np.empty(len(hc)); ho[0] = (o[0] + c[0]) / 2
    for i in range(1, len(hc)):
        ho[i] = (ho[i - 1] + hc[i - 1]) / 2
    hh = np.maximum.reduce([h, ho, hc]); hl = np.minimum.reduce([l, ho, hc])
    return ho, hc, hh, hl


def signals(d, rule, n, side, ema_f):
    ho, hc, hh, hl = ha(d)
    g = hc > ho
    want, prev = (g, ~g) if side > 0 else (~g, g)
    # run length of 'prev' colour ending at i-1
    run = np.zeros(len(g), int)
    for i in range(1, len(g)):
        run[i] = run[i - 1] + 1 if prev[i - 1] else 0
    rng_ = np.maximum(hh - hl, 1e-9)
    if rule == "FLIP":
        sig = want & (run >= n)
    elif rule == "STRONG":
        nowick = np.isclose(hl, ho) if side > 0 else np.isclose(hh, ho)
        sig = want & (run >= n) & nowick
    else:  # DOJI: bar i-1 doji after >= n opposite bars, bar i flips
        doji = np.abs(hc - ho) <= 0.25 * rng_
        run2 = np.r_[0, run[:-1]]
        sig = want & np.r_[False, doji[:-1]] & (run2 >= n)
    if ema_f:
        e = d["close"].ewm(span=200, adjust=False).mean().to_numpy()
        sig &= (d["close"].to_numpy() > e) if side > 0 else (d["close"].to_numpy() < e)
    return sig, g


def trades(d, sig, g, side, cost, day=None):
    o = d["open"].to_numpy(float); c = d["close"].to_numpy(float)
    out, i, n = [], 0, len(d)
    while i < n - 1:
        if not sig[i]:
            i += 1; continue
        e = i + 1; j = e
        while True:
            if day is not None and (j == n - 1 or day[j + 1] != day[e]):
                px, k = c[j], j; break                       # flat at the session's last bar close
            if j >= n - 1:
                px, k = c[j], j; break
            if (g[j] != (side > 0)) or j - e + 1 >= MAXH:
                px, k = o[j + 1], j + 1; break               # opposite colour on bar j -> next open
            j += 1
        out.append((e, k - e, side * (px / o[e] - 1) - cost))
        i = k
    return out


def random_twin(d, tr, side, cost, day=None, reps=200):
    o = d["open"].to_numpy(float); c = d["close"].to_numpy(float); n = len(d)
    hold = [h for _, h, _ in tr]
    sims = []
    for _ in range(reps):
        r = []
        for h in hold:
            s = int(RNG.integers(1, max(2, n - h - 1)))
            if day is not None:
                ix = np.where(day == day[s])[0]
                ex = min(s + h, ix[-1]); px = c[ex]
            else:
                px = o[min(s + max(h, 1), n - 1)]
            r.append(side * (px / o[s] - 1) - cost)
        sims.append(np.mean(r))
    return np.array(sims)


def evaluate(name, d, cost, side_list=(1, -1), day_col=False):
    rows = []
    mid = d["date"].iloc[len(d) // 2]
    for rule in ("FLIP", "STRONG", "DOJI"):
        for n in (3, 5):
            for ema_f in (False, True):
                for side in side_list:
                    res = {"market": name, "rule": f"{rule}-{n}{' +EMA200' if ema_f else ''}", "side": "LONG" if side > 0 else "SHORT"}
                    ok_all = True
                    for half, part in (("H1", d[d.date < mid]), ("H2", d[d.date >= mid])):
                        part = part.reset_index(drop=True)
                        day = part["date"].dt.date.to_numpy() if day_col else None
                        sig, g = signals(part, rule, n, side, ema_f)
                        tr = trades(part, sig, g, side, cost, day)
                        if len(tr) < 15:
                            res[f"{half} n"] = len(tr); ok_all = False; continue
                        r = np.array([x for _, _, x in tr])
                        pf = r[r > 0].sum() / max(-r[r < 0].sum(), 1e-12)
                        pct = (random_twin(part, tr, side, cost, day) < r.mean()).mean() * 100
                        res.update({f"{half} n": len(r), f"{half} avg%": round(r.mean() * 100, 3),
                                    f"{half} PF": round(pf, 2), f"{half} vsRand": round(pct)})
                        ok_all &= r.mean() > 0 and pf >= 1.1 and pct >= 95
                    res["PASS"] = "YES" if ok_all else ""
                    rows.append(res)
    return rows


def load_index(name, tf):
    if tf == "1D":
        d = pd.read_csv(ROOT / "data" / "index_daily" / f"{name}_1D.csv")
    else:
        d = pd.read_csv(ROOT / "data" / "index_intraday" / f"{name}_15m.csv")
    d["date"] = pd.to_datetime(d["datetime"].str[:19])
    if tf != "1D":
        t = d["date"].dt.strftime("%H:%M"); d = d[(t >= "09:15") & (t <= "15:15")]
    return d.reset_index(drop=True)


def main():
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 20); pd.set_option("display.max_rows", 500)
    rows = []
    for nm in ("NIFTY", "BANKNIFTY"):
        rows += evaluate(f"{nm} daily", load_index(nm, "1D"), 0.0003)
        rows += evaluate(f"{nm} 15m", load_index(nm, "15m"), 0.0003, day_col=True)
    from trading.research.heikin_ashi_mcx_lab import load_daily
    for sym in ("GOLDM", "SILVERM", "CRUDEOIL", "NATURALGAS", "COPPER"):
        try:
            rows += evaluate(f"MCX {sym}", load_daily(sym), 0.0006)
        except Exception as e:
            print(sym, e)
    # stocks: pool all Nifty 500 trades per rule (long only)
    files = sorted((ROOT / "data" / "stock_daily_n500").glob("*.csv"))
    stock_rows = {}
    for f in files:
        d = pd.read_csv(f); d.columns = ["datetime", "open", "high", "low", "close", "volume"][: len(d.columns)]
        d["date"] = pd.to_datetime(d["datetime"].astype(str).str[:10]); d = d.drop_duplicates("date").reset_index(drop=True)
        if len(d) < 600:
            continue
        for rule in ("FLIP", "STRONG", "DOJI"):
            for n in (3, 5):
                for ema_f in (False, True):
                    sig, g = signals(d, rule, n, 1, ema_f)
                    tr = trades(d, sig, g, 1, 0.003)
                    tw = random_twin(d, tr, 1, 0.003, reps=20) if tr else np.array([])
                    k = f"{rule}-{n}{' +EMA200' if ema_f else ''}"
                    for (e, h, r) in tr:
                        stock_rows.setdefault(k, []).append((d["date"].iat[e], r))
                    stock_rows.setdefault(k + "#rand", []).append((len(tr), tw))
    for k in [x for x in stock_rows if not x.endswith("#rand")]:
        t = pd.DataFrame(stock_rows[k], columns=["date", "r"])
        res = {"market": "N500 stocks", "rule": k, "side": "LONG"}
        ok = True
        for half, part in (("H1", t[t.date < "2021-01-01"]), ("H2", t[t.date >= "2021-01-01"])):
            r = part.r.to_numpy()
            pf = r[r > 0].sum() / max(-r[r < 0].sum(), 1e-12)
            res.update({f"{half} n": len(r), f"{half} avg%": round(r.mean() * 100, 3), f"{half} PF": round(pf, 2)})
            ok &= r.mean() > 0 and pf >= 1.1
        # random baseline (pooled, whole period): mean of per-stock random-twin means weighted by trade count
        rr = stock_rows[k + "#rand"]
        w = np.array([n for n, s in rr if len(s)]); sims = np.array([s for n, s in rr if len(s)])
        pooled = (sims * w[:, None]).sum(0) / w.sum()
        res["vsRand(all)"] = round((pooled < t.r.mean()).mean() * 100)
        ok &= res["vsRand(all)"] >= 95
        res["PASS"] = "YES" if ok else ""
        rows.append(res)
    out = pd.DataFrame(rows)
    p = ROOT / "data" / "backtests" / "ha_reversal"; p.mkdir(parents=True, exist_ok=True)
    out.to_csv(p / "summary.csv", index=False)
    print(f"variants: {len(out)} | PASS: {(out.PASS == 'YES').sum()}")
    print(out[out.PASS == "YES"].to_string(index=False) if (out.PASS == "YES").any() else "no variant passed")
    print("\nbest by H2 avg% per market:")
    print(out.sort_values("H2 avg%", ascending=False).groupby("market").head(2).to_string(index=False))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT))
    main()
