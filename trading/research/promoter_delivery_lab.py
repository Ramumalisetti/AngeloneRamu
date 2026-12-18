"""Two NSE disclosure footprints, Nifty 500 (today's list), 2016-2026 (8 Dec 2026).

PROMOTER  : SEBI PIT disclosures (data/nse_pit). Event = Promoter / Promoter Group MARKET PURCHASE, summed per
            stock per disclosure day, value >= MIN_CR crore. One event per stock per 30 days.
            Variants: value thresholds, director/KMP buys, promoter market SALES (should be weak).
DELIVERY  : NSE MTO delivery files (data/nse_delivery). Event = up day (>= +1%) whose delivery QUANTITY is >= 2x its
            50-day average and delivery % >= its 50-day average + 10 pts. Also: does high delivery improve the
            already-validated ACCUMULATION DAY (volume >= 2x, up >= 1%, close in top 25% of range, above 50-DMA)?
Common rules: entry at the NEXT session's open after the information is public (PIT: day after the filing
timestamp; delivery: next day, because MTO is published after the close). Exit at the close 20 / 60 sessions
later. Cost 0.3% round trip. Baseline: 1,000 random groups drawn from all stocks with data on the same entry
days ("beats random %"). Split: in-sample 2016-2020, out-of-sample 2021-2026.
Portfolio B filter: B replay trades (data/backtests/pb_vs_mom/pb_replay/ledger.csv) split by whether the stock
had a promoter buy in the prior 90 days / a high-delivery day in the prior 10 sessions.

    python trading/research/promoter_delivery_lab.py promoter
    python trading/research/promoter_delivery_lab.py delivery
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
COST = 0.003
H = (20, 60)
SIMS = 1000


def prices():
    px = {}
    for f in (ROOT / "data" / "stock_daily_n500").glob("*.csv"):
        d = pd.read_csv(f)
        d.index = pd.to_datetime(d.iloc[:, 0].astype(str).str[:10])
        d = d.iloc[:, 1:6].set_axis(["open", "high", "low", "close", "volume"], axis=1)
        px[f.stem] = d[~d.index.duplicated()].sort_index()
    return px


def fwd_table(px):
    """For every stock: forward return from next open to close h-1 sessions later, indexed by the SIGNAL day."""
    out = {}
    for s, d in px.items():
        o, c = d["open"].to_numpy(), d["close"].to_numpy()
        cols = {}
        for h in H:
            r = np.full(len(d), np.nan)
            n = len(d)
            idx = np.arange(n)
            ok = idx + h < n
            r[ok] = c[idx[ok] + h] / o[idx[ok] + 1] - 1 - COST
            cols[h] = r
        out[s] = pd.DataFrame(cols, index=d.index)
    return out


def evaluate(events: pd.DataFrame, F: dict, label: str, rng):
    """events: columns day (signal day, entry next open), symbol."""
    rows = []
    days_all = sorted(set().union(*[set(f.index) for f in F.values()]))
    for per, a, b in (("2016-20 IS", "2016-01-01", "2020-12-31"), ("2021-26 OOS", "2021-01-01", "2026-12-31")):
        e = events[(events.day >= a) & (events.day <= b) & events.symbol.isin(F.keys())]
        res = {"test": label, "period": per, "events": len(e)}
        for h in H:
            r = np.array([F[s].at[d, h] if d in F[s].index else np.nan for s, d in zip(e.symbol, e.day)])
            m = ~np.isnan(r)
            if m.sum() < 10:
                res[f"avg {h}d"] = None; continue
            ee = e[m]
            pools = {}
            for d in ee.day.unique():
                v = np.array([F[s].at[d, h] for s in F if d in F[s].index])
                pools[d] = v[~np.isnan(v)]
            cnt = ee.groupby("day").size()
            sims = np.array([np.mean(np.concatenate([rng.choice(pools[d], n) for d, n in cnt.items() if len(pools[d])]))
                             for _ in range(SIMS)])
            base = np.mean(np.concatenate([pools[d] for d in cnt.index]))
            res[f"avg {h}d"] = round(r[m].mean() * 100, 2)
            res[f"all-stocks {h}d"] = round(base * 100, 2)
            res[f"win {h}d"] = round((r[m] > 0).mean() * 100)
            res[f"beats random {h}d"] = round((sims < r[m].mean()).mean() * 100)
        rows.append(res)
    return rows


def next_day(ts: pd.Series) -> pd.Series:
    return ts.dt.normalize()                     # signal day = filing day; entry = next session open


def promoter(px, F, rng):
    rows = []
    for f in sorted(glob.glob(str(ROOT / "data" / "nse_pit" / "*.json"))):
        rows += json.load(open(f, encoding="utf-8"))
    d = pd.DataFrame(rows)
    d["val"] = pd.to_numeric(d["secVal"], errors="coerce") / 1e7
    d["filed"] = pd.to_datetime(d["date"], format="%d-%b-%Y %H:%M", errors="coerce")
    d = d.dropna(subset=["filed", "val"])
    d["day"] = next_day(d["filed"])
    prom = d.personCategory.isin(["Promoters", "Promoter Group"])
    insider = d.personCategory.isin(["Director", "Key Managerial Personnel"])
    buy = (d.acqMode == "Market Purchase") & (d.tdpTransactionType == "Buy")
    sell = (d.acqMode == "Market Sale") & (d.tdpTransactionType == "Sell")

    def events(mask, min_cr):
        g = d[mask].groupby(["symbol", "day"])["val"].sum().reset_index()
        g = g[(g.val >= min_cr) & g.symbol.isin(px.keys())].copy()
        # filing on a holiday / weekend -> signal day = last session on or before it (entry = next open)
        g["day"] = [px[s].index[max(px[s].index.searchsorted(d, "right") - 1, 0)] for s, d in zip(g.symbol, g.day)]
        g = g.sort_values("day")
        keep, last = [], {}
        for r in g.itertuples():
            if r.symbol in last and (r.day - last[r.symbol]).days < 30:
                continue
            last[r.symbol] = r.day; keep.append(r)
        return pd.DataFrame(keep)

    out = []
    for lab, mask, mc in (("Promoter BUY >= 0.1 cr", prom & buy, 0.1), ("Promoter BUY >= 1 cr", prom & buy, 1),
                          ("Promoter BUY >= 5 cr", prom & buy, 5), ("Director/KMP BUY >= 0.1 cr", insider & buy, 0.1),
                          ("Promoter SELL >= 1 cr", prom & sell, 1)):
        ev = events(mask, mc)
        out += evaluate(ev, F, lab, rng)
    pb = events(prom & buy, 0.1)
    return pd.DataFrame(out), pb


def pb_filter(flag_fn, label):
    L = pd.read_csv(ROOT / "data" / "backtests" / "pb_vs_mom" / "pb_replay" / "ledger.csv", parse_dates=["entry_date"])
    L["flag"] = [flag_fn(s, d) for s, d in zip(L.symbol, L.entry_date)]
    out = []
    for per, a, b in (("2016-20 IS", "2016", "2020-12-31"), ("2021-26 OOS", "2021", "2026-12-31")):
        x = L[(L.entry_date >= a) & (L.entry_date <= b)]
        for f, g in x.groupby("flag"):
            out.append({"Portfolio B trades": f"{label}: {'YES' if f else 'no'}", "period": per, "trades": len(g),
                        "avg ret %": round(g.ret_pct.mean(), 2), "win %": round((g.ret_pct > 0).mean() * 100)})
    return pd.DataFrame(out)


def delivery_events(px):
    dl = pd.concat([pd.read_csv(f) for f in sorted((ROOT / "data" / "nse_delivery").glob("*.csv"))])
    dl["date"] = pd.to_datetime(dl["date"])
    dl = dl.drop_duplicates(["date", "symbol"])
    hi, acc, acc_hi, acc_lo = [], [], [], []
    for s, g in dl.groupby("symbol"):
        if s not in px:
            continue
        p = px[s]
        g = g.set_index("date").sort_index().reindex(p.index)
        q, pct = g["deliv"], g["deliv_pct"]
        q50, pct50 = q.rolling(50, min_periods=30).mean().shift(1), pct.rolling(50, min_periods=30).mean().shift(1)
        up = p.close.pct_change() >= 0.01
        high_d = up & (q >= 2 * q50) & (pct >= pct50 + 10)
        rng_ = (p.high - p.low).replace(0, np.nan)
        clv = (p.close - p.low) / rng_
        v50 = p.volume.rolling(50).mean().shift(1)
        accd = up & (p.volume >= 2 * v50) & (clv >= 0.75) & (p.close > p.close.rolling(50).mean())
        for mask, lst in ((high_d, hi), (accd, acc), (accd & (pct >= pct50 + 10), acc_hi), (accd & (pct < pct50), acc_lo)):
            for d in p.index[mask.fillna(False).to_numpy()]:
                lst.append((s, d))
    mk = lambda L: pd.DataFrame(L, columns=["symbol", "day"])
    return mk(hi), mk(acc), mk(acc_hi), mk(acc_lo)


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    rng = np.random.default_rng(11)
    px = prices(); F = fwd_table(px)
    if sys.argv[1] == "promoter":
        t, pb = promoter(px, F, rng)
        print(t.to_string(index=False))
        by = pb.groupby("symbol")["day"].apply(list).to_dict()
        print(pb_filter(lambda s, d: any(0 < (d - x).days <= 90 for x in by.get(s, [])), "promoter buy in last 90d")
              .to_string(index=False))
    else:
        hi, acc, acc_hi, acc_lo = delivery_events(px)
        out = []
        for lab, ev in (("HIGH-DELIVERY up day", hi), ("Accumulation day (validated)", acc),
                        ("Accumulation + HIGH delivery", acc_hi), ("Accumulation + LOW delivery", acc_lo)):
            out += evaluate(ev, F, lab, rng)
        print(pd.DataFrame(out).to_string(index=False))
        by = hi.groupby("symbol")["day"].apply(list).to_dict()
        print(pb_filter(lambda s, d: any(0 < (d - x).days <= 14 for x in by.get(s, [])), "high-delivery day in last 10 sessions")
              .to_string(index=False))
