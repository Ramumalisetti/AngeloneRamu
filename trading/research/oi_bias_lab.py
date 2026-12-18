"""Which Nifty "bias" actually predicts direction? (user request 17 Dec 2026, after the OI Wall engine said BEARISH
and the day closed up).

PART A — the OI Wall engine's bias as coded (trading/oiwall/signals.py bias_from(classify_buildup)):
  price up vs previous close -> BULLISH (long buildup / short covering), price down -> BEARISH (short buildup / long
  unwinding). The OI change only picks the NAME; the direction is the sign of the price change. So the engine's bias
  at 09:25 == "is Nifty above or below yesterday's close at 09:25". Tested on Nifty 15m 2016-2026:
  bias at the 09:15-09:30 candle close -> does Nifty move that way from 09:30 to 15:30?
PART B — option-chain biases from NSE end-of-day bhavcopies, judged on the NEXT day (close->close and open->close):
  PCR        = put OI / call OI, strikes within +-5% of spot, nearest expiry
  dPCR       = PCR today - PCR yesterday
  NETWRITE   = (put OI change - call OI change) within +-3% of spot, scaled by total OI  (puts written = bullish)
  MAXPAIN    = (max-pain strike - spot) / spot  (spot pulled towards max pain?)
  Signal: feature in the top / bottom third of its own PAST 250 days (no look-ahead) -> BULLISH / BEARISH.
  Both "follow" and "contrarian" readings shown. Data: nse_optidx_monthly 2012-2026 (monthly expiries, OI only ->
  OI change computed day over day) and nse_optidx 2024-11..2026-12 (weekly expiries, with NSE oi_chg).
Split: first half / second half of the days. Money: Nifty points x 65 per lot, before costs.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LOT = 65


def part_a():
    d = pd.read_csv(ROOT / "data" / "index_intraday" / "NIFTY_15m.csv")
    d["ts"] = pd.to_datetime(d.datetime.astype(str).str[:19])
    d["day"] = d.ts.dt.date
    g = d.groupby("day")
    day = pd.DataFrame({"close": g.close.last(), "first": g.close.first(), "open": g.open.first()})
    day["prev"] = day.close.shift()
    day = day.dropna()
    day["bias"] = np.sign(day["first"] - day.prev)                 # engine bias at ~09:30
    day["rest"] = day.close - day["first"]                          # 09:30 -> close, points
    day["gap"] = np.sign(day.open - day.prev)
    day = day[day.bias != 0]
    half = day.index[len(day) // 2]
    print("PART A — OI Wall engine bias (price vs yesterday's close at 09:30) -> 09:30..15:30 move")
    for lab, sub in (("2016-21", day[day.index < half]), ("2021-26", day[day.index >= half]), ("all", day)):
        hit = (np.sign(sub.rest) == sub.bias).mean() * 100
        pts = (sub.bias * sub.rest).mean()
        bear = sub[sub.bias < 0]
        print(f"  {lab}: days {len(sub)} | moved WITH the bias {hit:.1f}% | avg pts if you follow it {pts:+.1f} "
              f"(Rs {pts * LOT:+,.0f}/lot) | BEARISH days: Nifty then fell on {100 * (bear.rest < 0).mean():.0f}%")
    big = day[(day["first"] / day.prev - 1).abs() > 0.004]
    print(f"  only days with a >0.4% move by 09:30: {len(big)} days, with-bias {100 * (np.sign(big.rest) == big.bias).mean():.1f}%, "
          f"avg follow {(big.bias * big.rest).mean():+.1f} pts")


def chain_features(files, has_chg):
    rows = []
    prev_oi = None
    for f in files:
        d = pd.read_csv(f)
        for dt, x in d.groupby("date"):
            exps = sorted(x.expiry.unique())
            e = next((v for v in exps if (pd.Timestamp(v) - pd.Timestamp(dt)).days >= 2), exps[-1])
            x = x[x.expiry == e]
            if "und" in x and x.und.notna().any():
                spot = float(x.und.iloc[0])
            else:                                                    # monthly file: spot = strike where CE~PE
                p = x.pivot_table(index="strike", columns="type", values="close")
                if not {"CE", "PE"} <= set(p.columns):
                    continue
                p = p.dropna()
                if p.empty:
                    continue
                k = (p.CE - p.PE).abs().idxmin()
                spot = float(k + p.CE[k] - p.PE[k])
            w5 = x[(x.strike - spot).abs() <= 0.05 * spot]
            w3 = x[(x.strike - spot).abs() <= 0.03 * spot]
            ce, pe = w5[w5.type == "CE"].oi.sum(), w5[w5.type == "PE"].oi.sum()
            if ce <= 0 or pe <= 0:
                continue
            if has_chg:
                chg_pe, chg_ce = w3[w3.type == "PE"].oi_chg.sum(), w3[w3.type == "CE"].oi_chg.sum()
            else:
                cur = w3.set_index(["expiry", "strike", "type"]).oi
                if prev_oi is not None:
                    dd = cur - prev_oi.reindex(cur.index)
                    chg_pe = dd.xs("PE", level="type").sum(skipna=True)
                    chg_ce = dd.xs("CE", level="type").sum(skipna=True)
                else:
                    chg_pe = chg_ce = np.nan
            prev_oi = x.set_index(["expiry", "strike", "type"]).oi
            # max pain on the +-5% chain
            ks = np.sort(w5.strike.unique())
            cek, pek = w5[w5.type == "CE"].set_index("strike").oi, w5[w5.type == "PE"].set_index("strike").oi
            pain = [(cek * np.maximum(k - cek.index, 0)).sum() + (pek * np.maximum(pek.index - k, 0)).sum() for k in ks]
            mp = ks[int(np.argmin(pain))] if len(ks) else np.nan
            rows.append(dict(date=pd.Timestamp(dt), spot=spot, PCR=pe / ce, NETWRITE=(chg_pe - chg_ce) / (ce + pe),
                             MAXPAIN=(mp - spot) / spot))
    f = pd.DataFrame(rows).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    f["dPCR"] = f.PCR.diff()
    return f


def part_b(name, files, has_chg):
    f = chain_features(files, has_chg)
    n = pd.read_csv(ROOT / "data" / "index_daily" / "NIFTY_1D.csv")
    n["date"] = pd.to_datetime(n.datetime.astype(str).str[:10])
    n = n[["date", "open", "close"]].sort_values("date").reset_index(drop=True)
    n["next_cc"] = n.close.shift(-1) - n.close
    n["next_oc"] = n.close.shift(-1) - n.open.shift(-1)
    n["today"] = np.sign(n.close.diff())
    f = f.merge(n, on="date").dropna(subset=["next_cc"])
    half = f.date.iloc[len(f) // 2]
    print(f"\nPART B — {name}: {len(f)} days {f.date.min():%Y-%m-%d} .. {f.date.max():%Y-%m-%d}; split at {half:%Y-%m-%d}")
    print("  feature   reading      half    days  next-day with-signal %   avg pts close->close   avg pts open->close")
    for feat in ("PCR", "dPCR", "NETWRITE", "MAXPAIN", "TODAY"):
        if feat == "TODAY":
            sig = f.today                                            # = OI Wall engine bias at the close
        else:
            pct = f[feat].rolling(250, min_periods=120).apply(lambda s: (s[:-1] < s[-1]).mean(), raw=True)
            sig = np.where(pct >= 2 / 3, 1, np.where(pct <= 1 / 3, -1, 0))
        f["sig"] = sig
        for reading, s in (("follow", 1), ("contrarian", -1)):
            if feat == "TODAY" and reading == "contrarian":
                pass
            for lab, sub in (("1st", f[f.date < half]), ("2nd", f[f.date >= half])):
                a = sub[sub.sig != 0]
                if len(a) < 20:
                    continue
                dirn = s * a.sig
                hit = (np.sign(a.next_cc) == dirn).mean() * 100
                print(f"  {feat:<9} {reading:<11} {lab:<5} {len(a):5d}   {hit:5.1f}%                  "
                      f"{(dirn * a.next_cc).mean():+7.1f}                {(dirn * a.next_oc).mean():+7.1f}")


def main():
    part_a()
    part_b("weekly expiries (NSE oi_chg)", sorted(glob.glob(str(ROOT / "data" / "nse_optidx" / "nifty_*.csv"))), True)
    part_b("monthly expiries 2012-2026", sorted(glob.glob(str(ROOT / "data" / "nse_optidx_monthly" / "nifty_m_*.csv"))), False)


if __name__ == "__main__":
    main()
