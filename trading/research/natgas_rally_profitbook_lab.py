"""User angle 18 Dec 2026: natural gas rallied fast for a few days, then profit booking (17 Dec -7.8% while crude +3.4%, gold +2.2%).
Daily MCX NATURALGAS / CRUDEOIL / GOLD continuous 2015-2026. Next-day returns measured from next OPEN (no look-ahead).
  A  RALLY      : natgas 5-day return >= top-10% threshold (expanding, past data only) -> SHORT next open, hold 1/3/5 days
  B  RALLY+DOWN : A, AND today natgas closes down >= 2% (first profit-booking day) -> SHORT next open
  C  B + DIVERGE: B, AND crude and gold both closed up today (the 17 Dec picture)
  D  B LONG     : same as B but buy (does the drop bounce?)
Baseline: every day, same side, same hold (unconditional drift). Cost 0.1% round trip. Halves 2015-20 | 2021-26.
"""
import numpy as np
import pandas as pd

from trading.research.stochrsi_angle_adx_mcx_lab import ROOT


def ld(name):
    d = pd.read_csv(ROOT / f"data/mcx_history/{name}_ONE_DAY.csv")
    d["date"] = pd.to_datetime(d["datetime"].astype(str).str[:10])
    return d.drop_duplicates("date").set_index("date")[["open", "high", "low", "close"]]


def main():
    ng, cr, gd = ld("NATURALGAS"), ld("CRUDEOIL"), ld("GOLDM")
    d = ng.join(cr.close.rename("cr"), how="left").join(gd.close.rename("gd"), how="left").ffill()
    r1 = d.close.pct_change()
    r5 = d.close.pct_change(5)
    thr = r5.expanding(250).quantile(0.9).shift(1)
    rally = r5 >= thr
    down = r1 <= -0.02
    div = (d.cr.pct_change() > 0) & (d.gd.pct_change().fillna(1) > 0)   # gold daily may be short; then crude only
    o = d.open.values
    sig = {"A RALLY short": (rally, -1), "B RALLY+DOWN short": (rally.shift(1, fill_value=False) & down, -1),
           "C B+crude&gold up short": (rally.shift(1, fill_value=False) & down & div, -1),
           "D B long (bounce?)": (rally.shift(1, fill_value=False) & down, 1)}
    rows = []
    for H in (1, 3, 5):
        fwd = pd.Series(np.r_[o[1 + H:] / o[1:-H] - 1, [np.nan] * (H + 1)][:len(d)], index=d.index) * 100
        for lab, (m, side) in sig.items():
            for per, a, b in (("2015-20", "2015", "2020"), ("2021-26", "2021", "2026")):
                x = (side * fwd[m.fillna(False)].loc[a:b] - 0.1).dropna()
                base = (side * fwd.loc[a:b] - 0.1).dropna()
                t = (x.mean() - base.mean()) / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 else np.nan
                rows.append(dict(rule=lab, hold=H, period=per, n=len(x), avg_pct=round(x.mean(), 2),
                                 win=round(100 * (x > 0).mean()) if len(x) else np.nan, base_pct=round(base.mean(), 2), t_vs_base=round(t, 2)))
    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "data/backtests/natgas_rally_profitbook.csv", index=False)
    pd.set_option("display.width", 200)
    print(R.to_string(index=False))
    print("\nrecent rally/down days:"); print(d.assign(r5=(r5 * 100).round(1), r1=(r1 * 100).round(1), thr=(thr * 100).round(1))
                                           [rally | down].tail(8)[["close", "r1", "r5", "thr"]])


if __name__ == "__main__":
    main()
