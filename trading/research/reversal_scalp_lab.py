"""Intraday reversal scalp, 5-10 points (8 Dec 2026). Nifty 50 stocks 5m, Jun 2025 - Dec 2026.

Reversal LONG: candle i-1 makes the lowest low of the last LOOK candles (intraday swing low), candle i closes above the
high of candle i-1 (bullish reversal candle). Buy at the next candle's open (09:30-14:45). SHORT = mirror at a swing high.
Target: TITAN in rupees (5 / 10 pts); all 50 stocks in % of price (0.1% / 0.2% ~ 5 / 10 pts on a Rs 4,800 stock).
Stop: same distance as the target, or the reversal candle's extreme. Exit 15:15. Stop first if one candle hits both.
Cost 0.05% per side (futures/cash: brokerage + STT + slippage). Random twin: random entry candle, same exits.

    python -m trading.research.reversal_scalp_lab
"""
import numpy as np
import pandas as pd

from trading.research.gap_pullback_lab import TICKERS, load, TUNE_END

COST = 0.0005
RNG = np.random.default_rng(4)


def walk(h, l, o, hm, e, side, tgt, stp):
    en = o[e]
    for j in range(e, len(h)):
        if hm[j] >= "15:15":
            return side * (o[j] - en)
        if (l[j] <= en - stp) if side > 0 else (h[j] >= en + stp):
            return -stp
        if (h[j] >= en + tgt) if side > 0 else (l[j] <= en - tgt):
            return tgt
    return 0.0


def run(days, look, mode, val, stop_mode):
    real, rnd = [], []
    for day, x in days:
        o, h, l, c = (x[k].to_numpy() for k in ("open", "high", "low", "close")); hm = x.hm.to_numpy()
        i = look + 1
        while i < len(x) - 1:
            e = i + 1
            if not ("09:30" <= hm[e] <= "14:45"):
                i += 1; continue
            side = 0
            if l[i - 1] <= l[i - look:i].min() and c[i] > h[i - 1]:
                side = 1; ext = min(l[i - 1], l[i])
            elif h[i - 1] >= h[i - look:i].max() and c[i] < l[i - 1]:
                side = -1; ext = max(h[i - 1], h[i])
            if not side:
                i += 1; continue
            en = o[e]; tgt = val if mode == "pts" else en * val
            stp = tgt if stop_mode == "same" else max(abs(en - ext), 0.0005 * en)
            p = walk(h, l, o, hm, e, side, tgt, stp)
            real.append((day, side, p - COST * 2 * en, p - COST * 2 * en > 0, en))
            ee = int(RNG.integers(look + 2, len(x) - 1))
            if "09:30" <= hm[ee] <= "14:45":
                en2 = o[ee]; t2 = val if mode == "pts" else en2 * val
                s2 = t2 if stop_mode == "same" else stp / en * en2
                q = walk(h, l, o, hm, ee, side, t2, s2)
                rnd.append((day, q - COST * 2 * en2, (q - COST * 2 * en2) / en2 * 100))
            i = e + 1
    return pd.DataFrame(real, columns=["date", "side", "pnl", "win", "px"]), pd.DataFrame(rnd, columns=["date", "pnl", "pct"])


def report(lab, t, r, scale=None):
    out = []
    for per, m in (("Jun25-May26", lambda z: pd.to_datetime(z.date) < TUNE_END), ("Jun26-Dec26", lambda z: pd.to_datetime(z.date) >= TUNE_END)):
        a, b = t[m(t)], r[m(r)]
        k = a.pnl / a.px * 100 if scale == "pct" else a.pnl
        kb = b.pnl / 1 if scale != "pct" else b.pnl  # random compared in same units below
        out.append(f"{per}: n {len(a)} win {100*a.win.mean():.0f}% avg {k.mean():+.3f}{'%' if scale=='pct' else ' pts'}")
    print(f"{lab:48s} | " + " | ".join(out))


def main():
    data = {s: load(s) for s in TICKERS}
    print("=== TITAN, rupee points (cost ~Rs 4.8 per round trip at Rs 4,800) ===")
    for look in (6, 12):
        for val in (5, 10):
            for sm in ("same", "candle"):
                t, r = run(data["TITAN"], look, "pts", val, sm)
                rr = r.pnl.mean()
                report(f"swing {look} candles, target {val} pts, stop {sm}", t, r)
                print(f"{'':48s} | all: avg {t.pnl.mean():+.2f} pts vs random {rr:+.2f} pts; Rs/lot(175) {t.pnl.mean()*175:+,.0f}")
    print("\n=== ALL 50 stocks, target in % (0.1% ~ 5 pts, 0.2% ~ 10 pts on Titan) ===")
    for look in (6, 12):
        for val in (0.001, 0.002):
            for sm in ("same", "candle"):
                T, Rr = [], []
                for s, days in data.items():
                    t, r = run(days, look, "pct", val, sm)
                    t["pnl"] = t.pnl / t.px * 100; T.append(t)
                    Rr.append(r)
                t = pd.concat(T); r = pd.concat(Rr)
                sims = []
                # random baseline in % terms: approximate with the random trades' pnl / mean price of the stock set
                half = pd.to_datetime(t.date) < TUNE_END
                print(f"swing {look}, target {val*100:.1f}%, stop {sm:6s} | n {len(t)} win {100*t.win.mean():.0f}% "
                      f"avg {t.pnl.mean():+.3f}% | tune {t.pnl[half].mean():+.3f}% oos {t.pnl[~half].mean():+.3f}% | "
                      f"random {r.pct.mean():+.3f}% | cost alone {COST*200:.2f}%")


if __name__ == "__main__":
    main()
