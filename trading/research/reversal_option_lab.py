"""Reversal entry, buy ATM CE (long) / PE (short) for a +10 OPTION-point target (8 Dec 2026, user's numbers).
Titan lot 175: 10 pts = Rs 1,750, charges ~Rs 200 = 1.14 option pts. Option move ~ 0.5 x stock move (ATM delta),
so +10 option pts needs ~+20 stock pts (~0.42% of Rs 4,800). Same reversal signal as reversal_scalp_lab.py.
Variants: stop = -10 option pts or the reversal candle; cost 1.14 pts (charges only) / 2.14 (+1 pt bid-ask);
theta 0 / 0.5 option pts per hour held. ALL 50 stocks use the same thing in % (target 0.42% stock move).

    python -m trading.research.reversal_option_lab
"""
import numpy as np
import pandas as pd

from trading.research.gap_pullback_lab import TICKERS, load, TUNE_END

RNG = np.random.default_rng(12)


def walk(h, l, o, hm, e, side, tgt, stp):
    en = o[e]
    for j in range(e, len(h)):
        if hm[j] >= "15:15":
            return side * (o[j] - en), j - e
        if (l[j] <= en - stp) if side > 0 else (h[j] >= en + stp):
            return -stp, j - e + 1
        if (h[j] >= en + tgt) if side > 0 else (l[j] <= en - tgt):
            return tgt, j - e + 1
    return 0.0, len(h) - e


def trades(days, look, tgt_pct, stop_mode, rand=False):
    out = []
    for day, x in days:
        o, h, l, c = (x[k].to_numpy() for k in ("open", "high", "low", "close")); hm = x.hm.to_numpy()
        i = look + 1
        while i < len(x) - 1:
            e = i + 1
            if not ("09:30" <= hm[e] <= "14:45"):
                i += 1; continue
            side = 0
            if l[i - 1] <= l[i - look:i].min() and c[i] > h[i - 1]:
                side, ext = 1, min(l[i - 1], l[i])
            elif h[i - 1] >= h[i - look:i].max() and c[i] < l[i - 1]:
                side, ext = -1, max(h[i - 1], h[i])
            if not side:
                i += 1; continue
            ee = e
            if rand:
                ee = int(RNG.integers(look + 2, len(x) - 1))
                if not ("09:30" <= hm[ee] <= "14:45"):
                    i = e + 1; continue
            en = o[ee]; tgt = en * tgt_pct
            stp = tgt if stop_mode == "same" else max(abs(o[e] - ext), 0.0005 * en)
            p, bars = walk(h, l, o, hm, ee, side, tgt, stp)
            out.append((day, p / en, bars, en))       # stock move as a fraction of price
            i = e + 1
    return pd.DataFrame(out, columns=["date", "mv", "bars", "px"])


def opt_pts(t, px_ref, cost, theta):
    # option points scaled to a Rs-4,800 stock (Titan): 0.5 delta x stock move
    return 0.5 * t.mv * px_ref - cost - theta * t.bars / 12


def main():
    data = {s: load(s) for s in TICKERS}
    TP = 20 / 4800                                   # +10 option pts on Titan
    for uni in ("TITAN", "ALL 50"):
        sets = [data["TITAN"]] if uni == "TITAN" else list(data.values())
        for look in (6, 12):
            for sm in ("same", "candle"):
                t = pd.concat([trades(d, look, TP, sm) for d in sets])
                r = pd.concat([trades(d, look, TP, sm, rand=True) for d in sets])
                half = pd.to_datetime(t.date) < TUNE_END
                line = []
                for cost, th in ((1.14, 0), (2.14, 0.5)):
                    q = opt_pts(t, 4800, cost, th); qr = opt_pts(r, 4800, cost, th)
                    line.append(f"cost {cost}{' +theta' if th else ''}: avg {q.mean():+.2f} pts (Rs {q.mean()*175:+,.0f}/lot) "
                                f"tune {q[half].mean():+.2f} oos {q[~half].mean():+.2f} random {qr.mean():+.2f}")
                gross = 0.5 * t.mv * 4800
                print(f"{uni:6s} swing {look:2d} stop {sm:6s} n {len(t):6d} target hit {100*(gross>=9.99).mean():3.0f}% "
                      f"gross {gross.mean():+.2f} pts | " + " | ".join(line))


if __name__ == "__main__":
    main()
