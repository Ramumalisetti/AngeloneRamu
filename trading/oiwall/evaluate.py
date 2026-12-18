"""Weekly evaluation: paper trades vs RANDOM entries (same instrument, side, clock time, stop distance,
same E1/E2/E3 exit logic), after charges.  A variant passes only with t > 2 over >= 50 trades.

    python -m trading.oiwall.evaluate
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from trading.oiwall.paper_trader import PaperLog, hhmm, prepare_bars, simulate, tod

ROOT = Path(__file__).resolve().parents[2]
N_RANDOM = 20


def tstat(x) -> float:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2 or x.std(ddof=1) == 0:
        return float("nan")
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))))


def random_baseline(trade, bars: pd.DataFrame, end_tod: int, trail_mode: str, rng) -> dict:
    """Mean net points per exit type for N random days at the same clock time with the same stop distance."""
    et = pd.Timestamp(trade.entry_time)
    clock = tod(et)
    b = bars[bars["dt"].dt.normalize() != et.normalize()]
    cand = np.flatnonzero((b["dt"].dt.hour * 60 + b["dt"].dt.minute).values == clock)
    if len(cand) == 0:
        return {}
    pick = rng.choice(cand, size=min(N_RANDOM, len(cand)), replace=False)
    sgn = 1 if trade.side == "LONG" else -1
    risk = sgn * (float(trade.entry) - float(trade.stop))
    out = {e: [] for e in ("E1", "E2", "E3")}
    bb = b.reset_index(drop=True)
    for k in pick:
        stop = bb["open"].iat[k] - sgn * risk
        r = simulate(bb, int(k), trade.side, stop, end_tod=end_tod, trail_mode=trail_mode, complete=True)
        ch = bb["open"].iat[k] * float(trade.charges) / float(trade.entry)
        for e in out:
            out[e].append(r[e][1] - ch)
    return {e: float(np.mean(v)) for e, v in out.items()}


def summarize(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = [(("all", "all"), d)] + [((c, v), x) for c in ("trigger", "regime") for v, x in d.groupby(c)]
    if "trend_filter" in d:                                            # Trigger C trend-filter paper variant (18 Dec 2026)
        c = d[d["trigger"] == "C"]
        groups += [(("C_trend_filter", v), x) for v, x in c.groupby(c["trend_filter"].fillna("NA"))]
        groups += [(("C_trend", v), x) for v, x in c.groupby(c["trend"].fillna("NA"))]
    for (grp, val), g in groups:
        for e in ("E1", "E2", "E3"):
            net = g["net_" + e].astype(float)
            rnd = g["rnd_" + e].astype(float)
            wins, losses = net[net > 0], net[net <= 0]
            diff = (net - rnd).dropna()
            n = len(net)
            t = tstat(diff)
            rows.append({"group": grp, "value": val, "exit": e, "n": n,
                         "win%": round(100 * len(wins) / n, 1) if n else np.nan,
                         "avg_win": round(wins.mean(), 1) if len(wins) else np.nan,
                         "avg_loss": round(losses.mean(), 1) if len(losses) else np.nan,
                         "exp_pts": round(net.mean(), 2) if n else np.nan,
                         "exp_rs": round(g["rs_" + e].mean(), 0) if n else np.nan,
                         "t": round(tstat(net), 2), "random_pts": round(rnd.mean(), 2) if rnd.notna().any() else np.nan,
                         "t_vs_random": round(t, 2),
                         "PASS": bool(n >= 50 and t > 2)})
    return pd.DataFrame(rows)


def _table(s: pd.DataFrame) -> str:
    try:
        return s.to_markdown(index=False)
    except ImportError:
        return "```\n" + s.to_string(index=False) + "\n```"


def weekly_report(cfg: dict, send: bool = True) -> str:
    from trading.oiwall import telegram_alert as tg
    data_dir = ROOT / cfg["data_dir"]
    d = PaperLog(data_dir / "paper_log.csv").load()
    d = d[d["status"] == "CLOSED"].copy()
    if d.empty:
        msg = "OI-Wall weekly report: no closed paper trades yet."
        if send:
            tg.send(msg)
        return msg
    rng = np.random.default_rng(7)
    for e in ("E1", "E2", "E3"):
        d["net_" + e] = d["pts_" + e].astype(float) - d["charges"].astype(float)
        d["rs_" + e] = d["net_" + e] * d["instrument"].map(lambda n: cfg["instruments"][n]["point_value"])
        d["rnd_" + e] = np.nan
    cache = {}
    for i, r in d.iterrows():
        ic = {**cfg["defaults"], **cfg["instruments"][r.instrument]}
        if r.instrument not in cache:
            f = data_dir / "candles" / f"{r.instrument}_5m.csv"
            cache[r.instrument] = prepare_bars(pd.read_csv(f, parse_dates=["dt"])) if f.exists() else None
        bars = cache[r.instrument]
        if bars is None:
            continue
        rb = random_baseline(r, bars, hhmm(ic["square_off"]), ic["trail_mode"], rng)
        for e, v in rb.items():
            d.at[i, "rnd_" + e] = v
    s = summarize(d)
    out = ROOT / "reports" / f"oiwall_weekly_{datetime.now():%Y%m%d}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("# OI-Wall paper vs random - " + datetime.now().strftime("%Y-%m-%d") + "\n\n"
                   + _table(s) + "\n\nPASS = t (paper minus random) > 2 with n >= 50.\n",
                   encoding="utf-8")
    a = s[s["group"] == "all"]
    lines = ["OI-WALL WEEKLY (paper vs random, after charges)", f"Closed trades: {len(d)}"]
    for _, r in a.iterrows():
        lines.append(f"{r['exit']}: exp {r['exp_pts']:+.1f} pts ({r['exp_rs']:+.0f} Rs/lot) win {r['win%']}%"
                     f" | random {r['random_pts']:+.1f} | t vs random {r['t_vs_random']}"
                     f" -> {'PASS' if r['PASS'] else 'not proven'}")
    lines.append("Full table: " + str(out.relative_to(ROOT)))
    msg = "\n".join(lines)
    if send:
        tg.send(msg)
    return msg


if __name__ == "__main__":
    import yaml
    cfg = yaml.safe_load((Path(__file__).with_name("config.yaml")).read_text(encoding="utf-8"))
    print(weekly_report(cfg, send=False))
