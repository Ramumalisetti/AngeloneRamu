"""Pure signal logic: walls, buildup, triggers A/B, R:R filter, instrument suggestion, sizing.

Everything here is side-effect free so it can be unit tested with small fixtures.
PAPER MODE: nothing in this package places orders.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd


# ─────────────────────────────── walls ───────────────────────────────

@dataclass
class Walls:
    resistance: Optional[float]
    support: Optional[float]
    res_next: Optional[float]          # next CE wall above resistance (breakout target)
    sup_next: Optional[float]          # next PE wall below support (breakdown target)
    res_src: str = ""                  # "max OI" / "fresh OI"
    sup_src: str = ""
    reliable: bool = True
    reasons: list = field(default_factory=list)


def _pick(side: pd.DataFrame, price: float) -> tuple[Optional[float], str]:
    """Max-OI strike vs max-fresh-OI strike: take whichever is nearer to price."""
    if side.empty:
        return None, ""
    k_oi = float(side.loc[side["oi"].idxmax(), "strike"])
    chg = pd.to_numeric(side["oi_chg"], errors="coerce").fillna(0) if "oi_chg" in side else pd.Series(0, index=side.index)
    if not (chg > 0).any():
        return k_oi, "max OI"
    k_fr = float(side.loc[chg.idxmax(), "strike"])
    if abs(k_fr - price) < abs(k_oi - price):
        return k_fr, "fresh OI"
    return k_oi, "max OI"


def _next_wall(side: pd.DataFrame, beyond: float, up: bool) -> Optional[float]:
    far = side[side["strike"] > beyond] if up else side[side["strike"] < beyond]
    if far.empty:
        return None
    return float(far.loc[far["oi"].idxmax(), "strike"])


def find_walls(chain: pd.DataFrame, price: float, adr: float, *, adr_mult: float = 1.0,
               lot_size: float = 1.0, min_oi_lots: float = 300, max_spread_pct: float = 5.0) -> Walls:
    """chain columns: strike, type (CE/PE), oi, oi_chg (may be NaN), bid, ask.

    Resistance = CE wall at/above price, support = PE wall at/below price, both within adr_mult * adr. Next walls (targets) may lie up to 2x that distance.
    """
    lim = adr_mult * adr
    ce = chain[chain["type"] == "CE"]
    pe = chain[chain["type"] == "PE"]
    # resistance must be above price, support below (a wall already crossed is a breakout, judged on
    # the previous 15m close's walls by the caller)
    ce_in = ce[(ce["strike"] >= price) & (ce["strike"] - price <= lim)]
    pe_in = pe[(pe["strike"] <= price) & (price - pe["strike"] <= lim)]
    r, r_src = _pick(ce_in, price)
    s, s_src = _pick(pe_in, price)
    ce_far = ce[(ce["strike"] - price).abs() <= 2 * lim]
    pe_far = pe[(pe["strike"] - price).abs() <= 2 * lim]
    w = Walls(r, s,
              _next_wall(ce_far, r, True) if r is not None else None,
              _next_wall(pe_far, s, False) if s is not None else None,
              r_src, s_src)

    if r is None or s is None:
        w.reliable = False
        w.reasons.append("no wall within range")
        return w
    for k, typ, label in ((r, "CE", "resistance"), (s, "PE", "support")):
        row = chain[(chain["strike"] == k) & (chain["type"] == typ)].iloc[0]
        lots = row["oi"] / max(lot_size, 1)
        if lots < min_oi_lots:
            w.reliable = False
            w.reasons.append(f"thin OI at {label} {k:g} ({lots:.0f} lots)")
        bid, ask = row.get("bid"), row.get("ask")
        if bid is not None and ask is not None and pd.notna(bid) and pd.notna(ask):
            if bid <= 0 or ask <= 0:
                w.reliable = False
                w.reasons.append(f"no two-way quote at {label} {k:g}")
            else:
                spr = (ask - bid) / ((ask + bid) / 2) * 100
                if spr > max_spread_pct:
                    w.reliable = False
                    w.reasons.append(f"wide spread at {label} {k:g} ({spr:.1f}%)")
    if w.reliable and r < s:
        w.reliable = False
        w.reasons.append(f"walls crossed (CE {r:g} <= PE {s:g})")
    return w


# ─────────────────────────────── buildup / bias ───────────────────────────────

def classify_buildup(price_chg: float, oi_chg: float) -> str:
    if price_chg > 0 and oi_chg > 0:
        return "long buildup"
    if price_chg < 0 and oi_chg > 0:
        return "short buildup"
    if price_chg > 0 and oi_chg < 0:
        return "short covering"
    if price_chg < 0 and oi_chg < 0:
        return "long unwinding"
    return "neutral"


def bias_from(buildup: str) -> str:
    if buildup in ("long buildup", "short covering"):
        return "BULLISH"
    if buildup in ("short buildup", "long unwinding"):
        return "BEARISH"
    return "NEUTRAL"


# ─────────────────────────────── triggers ───────────────────────────────

@dataclass
class Setup:
    trigger: str            # "A" (fade) / "B" (breakout)
    side: str               # "LONG" / "SHORT"
    status: str             # "ENTRY" / "WATCH"
    entry: float
    stop: float
    t1: float               # 2R
    t2: Optional[float]     # wall target
    rr: float
    wall: float
    note: str = ""


def rr_ratio(entry: float, stop: float, target: Optional[float]) -> float:
    if target is None:
        return 0.0
    risk = abs(entry - stop)
    return abs(target - entry) / risk if risk > 0 else 0.0


def _setup(trig, side, entry, stop, target, wall, min_rr, note=""):
    rr = rr_ratio(entry, stop, target)
    sg = 1 if side == "LONG" else -1
    t1 = entry + sg * 2 * abs(entry - stop)
    ok = target is not None and rr >= min_rr and sg * (target - entry) > 0 and sg * (entry - stop) > 0
    return Setup(trig, side, "ENTRY" if ok else "WATCH", entry, stop, t1, target, round(rr, 2), wall, note)


def trigger_a(price: float, w: Walls, near_pts: float, buf_pts: float, min_rr: float = 2.0) -> list[Setup]:
    """Fade the wall: price within near_pts of a wall (on the inside). Target = opposite wall."""
    out = []
    if not w.reliable:
        return out
    if 0 <= price - w.support <= near_pts:
        out.append(_setup("A", "LONG", price, w.support - buf_pts, w.resistance, w.support, min_rr))
    if 0 <= w.resistance - price <= near_pts:
        out.append(_setup("A", "SHORT", price, w.resistance + buf_pts, w.support, w.resistance, min_rr))
    return out


def trigger_b(close15: float, prev_close15: Optional[float], w: Walls, buf_pts: float,
              min_rr: float = 2.0) -> list[Setup]:
    """Breakout: a 15m candle CLOSES beyond a wall (and the previous 15m close was not beyond it)."""
    out = []
    if not w.reliable:
        return out
    if close15 > w.resistance and (prev_close15 is None or prev_close15 <= w.resistance):
        out.append(_setup("B", "LONG", close15, w.resistance - buf_pts, w.res_next, w.resistance, min_rr,
                          "" if w.res_next else "no next CE wall in range"))
    if close15 < w.support and (prev_close15 is None or prev_close15 >= w.support):
        out.append(_setup("B", "SHORT", close15, w.support + buf_pts, w.sup_next, w.support, min_rr,
                          "" if w.sup_next else "no next PE wall in range"))
    return out


def range_position(price: float, w: Walls, near_pts: float) -> str:
    if w.resistance is None or w.support is None:
        return "unknown"
    if price > w.resistance:
        return "above resistance"
    if price < w.support:
        return "below support"
    if price - w.support <= near_pts:
        return "at support"
    if w.resistance - price <= near_pts:
        return "at resistance"
    return "mid-range"


# ─────────────────────────────── instrument / size / regime ───────────────────────────────

def suggest_instrument(side: str, wall: float, step: float, *, iv: Optional[float], iv_avg: Optional[float],
                       thin: bool, dte: float, mini: str, iv_high_ratio=1.15, iv_low_ratio=0.90,
                       trigger: str = "A") -> str:
    if thin:
        return f"options thin -> futures ({mini})"
    width = step * 2
    bull = side == "LONG"
    if dte <= 2:
        return (f"<=2 days to expiry -> futures or tight spread only "
                f"({'bull call ' if bull else 'bear put '}{wall:g}/{wall + width if bull else wall - width:g}); no naked buying")
    if iv and iv_avg and iv > iv_avg * iv_high_ratio:
        # sell premium beyond the wall that should hold
        if bull:
            k1, k2 = (wall, wall - width) if trigger == "A" else (wall - step, wall - step - width)
            return f"IV high ({iv:.1f} vs avg {iv_avg:.1f}) -> bull put spread {k1:g}/{k2:g}, min credit {width / 3:.0f}"
        k1, k2 = (wall, wall + width) if trigger == "A" else (wall + step, wall + step + width)
        return f"IV high ({iv:.1f} vs avg {iv_avg:.1f}) -> bear call spread {k1:g}/{k2:g}, min credit {width / 3:.0f}"
    if iv and iv_avg and iv < iv_avg * iv_low_ratio:
        return (f"IV cooled ({iv:.1f} vs avg {iv_avg:.1f}) -> buy ATM {'CE' if bull else 'PE'} "
                f"or {'bull call' if bull else 'bear put'} debit spread")
    lab = "IV normal" if iv and iv_avg else "IV history building"
    return f"{lab} -> {'bull call' if bull else 'bear put'} debit spread or futures"


def position_size(capital: float, risk_pct: float, stop_pts: float, point_value: float) -> tuple[int, float]:
    """Lots so that max loss <= risk_pct of capital. Returns (lots, max_loss_rupees)."""
    per_lot = abs(stop_pts) * point_value
    if per_lot <= 0:
        return 0, 0.0
    lots = int(capital * risk_pct / 100 // per_lot)
    return lots, lots * per_lot


def is_headline(adr: float, price: float, limit_pct: float = 2.5) -> bool:
    return price > 0 and adr / price * 100 > limit_pct


# ─────────────────────────────── Trigger C: 1h Stoch RSI ───────────────────────────────

def stoch_rsi(close: pd.Series, n: int = 14, k: int = 3, d: int = 3) -> tuple[pd.Series, pd.Series]:
    """TradingView-style Stoch RSI: %K = SMA3 of stochastic(n) of RSI(n), %D = SMA3 of %K."""
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rsi = 100 - 100 / (1 + up / dn)
    lo, hi = rsi.rolling(n).min(), rsi.rolling(n).max()
    K = (100 * (rsi - lo) / (hi - lo)).rolling(k).mean()
    return K, K.rolling(d).mean()


def stochrsi_cross(K: pd.Series, hi: float = 70, lo: float = 30) -> pd.Series:
    """+1 where %K crosses above `hi`, -1 where it crosses below `lo`, else 0."""
    s = pd.Series(0, index=K.index)
    s[(K > hi) & (K.shift() <= hi)] = 1
    s[(K < lo) & (K.shift() >= lo)] = -1
    return s
