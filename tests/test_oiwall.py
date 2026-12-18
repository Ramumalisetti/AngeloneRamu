"""Unit tests for the OI-Wall engine: walls, R:R filter, buildup, triggers, exits (small fixtures)."""
import pandas as pd
import pytest

from trading.oiwall import signals as sg
from trading.oiwall.paper_trader import prepare_bars, simulate


def chain(ce_oi: dict, pe_oi: dict, ce_chg=None, pe_chg=None, bid=10.0, ask=10.2):
    rows = []
    for k, v in ce_oi.items():
        rows.append({"strike": k, "type": "CE", "oi": v, "oi_chg": (ce_chg or {}).get(k), "bid": bid, "ask": ask})
    for k, v in pe_oi.items():
        rows.append({"strike": k, "type": "PE", "oi": v, "oi_chg": (pe_chg or {}).get(k), "bid": bid, "ask": ask})
    return pd.DataFrame(rows)


# ── walls ──
def test_walls_max_oi_within_range():
    ch = chain({7300: 5000, 7400: 9000, 8000: 50000}, {7000: 6000, 7100: 2000, 6000: 90000})
    w = sg.find_walls(ch, 7237, adr=300, min_oi_lots=300)
    assert w.resistance == 7400          # 8000 is outside 1x ADR, ignored
    assert w.support == 7000             # 6000 is outside 1x ADR, ignored
    assert w.reliable


def test_fresh_oi_wall_wins_when_nearer():
    ch = chain({7300: 5000, 7400: 9000}, {7000: 6000}, ce_chg={7300: 3000, 7400: 100})
    w = sg.find_walls(ch, 7237, adr=300, min_oi_lots=300)
    assert w.resistance == 7300 and w.res_src == "fresh OI"


def test_thin_oi_marks_unreliable():
    ch = chain({7300: 100}, {7000: 6000})
    w = sg.find_walls(ch, 7237, adr=300, min_oi_lots=300)
    assert not w.reliable and any("thin OI" in r for r in w.reasons)


def test_wide_spread_marks_unreliable():
    ch = chain({7300: 5000}, {7000: 6000}, bid=10, ask=13)
    w = sg.find_walls(ch, 7237, adr=300, min_oi_lots=300, max_spread_pct=5)
    assert not w.reliable and any("spread" in r for r in w.reasons)


def test_lot_size_converts_oi_to_lots():
    ch = chain({26000: 65 * 400}, {25500: 65 * 400})
    assert sg.find_walls(ch, 25800, adr=400, lot_size=65, min_oi_lots=300).reliable
    assert not sg.find_walls(ch, 25800, adr=400, lot_size=65, min_oi_lots=500).reliable


# ── buildup ──
@pytest.mark.parametrize("p,o,exp", [(1, 1, "long buildup"), (-1, 1, "short buildup"),
                                     (1, -1, "short covering"), (-1, -1, "long unwinding"), (0, 5, "neutral")])
def test_buildup(p, o, exp):
    assert sg.classify_buildup(p, o) == exp


# ── R:R filter / triggers ──
def walls(s=7000, r=7300, sn=6900, rn=7500):
    return sg.Walls(r, s, rn, sn)


def test_trigger_a_long_entry_when_rr_ok():
    out = sg.trigger_a(7010, walls(), near_pts=15, buf_pts=20)
    assert len(out) == 1 and out[0].side == "LONG" and out[0].status == "ENTRY"
    assert out[0].stop == 6980 and out[0].rr == pytest.approx(290 / 30, rel=1e-3)


def test_trigger_a_watch_when_rr_below_2():
    # near resistance but support close: entry 7290, stop 7320 (risk 30), target 7240 (50) -> R:R 1.7
    out = sg.trigger_a(7290, walls(s=7240), near_pts=15, buf_pts=30)
    assert out[0].side == "SHORT" and out[0].status == "WATCH" and out[0].rr < 2


def test_no_signal_mid_range():
    assert sg.trigger_a(7150, walls(), near_pts=15, buf_pts=20) == []
    assert sg.trigger_b(7150, 7140, walls(), buf_pts=20) == []
    assert sg.range_position(7150, walls(), 15) == "mid-range"


def test_trigger_b_breakout_only_on_cross():
    out = sg.trigger_b(7310, 7290, walls(), buf_pts=20)
    assert out[0].trigger == "B" and out[0].side == "LONG" and out[0].stop == 7280 and out[0].t2 == 7500
    assert out[0].status == "ENTRY"                 # (7500-7310)/30 = 6.3
    assert sg.trigger_b(7320, 7310, walls(), buf_pts=20) == []   # already above: no repeat


def test_trigger_b_without_next_wall_is_watch():
    out = sg.trigger_b(6990, 7005, walls(sn=None), buf_pts=20)
    assert out[0].side == "SHORT" and out[0].status == "WATCH"


def test_unreliable_walls_give_no_triggers():
    w = walls(); w.reliable = False
    assert sg.trigger_a(7010, w, 15, 20) == [] and sg.trigger_b(7310, 7290, w, 20) == []


# ── suggestion / size / regime ──
def test_suggestions():
    kw = dict(mini="CRUDEOILM", dte=10)
    assert "futures" in sg.suggest_instrument("SHORT", 7300, 50, iv=40, iv_avg=30, thin=True, **kw)
    assert "bear call spread 7300/7400" in sg.suggest_instrument("SHORT", 7300, 50, iv=40, iv_avg=30, thin=False, **kw)
    assert "buy ATM PE" in sg.suggest_instrument("SHORT", 7300, 50, iv=20, iv_avg=30, thin=False, **kw)
    assert "no naked buying" in sg.suggest_instrument("LONG", 7000, 50, iv=20, iv_avg=30, thin=False,
                                                       mini="x", dte=1.5)


def test_position_size_1pct():
    lots, loss = sg.position_size(620000, 1.0, 31, 100)   # 31 pts * Rs100 = 3100/lot
    assert lots == 2 and loss == 6200


def test_headline_flag():
    assert sg.is_headline(200, 7000, 2.5)        # 2.86%
    assert not sg.is_headline(100, 7000, 2.5)


# ── exits ──
def bars_from(prices, start="2026-12-15 09:15"):
    """prices: list of (open, high, low, close) 5m bars."""
    dt = pd.date_range(start, periods=len(prices), freq="5min")
    return prepare_bars(pd.DataFrame({"dt": dt, "open": [p[0] for p in prices], "high": [p[1] for p in prices],
                                      "low": [p[2] for p in prices], "close": [p[3] for p in prices]}))


def test_e1_hits_2r():
    # entry 100 (bar 1 open), stop 95 -> risk 5, 2R = 110
    b = bars_from([(100, 100, 100, 100), (100, 103, 99, 102), (102, 111, 101, 109), (109, 109, 100, 101)])
    r = simulate(b, 1, "LONG", 95, end_tod=15 * 60 + 15)
    assert r["E1"][0] == 110 and r["E1"][2] == "2R" and r["E1"][1] == 10


def test_stop_needs_15m_close():
    # bar 1 (09:20-09:25) closes below stop but is not a 15m close; bar 2 (09:25-09:30) is
    b = bars_from([(100, 100, 100, 100), (100, 100, 93, 94), (94, 97, 92, 96), (96, 97, 95, 96)])
    r = simulate(b, 1, "LONG", 95, end_tod=15 * 60 + 15)
    assert r["E1"] == (96, -4, "time")            # 09:30 close 96 is above stop -> no stop; time exit
    b2 = bars_from([(100, 100, 100, 100), (100, 100, 93, 94), (94, 95, 92, 93), (93, 94, 92, 93)])
    r2 = simulate(b2, 1, "LONG", 95, end_tod=15 * 60 + 15)
    assert r2["E1"][2] == "stop" and r2["E1"][0] == 93


def test_e2_half_then_trail():
    rising = [(100, 100, 100, 100)] + [(100 + i, 101 + i, 99 + i, 101 + i) for i in range(12)]
    rising += [(112, 112, 100, 101)]           # sharp drop closes below ema9 -> trail exit
    b = bars_from(rising)
    r = simulate(b, 1, "LONG", 95, end_tod=15 * 60 + 15)
    assert r["E1"][2] == "2R"
    assert r["E2"][2] == "2R+trail" and r["E2"][0] == pytest.approx((110 + 101) / 2)
    assert r["E3"][2] == "trail"


def test_time_stop_and_live_open():
    b = bars_from([(100, 100, 100, 100), (100, 102, 99, 101), (101, 103, 100, 102)])
    live = simulate(b, 1, "LONG", 95, end_tod=15 * 60 + 15, complete=False)
    assert live["E1"] is None                  # still open intraday
    done = simulate(b, 1, "LONG", 95, end_tod=9 * 60 + 30)
    assert done["E1"] == (102, 2, "time")


def test_short_side_mirror():
    b = bars_from([(100, 100, 100, 100), (100, 101, 97, 98), (98, 99, 89, 91)])
    r = simulate(b, 1, "SHORT", 105, end_tod=15 * 60 + 15)
    assert r["E1"][0] == 90 and r["E1"][1] == 10


def test_walls_on_correct_side_of_price():
    # biggest CE OI sits below price (already broken) -> resistance is the best CE strike above price
    ch = chain({7100: 90000, 7200: 8000, 7300: 5000}, {7100: 70000, 7000: 6000, 7200: 99999})
    w = sg.find_walls(ch, 7150, adr=300, min_oi_lots=300)
    assert w.resistance == 7200 and w.support == 7100 and w.reliable


# ── Trigger C ──
def test_stochrsi_cross_signs():
    K = pd.Series([50, 65, 72, 80, 60, 35, 28, 20, 31])
    s = sg.stochrsi_cross(K, 70, 30)
    assert s.tolist() == [0, 0, 1, 0, 0, 0, -1, 0, 0]


def test_stoch_rsi_range():
    import numpy as np
    c = pd.Series(100 + np.cumsum(np.random.default_rng(1).normal(0, 1, 200)))
    K, D = sg.stoch_rsi(c)
    assert K.dropna().between(0, 100).all() and D.dropna().between(0, 100).all()


def test_simulate_c_exits():
    from trading.oiwall.paper_trader import simulate_c
    px = [(100 + i, 101 + i, 99 + i, 100.5 + i) for i in range(60)]      # 5 hours of 5m bars, rising
    b = bars_from(px, start="2026-12-16 10:00")
    opp = pd.Timestamp("2026-12-16 11:00")
    r = simulate_c(b, 0, "LONG", hold_min=240, end_tod=23 * 60 + 15, opposite_after=opp)
    assert r["E1"][2] == "4h" and r["E1"][0] == 148           # bar at 14:00 = index 48, open 148
    assert r["E2"][2] == "opposite cross" and r["E2"][0] == 112
    assert r["E3"][2] == "square-off"                        # data ends -> closed at last bar (complete=True)
    live = simulate_c(b.iloc[:10], 0, "LONG", hold_min=240, end_tod=23 * 60 + 15, complete=False)
    assert live["E1"] is None
