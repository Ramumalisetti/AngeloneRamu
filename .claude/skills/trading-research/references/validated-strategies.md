# Validated and rejected strategies (as of Dec 2026)

All figures after costs. Index/MCX per 1 lot; stocks on ₹10L with 10 slots of ₹1L.
"Since 2020" = out-of-sample years unless stated. Expect live results 30-50% lower.

## Passed — in the daily signal report

| Strategy | Rules | Evidence |
|---|---|---|
| NIFTY Turn-of-Month | Long from the open of the 3rd-last session of the month to the open of the 4th session of the next month | Passed all selection rules; 12 trades/yr, win 58.7%, OOS PF 2.17, ~₹91k/yr per lot since 2020, worst DD ₹1.69L/lot; 2024-26 weaker (+1-3%/yr) |
| NIFTY Aroon 25 trend | Long on Aroon-Up crossing above Aroon-Down with Up ≥ 70; exit when Aroon-Down > Aroon-Up | Passed with 39 IS trades (IS PF 1.94, OOS PF 2.67); ~4 trades/yr, ~₹76k/yr per lot since 2020; OOS DD −23%. 0.76 correlated with EMA 20/50 → use one trend leg, not both |
| Stock swing: Band + EFI + OBV + Trend | Nifty 50: low touched lower BB(20,2) in last 3 sessions and close back above it; EFI(2) crosses above 0; OBV 20-day rank ≥ 0.30; close > 200-DMA. Buy next open; stop 3-day low − 0.5 ATR; exit at upper band, stop, or 20 sessions | IS PF 1.23, OOS PF 1.41; ~86 trades/yr; ~₹73k/yr on ₹10L since 2021; worst DD ₹2.55L; loses in correction years (2018, 2022, 2026). Equal-weight buy & hold of the same stocks returned more (survivorship-inflated) |
| Accumulation Day (institutional footprint) | volume ≥ 2× 50-day avg, up ≥ 1%, close in top 25% of range, above 50-DMA; buy next open; exit on close below 20-EMA; stop 3-day low − 0.5 ATR; max 40 days | Beat all 20 random baselines in 2015-20 and 2021-26 (avg/trade 1.44% / 0.75%, PF 1.65 / 1.32); 25/36 threshold variants pass, all at ≥ 2.5× volume |

Combined NIFTY Turn-of-Month + Aroon: 2020-26 CAGR 8.4%, max DD −15.6%, Sharpe 0.95
(buy & hold: 11.4%, −38.4%, 0.71).

## Promising, not proven

| Strategy | Why not yet |
|---|---|
| NIFTY EMA 20/50 trend | OOS PF 10.3 but only 18 IS / 12 OOS trades; Aroon covers the same trend leg with more evidence |
| GOLDM ORB + 7-agent (15m) | +₹1.31L/lot in 15 months, but ₹91k came in one quarter (Q1 2026 gold rally) |
| GOLDM FVG + 7-agent (15m) | +₹46k/lot, 51 trades, positive in both halves — small sample |
| BANKNIFTY ORB + 7-agent (intraday) | Positive in 2024 and 2026 tests but ₹1L drawdown per lot. Exit test (same entries, BE 0.8R, bot's 0.45-delta spread model): 2R target best (+₹53k, PF 1.29); 1.5R close (+₹49k); a fixed ₹2,000 target lifts win rate 33%→51% but turns it losing (−₹9.7k) |
| NIFTY RSI-2 pullback | Failed 2010-19 (PF 1.04), improved since 2020 — watchlist only |

## Gold swing / trend (daily GOLDM 2015-2026, `gold_swing_lab.py`)

Repo MCX systems were intraday only (flat overnight), so they could not ride gold's ~18% fall
(Sep-Dec 2026). Daily trend rules, long/short, select 2015-20 / judge 2021-26, carry 0% vs 6%:
- 200-DMA LS (±1% band): IS PF 3.44 / 2.39, OOS PF 11.0 / 9.8, robust 100%; SHORT since 30 Sep 2026.
- Weekly Supertrend LS: IS PF 5.55 / 4.27, OOS PF 13.2 / 8.8; SHORT since 4 Nov 2026.
- Donchian 55 LS: IS PF 2.21 / 1.85, OOS PF 3.04 / 2.46; SHORT since 23 Oct 2026.
- Aroon LS and EMA 20/50 LS: short side fails (PF < 1 in-sample) — long-only versions fine.
- All are near-misses only: 3-24 trades per period (gold trends last months). Long-only versions are
  roughly as good as buy & hold risk-adjusted; their value is being FLAT in falls.
- Live MCX trader must roll GOLDM 5 days before expiry (compulsory delivery) — fixed Dec 2026.

## Broad commodity test (daily, 8 MCX commodities 2015-26, `commodity_broad_lab.py`)

12 rules (SMA 50/100/200, EMA 20/50 & 50/200, Donchian 20/55, TSMOM 63/126/252, weekly Supertrend,
RSI-2 MR) × GOLDM, SILVERM, CRUDEOIL, NATURALGAS, COPPER, ZINC, ALUMINIUM, LEAD; BUY / SELL legs apart.
- SELL legs lose in every rule, both periods (median Sharpe −0.22 to −0.54): INR commodity prices drift up.
- BUY-only, vol-scaled 8-commodity portfolio: weekly Supertrend IS 0.73 / OOS 1.01 Sharpe, DD −9.9%;
  but plain buy & hold of the same basket: 0.72 / 1.12, +6.4% / +10.6% per yr, DD −17.5%. Trend timing
  only halves drawdown, it does not add return. RSI-2 mean reversion fails. Crude: no rule works.
- US jobs-report Fridays (release bar 19:00/18:00 IST), 15m Sep 2025-Dec 2026: following the release-bar
  direction to close = coin flip (GOLDM 10 events 40% win, CRUDEOILM 13 events 46%); range is larger.

## Option selling (MODELLED — India VIX as IV, Black-Scholes, no skew; `option_selling_lab.py`)

- Short NIFTY options earn a volatility risk premium: implied move ~2.4-2.5% vs realized ~1.8% (weekly).
- Best risk shape: weekly iron condor (short ±1σ, long ±2σ), every week: ~₹34k/yr per lot 2010-19,
  ~₹49k/yr 2020-26, win ~80%, worst week −₹30k, max DD ₹86k. Naked straddles made similar money but
  with −₹1.06L weekly / −₹1.58L monthly worst trades (COVID 2020).
- "Sell after a big move when IV is high" is WORSE, not better: in 2020-26 high-IV and post-big-move
  entries lost (monthly straddle after big move −₹52k/yr; realized 9.6% vs implied 7.2%) because
  volatility clusters. Stocks confirm it: after a 3-5% day, the next 5 days move 1.70%/day vs 1.21%
  on normal days (after a 3-5% DOWN day: 1.86%). Samples for these conditions are small (8-64 trades).
- Unproven until tested on real option prices (start collecting via option_chain_snapshot.py).
- Playbook test (`option_playbook_lab.py`, weekly, per lot): always-condor +₹34k / +₹50k per yr
  (2010-19 / 2020-26) beat trend-picked credit spreads (+₹15k / +₹25k) — and trading AGAINST the
  20-EMA trend did as well as with it, so direction adds nothing. Weekly debit spreads lost
  (−₹25k / −₹16k per yr). Skipping hot weeks roughly halved credit-spread drawdowns.
  Live tools: `trading/execution/spread_legs.py` (bull_call, bear_put, credit_put, credit_call,
  calendar, iron_condor with real bid/ask) and the playbook block in `level_alerts.py`.
- 8 Dec 2026 (modelled, weekly, per lot, checked at daily close): iron BUTTERFLY loses to the condor — wings 1σ
  −₹5k/yr 2020-26; wings 2σ +₹54k/yr but win 59% and max DD ₹2.4L vs condor ₹86k; on 300+ pt weeks fly −₹7.5k avg vs condor −₹1.1k.
  Condor exits: stop when loss = 2x credit keeps profit (+₹35.8k / +₹49.1k per yr vs hold +₹34.3k / +₹49.6k) and cuts
  max DD ₹25.7k→₹23.2k / ₹86k→₹67k; 1x credit stop cuts 2020-26 profit to ₹36k; exiting on touch of the sold strike
  or 70% of the way cuts profit hard. Worst week stays ~−₹28k (gaps). Best: 2x-credit stop at the 15:15 check.
- 8 Dec 2026 DAILY iron butterfly (sell ATM, hold 1 day, 5 lots, modelled): wings 1σ −₹0.9L / −₹4.3L per yr; wings 2σ
  +₹2.4L / +₹2.4L per yr vs weekly condor ×5 +₹1.7L / +₹2.5L, but max DD ₹2.7L / ₹8.5L (condor ₹1.3L / ₹4.3L), worst day −₹1.77L.
  All profit comes from the last 2 days before expiry (d=1: +₹4.6k, d=5: −₹1.7k avg), exactly where VIX-as-IV is least
  trustworthy. Rejected; re-check only with real short-dated option prices.
- 8 Dec 2026 weekly CALENDAR (sell ATM weekly CE, buy next-week or monthly CE, close at weekly expiry, modelled,
  1 lot): −₹13k / −₹38k to −₹43k per yr, win 41-47%, max DD ₹1.3L / ₹2.8-3.2L. Model uses one IV for both expiries
  (no term structure), so any real edge must come from near IV > far IV — unproven. Rejected.
  Follow-up 8 Dec: live check — model (VIX) vs market calendar debit at 26000: CE this/next week 102.0 vs 101.0
  (match), PE 69.7 vs 61.8, further-out 8-12 pts cheaper in market. Re-run with realistic cost 1.5 pt/leg: calendar CE/PE
  −₹7.5k / −₹5k per yr; only with an assumed +8 pt price advantage +₹17.6k / +₹20.8k (still < condor; today's CE shows ~1 pt,
  not 8). REVERSE calendar (buy near, sell far) loses in every version: −₹21k to −₹50k per yr, also in low-VIX weeks. Both rejected.
- 8 Dec 2026 FIBONACCI PIVOTS intraday (`fib_pivot_lab.py`, NIFTY/BANKNIFTY 15m 2016-26, next-open fills, 0.015%/side):
  breakout R1->R2 / S1->S2 (stop P) −3.9 to −8.7 %/yr, worse than random timing (0th pct) despite 62-66% win;
  bounce at S1/R1 -> P (stop S2/R2) beats random (92-100th pct) but still −1.5 to −4.7 %/yr after costs (gross ~+0.01%/trade);
  open above/below P bias −10 to −16 %/yr. Rejected.
- NEWS AGENT — silent FORWARD test started 8 Dec 2026 (no honest backtest possible). Task NewsAgent 19:00 weekdays ->
  `trading/execution/news_agent.py` logs Google News headlines for all Nifty 500 names + fixed keyword score to
  data/news_agent/YYYY-MM-DD.json (no Telegram). Evaluate ~Mar 2027 with `trading/research/news_agent_eval.py`:
  pass only if score>=2 stocks beat >=95% of random same-day groups at 20 sessions and avg > 0 after 0.3% cost.
  Headlines are archived so an AI scorer can be tested later on the same text (AI cutoff must be before Dec 2026).
- 8 Dec 2026 PROMOTER BUYING (`promoter_delivery_lab.py promoter`, NSE PIT Nov 2015-Apr 2026, Nifty 500 today's list,
  entry next open after the filing, 0.3% cost): promoter/promoter-group MARKET PURCHASE >= 0.1 cr: 20d avg 2.25% / 4.08%
  vs all stocks 1.49% / 1.90% (beats random 84 / 100 %), 60d 8.4% / 8.2% vs 5.6% / 6.1% (94 / 93 %). >= 1 cr similar;
  >= 5 cr WEAKER (38-80 %) — not monotonic. Director/KMP buys inconsistent; promoter sells ~ market. Portfolio B trades
  with a promoter buy in the prior 90d: only 12 / 3 trades — cannot judge. Verdict: small real-looking edge (~+2-3% over
  60d), borderline vs the 95% bar, does not beat Portfolio B -> not a signal; candidate for a silent forward log.
- 8 Dec 2026 DELIVERY % (`promoter_delivery_lab.py delivery`, NSE MTO 2015-2026, next-open entry, 0.3% cost):
  high-delivery up day (deliv qty >= 2x 50d avg, deliv% >= 50d avg + 10): 20d beats random 94% IS but 3% OOS; 60d 61% / 0%.
  Accumulation day + HIGH delivery is WORSE than accumulation + LOW delivery out of sample (20d 1.30% vs 1.83%, beats
  random 3% vs 99%). Portfolio B trades with a recent high-delivery day: IS 3.0% vs 5.05% (worse), OOS 12.95% vs 9.04%
  (19 trades) — inconsistent. Verdict: delivery % adds nothing. Rejected.

## Rejected (tested, no edge or negative)

- Live MCX ST+VWAP+MACD: −₹3.2L over 15 months (1,017 trades), 0/6 profitable quarters; GOLDM −₹2.93L.
- ICT liquidity sweep / Turtle Soup (index and MCX); ICT FVG on index; VWAP pullback; NIFTY ORB intraday.
- Short selling in every NIFTY swing strategy (upward drift).
- Squeeze breakout + VIX (all 36 variants lost); IBS mean reversion; 55-day Donchian (IS).
- Vortex crossover (IS Sharpe 0.13); DMI + ADX (fails IS and OOS); ADX/DMI/Vortex/Aroon as filters on
  Turn-of-Month (cut drawdown but cut profit more).
- Volume Profile value-area-low and LVN entry filters on the lower-band setup (LVN: IS PF 1.43, OOS 1.00).
- ML direction models for NIFTY (walk-forward AUC 0.49-0.50 = coin flip).
- ML meta-labeling of band signals (never beat the EFI + OBV hand rules).
- Predicting +3% intraday movers: ML ranks *volatility* well (top decile 27% hit rate vs 1.5% bottom)
  but direction is a coin flip — every long +3%/−1.5% bracket selector lost money even under the
  optimistic same-bar assumption.
- Pocket pivot, A/D count, volume dry-up, absorption footprints (see institutional-footprint.md).
- Post-earnings drift (PEAD), Nifty 500 2015-26 (`pead_lab.py`; results day PROXIED as the max-volume
  >=2x day in each results season, 15,759 events): no drift after good surprises (EAR +4..+8%: abnormal
  +60d −0.26% / +3.26% vs all-days baseline +1.91% / +3.75%). Buy-good-surprise + 50-DMA exit, capped avg
  0.58% / 1.44% vs random 0.89% / 1.12%; years swing −4% to +15.7%. Accumulation days ON results days
  were WORSE (capped 0.85% / 1.33%) than those NOT on results days (2.10% / 2.61%).
  Follow-up (`f52_results_filter_lab.py`): dropping results-day accumulation days from Portfolio B's
  cluster changed capped avg only 2.61→2.82% / 5.19→5.24% (±50% cap) while cutting ~20% of trades;
  the removed signals still beat random in 2021-26 (4.71%). Excluding whole results seasons failed
  2015-20 (−0.45%). Verdict: noise — Portfolio B rule left unchanged.
- Intraday 1% moves via 15-min opening-range breakout on Nifty 50 stocks (5-min data Jun 2025-Dec 2026,
  13,142 breakouts; `intraday_1pct_lab.py`): every universe (all / in-play rvol>=2 / top-5 rvol) and exit
  (+1%/-0.5%, +1%/OR stop, hold-to-close/10% ATR) lost about -0.01% to -0.16% per trade after 0.14% costs.
  Edge over a coin-flip direction on the same bar: -0.03% to +0.07% => the breakout carries ~no direction
  information. 1% moves are common (45% of days reach +1%, 51% reach -1%; over 5 days both happen 52% of
  the time) — frequency is not the problem, direction is. Stock options only multiply this zero edge
  (~20x leverage on an ATM monthly), and on multi-day swings their time decay eats most of the stock edge.

## External scanner projects (C:\Work\Developments)

Candlestick price action (`price_action_lab.py`, daily 2015-26, context-filtered: bullish at 20-day low / 50-DMA
support, bearish at 20-day high; breakouts above 50-DMA; stop beyond the bar, 2R target, 10-day max):
Nifty 500 stocks — bull engulfing −0.04 / −0.19%, hammer −0.11 / +0.01%, inside-bar −0.33 / −0.31%, NR7
−0.25 / −0.25%, bear engulfing −0.33 / −0.36%, shooting star −0.27 / −0.22% per trade after 0.30% costs, win
36-40%. "Beats random" only because random entries with the same tight bar stop lose more (≈ −0.4%).
NIFTY/BANKNIFTY: 3-55 signals per period, none beat random, signs flip between periods. Rejected.

Covered call on NIFTY (MODELLED, `covered_call_lab.py`, VIX-based BS with call skew, monthly, 2010-26):
buy & hold 9.7% CAGR / Sharpe 0.66; sell ATM 9.3% / 0.58; +2% 7.5%; +3% 6.6%; +5% 6.3%. ATM helped only in
flat periods (2010-19 10.2%, 2024-26 9.9% vs B&H 8.8 / 5.3) and lost in 2020-26 (7.9 vs 11.1). Drawdowns barely
shrink. Needs a full lot (65 NIFTY ~ Rs 16.7L). No edge over holding.

ETF average-down (`etf_average_down_lab.py`, NIFTY & BANKNIFTY index 2010-26, Rs 10k/month): SIP XIRR 10.8% /
12.5%; buy-the-dip (-5% / -10% from 52w high) and a -2/-4/-6/-8% monthly ladder all within ±0.5 pt of SIP
(DIP only cut drawdowns in 2020-26). 'ETF shop' (buy below 20-DMA, add every -2.5%, sell each lot +6%):
4.4% / 5.1% per yr on the capital it needs (9 / 14 lots), lots stuck up to 3.4 years. No edge over a SIP.

Portfolio B universe test (`universe_3000cr_lab.py`): 352 NSE stocks with TODAY's mcap >= Rs 3,000 cr outside
the Nifty 500 (293 with >= 300 bars; data/stock_daily_3000cr). Rule beats random there too (capped 4.22% / 3.91%
vs random best 2.32 / 2.18) but vs Nifty 500 (2.61 / 5.19) it is better in 2015-20, worse in 2021-26 — and the
hindsight mcap pick biases it up. Signal-day median turnover Rs 1.0 / 8.5 cr (N500 12.7 / 46), circuit-like
close-at-high >=4.9% days 15% / 12% (N500 7 / 5). Verdict: keep Nifty 500. Pre-close (15:15) entry for B:
next open gapped +0.62% / +0.72% after B signals; a 15:15 snapshot matched the close 83% (Nifty 50 5m data).

OI build-up screens (order-block.com style; `oi_buildup_lab.py`, NSE F&O bhavcopy 2019-26, 283 stocks,
OI summed over expiries, data in data/nse_fo_oi via `download_fo_oi.py`): LONG BUILD-UP did no better than
SHORT COVERING for the same price jump (2019-22: −0.55 to −2.56% worse at +10d in all 9 grid cells;
2023-26 ≈ 0). Buy 10d after LBU +0.46% / +0.03% vs any day +0.87% / +0.20%. Short build-up lagged long
unwinding in all 18 cells, but selling after SBU still made −0.76% / −0.06% (2%/10%). Rejected. Untested
hint: LONG UNWINDING days rebounded (+2.02% / +0.90% abnormal 10d vs base 0.59 / 0.18).

Weekly Darvas box (@AmitabhJha3 thread; `darvas_weekly_lab.py`, Nifty 500 2015-26, box top = 52w high,
trail to each new box bottom): capped avg 10.0% / 9.3% per trade, win 54%, ~48 weeks held; beats all 20
random-entry seeds using the SAME Darvas exit (best 6.4% / 6.4%). Per week held it is only ~0.2%/wk capped
vs random ~0.17 and Portfolio B 0.29 / 0.59 — a long-hold investing rule, not better use of capital than B.
2025 +0.9%, 2026 −4.6%. Uncapped averages (~38%) are survivorship-inflated (today's Nifty 500, 1-yr holds).

LLM_ChromeExtension "AI trader" (Paytm SMC + option flow + local LLM, `ai_trader_smc_test.py`): its own
SMC scorer replayed on NIFTY/BANKNIFTY 10-min bars (Aug-Oct 2024, Mar-Nov 2026; OI half untestable).
First signal per day, +60 min: no rule positive in both periods AND both sides (e.g. BANKNIFTY CE>=86
−11.4 / +18.8 pts, PE>=86 −7.4 / −29.8; NIFTY CE>=86 −11.7 / +7.3). Per-bar counts looked strong only
because one setup repeats for many bars. Rejected.

vercel-trading-app's "77.8% win rate" came from 9 trades; Darvas averaged −0.45%/trade; Swing Agent
Desk and nifty-trader have no backtests. The paytm_smc_option_flow_agent holds 1,830 parsed Telegram
signals (8 channels, Nov 6 – Dec 3 2026) but only 11 trades with recorded P&L — channels cannot be
graded until signals are replayed against market prices.

### Long straddle on Nifty 50 stock breakouts — FAILED (7 Dec 2026, REAL option prices)
- Data: NSE F&O bhavcopy OPTSTK closes 2019-2026 for Nifty 50 names (`trading/research/download_optstk.py` -> data/nse_optstk). Lab: `trading/research/breakout_straddle_lab.py`.
- Buy ATM CE+PE at the breakout day's close (expiry >= 10 days), 3% premium round-trip cost; ~6,500 trades.
- 1-day hold: -3.7/-4.3/-4.0% (2019-22) and -0.5/-3.6/-2.7% (2023-26) for 20d-high+volume / 52w high / tight-range breakout; win rate 17-23%. 10-day hold: -2% to -14%. Random-day straddles lose about the same: breakouts add no extra move, while premium (5-7% of stock price) decays.
- Verdict: do not trade. Long options need a move bigger than the implied move; stock breakouts do not deliver it.

### "Sideways day" filters + NIFTY intraday short straddle 09:30->15:15 — NOT VALIDATED (7 Dec 2026, MODELLED)
- Data: NIFTY 15m 2016-2026 (`download_index_intraday.py` -> data/index_intraday), VIX daily. Lab: `sideways_straddle_lab.py`.
- Predicting sideways (15:15 within +-0.4% of 09:30): base rate 53-54%. First 15-min range <= 0.25% lifts it to 63-66%; NR7+small OR 61-68%; NR7 / inside / low VIX / small gap alone barely help (47-60%).
- But no filter improves straddle P&L over ALL days (quiet days also carry lower premium).
- Absolute P&L depends entirely on the intraday theta assumption: calendar clock -Rs 900 to -1,300/lot/day; trading-session clock +Rs 800 to +1,700. Worst day -Rs 64k without a stop, about -Rs 13-15k with a 1.3x stop.
- Verdict: cannot judge without REAL intraday option prices. Collect 09:30 and 15:15 ATM straddle snapshots for 2-3 months first; keep the weekly condor.
- 1-hour ORB (09:15-10:15) as a sideways filter, price only (valid without option prices). Sideways = 15:15 within +-0.4% of 10:15:
  - All days: 57% / 60% (2016-20 / 2021-26).
  - 1h range <= 0.4%: 67% / 73%, avg move 0.36% / 0.31%.
  - 1h range > 1%: 25% / 49%.
  - Price almost never stays inside the 1h range (3-4%); one side usually breaks.
  - A quiet first hour also means lower premium; real straddle prices are needed to judge P&L.
- Real-price collection started 7 Dec 2026: task StraddleRecorder (09:14 weekdays) -> `straddle_recorder.py` -> data/straddle_intraday/NIFTY_<date>.csv (ATM+-3 strikes, 2 expiries, every 5 min, LTP/bid/ask). Re-test the 09:30 vs 10:15 entry + 1h ORB filter after 2-3 months.

### MCX time of day (7 Dec 2026, 15m front-month Sep 2025-Dec 2026, `mcx_time_of_day_lab.py`)
- Profile (IST):
  - 09:00 hour moves most (CRUDEOILM 0.75%, SILVERM 0.83% abs) and makes the day's high/low 13-33% of days.
  - Volume peaks 18:00-21:00 (US session), with a second wave of moves (crude 0.52-0.60%/hr, natgas 0.72-0.77%).
  - 10:00-17:00 is the quietest stretch (gold/copper ~0.15-0.2%/hr).
- Time-window rules (exit 23:15, 0.04% cost), each vs the best of 20 random-side seeds:
  - Morning ORB 09-10: crude +0.04%/+0.25%, natgas win rate 24-27%.
  - Break of the 09-17 range after 17:00.
  - Follow or fade the 18:00-19:00 hour.
  - Result: NONE beats random in both halves; the US-hour direction flips sign between halves.
- Verdict: no tradable time-of-day edge (only ~15 months of data). The evening session is simply where the volatility is.
- Small-stop window breakouts (`mcx_window_scalp_lab.py`):
  - Setup: 09:00 or 18:00 15m-bar range breakout, stop 0.15/0.25/0.40%, target 2R/3R, 5 commodities.
  - Result: 0 of 60 variants positive and above the best random side in both halves.
  - Tighter stops are worse: 0.15% stops win only 18-38% because the 15m noise hits them first.
  - Verdict: FAILED.
- Trend days (|close-open| >= 60% of the day's range): 35-41% of MCX days, so charts look one-way in hindsight. Direction is not knowable early:
  - First-hour direction continues 45-53% of days (coin flip).
  - Morning (9-13) direction continues 47-55%.
- ONE candidate, not validated: CRUDEOILM, take the 09:00->17:45 direction and hold to 23:00. Continues 58% of days.
  - Sep25-Apr26 +0.08%/trade (51% win, below random 95th pct 0.21%).
  - May-Dec26 +0.30% (63% win, above random 0.20%).
  - Passes only one half and came from 15 looks: WATCH, re-test when more data exists.

### 7-agent on 5 MCX commodities (7 Dec 2026, 15m Sep 2025-Dec 2026, output data/backtests/7agent_mcx5)
- ST+VWAP+MACD (the old live MCX bot's entry) loses with the 7-agent filter on ALL five: total -Rs 3.9L.
- VWAP pullback: loses on 4 of 5.
- FVG retest: + on gold and silver, - on copper and natgas.
- ORB + 7-agent:
  - Positive: GOLDM +1.20L, SILVERM +2.77L.
  - Negative: NATURALGAS -91k, COPPER -30k, CRUDEOILM -5k.
  - Gold/silver profit is mostly SHORT trades in ONE quarter (2026 Q1 metals crash): gold Q1 shorts +94k of 1.20L, silver Q1 shorts +2.11L of 2.77L.
- Verdict: no commodity-wide edge; the metals result is one crash event. Do not trade; re-check with more history.
- ORB + Elder Force Index (`mcx_orb_efi_lab.py`, 5 commodities, ORB 09:00-09:15 and 09:00-10:00, stop at the other side, 2R):
  - Filters tried: EFI(2) on 15m, EFI(13) on 15m, daily EFI(13), and both EFI(13) together.
  - Result: 0 of 50 variants beat the best random side in both halves.
  - The daily-EFI filter made Sep25-Apr26 worse for every commodity.
  - Index candles carry no volume, so EFI cannot be tested on NIFTY/BANKNIFTY. Verdict: FAILED.

### Commodities, different angles (7 Dec 2026, `commodity_different_lab.py`, daily 2015-26 + 15m)
- Monthly time-series momentum portfolio (7 commodities, 10% vol per leg): FAILED.
  - Long/short with 1/3/6/12-month lookbacks: Sharpe -0.85 to -0.09 in 2015-20, 0.15-0.68 in 2021-26.
  - Vol-scaled always-long: 1.04 / 0.78.
  - 12m long-only: 0.85 / 0.76, similar to always-long, smaller fall in 2015-20.
- Seasonality: weak.
  - Same-month correlation between periods: silver 0.55, zinc 0.49, gold 0.26, crude -0.52 (reversed).
  - Silver OOS month rule +2.2%/month, but inflated by the 2025-26 silver rally; 12 points per period. Not validated.
- Gold/silver ratio mean reversion: FAILED (-6.4%/yr, -36% drawdown in 2021-26).
- KEY INSIGHT, overnight vs daytime (Sep25-Dec26):
  - Most of the move happens while MCX is closed (23:15 -> 09:15). Overnight: crude +26.5%, gold +21.2%, copper +22.8%, silver +66.3%.
  - Daytime: +8.1%, +1.8%, +5.1%, -21.9%.
  - Intraday MCX trading fights noise; the trend lives in multi-day holds.
  - Hold-overnight-only after costs < buy & hold, so multi-day trend rules (gold 200-DMA / weekly Supertrend) are the right family.

### 10-point scalp target (7 Dec 2026) — FAILED
User asked for "10 points a day = Rs 1000" (crude full lot 100 bbl; Nifty lot 65 -> Rs 650). Tested target 10 pts, stops 10/15/20/30, entry on first 15m close beyond the opening/18:00 bar, exit at day end; costs Nifty 2.5 pts, crude 3 pts (brokerage+taxes+slippage). Nifty ORB 2021-26 (~1,360 days) and crude 9:00 / 18:00 breaks (Sep25-Dec26). Pessimistic same-bar fill (stop first): -Rs 170 to -1,000 per lot per trade. Optimistic (target first): about Rs 0 (-160..+100), and never above the random-side baseline. Costs eat 25-30% of a 10-pt target; direction edge is zero, so the result is a coin flip minus costs. Script: scratchpad scalp10.py (not kept).

### 15-minute ATM short straddle on gap days (7 Dec 2026) — NOT supported by the model
NIFTY 2019-26, Black-Scholes, IV = prev VIX held constant, 3 sessions to expiry, cost 3 pts. Sell 9:15 open / buy 9:30: -3.9 to -5.0 pts per trade on gap-up days (all days -4.6, gap-down -8.8), win rate 0-3%. Sell 9:30 / buy 9:45: about -2 pts. 15 minutes of theta is only about 2 pts, which is less than the costs. Gap-up days are no better than other days. The only possible edge is an IV drop after the open; breaking even needs a drop of about 0.15-0.3 vol points in 15 minutes. The model cannot see that, so StraddleRecorder data (9:16 onward, every 5 min) must measure it (~Feb-Mar 2027). Stock options: open spreads are too wide, so no.

### Crude OPTION 10-pt scalp, 5m (7 Dec 2026) — engine variant is a WATCH candidate, not validated
Data: trading/research/download_crude_options.py -> data/crude_options (CRUDEOIL Dec-26 options, 5m + OI; Angel One serves
only listed contracts, liquid ATM data exists only from 17 Nov = 15 days). Backtest: trading/research/crude_option_scalp_lab.py.
- A. Base rule (futures close beyond the prior 12-candle range, buy ATM-ish option at next open, SL min(MA9, swing low) capped at 8, target +10, 23:00 exit, cost 1.5): 15 trades, win 27%, -4.8 pts/trade, beats only 8% of random runs. FAIL.
- B. Engine rule (+ option close > MA9 and > previous high, skip if option OI fell vs previous candle, buy-stop at signal high +1, cancel if futures closes back inside the range): 13 trades, win 69%, +3.15 pts (Rs 315/lot), above the 95th percentile of random runs.
  Fragile: signals from 09:00 give -2.4; without the OI filter +0.3; target 15 gives -0.65; including the thin 3-16 Nov data gives +0.84. 9 wins / 4 losses: p about 0.17 versus break-even. The stop is always the 8-pt cap.
  Verdict: paper-watch only. Need about 60 trades: re-download before each option expiry (data disappears after expiry) and re-test.

## Indicator sweep (7 Dec 2026) — 25 untested indicators, 77 variants (`indicator_sweep_lab.py`)
MACD cross/>0, Ichimoku, PSAR, Keltner, KST, TRIX, ROC, Coppock, Hull, KAMA, Heikin-Ashi, Elder Impulse/Ray,
Stochastic, Williams %R, CCI (rev/trend), Connors RSI, Ultimate Osc, z-score, MFI, CMF, Chaikin osc. Long only, next-open fills.
- NIFTY daily (2010-19 / 2020-26): 0 of 66 pass. No variant's average trade beats the 95th percentile of random timing with the same holding lengths; trend rules only cut exposure. Oscillator mean-reversion (Stoch, %R, CCI, z) worked 2010-19 and FAILED 2020-26 (PF < 1).
- Nifty 500 stocks (2015-20 / 2021-26, 0.30% cost, 20 random seeds): 7 of 77 pass (MACD>0 8/21 & 12/26, KST>0, Hull 50/100, HA 2-bar, Elder Impulse green). Margins over the best random seed are tiny (+0.0 to +0.5% per ~30-day trade). All are "stock is in an uptrend" = momentum proxies. Every oscillator, MFI, CMF and Chaikin variant fails in-sample.
- Factor rotation (`factor_rotation_lab.py`, monthly top 30, 0.30% on turnover), the thing the sweep pointed at:
  MOM 12-1: 24.5% / 47.2% CAGR (2015-20 / 2021-26) vs equal-weight all 16.2 / 25.8, random 95th pct 18.4 / 27.7, NIFTY 13.3 / 11.1; worst fall −30 / −26%, worst month −29%.
  Bias check (only stocks trading >= Rs 25 cr/day AT THE TIME): MOM 12-1 18.4 / 28.9 vs random 95th 14.5 / 21.5, EW 12.7 / 19.3, NIFTY 13.3 / 11.1. It still passes.
  Nifty 50 top 10: 19.5 / 23.8 vs random 95th 25.1 / 22.4. Fails in-sample (10 of 50 is too concentrated).
  LOW VOL: Sharpe 1.22 / 1.01 with half the drawdown, but CAGR is near equal weight. MOM + NIFTY 200-DMA cash filter: lower CAGR, worst fall −15% in 2021-26.
  Verdict: cross-sectional momentum is the one robust effect found. It is a known global factor; NSE publishes Nifty200 Momentum 30, a survivorship-free check. Still survivorship-inflated here: expect much less live. Not yet compared with Portfolio B at portfolio level.
- Portfolio B vs momentum, same Rs 3L, Nifty 500, 0.30% cost (`pb_vs_momentum.py`; PB = live engine replayed from 2015, 316 trades, win 48%, only 45% invested on average). Feb 2016-Nov 2026 monthly, 2016-20 / 2021-26:
  PB 7.6 / 24.6% CAGR, Sharpe 0.71 / 1.57, worst fall −17.6 / −6.6%. MOM top 30: 24.5 / 47.2%, Sharpe 0.97 / 1.67, worst fall −30.5 / −26.1%. Liquid-only MOM: 18.4 / 28.9%, Sharpe 0.87 / 1.22, worst fall −31 / −26%.
  50/50 PB + MOM30: 16.6 / 36.1%, Sharpe 1.01 / 1.82 (best of all in both periods), worst fall −23 / −15.6%. Monthly correlation PB vs MOM 0.55.
  Verdict: momentum makes more money, but with 2-4x deeper falls. Bias-reduced, it is not clearly better than B risk-adjusted. The combination beats both.
- LIVE PAPER from 7 Dec 2026: `trading/execution/momentum_portfolio.py` (top 30 MOM 12-1, >= Rs 25 cr/day, month-end rebalance, next-open fills, 0.15%/side), state in data/model_portfolio_mom, run inside daily_signals.py. Compare with Portfolio B around Mar 2027.

## Heikin-Ashi + one indicator on MCX (8 Dec 2026, `heikin_ashi_mcx_lab.py`) — REJECTED
Entry after 1/2/3 same-colour HA candles plus a filter (none, EMA50/100, EMA200, Supertrend 10/3, ADX>25, RSI 50, MACD hist, EFI13, VWAP on 15m); exit on the opposite run or the filter turning; next-open fills.
- Daily, 8 commodities 2015-20 / 2021-26, cost 0.06%: 0 of 384 pass. LONG averages +0.1..+0.4% / +0.5..+0.6% per trade, but never above the 95th percentile of random timing with the same holding lengths; that is only commodity drift. SHORT loses for every filter in both periods. Only 1 of 384 beat random in both periods (chance level).
- 15m, 5 commodities Sep25-Dec26, flat at 23:15, cost 0.04%: 1 of 180 pass (CRUDEOILM plain HA 2-bar long: +0.015% then 0.000%, which is chance). The average per filter is about 0 in H1 and −0.01..−0.04% in H2. No filter (VWAP, Supertrend, MACD, EFI) turns HA into an edge.

## Heikin-Ashi REVERSAL (8 Dec 2026, `ha_reversal_lab.py`, data/backtests/ha_reversal/summary.csv)
Rules FLIP / STRONG (no lower wick) / DOJI after >= 3 or 5 opposite HA bars, +/- EMA200 filter; exit on the first
opposite-colour bar (next open), max 20 bars. NIFTY/BANKNIFTY daily + 15m, 5 MCX daily, Nifty 500 stocks long-only.
- 1 of 228 variants passes: N500 STRONG-3 +EMA200 long, +0.22% / +0.21% per trade after 0.3% cost, PF 1.13 / 1.12
  (2015-20 / 2021-26). About what chance gives among 228 tries. The edge is tiny, it uses a survivorship-biased list (today's N500),
  and its random baseline is pooled and weaker. It is the same "buy the dip in an up-trend" effect as momentum.
- Index daily/15m and MCX: none pass (too few trades, or fail one half). Intraday 15m loses after costs.
- Verdict: REJECTED as a signal. Combining it with oscillator mean reversion (already failed 2020-26) not worth testing.

## User asks 8 Dec 2026 (`scalp_farotm_lab.py a|b|c`) — all REJECTED
- Nifty 50 stocks 5m (Jun 2025-Dec 2026): first cross above the 2-day high -> buy ATM option, sell at +5 option pts
  (delta 0.5, cost 1.2 pts): 4,204 trades, -1.4 pts/trade, same as random entry (beats random 38% / 6% with stop). Target hit 38%.
- NIFTY 1m (Dec 2024-Dec 2026), 2-day high/low cross, 30-pt target, cost 2.5: long no-stop +2.0 pts/trade (Rs 130/lot),
  30 pts hit 76%, beats random 96%, but H2 only +0.4 and 125 trades; with a 30 stop about 0. Short: no edge. Not a signal.
- Far-OTM weekly NIFTY selling (modelled, BS on VIX, no skew): the further out, the worse. +-1.5 sigma naked 2020-26 +Rs 10k/yr,
  worst week -Rs 82k; +-2 sigma -Rs 11k/yr (win 98%, avg win Rs 371, worst -Rs 68k); +-2.5/3 sigma lose (credit < costs).
  The live condor (+-1 sigma, wings +-2 sigma) +Rs 45k/yr, worst -Rs 30k stays best.
- Gap-up pullback continuation (spec pasted by user from another AI; `gap_pullback_lab.py`, Nifty 50 5m Jun 2025-Dec 2026,
  next-candle fills, 0.05%/side): only 54 trades in 18 months across 50 stocks. Tune 29 trades expectancy +0.00R (PF 1.0),
  OOS 25 trades -0.07R (PF 0.85); beats random-entry-same-day 66% / 60%. Sweep 81 combos: median -0.03R / -0.06R; the best
  tune combos (gap 1%) gave +0.00R OOS. REJECTED.
- Gap-up -> fall -> reversal re-entry (`gap_reversal_lab.py`, Nifty 50 5m Jun 2025-Dec 2026): fall = below VWAP / half-gap fill /
  below prev close; trigger = close back above VWAP / day open / 3-candle high; SL = day low; 2R or EOD exit. 72 combos:
  0 pass, 0 positive in OOS, median -0.24R / -0.25R per trade. REJECTED. (All-F&O universe not tested: no 5m data beyond Nifty 50.)
- Intraday REVERSAL scalp, 5-10 points (`reversal_scalp_lab.py`, Nifty 50 5m Jun 2025-Dec 2026): swing low/high of last 6/12
  candles + reversal candle close beyond the prior candle, next-open fill, target 5/10 pts (TITAN) or 0.1/0.2% (all 50),
  stop same / reversal candle, cost 0.05%/side. Before costs ~0 (coin flip); after costs = -cost every variant
  (TITAN -4.4 pts/trade vs random -4.6; all stocks -0.105% vs random -0.106%, 43k-77k trades). REJECTED.
- Same reversal signal, buying the ATM CE/PE for +10 option pts (user's numbers: Titan lot 175 = Rs 1,750, charges Rs 200;
  `reversal_option_lab.py`, delta 0.5, +10 opt = +20 stock pts): target hit only 28-36%; gross about -0.4 pts (no edge);
  after Rs 200 charges -Rs 255 to -290 per lot per trade; with 1 pt bid-ask + theta -Rs 500 to -575. Same as random. REJECTED.
- Monthly SHORT STRANGLE on Nifty 50 stocks, PE at 20/60-day low, CE at 20/60-day high (`stock_strangle_lab.py`, MODELLED:
  BS with IV = 20d realized x 1.0/1.2/1.4, no stock option history here). Result depends entirely on the IV assumption:
  IV = RV loses (-0.2..-0.5%/trade); IV = 1.2x RV support-20d +0.5/+0.7% of spot per month (~Rs 3-4k per Rs 6L lot);
  1.4x +1.6%. Strikes AT support/resistance beat the same distances shuffled across trades 99-100% (real information).
  But naked: worst trade -37..-50% of notional (Rs 2-3L per lot), worst month for an equal-weight book -24% (Mar 2020).
  NOT VALIDATED: needs real stock IV vs realized (no data) and has unbounded single-stock tail. Not adopted.
- "NRB / Aarti Drugs type" big day (`bigday_breakout_lab.py`; up >= 5% on >= 2x volume, +near/new 52w high, +1M >= 10%;
  next-open entry, 0.3% cost, same-day random groups; N500 and 352 Rs 3,000cr+ stocks outside N500):
  next 5 days worse than random in 2016-20 in every variant (0-16%). 20/60 days: N500 near-high / strong-1M beat random
  100% in 2021-26 but only 6-82% in 2016-20 = the momentum bull run, not a stable edge. Smaller stocks: never >= 95% in both.
  REJECTED as a separate signal; Portfolio B / momentum already hold this effect.
- User's "3:05 dip" (9 Dec 2026, `dip_305_lab.py`, Nifty 50 5m Jun 2025-Dec 2026): stock up >= 2% at 15:00, 15:05 candle red,
  buy ATM CE at 15:10, target Rs 900/lot (stock +0.3%, delta 0.5, Rs 6L lot) or exit 15:30. 656 days: target hit 32%,
  gross +Rs 64/lot, after Rs 200 charges -Rs 136, with bid-ask -Rs 436; both halves negative. Same as buying 15:10 on any
  day (+Rs 40 gross). Stock 15:10->15:30 avg +0.04%, up 51% of days. REJECTED.

### Intraday scalping sweep (9 Dec 2026) — REJECTED
`trading/research/scalp_sweep_lab.py` -> data/backtests/scalp_sweep.csv. 50 Nifty-50 stocks 5m + NIFTY 1m->5m; 8 setups
(VWAP cross, EMA 9/21, 6-bar breakout, RSI2 MR, big-candle continue/fade, 15m ORB, volume spike) x long/short x 5/15/30 min,
next-candle-open entry, random-candle baseline, H1/H2 split. 102 combos, 0 pass even cash-equity cost (5bp).
Best gross edge: stocks +1.4bp (~Rs 42/lot option vs ~Rs 500 cost); NIFTY +1.8bp (~4.5 pts, H1 negative). Edges ~0 vs baseline.

### NIFTY breakout + EFI (constituent turnover) (9 Dec 2026) — REJECTED
`trading/research/index_efi_breakout_lab.py`. EFI built from Nifty-50 stocks' summed Rs turnover (index has no volume).
- Daily 2015-26, 20d/55d high break, hold 5/10/20d: EFI13>0 / EFI2>0 change nothing (breakout days already have EFI>0).
  "EFI13 at 20d high" variant: IS ≈ buy-any-day (20d hold 0.69% vs 0.68%; 10d −0.04% vs 0.27%); OOS better only. No IS edge.
- 5m Jun25-Dec26: 12-bar breakouts lose (−2..−5 pts after cost, worse than random). PDH break+EFI 60m +3 pts both halves but
  n=73, SE ~5 pts, PDL mirror loses -> chance. EFI filter changes 0-2 trades of ~1,600.

### StochRSI %K>80 cross + EFI>0 + OBV up + +DI>-DI + ADX>=20 rising, exit EFI<0 (10 Dec 2026) — REJECTED
`trading/research/stochrsi_efi_adx_lab.py`, Nifty 500 daily 2015-26, next-open entry, 0.25% cost, same-stock same-hold random baseline.
EFI13 exit: ~700 trades/yr, hold ~24d, +1.7% (IS) / +2.4% (OOS) per trade but random entries +2.1% / +2.2% -> edge −0.06..−0.17%,
win 39%, negative vs random in 7 of 12 years (2025 −2.8, 2026 −3.1). EFI2 exit: hold ~4d, −0.2%/trade, PF 0.9. Profit = market drift only.
- 15m version (`stochrsi_efi_adx_15m_lab.py`, Nifty 50, Jun25-Dec26): intraday EFI13 3,210 trades −0.05%/trade (random −0.03..−0.04%),
  PF 0.85, win 39%; swing −0.12% (= random), PF 0.57-0.75. At entry the stock is already +0.86% from day open and +1.1% in the
  prior 2h (random candle ~0%) -> signal fires AFTER the move. REJECTED.
- 5m version (`stochrsi_efi_adx_15m_lab.py 5min`): 8-10k intraday trades; exits EFI13/EFI2 cross or fixed 15/30/60 min all
  −0.04..−0.05%/trade after 0.05% cost = gross ~0 = random; PF 0.68-0.81. Entry already +0.7% from open. No momentum follow-through. REJECTED.
- MCX (`stochrsi_efi_adx_mcx_lab.py`): daily 8 commodities 2015-26 full rule EFI13 exit: 173 trades, edge vs random +0.67%/trade
  but t=0.97 and all from SILVERM (ex-silver −0.08%). 15m 5 commodities intraday: ±0.05%, PF 0.87-1.06 = random. REJECTED.
- Stoch-RSI cross 80 + EFI>0 ONLY (env SIMPLE=1, all labs): N500 daily edge +0.02..+0.09% (= random, 6/12 yrs negative);
  N50 15m/5m −0.04..−0.05% = random, PF 0.5-0.85; MCX daily +0.31% t=1.1 (silver/crude), ex-silver t=0.46. REJECTED.
- Silver/crude only (picked after seeing results = selection bias): daily SILVERM full rule +3.8%/+6.6% edge IS/OOS but n=11/13
  (2/yr), t 1.3/0.9; CRUDEOIL daily flips negative OOS. 15m CRUDEOILM SRSI+EFI edge H1 +0.17% (t1.9) -> H2 +0.08% (t1.0),
  ~Rs 27/trade on a mini lot after cost; SILVERM 15m H2 negative. Not adopted.
- ADX threshold sweep on MCX (env ADX=0/10/15/20/25): lower ADX -> more trades, IS edge t~2 (daily +0.9%, 15m +0.16%) but OOS
  flips negative for all 8/5 commodities (daily −0.3..−0.55%, 15m −0.06..−0.09%). Silver daily stays positive but n≈20/half, t≤1.4;
  crude negative OOS at every ADX. Lower ADX does not help. REJECTED.
- SELL side (env SIDE=short): StochRSI %K cross below 20 + EFI<0 + OBV falling + -DI>+DI + ADX>=20 rising, exit EFI cross >0.
  N50 15m/5m intraday −0.04..−0.06%/trade = random, PF 0.57-0.85; N500 daily (futures) −0.5%/−2.0% IS/OOS, PF 0.42 OOS.
  MCX 15m: beats random shorts (simple version edge +0.09%, t 3.4) only because random shorts lost in the 2025-26 metals rally;
  absolute net +0.02..+0.03%/trade (t<0.8, ~Rs 10-15 per mini lot). MCX daily: −1.1% OOS. REJECTED.

### StochRSI %K cross 60 THEN EFI cross 0 (within 5 bars), exit EFI cross <0 (10 Dec 2026) — NOT VALIDATED (watch: MCX daily EFI2)
Env SEQ=1 (`seq_signal` in stochrsi_efi_adx_lab.py; LEVEL/WIN env in the MCX lab).
- N500 daily: EFI13 edge +0.07%, EFI2 IS +0.52% -> OOS 0.00%. N50 15m/5m intraday −0.04..−0.05% = random, PF 0.54-0.84. MCX 15m ≈0.
- MCX daily EFI2 (hold ~3d, 8 commodities, 60/yr): IS 2015-20 edge +0.24% t1.3, OOS 2021-26 +0.51% t2.4, PF 1.83; 7/8 commodities
  positive OOS; 9/12 years positive. Level 50/60/70 x window 2/5/10: OOS t 1.5-2.9 everywhere (plateau) but IS t 0-1.3 everywhere
  -> edge exists only in 2021-26 regime, and found after ~40 MCX variants this session. Fails IS rule. Candidate for forward paper only.
- Forward paper test live from 11 Dec 2026: task MCXSeqPaper (Mon-Fri 08:15) -> trading/execution/mcx_seq_paper.py, log
  data/paper_trades/mcx_seq_trades.csv. Review ~Mar 2027 (~15 trades).
- StochRSI + EFI ONLY combos on MCX daily (`stochrsi_efi_only_mcx_lab.py`): 5 entries (K cross60/80/20 & EFI>0, EFI cross0 & K>60,
  K60->EFI cross) x 2 exits (EFI<0, K<50). 0/10 pass IS&OOS t>=2. Best = live rule C (OOS t2.2, IS t1.1) and B (OOS t2.4, IS t0.7).

### NIFTY double-top / double-bottom break, 5m (10 Dec 2026) — REJECTED
trading/research/nifty_double_resistance_lab.py. User idea: level rejects price twice on 5m, then a cross runs 30+ ATM option pts.
Tested on NIFTY spot 1m->5m (Dec 2024-Dec 2026; no historical option candles), option pts = spot x 0.5 - 2.3 cost. Entry next 1m open after first close beyond the level, 10:00-14:30.
~960 signals (TOL 15 / PULL 30). Reaching +60 spot (~30 opt) before close: long 37% vs random 37%, short 43% vs 40%.
Every exit (T60/S30, T60/S20, T40/S20, hold 15/30/60) loses -1 to -5 opt pts/trade; edge vs random IS t -3.0..+1.2, OOS t < 1.7.
Variants TOL 8/25 x PULL 20/50 same (best TOL8/PULL50 long OOS +0.6 pts t 1.6 but IS -1.9). "Runs 30+ pts sometimes" = normal NIFTY range, not the pattern.
- User's refined "3:05 dip" (10 Dec 2026, `top_gainer_305_lab.py`, N50 5m Jun 2025-Dec 2026): each day the single biggest
  gainer within +1..3% at 15:05, 15:05 candle red, buy ATM CE 15:10, target +0.3% (~Rs 900/lot) or 15:25 close. 172 days:
  target 31%, win 57%, gross +Rs 100/lot vs random 1-3% dip stock +31, every stock +40. After Rs 200: -100 (H1 -161, H2 -40);
  after Rs 500 (bid-ask): -400. Stops 0.2%/0.3% make it worse (-305/-262). Slightly better than random gross, still
  negative after costs in both halves. REJECTED. (User won Rs 1,700 on BEL 2 lots that day — one winning sample.)

### User's Stoch RSI "V-reversal" scanner (Downloads/stochrsi_v_detector.py + mcx_v_scanner.py, 10 Dec 2026) — REJECTED
`trading/research/stochrsi_v_mcx_lab.py` (imports the user's own find_v/indicators). Detector has look-ahead: VALID uses EFI/OBV
breakout up to +3 bars AFTER the entry bar, and "confirmed" uses future %K; no costs, no baseline. Fixed: VALID decided on
existing bars only, next-bar-open entry, 0.04% cost, random baseline, IS/OOS halves.
MCX 15m (CRUDEOILM, GOLDM, SILVERM, NATURALGAS, COPPER; Sep25-Dec26): all V crosses ~1,900 = random (edge t -2.2..+1.0).
VALID V 151 trades: 3/6/12-bar and 1.5R/2R exits, edge t -0.7..+1.3, IS negative on R exits; NATURALGAS IS -1.0%/trade.
10m (CRUDEOILM/GOLDM from 5m): only 12 VALID, all negative. Not tradable.
- User's "up 3% by 10:00 then EFI < 0 -> buy PE" (10 Dec 2026, `gap3_efi_short_lab.py`, N50 5m Jun25-Dec26): 288 up-3% days,
  ~265 EFI13 signals. Every exit (EFI back >0, 15/30/60 min, EOD, -0.3% target) loses Rs 290-810/lot after Rs 500 cost,
  both halves; vs random time same day and vs any stock same time edge ~0 or negative (EFI2 worse). Target 0.3% hits 70-78%
  but misses run to close. REJECTED: strong 3% stocks don't fade on EFI turning negative.
  With stop-loss (T0.3/S0.15 .. T1.0/S0.5, env MODES): gross stock move ~0 (-0.1..+0.02%), net -Rs 430..-790/lot, both halves.

### NIFTY Bollinger squeeze -> long strangle ATM+-200 (11 Dec 2026) — REJECTED (modelled prices)
`trading/research/squeeze_strangle_lab.py`. User's trade: 26100CE+25700PE 13:49->14:08, +13.6 pts. NIFTY 1m Dec24-Dec26,
5m BB(20,2) bandwidth = 50-bar low, entry 09:45-14:30, BS with VIX (and 'cal' expiry multiplier), 2.5 pts cost.
576 entries. Exits break / break+1 / 20/40/60 min / +20%-15% / 15:15: avg -1.3 to -3.7 pts (-Rs 85..-240/lot), win 7-28%.
vs random clock-matched entries: IS edge -0.2..-3.3 (t to -5.4, squeeze WORSE than random), OOS ~0 (t<0.8).
Caveat: IV held at VIX (no IV pop on breakout). Re-check with StraddleRecorder real 5m prices (ATM+-150) after ~Feb 2027.
- 11 Dec 2026 follow-up: squeeze (BW 50-bar low in last 6/12 5m bars) then Stoch RSI %K cross ABOVE 80 -> ATM CE
  (`squeeze_stoch80_lab.py`, spot x0.5 - 2.3 pts): 270-370 trades, every exit (K<80, 15/30/60 min, T60/S30, EOD) loses
  Rs 90-600/lot in both halves; edge vs random ~0/negative; squeeze adds nothing vs any 80 cross. Mirror (cross <20 -> PE)
  near 0, no exit positive in both halves. REJECTED.

### User's "F&O analyst" OI-wall framework (11 Dec 2026) — NOT VALIDATED (no edge beyond noise)
NIFTY: `oi_wall_framework_lab.py`, walls from previous-day EOD strike OI (NSE bhavcopy, `download_nifty_optidx_oi.py` ->
data/nse_optidx, Nov 2024-Dec 2026), next day 15m: A = fade at wall with R:R>=2 (stop beyond wall, target opposite wall),
B = 15m close breakout to next wall; first trade/day, futures cost 2 pts, random clock-matched baseline, env NEAR = walls
within +-N% of spot. 12 variants (maxOI/freshOI x NEAR 0/1/2 x A/B): edge vs random -6..+18 pts, every |t| < 1; ADX/DI chart
filter makes A worse (IS t -1.5..-2.0). Best-looking: freshOI NEAR2 A +1.8/+2.9 pts/trade (IS/OOS, t 0.6), B +11/+8 (t 0.5-0.7).
Unfiltered walls are ~+-1000 pts apart so intraday targets rarely hit.
MCX: `oi_wall_framework_mcx_lab.py` with LIVE 5m strike OI (Angel, current contract only; `download_crude_options.py --name`):
CRUDEOIL 44 sessions 22-32 trades, GOLD 51 sessions 10-24 trades — edge t -1.5..+1.8, too few trades to judge.
MCX bhavcopy site blocks automated access (403), so no longer MCX OI history.
- 11 Dec 2026 debate (advocate / news / skeptic models): EVENT-WEEK CONDOR SKIP (skip weeks with FOMC/RBI/Budget, or +CPI;
  approx dates, option_playbook weekly_pnl.csv, vs 2,000 random skips on P&L/DD): FOMC+RBI+Budget 95.5 / 75.7 pct, all events
  79.7 / 96.7 pct — not 95 in both halves; event weeks earn less (~Rs 500 vs 1,100/wk) but still positive. Not adopted.
  Skeptic's after-tax estimate of the full plan (PB+MOM 40%, TOM 15%, condor 15%, SIP 30%): ~8-13%/yr vs SIP ~10-11% after tax,
  i.e. edge ~0 +-2 pts; crash DD ~-25% blended. Momentum real-money decision deferred to Mar 2027 paper comparison.
- 12 Dec 2026 MONTHLY candle breakout (`monthly_breakout_lab.py`, N500 today's list, 2015-26, 0.3% cost, vs all stocks that month):
  next-month direction ~coin flip (stock up 49-55% for every signal). BULL-1M (close > prev month high) excess ~0;
  BULL-12M (close > 12m high) +0.6 / +0.2%/m (t 1.0 / 0.6), 3m +1.8 / +0.4% (t 1.7 / 0.8) = weak momentum, already in MOM;
  BEAR-1M (close < prev month low) 3m -1.1 / -1.1% vs all (t -1.8 / -2.0) = mild "avoid" signal, not a short (still +3-5%).
  BEAR-12M mixed. Not a stand-alone predictor.

### YouTube/broker-blog ideas sweep (12 Dec 2026; Haiku sourced -> Sonnet/Opus tested) — ALL REJECTED
Ideas list: research_notes/youtube_strategy_ideas.md. NIFTY: `youtube_nifty_ideas_lab.py` (spot x0.5 - 2.3 opt pts, random
clock-matched baseline, IS < 2025-12-01). Camarilla H3/L3 fade 5m/15m: IS -3.5/-4.7 pts, edge t -0.9 / OOS t 0.8. NARROW CPR
(<0.2%) breakout, stop opposite edge, 2R: +2.8 / +3.6 opt pts (Rs 183 / 234/lot), edge t 2.04 / 1.63 = BORDERLINE (fails OOS
t>=2; all-days CPR t 0.7/1.5) -> forward-watch only. RSI divergence 5m/15m: n 20-68, flips sign. Expiry-day PDH/PDL fade: n 50,
IS t 1.3, OOS t 0.0. Stocks: `youtube_stock_ideas_lab.py`. BTST (N50 5m, buy 15:15 sell 09:45, 0.1% cost): net -0.04 / -0.01%,
t 1.5 / 0.7 (gap fades by 09:45; daily close->open proxy "passes" but is untradeable). 52w-high + 2x vol retest (N500):
edge t 0.8 / 3.5 = bull-run momentum only, years 2018/19/22/26 negative. Gap>=1% 10:00 range breakout: t -1.0 / 1.2.

### Trading-BOOK strategies (12 Dec 2026) — none adopted
Index (`book_strategies_index_lab.py`, daily 2010-17/2018-26, 0.03% cost): LARRY WILLIAMS volatility breakout LONG (buy at
open + 0.6 x prior range, exit close / next open) passed both halves on NIFTY & BANKNIFTY (edge t 3.3-5.7) — BUT year-by-year
it DECAYS: NIFTY exit-close <=0 in 2023/24/26, next-open edge 2026 +0.01%; BANKNIFTY 2023-26 ~0. 1m check with real fills
(Dec24-Dec26, 156 trades): exit close -0.027% = random (-0.025%); next open +0.07% (t 1.05; IS +0.15 / OOS -0.01). Edge gone
since ~2023 -> not tradable. Shorts fail. Crabel NR7/NR4 + ORB: only BANKNIFTY NR7 long marginal (t 2.6/2.3); 1m n tiny.
Raschke Holy Grail: too few signals / negative. Turtle & NIFTY RSI2 already rejected (skipped).
Stocks (`book_strategies_stocks_lab.py`, N500 2016-26, survivorship): Minervini TT+VCP and O'Neil cup breakouts WORSE than
random same-hold (t -1.4..-2.6), portfolios 1-8% CAGR vs EW 16-27%. Weinstein Stage 2 weekly: portfolio 23.6 / 34.6% CAGR, DD
-25 to -27%, 2-3% overlap with MOM30, but per-trade edge t 1.1 / 1.9 -> forward-watch only. Clenow: inferior to MOM30.
Connors RSI(2) on stocks: edge t 3.8 / 8.6 every year positive, but +0.23 / 0.70% per 4-day trade, 1,000-1,600 trades/yr,
10-slot portfolio 8.5 / 14.2% CAGR with -40% DD (< EW) -> not worth capital; slippage at open unknown.
Narrow CPR stress (`cpr_stress_lab.py`): non-monotonic in width, no daily-history (2010-26) support for "narrow CPR = trend
day", no edge NIFTY/BANKNIFTY 15m 2016-24; edge only first trade before 10:00 in 2024-26, top 5 trades = half of P&L.
UNCLEAR leaning FLUKE; Bonferroni p_adj ~0.3-0.6.

### 7-EXPERT AUDIT PANEL of the live/paper sleeves (12 Dec 2026)
Audits: audit_portfolio_b.py, audit_momentum.py, audit_tom_condor.py (data/backtests/audit_*.csv). No look-ahead bugs anywhere;
all sleeves CORRECT BUT FRAGILE.
- Portfolio B: reproduced 7.6/24.6%. Top 10 trades = 64% of profit (post-2015 listings in today's N500). Pre-2015 listed +
  liquid>=25cr + next open+0.2% + 0.5% cost: 2.0/10.1% (6.4% full vs NIFTY 12.1%). 2016-20 beats random only 62-85% (fails).
  2018-20 ~0%. Params +/-20% swing 2016-20 from 2 to 17%. Realistic live 6-12%/yr (central 9%) pre-tax.
- Momentum: robust across lookback 3-12m, top 10-50, rebalance day, costs. But all 38.6% -> liquid 24.7% -> pre-2015+liquid
  17.8%. Published Nifty200 Momentum 30 lags backtest by 10-18 pts/yr. Realistic 8-15%, DD -35..-45%.
- TOM: ok, +15-35k/yr/lot recently; window 1 day later -> -30k/yr 2024-26. Aroon: 2024-26 negative in all 18 param cells.
- CONDOR on REAL NSE bhavcopy closes (109 weeks Nov24-Dec26): credit 54 vs BS-model 65 pts (0.81x, skew); gross +6-11k/yr
  vs model +41k; net at 2 pts/leg -21k/yr; 2x stop worse (-44k); VIX<15 filter no help. Model-based condor claim INVALID.
- Costs/tax (Budget 2026 STT: opt sell 0.15%, fut 0.05%): condor all-in Rs450-750/wk; DIY momentum at Rs10k tickets ~0.75% RT;
  after-tax 5y on Rs10L: B ~13.8L, DIY mom ~14.8L, Nifty50 fund ~16.0L, Momentum30 fund ~16.5-17.2L (LTCG 12.5% advantage).
- PANEL CONSENSUS (7/7): Aroon DROP; condor DROP live (paper only to collect real fills); index SIP = core (45-70%);
  momentum via Nifty200 Momentum 30 fund/ETF (10-15%) rather than DIY; DIY momentum paper-only; Portfolio B paper/small
  (0-25%, split); TOM paper or small (0-10%). Statistician kill rules: B kill if avg trade <0 after 25 trades at 0.6% cost
  or fills differ >0.5%/trade; TOM keep after 24 windows only if avg >0.3% t>=1.5; condor reopen only after 52 weeks real
  prices >= Rs500/wk net, t>=2; momentum ETF sell if 36m lag vs Nifty200 >15 pts or DD >45%.

### Calendar "Edge %" filter + DD super-candle system (13 Dec 2026) — both REJECTED
- Calendar (`calendar_edge_lab.py`, REAL NSE bhavcopy closes Nov24-Dec26, sell near-week ATM / buy next-week same strike,
  hold to near expiry). Edge=(Near/Next)/sqrt(nearDTE/nextDTE)-1. All entries: gross +3.8 pt, net(4pt) -0.2. Edge>+10%: net
  +5.8 pt (Rs380/lot), trade-level t 1.9 but clustered by week t 1.36 (H1 1.67 / H2 0.32); 125 of 225 edge>10% signals are
  1-DTE. Weekly-first-entry edge>10% only n=20. Quintiles U-shaped, not monotonic. Reverse calendar (edge<-10%) -21.8 pt net.
  Monthly calendars untestable (bhavcopy file keeps only 2 nearest expiries). Worst trade -175 pt (debit avg 97).
- DD system (`dd_supercandle_lab.py`): Supertrend(10,3) + RSI>70 + close>R1 + close>BB upper -> CE (mirror PE), ST exit,
  option = 0.65 x spot - 2.5 pt, NO theta. 1m-resampled Dec24-Dec26: H1 fails in all 21 variants (3/5/15m, ADX, window,
  drop RSI/BB, break-high), H2 (Dec25-Dec26) passes all (5m base +11.7 pt, t 2.6) -> one-year regime. NIFTY 15m 2016-24:
  +1.5 pt/trade (Rs~100/lot) before theta, edge vs random t 2.1; years mixed (2020 -5.1, 2024 +9.2). Trend-following beats
  random entry slightly but net ~0 after theta of a 1%-premium ITM option. Not tradable.
- DD stop-loss sweep (`dd_supercandle_sl_lab.py`, 9:30-14:30, theta est. 0.03 pt/min): SL 30/50/80, SL+T 60/100/150,
  trail 50/80. 5m Dec24-Nov25: ALL negative (Rs -97..-572/lot). Dec25-Dec26: positive (best ST-exit Rs+470, trail80 +493).
  15m 2016-24: ALL negative in both halves (Rs -57..-366/lot); stops beat random but never make it net positive.
  The recent 5/6 winning trades (Nov-Dec 2026) are from the one good regime year. REJECTED.
- "Keeps making 52w highs" (Glenmark/Navin/SAI Life/Cyient type, 13 Dec 2026, `repeat_high_lab.py`): 52w-high close with
  >=K such closes in last 20 sessions, buy next open, exit close<50-DMA/120d, 0.3% cost, monthly-clustered t. K>=3: vs
  trend-random +2.2% (t 1.9) 2016-20 / +0.6% (t 0.4) 2021-26; K>=5: +1.5 (t 0.2) / +1.2 (t 1.8). Win rate 36-44%, avg hold
  ~40d. Edge sits in 2020 and 2023 only. Pre-2015-listed + liquid >=25cr: NEGATIVE vs random in both halves. REJECTED;
  momentum ranking already holds Navin (rank 12-45) and SAI Life (6-53); Glenmark/Cyient ranked 61-445.
- SECTOR ROTATION (13 Dec 2026, `sector_rotation_lab.py`, NSE 'Industry', today's N500): industry 6m momentum top-3 vs all
  next month +0.81%/mo (t 2.3) 2016-20 / +0.56 (t 1.5) 2021-26; 3m and 12m lookbacks t 1.0-2.0. Top-3-industry EW portfolio
  29.1 / 31.1% CAGR vs EW 17.9 / 27.3 vs MOM30 28.4 / 43.8 (survivor-inflated); 2024/25/26 = +10/+5/-1% (below EW).
  MOM60 inside top industries ~= MOM30 (no add). Portfolio B signals in top-5 industries NOT better than bottom ones
  (8.9 vs 7.1%, 9.7 vs 8.6% avg trade). Verdict: weak sector-momentum tilt, fails 2021-26, adds nothing to MOM30. Not adopted.
  Dec 2026 leaders (6m EW): Realty +20, Healthcare +18 (14 stocks at 52w highs: Glenmark, SAI Life, Laurus, Divi's...),
  Auto +15, IT +14. Laggards: Telecom, Power, Metals -13..-15.
- Groww/Claude video demo 9/21 EMA crossover on NIFTY ATM options (13 Dec 2026, `ema921_lab.py`, 0.5 delta, 2.3 pt cost,
  theta 0.03 pt/min): 3/5/15m, all-day and 9:30-14:30, Dec24-Dec26 and NIFTY 15m 2016-24: EVERY cell net negative
  (Rs -90..-298 per trade per lot), win 24-43%, 1-3 trades/day. REJECTED.

## Upsurge Club YouTube strategies (tested 13-14 Dec 2026) — ALL REJECTED
Script trading/research/upsurge_strategies_lab.py; NIFTY ATM option model 0.5×pts −2.3 −0.03/min; halves 1m Dec24-Nov25/Dec25-Dec26, 15m 2016-20/2020-24; random same-time baseline.
Rs/lot (H1 | H2): 9:16 Red Bar −97|−85 (t .36/.71); 5EMA sell 5m 1:1 −241|−190, 1:3 −232|−229; 5EMA buy 15m −449..−520 (t −2); 5EMA buy 15m 2016-24 −301..−399;
9/21 pullback 15m −253|−225, 2016-24 −273|−309; Bow&Arrow 5m 1:3 −226|−204; ADX/DMI/ATR 15m −454|+63 (n≈50), 2016-24 −304|−36; ORB fakeout −324|−227; 9:25 ORB −265|−583;
1:15 PM 30m break intraday −355|−235, 2016-24 −159|−182 (beats random t 2.3/2.1 but still loses money); 1:15 BTST −281|+318, 2016-24 −195|−13.
Not testable: paid indicators (Prahaar, Disha Yantra, Ultraun, Stealth), discretionary (CRT, Trikal, Fib), stock option selling (no real stock option data).

## Upsurge Club round 2 (14 Dec 2026) — script trading/research/upsurge2_lab.py
- Mukul VWAP+10EMA+engulfing (50 stocks 5m, 0.1% cost): −0.10%|−0.085%/trade, ≈ random. REJECT.
- Raj Arora 9:25 range + HA: −0.09%|−0.07%. REJECT.
- Rashed Kazi first-15m ≥3% + 9EMA trail: +0.30%|+0.06% per trade; day-clustered t 2.16|1.32, H2 median negative, top-5 trades = most profit, only 171 trades in 18 months. WATCH ONLY (not validated; needs wider stock 5m data).
- Supertrend+EMA+BB scalp NIFTY: −165..−265 Rs/lot, ≈ random. REJECT.
- 34EMA+Heikin-Ashi NIFTY: beats random 15m 2016-24 (t 2.4/3.1) but −185..−244 Rs/lot after costs/theta. REJECT for option buying.
- Rashed Kazi monthly 9MA bottom (fell ≥50%): avg big but win 35-42%, t 1.8/1.3, heavy survivorship (today's N500 only). REJECT.
- Chirag RSI-60 daily: 3.1%|3.3% vs random 2.6%|2.9%, t 1.4/1.9. Weak, not better than momentum portfolio. REJECT.
- Sanjay Kathuria monthly strangle, real NSE stock options, 7 large caps: 2019-22 +0.5%/month of notional (t 1.7-1.9), 2023-26 −0.06..−0.13% (worst −16%). REJECT. (Reliance Oct-2024 bonus row removed as data artifact.)

## DD super-candle REVERSED (14 Dec 2026) — trading/research/dd_reverse_lab.py — REJECT
Rs/lot (Dec24-Nov25 | Dec25-Dec26 | 2016-20 | 2020-24), theta 0.03/min: DD buy −228|+427|−245|−317; reverse buy (opposite option) −614|−1417|−728|−863;
sell DD's option (same exit) −97|−752|−80|−8, worse than random-time selling (+136..+238, t −0.8..−2.6), worst trade −14k..−24k/lot. DD signals do carry direction (reverse loses vs random) but too small to pay costs either way.
- PE-buying only (14 Dec): DD bearish mirror (ST down, RSI<30, close<S1, close<lower BB) → buy PE: Rs/lot −226|+872|−207|−44 (random −620|−331|−342|−457, t 0.98/2.39/0.68/1.17). Beats random everywhere but net positive only Dec25-Dec26. WATCH, not validated.
  CE-signal→buy PE (reverse): −615|−883|−762|−718. REJECT.
- PAPER (14 Dec 2026 → review ~Mar 2027): DD CE + PE paper forward test live via task DDPaper (Mon-Fri 15:40, dd_paper.bat → trading/execution/dd_paper.py, log data/paper_trades/dd_trades.csv). Verified identical to backtest on 2 & 8 Dec. Kill rule per side: after 25 trades avg Rs/lot < 0 (0.65×pts −2.5 −0.03/min) → stop.
- PAPER (14 Dec 2026 → review ~Mar 2027): WATCH-LIST paper test, task WatchlistPaper Mon-Fri 16:20 (watchlist_paper.bat →
  trading/execution/watchlist_paper.py; logs data/paper_trades/watchlist_{kazi,cpr,wein,crude}.csv, wein state json).
  Rashed Kazi first-15m (50 stocks; verified identical to backtest on 25 Nov), NIFTY narrow CPR (verified 3-4 Dec),
  Weinstein stage-2 weekly (seeded with 11 Dec signals: APOLLOTYRE CENTRALBK DATAPATTNS FORCEMOT JUBLPHARMA TRIDENT, fill 14 Dec open),
  CRUDEOILM 09:00→17:45 direction held to 23:00 (prev session). Kill: Kazi/CPR 25 trades avg<=0; Wein 20 closed; Crude 40 sessions.
  Not added (need data re-download / complex engines): GOLDM ORB/FVG 7-agent, crude option scalp, BANKNIFTY ORB.
- PAPER add (14 Dec): WatchlistPaper also runs GOLDM ORB + 7-agent (backtest_7agent_ict_mcx simulate, 7-AGENT, front-month 15m;
  verified identical on 17 & 26 Nov; around the ~5th-of-month rollover the front contract differs from the continuous
  backtest series, e.g. 4 Dec gap-stop not reproduced) and CRUDEOIL option scalp engine (crude_option_scalp_lab.run_engine,
  17:00 start; raw fut/opt candles saved daily in data/paper_trades/crude_opt_raw/ for the 60-trade re-test). Kill: 25 trades avg<=0.

## Upsurge Club round 3 (14 Dec 2026, rules from transcripts) — trading/research/upsurge3_lab.py — ALL REJECTED
50 stocks 5m (0.1% cost, halves Jun25-Feb26 | Mar26-Dec26, day-clustered t vs random):
- Rajesh Jain 9:30 open=low/high, 15m break, SL other side, exit 14:00: −0.03%|−0.07% (t 0.9/0.1).
- Chirag gap ±2% + hourly BB + VWAP reversal: −0.13%|+0.10% (n 62/137, t 1.5/0.8).
- Amarlal "Breakfast" 9:20 strongest sector's strongest stock: +0.04%|−0.08% (t 1.7/0.0).
- Vijay Thakare Open-High + 20EMA + VWAP back to open: −0.10%|−0.09% = random.
NIFTY option model: Rajesh Jain 9:15 "Morning Tea" first 1m candle → 9:30: −125|−314 Rs/lot; Himanshu 9/15 EMA 5m 1:2: −195|−241.
Not testable / skipped: Inside Bar (no transcript), Dr. Devendra 9:45 & 30m-candle (paid Smart Renko indicator), BTST chartink (params paid), ADX Rajesh Jain (≈ ADX/DMI already rejected).
Upsurge total so far: 23 strategies tested, 0 validated; 2 on paper watch (DD PE, Rashed Kazi).

## Power of Stocks (Subasish Pani) setups (14 Dec 2026) — trading/research/powerofstocks_lab.py — ALL REJECTED
- 5 EMA (sell 5m / buy 15m, 1:1-1:3): rejected earlier (upsurge_strategies_lab).
- Inside candle 15m (top-10 stocks −0.07%/−0.06% after 0.1% cost; NIFTY option −89/−92 Rs/lot). First run looked strong
  (NIFTY futures +6 pts/trade, t 2-5 in 4 periods) BUT that was LOOKAHEAD: bars that broke both baby high and low were
  dropped. Counting them as losses: gross +1.0..+2.0 pts; net with 2026 futures STT (0.05% sell ≈ 12.5 pts) −372..−889 Rs/lot.
  LESSON: in stop-entry breakout labs, a bar breaking both sides must be a loss, never skipped. (traffic/inside in this lab
  have the same skip; both already negative.)
- IB first-hour breakout, SL IB mid, 1:2: stocks −0.06%/−0.07%; NIFTY option −492/−323, 2016-24 −257/−356 Rs/lot.
- Traffic light (2 opposite-colour 5m candles, break of combined range, 1:2): stocks −0.10%/−0.09%; NIFTY −153/−193.
- 4-5 same-colour NIFTY daily candles → reversal: 2010-17 +0.10..0.14%/day (t 1.5), 2018-26 −0.04..0.00% (t −0.6). No edge now.
- Not found as written rules: Traffic Light video details, Bollinger 1.5 SD, IB exact SL/target (used the common version).

## HOLD with Priyank (Priyank Sharma, SEBI RA INH000017268 per channel) (14 Dec 2026) — trading/research/priyank_lab.py — REJECTED
- Candle Range Strategy (first 15m range, 5m fakeout/breakout, 1:1 or opposite range side, exit 10:15 or EOD):
  NIFTY option model −76..−764 Rs/lot in all 12 cells but one; n only ~40 fakeouts/half. 50 stocks −0.09..−0.15% = random.
- Triple EMA 30/50/100 daily pullback to EMA30, SL close < EMA100, 1:2, N500 2015-26 (0.3% cost):
  2015-20 +0.78% vs random +0.39% (t 2.0); 2021-26 +0.49% vs random +0.39% (t 0.6). Edge disappears in 2nd half;
  random also positive = survivorship drift of current N500 list. REJECT.

## P R Sundar style far-OTM NIFTY short strangle (14 Dec 2026) — REAL NSE bhavcopy closes Nov24-Dec26 — NOT VALIDATED
(He: unregistered; SEBI settlement May 2023: ₹6.07 cr disgorgement, 1-yr trading bar.) data/nse_optidx has only the
nearest 2 weekly expiries (≤14 DTE) so monthly not testable. Cost 4 pts + 0.15% STT; stops checked on daily close only.
Per lot per trade (Nov24-Nov25 | Dec25-Dec26): 1-wk 3% OTM hold +920 | +885 (win 93%, worst −13.6k | −55.6k);
1-wk 4% hold +717 | +406 (worst −40k); 1-wk max-OI hold −211 | −1356; 2-wk 3% hold +2237 | −375 (worst −1.0L);
2-wk 2% hold +1419 | −1304 (worst −1.09L). Stops at 2x/3x mostly cut profit. Only ~55 trades/half, 1 tail event erases
months; mixed sign across 24 cells. Same family as the condor (real-data DROP). Not added to paper (condor paper already
collects real short-premium fills).

## OptionMate (Telugu) & KR Market Gurukul (14 Dec 2026) — NOT TESTABLE (no fixed public rules)
- OptionMate (@OptionmateEducation, 2.04L subs, Eeda Damodara Rao, SEBI RA INH000024967 per channel): mostly live
  trading + shorts; "AI + Price Action" framework = paid app signals + discretionary confirmation. No rule set to test.
- KR Market Gurukul (@krmarketgurukul, 41.4K subs): "Price Action + AI Toolkit" webinars are membership sales; claims
  80-90% accuracy, "1 stop loss in 2 months", gives option targets/stock lists to members. No SEBI number on channel or
  site, nothing found in SEBI orders. Rules not disclosed -> untestable; accuracy claims unverified.
- KRMG public Telegram t.me/kr_market_gurukul (14.6K subs, 2,108 msgs Jun24-Dec26; data/backtests/krmg_telegram_calls.csv):
  mostly course ads (₹599 → ₹2,999 → ₹3,999 mentorship; 31 May 2026 promo of a ₹2,999/month paid tips channel by
  "Bhushan Kanathe, SEBI RA" — no INH number in the post). Only ~58 explicit "#SYM BUY @px" posts, NO target/SL in text.
  Gradeable (price inside day range): intraday n=34 stated-price→close +1.44% win 88%, BUT posts come 10:00-12:30 IST
  (3 after 15:30) and on 8 calls with 5m data the price had ALREADY moved +1.13% from the stated entry when posted;
  from post time to close only +0.18% (win 62%). Stated entry median at 30% of day range (near the day's best price).
  => results are hindsight "trade taken in live session" screenshots, not followable calls. Swing n=9 +2.0% 20d vs NIFTY
  −1.4% (too few). 15 posts unpriceable (split/bonus adjusted data). VERDICT: not a verifiable edge.

## InvestwithBhavesh Telegram (t.me/thesocialtrader, 1,631 subs, "NISM certified", NOT SEBI RA) (14 Dec 2026)
Read 752 msgs (Mar25-Dec26) READ-ONLY via user's Telethon session (paytm_smc_agent .env/session, copied to scratchpad).
Mostly morning briefs, FII data, premium promos (cosmofeed); 264/752 msgs EDITED (originals unknown). 30 calls with
entry zone + SL (Jul-Dec 2026) graded on Angel One daily: fill at zone top or better within 3 sessions, SL first if same
bar, exit T1 / SL / stated max holding, 0.3% cost (data/backtests/investwithbhavesh_calls.csv):
T1 7, SL 17, time-exit 6. Avg +0.64%/call, MEDIAN −2.99%, sum +19%, but +54% of it from 2 calls with NO target
(WELSPUNLIV +27%, SPECTRUM +27% in a +11% NIFTY month); other 28 avg ≈ −1.2%. NIFTY same windows −1.2%.
Verdict: no demonstrable edge; promo posts ("15% in 4 days with premium members") cherry-pick.
- Bhavesh calls, 7 ways to follow (no-target calls given +8% T1): T1/SL −0.65% avg (median −3%); T2 −1.23%; 50/50 + SL
  to cost −0.80%; trail after T1 −1.88%; hold 2x −0.75%; BUY NEXT-DAY OPEN (realistic follower) −3.28%/call;
  NO SL (T1 or time) +1.24% avg, median +3.5%, win 57% but worst −20.8%, n=30 in a +11% NIFTY month — not robust. REJECT.

## "Champion" traders (14 Dec 2026) — trading/research/champions_lab.py — REJECTED
Famous names (Jhunjhunwala, Damani, Kedia, Kacholia...) = investors, no rules. Tanmay Khandelwal (US Investing Champ):
only "avoid stocks below 200-DMA". Testable = Zerodha 'Winners' interviews 2013-16 (spot as futures proxy,
cost old 2 pts vs 2026 STT 0.05% sell + 2 pts; Rs per 65 NIFTY / 30 BNF qty; halves):
- Madan K pivot breakout + 60m EMA20 trend, trail to pivots, no target, ≤3 days: gross NIFTY 16-24 +5.7/+13.6 pts
  (random same exit +8.9/+6.8), BNF +19.5/+32.8 (random +13.0/+19.5); 2026 costs NIFTY −86/+168, BNF +163/+333 per trade
  (t 0.8/1.1), NIFTY 10m Dec24-26 −375/−310. Worked under old costs; 2026 futures STT kills it. Not significant.
- Pawan Arora 60m 34-EMA trend + 15m 34-EMA pullback, SL30/TG40 (BNF 70/100): gross ≈0, −364..−1063 Rs/trade. REJECT.

## OI-Wall live engine logic (trading/oiwall) - backtest 15 Dec 2026 - REJECTED (kept as paper data collector)
Script: trading/research/oiwall_engine_backtest.py (re-uses engine signals.py + paper_trader.simulate, config thresholds,
next-bar fills, first entry/day). NIFTY: 5m index, walls from previous-day bhavcopy OI, Dec24-Dec26. MCX: live 5m option OI (weeks only).
- NIFTY 409 trades: E1 -13.6 pts (-883 Rs/lot), E2 -949, E3 -1109; random -15.8 -> t vs random 0.6 / 0.2 / -1.1. Both halves negative.
  Trigger A (fade) n=366 -1013 Rs/lot; Trigger B (breakout) n=43 +222 Rs/lot, t vs random 1.4 (too few, not proven).
- CRUDEOIL 19 trades: -1707 Rs/lot E1, worse than random (t -1.8). GOLD: 99% of bars UNRELIABLE (thin OI), 4 trades - no data.
- User variant 10/15/20-pt fixed target (oiwall_fixed_points.py): NIFTY 10-pt target hits 86% but gross -0.2 pts (= random -0.3);
  after futures cost -963 Rs/lot, as ATM option -155 Rs/lot, both halves. CRUDEOIL -685 to -1264 Rs/lot. High hit-rate trap.

## YouTube "monthly income" NIFTY option selling on REAL monthly prices (15 Dec 2026), NONE PASS
`monthly_income_options_lab.py` + `download_nifty_monthly_options.py` (NSE bhavcopy old+UDiFF formats, 2 nearest MONTHLY expiries,
2012-2026, 3,685 days, data/nse_optidx_monthly). Entry: close of the day after the monthly expiry, held to the next expiry; 1 pt/leg/side + Rs 20 + STT;
Rs per lot in today's terms (pts/spot x 25,900 x 65). 2012-19 / 2020-26:
- Straddle ATM: -20k / -33k per yr (hold); every exit rule negative or ~0. Iron condor 3/5/7% (wings +3%): ALL 9 cells negative in both halves.
  Real far-OTM put wings cost ~8x the flat-VIX BS price (skew; liquid, thousands of contracts), so they eat the credit.
- Strangle 7% hold +33.6k (t 3.2) / -6.7k; worst month -2.5L (Mar 2020), -1.3L years in 2020 and 2026. 2x stop: +3k / +26k (worst -1.26L).
- Bull put 5% 2x stop +4.0k (t 0.5) / +21.6k (t 2.6); worst -32.5k; 12/15 years positive; neighbours disagree (3%: -2k / +29k; 7% hold: +9k / +4k).
  NEAR-MISS only: 2012-19 weak, and 2020-26 profit is mostly bull-market drift. Not adopted.

## MCX 1h Stoch RSI 70/30 cross (user rule 16 Dec 2026) - GOLD WATCH-LIST, CRUDE REJECTED
Script: trading/research/mcx_stochrsi_1h_lab.py (15m continuous CRUDEOILM/GOLDM Sep25-Dec26 -> 1h; next-bar fill; 0.04% cost).
- MOM (%K cross above 70 = long, below 30 = short), 4h hold: GOLDM +0.081%/trade, t vs random 2.9-3.1, halves t 1.5 / 2.7;
  80/20 t 3.3, 60/40 t 1.8, hold 2h-12h all positive; long side stronger (t 3.2) than short (1.5). Intraday-capped (exit 23:00):
  ~Rs8,200 per GOLD lot both halves (t 1.7 raw). Only 15 months, gold was strongly trending -> paper only.
- CRUDEOILM MOM ~0 (t 0.1); REV (fade 70/30) negative on both. Rejected.
- Wired into the OI-Wall engine as Trigger C for MCX (config entry_triggers: [C]); engine now auto-picks the highest-OI future.

## "Regular income, no screen-watching" review (16 Dec 2026)
SWP check (NIFTY monthly 2010-26 + 1.1%/yr dividend net of fund cost; debt 7%; 144 rolling 5-yr starts, Rs10L, pre-tax, no inflation):
- 100% Nifty fund: 6%/yr (Rs5,000/month) -> median 14.4L after 5y, worst 7.9L, 5% of starts below 10L; 8% -> 14% below; 12% -> 47% below.
- 50/50 Nifty + debt (yearly rebalance): 6% -> median 12.6L, worst 9.3L, 1% below 10L; 8% -> 21% below; 12% -> 90% below.
- 100% debt 7%: 6% -> 10.6L flat; >=8% always erodes capital.
Option "monthly income" (condor/strangle/straddle/bull put/covered call) all failed on real prices (see 15 Dec section).

## Famous YouTube swing set (16 Dec 2026) - trading/research/youtube_famous3_lab.py (+ _income.py) - ALL REJECTED
N500 daily 2015-26 (survivorship), 0.3% cost, buy-stop entries with stop-first on entry day, 10 random same-day stocks baseline.
- Siddharth Bhanushali 44-MA (rising 44 SMA touch, buy above high, SL low, 1:2): avg -0.04% | +0.24% vs random +0.28 | +0.26 -> edge -0.32 | -0.01, month-clustered t -3.8 | -0.3. WORSE than random.
- 20-EMA pullback (close>EMA50>SMA200, touch EMA20): +0.19 | +0.24% vs random +0.43 | +0.30 -> t -2.6 | -1.1. Worse than random.
- RSI 60 breakout (>SMA200, exit RSI<40 / 20d): +1.09 | +1.55% vs random +1.20 | +1.30 -> t -0.9 | +1.3. = market drift.
- Income view (Rs10L, 10x1L slots): 44MA -9.2% | +0.3%/yr, EMA20 -2.7 | +8.6%, RSI60 +4.0 | +23.6% (2021-26 bull + survivorship);
  worst month about -1.1 to -1.8L, worst year -2.1 to -3.4L. Not regular income.

## Pushkar Raj Thakur "ETF strategy for regular income" (16 Dec 2026) - trading/research/etf_shopping_lab.py - REJECTED
Real Angel daily prices of 26 NSE ETFs (data/etf_daily, LIQUIDBEES excluded). 40 units of Rs10L; buy the ETF furthest below
its 20-DMA (not held), else average the worst holding if >=3% below avg; sell whole position at +6%; no SL; next-open fills;
0.1%/side; idle cash 6%/yr. vs NIFTYBEES lump sum:
- 2016-20: CAGR 15.5% (DD -26%) vs NIFTYBEES 13.1% (DD -36%); booked "income" ~Rs16k/month, 82% months.
- 2021-26: CAGR 5.9% (DD -20.5%) vs NIFTYBEES 12.0% (DD -16%); ~Rs5.9k/month booked, 16 positions stuck at the end.
- Targets 3/5/10%: 2021-26 CAGR 4.7-10.2%, all below NIFTYBEES. Booked profits look like income but losers are held unsold.
Not better than holding the index in the recent half -> rejected. 2016-20 helped by gold/US ETFs diversifying.

## YouTube "monthly income" part 2 - iron fly / put ratio / jade lizard / BWB / double calendar (16 Dec 2026)
`monthly_income_options2_lab.py` (imports lab 1 loader; same entry/strike/costs/scaling; per-contract slippage for 2x legs).
Results: data/backtests/monthly_income2/{summary,trades,slippage}.csv. Rs/lot/month today's terms, 2012-19 | 2020-26 (t by month).
For debit / ~zero-premium trades stop2x/tp50 use R = max(|net premium|, 0.25% spot) (lab-1 rule undefined for debits; floor 0.1-2% gives same result).
- IRON FLY w2/3/5 (all exits): IS -2.3k..-5.6k (t -1.7..-2.5), OOS -1.4k..+1.2k (t <= 0.6). REJECTED, 0/9 cells both positive.
- BROKEN-WING PUT BUTTERFLY 1/3/6, 2/4/7: IS -1.0k..-2.4k, OOS -0.5k..+0.6k; win 16-57%. REJECTED.
- DOUBLE CALENDAR 1/2/3% (near sell / next-month buy, exit at near expiry): IS -0.6k..-5.3k (39-48 months, far strike often untraded), OOS ~0 (t <= 0.4). REJECTED.
- JADE LIZARD 3/2/4, 4/3/5: only 1/6 cells both positive, OOS t <= 1.0, hold worst month -3.0L (Mar 2020). REJECTED.
- PUT RATIO 1x2 (long 1 PE -a, short 2 PE -b), stop2x on daily close: 1/3 +392 (t 0.28) | +5,352 (t 2.86); 2/4 +544 (0.44) | +3,945 (2.40);
  0/2 +503 (0.29) | +7,765 (3.55). Mechanically passes the requested rule (both halves +, OOS t>=2, 6/9 family cells both +), BUT:
  IS is ~zero (t 0.3), at 2 pt slippage IS turns negative (-390 / -463); 2020 alone = 30-45% of OOS profit (post-crash IV);
  stop is on daily close -> Aug 2015 gap -75k/lot vs 2R ~ 130 pts planned; HOLD version worst month -2.9L..-3.1L/lot (Mar 2020).
  Verdict: WATCH-LIST / near-miss (same class as bull put 5% stop2x). Not BEST; does not beat 50/50 Nifty+debt SWP on risk.
Hand-checked: PRATIO 1/3 2023-06-30 (+1 PE19000 @112.00, -2 PE18600 @45.15, expiry 19700.2 -> all 0; -24.7 pts -> -2,230 Rs) and
IFLY w3 2016-05-27 (8150 CE/PE short 148.65/128.30, 8400 CE / 7900 PE long 46.75/53.30, credit 176.9, expiry 8287.75 -> +34.15 pts -> +6,674 Rs).

## 1h Stoch RSI 70/30 cross on NIFTY / BANKNIFTY 15m 2016-24 (persona Q2, 16 Dec 2026) - REJECTED
`index_stochrsi_1h_lab.py`: long %K>70 cross, short <30 cross, next-bar fill, 4h hold capped at 15:15 (and an overnight
4-bar version); futures cost 0.05% STT + 2/5 pts; ATM option 0.5 x pts - 2.3 - 0.03/min. 600-900 trades per half.
- Every futures cell loses money after costs: NIFTY intraday -321 | -574 Rs/lot, BNF -79 | -482; overnight NIFTY -69 | -237,
  BNF +169 | -187. Beats a (very negative) random baseline in 2016-20 only (t 1.9-2.8); 2020H2-24 t -0.4..1.7. Options worse.
- => The GOLD 1h result does not generalise to index; treat GOLD Trigger C as a possible one-instrument fluke (paper only).

## Daily Darvas box — book method (16 Dec 2026, `darvas_daily_book_lab.py`) - NOT VALIDATED
Nifty 500 (today's list) 2016-26, daily 3-day box, top = 52w high, close > top, next-open fill, 0.3% cost,
trail to each new box bottom; variants stop (box bottom | top −2%) × volume >1.5× × NIFTY>200DMA; 450-1,580 trades/half.
Avg +2.1..+4.5%/trade (capped), win 30-44%, 26-43 days, 0.39-0.64%/week — but random entries (close > 50DMA)
with the SAME exit earned about the same: t vs random −2.1..+3.2, no variant ≥2 in both halves (best: tight stop +
vol + mkt: 2016-20 −0.9, 2021-26 +3.2). Edge = trailing exit + bull market + survivorship, not the box entry.
Scanner kept for information: `darvas_scan_today.py`; skill `rule-stock-calls` labels it watch-list.

### Stoch RSI 78/80 cross + ANGLE (K slope) + ADX, MCX intraday 5m/15m/1h (16 Dec 2026) — REJECTED (one watch item)
`trading/research/stochrsi_angle_adx_mcx_lab.py`, output in data/backtests/stochrsi_angle_adx/.
- Data: CRUDEOILM, GOLDM, NATGASMINI, Sep 2025-Dec 2026 (crude 5m only from Jul 2026). Next-bar-open entry, hold 2-12 bars, same-day exit, MCX costs.
- Validation: IS/OOS 70/30 split, 20 random seeds. Grid: level 78/80, angle 0/10/20/30, ADX 0/20/25 with DI direction, LONG (momentum) and SHORT (fade).
- Result: 5 of 1,296 cells pass all rules, which is chance level.
- Crude and natgas: no edge at any timeframe, angle or ADX (net>0 in both halves in 0-15% of cells). 5m is worst everywhere: costs kill it.
- A steeper angle does not improve results smoothly; it helps in one cell and hurts in the next. ADX does not help crude or gas.
- Gold 15m SHORT with angle 20 + ADX 20-25 passes, but only 21-28 OOS trades, and the ADX filter makes LONG positive too, so it is not directional.
- Watch item, GOLDM 1h LONG (K cross 78/80, hold 2 h): Rs +607 / +1,093 per lot IS/OOS, PF 1.32/1.59, 50% of cells positive in both halves. Profit is concentrated in 2026 Q1 and Q3 (gold rally); 3 of 6 quarters were negative. Treat as a gold-trend effect; forward paper only.
- Same day: on user request, the live alert gained CCI(20) cross +100 / -100 alerts (info only, untested).

### CCI(20) +100 / -100 cross, MCX intraday 5m/15m/1h (16 Dec 2026) — REJECTED (one borderline watch item)
`trading/research/cci_cross_mcx_lab.py`, output in data/backtests/cci_cross/. Same data, engine, costs and pass rules as the angle lab.
- Six rules: up-cross momentum / fade, down-cross momentum / fade, return above -L (classic buy), return below +L (classic sell).
- Grid: L 80/100/120, ADX 0/20/25, 3 holds. Result: 2 of 1,458 cells pass.
- Crude and natgas: every rule loses at every timeframe (alert setting, middle hold: Rs -3..-408 per lot). Fade and "return" rules lose almost everywhere. 5m is worst.
- Borderline watch item, GOLDM 15m DN_MOM (CCI crosses below -100 -> short, hold 30-120 min):
  - About Rs +120 per lot per trade, PF ~1.1-1.4, 815 trades in 15 months; 4 of 6 quarters positive.
  - OOS is positive in all 27 cells, but IS is negative at L=120. Not monotonic.
  - Thin edge (PF ~1.1) against an 18-point cost assumption. Found among ~2,750 cells tested that day (selection risk).
  - Paper only.

### COVERED CALL and CASH-SECURED PUT-WRITE on NIFTY, real NSE monthly options 2012-2026 (17 Dec 2026)
`trading/research/covered_call_putwrite_lab.py`, output in data/backtests/covered_call_putwrite/.
- Setup: 175 months, enter the day after the previous monthly expiry, hold to expiry. Put-write keeps the full strike in a 6.5% liquid fund. Real costs and STT.
- COVERED CALL (0/2/4% OTM): REJECTED. CAGR 5.1-7.5%, below buy&hold (8.2/10.2) and below a liquid fund (6.7). Drawdown is still about -21% OOS.
- PUT-WRITE 2% OTM, CAGR IS/OOS:
  - 8.6% / 8.8% vs NIFTY price-only 8.2% / 10.2%, at about half the volatility (5.7 / 10.2 vs 14.6 / 18.2).
  - Max drawdown -7.9% / -19.1% vs -27 / -23. Positive months 79% / 85%.
  - Average Rs 6,700-7,200 per month per Rs 10L, vs Rs 5,100 from the liquid fund alone.
  - The 0% and 4% variants behave similarly; positive in both halves.
- Worst month: Mar 2020 -19.1% (Rs -1.9L on Rs 10L). Mar 2026 -9.3%. 2026 YTD -2.5%.
- Verdict: the only option "income" structure here that holds up in both halves. It is really a lower-risk NIFTY substitute, not free income: about +2%/yr over the liquid fund, with crash months.
- Capital: one lot needs about Rs 17L fully cash-secured. Selling on margin turns it back into the rejected naked-put risk.
- Hand check: Feb-2020 entry, 11000 PE at 205.3 -> -19.15%, matches the engine.
- User's exit for the gold CCI short (16 Dec 2026, `cci_exit_lab.py`): stop when CCI closes back above -100, next open.
  - GOLDM 15m: IS Rs -156 / OOS +107 per trade (PF 0.91 / 1.08), win 34-36%, 15-month total about Rs -57k. The 1-hour fixed exit made about Rs +100k.
  - Quarters with the user's exit: 2 of 6 positive.
  - Worse than fixed holds. Natgas and gold 5m are also negative with this exit.
  - Paper tracker logs both exits for the same entries (exit_rule 1H / CCI).

### MCX intraday SHORT STRADDLE timing, CRUDEOIL / NATURALGAS / GOLD, REAL 5m option prices (16 Dec 2026) — NOT VALIDATED
`trading/research/mcx_short_straddle_lab.py`. Data in data/mcx_options/<NAME>_<EXPIRY>; Angel serves only listed contracts, so this is Nov-Dec 2026 only.
- Setup: ATM monthly straddle, nearest expiry more than 2 days out. Entries 09:15-21:00, exits 15:00-23:00, stops none / 1.3x / 1.5x.
- Days with fills: crude 28, natgas 23, gold 18. Hand check (crude, 25 Nov, 13:00 -> 23:00) matches the engine.
- NATURALGAS: loses at EVERY entry/exit (0 of 147 cells positive in both halves), Rs -90..-600 per mini lot per day.
- CRUDEOIL:
  - Entry 11:00-14:00 -> exit 23:00 gives Rs +45..+88 per mini lot per day (big lot x10). 1st half only Rs +5..+21, 2nd half +71..+103, about 19 days. Worst day Rs -360..-1,057 per mini.
  - Entries after 16:00 lose (US session / EIA). 28 of 147 cells positive in both halves.
- GOLD: both legs traded in only 4 of 18 days (options illiquid), so it cannot be judged.
- Stops of 1.3x / 1.5x almost never fire (18 of about 1,950 trades). A monthly straddle's premium (crude ~650 pts, 9%) is large relative to one day's move, so the stop does not matter.
- Verdict: too few days. Crude midday -> 23:00 is the only region worth forward paper collection. Natgas: avoid.

### FAST CCI THRUST, MCX (user idea, 16 Dec 2026 night) — GOLD momentum = BEST MCX CANDIDATE SO FAR (paper)
`trading/research/cci_thrust_mcx_lab.py`.
- Rule: CCI crosses above +L with CCI <= -P within the previous N candles -> BUY; the mirror image -> SELL. User setting L90 / P80 / N3.
- Grid: L 80/90/100, P 60/80/100, N 2/3/5, MOM and FADE, 3 holds. 25 of 1,296 cells pass ALL rules, and every one is GOLDM MOM (5m/15m).
- GOLDM 15m MOM: 78% of cells positive in both halves (5m 57%). FADE loses everywhere, consistent with momentum.
- Crude and natgas: 0% of MOM cells pass (natgas 1h 4%). No edge.
- User rule on GOLDM 15m, hold 8 (2 h): 192 trades, ~Rs +880 per lot per trade, ~Rs 1.69L in 15 months. Every quarter positive combined (lowest +6.7k), 55% wins, worst trade Rs -35.7k.
  - The SELL side carries most of it (+1.30L vs BUY +39k).
  - Hold 2: 4 of 6 quarters positive. 5m hold 6: driven by 2026 Q1.
- Caveats: one instrument, 15 months with big gold trends, and selection after ~5,000 MCX cells tested that day.
- Paper tracked from 17 Dec (gold_cci_paper.py exit_rule THRUST2H). The live alert switched to this rule for all three commodities.
- SILVERM (added 16 Dec 2026). Data downloaded Sep 2025-Dec 2026; 5m and 15m agree. Cost 22 pts round trip, Rs 5 per pt.
  - 5m: 0% of grid cells positive in both halves. 15m: 27% MOM. Neither has an edge.
  - 1h MOM: 90% of cells positive in both halves, but only 1 of 486 passes ALL rules, because 1h gives fewer than 30 in-sample trades.
  - User rule, 1h, hold 2: 39 trades in 15 months, avg Rs +3.2k per lot, total Rs +1.25L, 62% wins, worst trade Rs -14k.
    - All 6 quarters positive, but 2026 Q2 alone is +71k. Without the best 3 trades the total is +57k.
    - SELL side +98k vs BUY +27k (same pattern as gold).
  - Verdict: promising but too few trades. Watch item only; not added to the live alert (silver is not in the alert loop).
- LONG straddle, every day, same data and grid (16 Dec 2026). REJECTED.
  - Crude and natgas: negative in every one of the 49 entry/exit cells.
    - Crude: Rs -100..-335 per mini lot per day.
    - Natgas: Rs -160..-680. Both short and long lose in natgas, so slippage and costs eat everything intraday.
  - Gold: too few days with fills to judge (0 of 49 cells positive in both halves).
  - The premium decays faster than one day's move can pay for it.
- NIFTY / BANKNIFTY, `cci_thrust_nifty_lab.py` (index 15m 2016-2026, morning candle skipped per the user). Result 16 Dec 2026:
  - 15m: 0% of cells positive in both halves.
  - 1h MOM: Nifty 44%, BankNifty 36% of cells positive in both halves. Skipping the morning candle HELPS here (15% / 6% without the skip). 9 of 1,296 cells pass.
  - User rule, 1h, hold 4:
    - Nifty: ~10 trades/yr, Rs ~5k per lot per yr, 5 of 11 years negative, and only the SELL side works.
    - BankNifty: ~10 trades/yr, Rs ~11k per lot per yr, 9 of 11 years positive but 2025 Rs -30k, and only the BUY side works.
  - Verdict: too small and too unstable. Not added.
- BTST (overnight) straddle, SHORT and LONG, `mcx_btst_straddle_lab.py` (17 Dec 2026). REJECTED.
  - Grid: evening entry 20:00-23:00/last candle -> next-day exit at the open..15:00. Hand-checked crude 19->20 Nov.
  - 0 of 30 cells positive in both halves, for every commodity, short and long.
  - Crude short: Rs -30..-250 per mini lot per night (overnight gaps hurt sellers). Crude long: Rs -217..+5.
  - Natgas long: Rs -330..-870. Gold: 14 nights, noisy.

## ETF "1% strategy" (17 Dec 2026), `etf_1pct_lab.py`: REJECTED
- Rule: buy a Rs 10k lot when the ETF closes >= 1 / 1.5 / 2% down; sell each lot at +1/2/3/5%. No stop loss.
- Data: 9 ETFs, 2011-18 vs 2019-26. Next-open fills, 0.05% per side.
- Return on peak capital vs buy & hold:
  - 2019-26: 0 of 108 cells beat buy & hold.
  - 2011-18: 13 of 84 cells beat it, and 12 of those are PSUBNKBEES, whose buy & hold was -3.5%.
- NIFTYBEES 1% / +1%: 2.2% / 6.7% CAGR on peak capital vs buy & hold 7.9% / 12.6%. Median hold 3 days; max hold 2 yrs.
- SILVERBEES / GOLDBEES / MON100: lots stuck in falls; silver ~0% CAGR.
- Booked profits look like regular income, but money sits idle and big rallies are missed.

## Nifty "falls then recovers" (user, 17 Dec 2026), `nifty_fall_recover_lab.py`: real but modest, NOT better than holding
- Rule: daily close >= X% below the N-day high -> buy next open; exit when the close regains that high, after H days, or at a stop. SELL-RIP is the mirror.
- Grid: 162 cells, IS 2010-19 / OOS 2020-26, 20 random seeds, 0.05% cost.
- BUY-DIP: 80% of cells positive in both periods; 10 cells beat >= 19/20 random seeds in both.
- SELL-RIP: 0% positive. Shorting rallies never works on Nifty.
- N5 X2.5 H10, no stop: 138 trades (8/yr), 59% win, ~Rs +3.9k per lot per trade, Rs 5.3L over 2010-26.
  - Worst trade Rs -1.07L, max DD Rs -1.9L, losing years 2010-12/2018/2022. In the market 29% of days.
- Buy & hold 1 lot over the same period: ~Rs 13.3L. The edge is "buy the dip in an up-trending index" (timing), not extra return.
- Verdict: useful only as WHEN to add to long-term NIFTYBEES/SIP money; not a standalone trading income strategy.

## User's NIFTYBEES ladder (17 Dec 2026), `niftybees_ladder_lab.py`: REJECTED
- Rule: Nifty falls 300 pts (as % of 25,700) -> buy 500 NIFTYBEES; each further 300-pt fall buys 500 more; sell all on an up-day, or on +300/+400/+600 from the last or average buy level.
- Fills at the next open, 0.05% per side.
- Sell on "+X from the LAST buy" or "next up day": about Rs 0 per yr (-5k..+6k), because the earlier, higher lots are sold at a loss.
- Best variant, "+400 from the AVERAGE buy level": Rs +10.5k / +22.8k per yr (2011-18 / 2019-26). But it needs up to 10-11 rungs (5,500 units ~ Rs 16L peak), and money is stuck up to 217 days.
  - That is ~1.4% per yr on the peak money vs NIFTYBEES buy & hold 7.9% / 12.6%.
- Looks like regular income (78-100% winning cycles) but money waits idle for falls. Same lesson as ETF 1% / ETF shop.

### CCI(20) +/-100 momentum cross + ORB / VWAP / EMA50 filters (17 Dec 2026, `cci_combo_lab.py`) - REJECTED
MCX 5m/15m Sep25-Dec26 (CRUDEOILM, GOLDM, NATGASMINI, SILVERM) + NIFTY 15m 2016-26; ORB = first 30 min; holds 5m 6/12, 15m 4/8.
- Filters cut losses a little but do not create an edge: avg OOS Rs/lot/trade NONE -133, ORB -80, ORB+EMA50 -59, VWAP -123;
  ORB alone (no CCI) worst (-223). Crude, natgas, NIFTY: 0% of cells positive in both halves with ANY filter (NIFTY ~-900/lot).
- 3/252 cells "pass", all SILVERM 15m (long AND short both positive -> silver's 2025-26 trend/volatility, not the filter).
  GOLDM 15m short with ORB ~+174 OOS but IS ~0. Watch only; nothing to the alert.

## Nifty BIAS test (17 Dec 2026), `oi_bias_lab.py`: OI Wall engine bias = coin flip
- The engine's bias (signals.bias_from) is just the sign of price vs yesterday's close; OI only changes the label.
  - At 09:30 it predicts the 09:30-15:30 move 51.5% of 2,644 days, avg +0.0 pts. Days with a >0.4% move by 09:30: 53%.
- EOD option chain -> next day, signal = top/bottom third of the past 250 days:
  - PCR, dPCR, max pain: ~50%, no edge.
  - NETWRITE (put OI added minus call OI added, +-3%, monthly expiries 2012-26):
    - Bullish side: next day up 57.8% / 60.4% vs base 53.4% / 54.0%; avg +7.8 / +24.2 pts vs +3.4 / +8.1.
    - Bearish side (call writing): coin flip (50%).
    - Weekly-expiry data 2024-26 (NSE oi_chg) did NOT confirm it (48-49%).
- Verdict: no usable direction bias. Put-writing is at most a weak bullish filter. Don't use the engine bias for direction.

### CCI(20) cross + DI direction + ADX rising (user rule, 18 Dec 2026, `cci_di_adx_lab.py`) - NOT VALIDATED
Long: CCI >+100 cross & +DI>-DI & ADX rising; short mirror. MCX 5m/15m/1h + NIFTY 15m; variants ADX up 1/3 bars, +ADX>=20.
- Filters do not improve CCI overall: share of cells positive in both halves CCI alone 25% vs +DI 23%, +ADX up 19-23%.
- Crude, natgas, NIFTY lose with every variant (NIFTY ~-900/lot). 5m loses everywhere.
- GOLDM 1h / 15m and SILVERM 15m / 1h positive in most variants incl. CCI alone (same trend-momentum effect as gold 1h Stoch RSI);
  GOLDM 1h 4-bar CCI+DI+ADXup1: Rs +663 / +1,592 per lot but only 83 / 29 trades. 4/260 cells pass, all SILVERM. Watch only.

## REJECTED: Morning 09:15 CCI cross + first-candle high break +0.2% → CE (18 Dec 2026)
- Lab: `trading/research/morning_cci_break_lab.py`, output in data/backtests/morning_cci_break/grid.csv.
- Test design:
  - NIFTY/BANKNIFTY 15m, 2016-2026, futures-cost proxy.
  - CCI(20) crosses +0/90/100 on the 09:15 bar, or is above 100, or no filter.
  - Buy-stop at high0×(1+0.1/0.2/0.3%) until 14:00. Exit EOD, or stop at the 09:15 low. The PE mirror was tested too.
- NIFTY CE, CROSS100, 0.2%, EOD:
  - 21 trades/yr, 52% win, +3.9 pts/trade, about Rs 5.5k/yr per lot, max DD −97k.
  - In-sample −1.9 pts, out-of-sample +17.
- Random-entry baseline: the breakout entry beat the 20-seed baseline on the same days in 0-2 of 20 seeds in almost every cell. So the high break adds NO timing edge.
- The CCI filter alone is not consistent either: NIFTY CROSS0 IS +18 / OOS −0.7, while BANKNIFTY CROSS0 is positive but random entry does better.
- A CE would capture only ~0.5 of the points and pay theta, so it is worse than these numbers.

### Natgas "fast rally then profit booking" (18 Dec 2026, `natgas_rally_profitbook_lab.py`) - REJECTED
Daily NATURALGAS 2015-26, next-open fills, 0.1% cost. 5-day return in top 10% (past-only threshold) -> short: t vs drift
-0.2..2.2, mixed sign by half. + first down day >=2%: short +0.24 / -0.54% (1d), +1.41 / -0.18% (5d); long bounce opposite.
+ crude & gold up same day (17 Dec picture): only 11 / 18 cases, sign flips. No stable edge.
17 Dec 15m replay: CCI<-100 + -DI>+DI + ADX rising fired 4 times; 3 small losers (11:45, 13:00, 13:30), 1 winner at 17:15
(~+9.5 pts, Rs ~2,400/NATGASMINI lot); the ADX>=20 version missed the winner (ADX 15 at the cross).
- **Correction, same day:** the 20-seed random baseline used above had look-ahead. It drew entry bars from the whole morning of days where a breakout was already known to happen.
  - Fair baselines were added: random entry only at or after the breakout bar, and a plain 09:30-open entry on all CCI days.
  - The breakout entry beats the 09:30-open entry by a lot (the 09:30 entry loses) and beats random-after-break slightly.
- **Add-on: +DI > −DI and ADX > 25** (user, 18 Dec), checked either on the 09:15 bar or on the bar before entry. It does NOT rescue the rule.
  - NIFTY CROSS100 + DMI: Rs 1.6-1.8k/yr, IS negative.
  - NIFTY CROSS0 + DMI at entry, ADX 25: +13 pts, IS +14 / OOS +10.5, Rs 10.9k/yr, DD −44k. But ADX 20 and 30 are weak (OOS +3.5 / −8.6), so this is a single peak.
  - BANKNIFTY: DMI lowers profit compared with no DMI.
- The only robust cell is BANKNIFTY CE, CCI crossing above 0 on the 09:15 bar, then a high break of 0.1-0.3%, without DMI.
  - Positive in both halves (+49 / +70 pts). CROSS90 is also positive. Rs 31k/yr per lot on futures, DD −81k.
  - It was not pre-registered, so treat it as paper-only.
- 18 Dec 2026 refresh (msgs 768-800, read-only): public calls 14-18 Dec graded on Angel 15m from the next bar after the post:
  BLS "on radar" 17 Dec pre-open (post later EDITED) +14.9% by 18 Dec; BSE "3950 good for accumulation" 17 Dec 12:56 +9.3%;
  BAJAJHCARE breakout 16 Dec (T1 450 hit, high +13.7%); WELSPUNLIV "above 295" not triggered yet; URBANCO 18 Dec +0.7%.
  Strong week (NIFTY rallied 17-18 Dec), no SL on BLS/BSE; adds 5 calls to the 30 — still too few to change the verdict.

## CCI + OBV breakout swing, Nifty 500 daily (18 Dec 2026): small real edge that does NOT beat Portfolio B, so not added
- Lab: `trading/research/cci_obv_breakout_lab.py`; output in data/backtests/cci_obv_breakout/.
- Test design:
  - CCI(20) crosses above 0/100/150, combined with OBV above its prior 20/50/120-day high: same day, within 3 days, or with a 20-day price breakout. Close must be above the 50-DMA.
  - Next-open fills, 0.3% cost. Two exits: a 20-EMA trail (max 40 days) or a 50-DMA exit (max 120 days).
  - Random baseline: 20 seeds of uptrend days.
- Best cell, CCI150 + OBV120 same day, 50-DMA exit:
  - 8,360 trades, 36% win, +4.04% per trade, PF ~2.0.
  - In-sample 3.99% / out-of-sample 4.08%. Beats the random baseline (3.25% / 2.82%) in 20 of 20 seeds in both halves.
  - Most CCI100/150 cells also beat random, so the edge is robust but only about +1% per trade over random.
- Portfolio B on the same engine: 487 trades, 47% win, +7.65% per trade (IS 5.85% / OOS 8.76%), OOS PF 2.94, 0.172%/day vs 0.12%/day.
- CCI+OBV fires about 900 signals/yr vs 45/yr for B. Verdict: B is better per trade and per day of capital.
- Hand check: INDHOTEL entry 19 May 2021 at 121.4, exit 11 Aug at 142.85 after the 50-DMA break → +17.37%. Matches.
- **F&O stocks only** (`cci_obv_breakout_lab.py --fno`, today's 216 F&O names):
  - CCI150+OBV120 same day, 50-DMA exit: +3.92% per trade (IS 3.82 / OOS 3.99). Random baseline: 3.31 / 2.69.
  - Portfolio B on F&O names: +9.45% per trade (OOS 11.48, 202 trades). Same verdict: B is far better.
- **Index swing** (`cci_obv_index_lab.py`, NIFTYBEES/BANKBEES as volume proxies, 2010-2026): no variant beats buy & hold.
  - Best Nifty: CCI150, 50-DMA exit, 7.6% CAGR vs buy & hold 10.9%. Best BankNifty: CCI100, 50-DMA exit, 10.5% vs 11.6%.
  - Adding OBV makes it worse. REJECTED.
- **CCI+OBV + news** (`cci_obv_news_lab.py`). Headline news only exists from Dec 2026, so proxies were used.
  - Good results-reaction day within 10 sessions: slightly WORSE (3.66% vs 4.04%).
  - Promoter market buy ≥ Rs 0.1 cr filed within 90 days (SEBI PIT, to Apr 2026): 549 trades, +7.75% per trade (IS 7.20 / OOS 8.67), 0.21%/day.
  - Ablation (`cci_obv_prom_ablation.py`): random uptrend days that also had a promoter buy give IS 4.81 / OOS 6.71. The rule beats them 20/20 and 19/20, but the OOS margin is thin (max seed 8.93).
  - Year by year it is lumpy: 2018, 2019, 2025 and 2026 were negative, and 2020 had 123 trades at +18.6%.
  - It ties Portfolio B (7.65%) rather than beating it. Not pre-registered. Verdict: candidate for a silent paper log only, NOT a new signal.

### CCI multi-timeframe confirmation (18 Dec 2026, `cci_mtf_lab.py`) - REJECTED
5m CCI +/-100 cross confirmed by last completed 1h CCI (>100 / >0 / just crossed); 15m confirmed by 2h. MCX + NIFTY.
Win rate does NOT rise: e.g. GOLDM 15m OOS win 48% (none) vs 47% (2h>100) vs 25% (2h just crossed); NIFTY 30-39% everywhere.
"Just crossed" leaves 26-126 trades. Share both-halves positive 17% (none) / 19% / 14% / 31% (tiny n). 3/144 pass, SILVERM only.
- Bhavesh 17 Dec calls: BLS had 20x volume on 16 Dec (news agent score 0); BSE was a -2% dip buy in an uptrend (score -2).
  Neither would have come from the news agent. News+technical combo alert started (`news_tech_combo.py`, task NewsTechCombo 10:02, paper).

### NEWS+ + CCI, buy 09:20 sell 09:30 (user idea 18 Dec 2026, `news_cci_920_lab.py`) - REJECTED
A) Real news-agent days 9-18 Dec (Angel 5m, 0.10% cost): NEWS+ -0.084%/trade (n 168, win 42%) = same as all stock-days
-0.079%; +CCI>100 -0.141% (n 70); NEWS- +0.12% (n 46). B) 50 stocks 5m Jun25-Dec26, gap>=+2% news proxy (& CCI>100):
gross +0.05/+0.06% per 10 min, net -0.05/-0.04% both halves; CCI adds nothing. 10 minutes is too short to beat costs.

### 09:15 CCI cross -> buy 09:20, exit at Rs 1,000 profit or 10:00 (user idea 18 Dec 2026, `cci_915_target_lab.py`) - REJECTED
50 stocks 5m Jun25-Dec26 + NEWS 5m Dec 2026; Rs1L (1% target) / Rs2L (0.5%); no stop | stop 9:15 low; exit 10:00 | 15:15; 0.10% cost.
Rs1L/10:00, CCI cross: target hit only 10% / 14%, avg -Rs98 / -Rs78 per trade (ALL days -116 / -84). Rs2L 0.5%: hit 33-42%,
avg -Rs148..-189. Every cell negative incl. 15:15 and with stop. CCI only trims the loss vs all days (~Rs20-30/trade).
