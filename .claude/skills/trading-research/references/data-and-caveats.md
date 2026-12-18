# Data sources, known problems, cost model

## Sources (Angel One SmartAPI via `_create_api_client()` with .env credentials)

| Data | Token / method | Coverage | Notes |
|---|---|---|---|
| NIFTY / BANKNIFTY / INDIA VIX daily | NSE 99926000 / 99926009 / 99926017, ONE_DAY, ≤1500-day chunks | 2010-2026 | Index volume is 0 → VWAP on index = time-weighted; no OBV/EFI/VP on indices |
| Nifty 50 stocks daily | NSE `<SYM>-EQ` tokens from scrip_master.json | 2015-2026 | Today's constituents → survivorship bias |
| MCX CRUDEOILM / GOLDM 15m | current front-month token | Sep 2025-Dec 2026 | Angel returns a CONTINUOUS front-month series under the current token; expired contract tokens are not available |
| Index intraday 5m | `data/2026_mar_nov_intraday`, `data/aug_oct_intraday` | Mar-Nov 2026, Aug-Oct 2024 | no volume |
| Option chain | `market/v1/quote` FULL mode (≤50 tokens/call): LTP, OI, volume, buy/sell qty, 5-level depth | live only | optionGreek endpoint often returns "No Data"; compute IV yourself; no history |

Rate limits: getCandleData returns 403/"exceeding access rate" under load — sleep ≥0.5 s between calls,
retry with backoff, and report symbols whose refresh failed (stale data must never be silent).
Each script login creates a new session; a running trader may need re-auth afterwards.

## Known data problems

- **Unadjusted corporate actions**: Angel had already adjusted most splits/bonuses, but TECHM's
  1:1 bonus on 2026-11-30 was raw. `efi_obv_vp_strategy.load_stock()` auto-adjusts gaps that match
  standard ratios (1/2, 1/3, 1/4, 1/5, 1/10, 2/3); scan for |overnight gap| > 30% after any download.
- **NIFTY feed holes**: 2013-06/08 (~27 days), 2014-10, 2017-09 — engines force-flat before a hole.
- **Evening-only MCX sessions** (holidays): no 09:00-14:00 range → ORB/sweep skip those days.
- **Daily bars hide intraday order**: if a bar touches both stop and target, assume the stop and
  also report the optimistic bound when it matters.
- **Small samples**: MCX has ~326 sessions; the EMA trend strategy has 30 trades in 16 years.
- **Survivorship**: stock results flatter both strategies and the buy-and-hold benchmark.

## Cost model

| Segment | Cost used |
|---|---|
| NIFTY futures / ETF swing | 0.05% round trip; futures carry (~5.5%/yr) treated as offset by interest on idle cash (CARRY_ANNUAL = 0) |
| NIFTY / BANKNIFTY intraday futures | slippage 1 / 3 pts per side + ₹60 + STT 0.02% sell side (≈₹500-570 per trade) |
| MCX | slippage 1 pt (crude) / 5 pts (gold) per side + ₹60 / ₹80 + CTT 0.01% sell side; P&L = pts × 10 for both (CRUDEOILM 10 bbl; GOLDM quoted per 10 g, 100 g lot) |
| Stocks delivery swing | 0.30% round trip |
| Stocks intraday | 0.10% round trip + 0.05% entry slippage |

Lot sizes: NIFTY 65, BANKNIFTY 30, SENSEX 20. One NIFTY lot ≈ ₹16.7L notional (Dec 2026);
margin roughly ₹2-2.5L but drawdowns reached ₹1.7L per lot, so plan ~₹5L per lot.
