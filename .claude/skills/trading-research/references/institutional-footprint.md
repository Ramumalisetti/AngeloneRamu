# Institutional footprint

Institutions (mutual funds, FIIs, insurers, prop desks) trade size they cannot hide. Buying ₹500 crore of
a stock takes days and leaves traces: unusual volume, closes near the day's high despite selling, quiet
pullbacks, open-interest build-ups, delivery spikes and block deals. "Footprint" analysis reads those
traces to trade alongside them.

## Contents
1. Price + volume footprints (tested)
2. Derivatives footprints (OI / option chain)
3. Disclosure footprints (delivery %, bulk/block deals, FII/DII)
4. What the tests showed
5. How to extend

## 1. Price + volume footprints

All computed on daily bars; `vol50` = 50-day average volume, `clv` = close location in the day's range
((close − low) / (high − low), 1 = closed at the high).

| Signal | Rule used in `institutional_footprint_lab.py` | Idea |
|---|---|---|
| Accumulation day | volume ≥ 2× vol50, up ≥ 1%, clv ≥ 0.75, close > 50-DMA | aggressive buying that held into the close |
| Pocket pivot | up day with volume above every down-day volume of the prior 10 days, above 10-EMA and 50-DMA | quiet accumulation inside a base |
| Absorption | volume ≥ 2× vol50 on a down day closing in the upper half, within 3% of a rising 50-DMA | a large buyer soaking up selling |
| Volume dry-up pullback | within 15 days of an accumulation day, pullback to 20-EMA on volume ≤ 0.6× vol50, close above it | no institutional selling on the dip |
| A/D count | (up days on rising, above-average volume) − (down days likewise) over 25 sessions crosses +5 | net demand (IBD-style) |
| OBV accumulation | OBV not near its 20-day low while price is | volume flowing in while price weakens |
| EFI (Elder Force Index) | EMA of (price change × volume); cross above 0 | selling pressure exhausted |
| Volume Profile | HVN / value area = where most volume traded; LVN = thin areas price moves through fast | institutional cost zones |

## 2. Derivatives footprints

From the option chain / futures OI (`option_chain_snapshot.py`):
- **OI build-up types** (price vs OI change): long build-up (↑price ↑OI), short build-up (↓price ↑OI),
  short covering (↑price ↓OI), long unwinding (↓price ↓OI).
- **Option walls**: largest call OI above price = resistance, largest put OI below price = support
  (only count walls on the correct side of price).
- **PCR** (put/call OI and volume), **max pain**, ATM straddle → market-implied move, IV skew.
- **Order flow**: total buy vs sell quantity per side, near-ATM depth imbalance.

Angel One provides no option-chain history, so none of this is backtestable yet. The snapshot tool
saves each run to `data/option_chain/`; once months of daily snapshots exist, test OI rules with the
same protocol (and consider ML there — flow data is where ML usually adds value).

## 3. Disclosure footprints (not yet in the repo)

- **Delivery %** (NSE bhavcopy): high delivery on an up day = buyers taking stock home.
- **Bulk / block deals** (NSE daily lists): named institutional buyers and sellers.
- **FII / DII cash and F&O participant data**: market-wide flow and positioning.
These need NSE downloads; check the site's terms and rate limits, and treat scraped data as untrusted.

## 4. What the tests showed (Nifty 50, 2015-2026, same exits for all, 0.3% costs)

Exits: stop = 3-day low − 0.5 ATR, trail = close below 20-EMA, max 40 sessions.
Baseline: random entries above the 50-DMA, 20 seeds (avg/trade range 0.36-0.92% in 2015-20,
0.06-0.44% in 2021-26).

| Signal | 2015-20 avg/trade, PF | 2021-26 avg/trade, PF | Verdict |
|---|---|---|---|
| **Accumulation day** | **1.44%, 1.65** | **0.75%, 1.32** | **Beats all 20 random seeds in both periods** |
| Pocket pivot | 0.95%, 1.49 | 0.42%, 1.21 | Beat random only in 2015-20 |
| A/D count ≥ +5 | 0.68%, 1.28 | 0.42%, 1.19 | Inside random range |
| Volume dry-up pullback | 0.70%, 1.48 | −0.03%, 0.98 | Failed out-of-sample |
| Absorption | −0.06%, 0.96 | 0.14%, 1.13 | No edge (few trades) |

Accumulation-day robustness: 25 of 36 threshold variants beat random in both periods, and every
variant at 2.5× and 3× volume did — the edge grows with the volume multiple (3× volume, clv ≥ 0.9:
+1.34%/trade in 2021-26). Win rate is low (~37-42%): it is a trend-following entry where a few large
winners carry it. Weak years: 2015, 2022, 2024.

Related results elsewhere: OBV accumulation and EFI turning up improved the lower-band setup
(PF 1.15 → 1.41 out-of-sample); Volume Profile value-area and LVN entry filters did not survive
out-of-sample in their tested form.

### Cluster entries and looser exits (`accumulation_cluster_lab.py`, inspired by PNB 2026)

Avg % per trade (2015-20 / 2021-26) and edge over the 20-seed random baseline WITH THE SAME EXIT:

| Entry \ Exit | EMA20 (current) | DMA50 | 3-ATR chandelier |
|---|---|---|---|
| SINGLE | 1.44 / 0.75 (+0.85 / +0.53) | 4.11 / 1.94 (+1.63 / +0.78) | 4.02 / 1.92 (+0.92 / +0.49) |
| CLUSTER 2-in-10 | 1.43 / 1.14 (+0.84 / +0.92) | **5.35 / 2.27 (+2.87 / +1.11)** | 5.75 / 2.30 (+2.65 / +0.87) |
| CLUSTER 3-in-15 | 2.57 / 1.17 | 6.46 / 1.04 (fails 2021-26) | 4.76 / 2.54 |

- Looser exits beat the 20-EMA on return per day held in both periods and catch ~50% more ≥15% winners.
- CLUSTER 2-in-10 + DMA50 is the most consistent: beats all random seeds both periods, win 46-47%,
  median −0.4/−0.7% (vs −1.6% single+EMA20), ~25 trades/yr on Nifty 50, avg hold ~40 days.
- CLUSTER 3-in-15 has only ~54 trades per period — too noisy.
- Caveats: hypothesis came from one stock; 9 combinations tested; 2022 negative for every variant.

### Nifty 500 multibagger study (`multibagger_study.py`, data/stock_daily_n500, 2015-2026)

Survivorship bias is LARGE (today's Nifty 500 list). PATANJALI 2020 (200x, relisting) excluded in checks.
- 2x stocks per year swing with the market: 49 (2017), 0 (2018), 73 (2021), 79 (2023), 5-6 (2025-26).
- Start-of-year traits of 2x stocks (lift vs all): ≥3 accumulation days in 60d 2.0x, RS vs NIFTY 6m > +20%
  1.9x, price < ₹200 1.8x, 6m return > 20% 1.7x; tight 60d base 0.2x (big winners were already volatile).
- A start-of-year screen failed 2016-20 and worked 2021-26 → not reliable.
- Cluster 2-in-10 + 50-DMA entered 91% of multibagger-years, median after a 29% head start, captured a
  median 41% vs the year's 146%.
- FIRST 52-week-high cross after 120 sessions without one, + 50-DMA exit: beats all 20 random seeds both
  periods (capped avg 4.26% / 4.64% vs random ≤3.13%); 71% of multibagger-years had one (median after 24%).
- Best: first 52w cross AND an accumulation cluster in the last 10 days: capped avg 4.29% / 7.33%, win
  46-48%, median −1.4%, PF 2.04 / 2.95, ~31-50 trades/yr on Nifty 500. One combination added after seeing
  the components, so treat as promising until paper results confirm.

## 5. How to extend

Add a footprint signal as a boolean column in `prepare()` of `institutional_footprint_lab.py`, keep
the shared exits so only the entry is compared, run against the 20-seed baseline, then a threshold
grid. Combine with a trend filter rather than trading footprints against a falling 50-DMA.
