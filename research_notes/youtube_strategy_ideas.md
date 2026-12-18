# Indian-trader strategy ideas NOT yet tested (Dec 2026)

Search note: web results were mostly broker blogs and TradingView scripts. No YouTube video URLs were found, and the Power of Stocks rules could not be located, so it is not listed. Sources below are the pages the rules came from. "(proposed)" marks parameters I chose because the source was vague. Overlap with validated-strategies.md is flagged on each item.

## 1. Camarilla H3/L3 intraday fade
- Source: Amol Kadam Camarilla script, https://br.tradingview.com/script/0GLNUqXO-Amol-Kadam/ ; Barchart, https://www.barchart.com/education/technical-indicators/camarilla_pivots
- Market / TF: NIFTY spot, 5m (confirm on 15m)
- Levels from prior day H/L/C: H3 = C + (H-L)x1.1/4, L3 = C - (H-L)x1.1/4; H4 = C + (H-L)x1.1/2, L4 = C - (H-L)x1.1/2
- Entry: short on a 5m close back below H3 after touching it; long on a 5m close back above L3. Setups valid 09:15-11:30 only; one trade per day.
- Stop: beyond H4 (short) / L4 (long). Target: 0.5% (source). Time exit 15:15 (proposed).
- Data: yes (NIFTY 5m 2024-26, daily 2010+ for levels)
- Testable: YES
- Overlap: pivot family (pivots and Fibonacci pivots already rejected). Test as a distinct level set.

## 2. Narrow CPR breakout
- Source: Groww CPR guide, https://groww.in/blog/central-pivot-range ; Lemonn, https://lemonn.co.in/blog/technical-analysis/central-pivot-range-cpr/ ; TradingView "Simple CPR for intraday index trading", https://www.tradingview.com/script/ZxHfZ6f5-Simple-CPR-for-intraday-index-trading/
- Market / TF: NIFTY, daily (levels for next session) and 5m
- Levels from prior session: PP = (H+L+C)/3, BC = (H+L)/2, TC = 2xPP - BC. Width = |TC-BC| / PP.
- Narrow day: width < 0.2% of price (proposed; sources give no number).
- Entry: first close above TC = long; first close below BC = short. Stop at the opposite CPR edge. Target 2R (proposed). Exit at close.
- Data: yes (NIFTY daily 2010+; NIFTY 5m 2024-26)
- Testable: YES
- Note: sources say narrow CPR does not indicate direction, so test both sides against a random-side baseline.

## 3. RSI divergence (5m / 15m)
- Source: AlgoTest, https://algotest.in/blog/rsi-divergence.md (Nifty example) ; Sahi, https://www.sahi.com/blogs/rsi-scalping-strategy-using-divergence-and-momentum-on-lower-timeframes ; Upstox, https://upstox.com/?p=22446
- Rules: RSI(14). Bullish divergence = price lower low while RSI higher low; first RSI low below 30. Entry on RSI crossing above 30 or a close above the divergence swing high. Stop below the divergence swing low. Target: prior swing high or 1.5R (Sahi). Bearish mirror uses 70.
- Data: yes (NIFTY 5m 2024-26; Nifty 50 5m Jun 2025-Dec 2026; Nifty 500 daily 2015-26)
- Testable: YES
- Overlap: oscillator sweep (66 variants, 0 pass) and RSI-2 rejected; divergence itself was not tested.

## 4. Weekly-expiry previous-day high/low fade
- Source: Groww expiry-day blog, https://groww.in/blog/expiry-day-trading (PDH/PDL as reversal zones)
- Market / TF: NIFTY spot, 5m, on the weekly NIFTY expiry day (verify weekday; Tuesday from Sep 2025)
- Rules: between 09:15 and 10:00, a 5m candle trades through PDH (short) or PDL (long) and closes back inside. Enter next 5m open. Stop 0.3% beyond the level (proposed). Target: the opposite PD level or 0.5% (proposed). Exit 15:15.
- Data: NIFTY 5m 2024-26 and daily for PDH/PDL; needs an expiry-date list (build from NSE calendar; not confirmed in repo).
- Testable: YES, once the expiry list is built
- Overlap: spot-level test. Expiry-day option selling is already modelled; this does not use options.

## 5. Monthly sector rotation (tilt)
- Source: sensexiq, https://sensexiq.vercel.app/learn/sector-rotation-india ; IJDKP 2025 paper, https://aircconline.com/ijdkp/V15N2/15225ijdkp05.pdf
- Rules: at each month-end, rank 11 NSE sectoral indices by 3-month return minus Nifty 50 3-month return. Weight top 3 at 1.5x, bottom 3 at 0.5x, others 1.0x. Source claims about 14% vs 12% CAGR since 2010 (unverified).
- Data: NOT as stated. Sector indices are not in the repo. Testable only after building a stock-to-sector map for Nifty 500.
- Testable: NO (as is)
- Overlap: heavy overlap with MOM 12-1, already in live paper.

## 6. BTST (buy 14:45-15:15, sell next morning)
- Source: AlgoTest BTST guide, https://algotest.in/blog/btst-trading/ ; Jainam, https://www.jainam.in/blog/btst-trading/
- Market / TF: Nifty 50 stocks, 15:15 snapshot and next-morning 5m
- Rules: at 15:15, stock up at least 1% on the day (proposed) and close in top 20% of day range (proposed). Buy at 15:15 snapshot. Sell at 09:45 next day; stop -1.5% from entry checked on 5m bars (proposed).
- Data: Nifty 50 5m covers only ~18 months (~380 nights). Nifty 500 daily gives a close-to-next-open proxy.
- Testable: YES (Nifty 50 5m short history; N500 daily proxy)
- Overlap: 15:15 entry and overnight drift were already measured for Portfolio B. Test only this filter variant.

## 7. 52-week-high breakout with volume, retest entry
- Source: Upstox 52-week playbook, https://upstox.com/learning-center/intraday-trading/the-52-week-high-and-low-playbook/article-1680/ ; TradingView swing setup, https://in.tradingview.com/chart/INFY/H5uirPs2-Swing-Positional-Trading-and-Stock-Options-Setup-High-Beta
- Rules: close above prior 252-day high on volume at least 2x the 20-day average. Wait up to 5 sessions for a pullback whose close stays above the breakout level; enter next open. Stop: close below 20-EMA (proposed alt: breakout level - 2 ATR). Exit on close below 20-EMA or after 40 sessions.
- Data: yes (Nifty 500 daily 2015-26)
- Testable: YES
- Overlap: close to Darvas box (52w-high top, tested) and monthly breakouts. Test the retest-entry version.

## 8. Gap-day 10:00 range breakout
- Source: one TradingView idea from the expiry-day search results (exact URL not confirmed): "after a big gap, mark the high and low until 10 o'clock and trade the breakout."
- Market / TF: NIFTY spot 5m, and Nifty 50 stocks 5m
- Rules: gap of at least 1% vs prior close (proposed). Range = high/low of 09:15-10:00. Enter on 5m close beyond the range in the gap direction after 10:00. Stop: opposite range edge. Target 2R or 15:15 exit.
- Data: yes (NIFTY 5m 2024-26; Nifty 50 5m Jun 2025-Dec 2026)
- Testable: YES, but few gap days
- Overlap: strong. NIFTY ORB and Nifty 50 15m ORB were rejected. Only the gap-conditioned subset is new.

## Summary
- Testable now: 1, 2, 3, 6, 7, 8 (4 after building the expiry list). 5 needs a sector map (not in repo).
- Most promising on the research bar: 2 (CPR, both sides tested) and 3 (RSI divergence, not yet tested).
- Expect the same result as the rejected list for anything that is only a level, oscillator, or ORB variant. Run each against a random-side baseline and H1/H2 halves before believing it.
