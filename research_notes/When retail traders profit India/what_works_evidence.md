# What works for retail traders and investors (with emphasis on India): evidence-backed approaches vs approaches that fail after costs

Research cutoff: December 2026. Some primary PDFs (S&P SPIVA, the NSE momentum whitepaper) blocked automated fetching (403 errors or timeouts), so a few figures come from search-engine extracts of those documents or from secondary reporting. Each such figure is flagged.

## 1. Day-trading profitability (global and India)

### Takeaway
Across Taiwan, Brazil and India, more than 90% of active day/derivatives traders lose money after costs. Under 1% earn persistent, reliable profits, and losers mostly keep trading instead of learning. This matches the reader's own result that intraday indicator rules lose after costs.

### Cited Findings
- Brazil (Chague, De-Losso & Giovannetti, "Day Trading for a Living?", 2019/2020): the sample was everyone who began day trading Brazilian equity futures in 2013-2015. Among those who persisted for more than 300 days, 97% lost money. Only 1.1% earned more than the Brazilian minimum wage, and 0.5% earned more than a bank teller's starting salary. There was no evidence that traders improved with practice. — [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3423101); [EconPapers](https://econpapers.repec.org/paper/spawpaper/2019wpecon47.htm)
- Brazil follow-up (Chague & Giovannetti, Brazilian Review of Finance, 2025): active day traders jumped to about 100,000 per day during COVID. The authors conclude that day trading is systematically unfavourable for individuals and works as a wealth transfer to financial institutions. — [FGV RBFin](https://periodicos.fgv.br/rbfin/article/view/94291)
- Taiwan (Barber, Lee, Liu & Odean, 1992-2006 data): most day traders lose money. Only the top ~4,000 traders by prior-year profit (<1% of all day traders) go on to earn reliably positive returns. — [Barber et al., "The cross-section of speculator skill" (Haas)](https://faculty.haas.berkeley.edu/odean/papers/day%20traders/Day%20Trading%20Skill%20110523.pdf); [J. Financial Markets 2014, EconPapers](https://econpapers.repec.org/RePEc:eee:finmar:v:18:y:2014:i:c:p:1-24)
- Taiwan, learning ("Learning, Fast or Slow", Review of Asset Pricing Studies 2020): experienced day traders (50+ prior days) who had lost money had a 95.3% probability of day trading again in the next 12 months, versus 96.4% for previously profitable traders. Rational learning does not explain this persistence. — [Barber et al. working paper (Haas)](https://faculty.haas.berkeley.edu/odean/papers/day%20traders/day%20trading%20and%20learning%20110217.pdf); [IDEAS/RAPS 2020](https://ideas.repec.org/a/oup/rasset/v10y2020i1p61-93..html)
- India, intraday equity cash (SEBI study, July 2024, FY2022-23):
  - 71% of individual intraday traders made a net loss. The figure rises to 80% for traders with more than 500 trades a year and is 76% for traders under 30.
  - Loss-makers paid trading costs equal to an extra 57% of their trading losses. Profit-makers paid 19% of their profits in costs.
  - Intraday traders at the top 10 brokers grew from 1.5 million (FY19) to 6.9 million (FY23).
  — [Business Standard](https://www.business-standard.com/markets/news/7-in-10-intraday-traders-in-equity-cash-suffered-losses-in-fy23-sebi-study-124072400975_1.html); [ThePrint](https://theprint.in/economy/71-of-intraday-traders-incur-losses-finds-sebi-report-impact-higher-among-young-small-traders/2192598)
- India, equity F&O (SEBI, Sept 2024, FY22-FY24):
  - 93% of 1.13 crore individual traders lost money. Aggregate net loss was about Rs 1.81 lakh crore including costs, an average of about Rs 2 lakh per person.
  - More than 75% of loss-makers kept trading after consecutive loss years.
  - More than 75% of FY24 traders declared income below Rs 5 lakh.
  — [SEBI press release](https://www.sebi.gov.in/media-and-notifications/press-releases/sep-2024/updated-sebi-study-reveals-93-of-individual-traders-incurred-losses-in-equity-fando-between-fy22-and-fy24-aggregate-losses-exceed-1-8-lakh-crores-over-three-years_86906.html)
- India, F&O in FY25 (SEBI, July 2025):
  - About 91% of individual equity-derivative traders had net losses.
  - Net losses were Rs 1,05,603 crore, up 41% from Rs 74,812 crore in FY24.
  - Share of loss-makers by year: 90.2% (FY22), 91.7% (FY23), 91.1% (FY24), 91% (FY25).
  - Unique individual traders fell from 61.4 lakh in Q1 FY25 to 42.7 lakh in Q4 FY25 after SEBI's curbs.
  — [SEBI document](https://www.sebi.gov.in/sebi_data/attachdocs/jul-2025/1751900271726.pdf); [Business Standard](https://www.business-standard.com/markets/news/net-losses-of-traders-in-fo-widens-in-fy25-sebi-study-125070701221_1.html); [Moneylife](https://moneylife.in/article/91-percentage-of-retail-traders-lost-money-in-derivatives-losses-in-fo-surged-41-percentage-to-rs105-lakh-crore-in-fy25-sebi-study/77613.html)

### Inferences
- The consistent result across three countries and several decades is that about 90-97% lose and fewer than 1-3% profit persistently. The reader's finding that intraday indicator rules lose after costs is the normal outcome, not a calibration problem.
- Costs (brokerage, STT, slippage) cost loss-makers an extra ~57% on top of their trading losses (SEBI). Any strategy with high turnover and a small edge per trade starts heavily handicapped.
- The SEBI F&O studies count option sellers and buyers together. The headline 91-93% does not say whether systematic index option selling loses. That question is in Section 4.

### Gaps
- The exact definition behind a "97%" figure in one Barber et al. draft could not be verified from snippets. Use the "<1% reliably profitable" figure instead.
- SEBI's breakdown of F&O losses by option buyers vs sellers was not extracted here. The full SEBI PDFs may contain it.

## 2. Technical analysis / indicator rules after costs and data-snooping corrections

### Takeaway
Early studies often found that technical rules were profitable. Once data snooping (testing thousands of rules) and realistic costs are accounted for, the apparent edge largely disappears, especially after the 1980s-90s.

### Cited Findings
- Park & Irwin review (Journal of Economic Surveys, 2007): of 95 modern studies, 56 found positive results for technical trading, 20 negative and 19 mixed. Most studies suffer from data snooping, ex-post selection of rules, and poor handling of risk and transaction costs. — [IDEAS](https://ideas.repec.org/a/bla/jecsur/v21y2007i4p786-826.html); [working-paper version](https://ageconsearch.umn.edu/record/37487/files/AgMAS04_04.pdf)
- Bajgrowicz & Scaillet (Journal of Financial Economics, 2012): the authors tested the 7,846 rules from Sullivan-Timmermann-White (1999) on daily DJIA data from 1897 to 2011, using false-discovery-rate control.
  - An investor could never have selected the future best-performing rules ex ante.
  - Even in-sample, performance is completely offset by low transaction costs.
  - The CFA digest notes that rules before 1962 might have paid only if costs were below roughly 16-70 bps.
  — [EconPapers JFE](https://econpapers.repec.org/RePEc:eee:jfinec:v:106:y:2012:i:3:p:473-491); [CFA Institute digest](https://rpc.cfainstitute.org/research/cfa-digest/2013/02/technical-trading-revisited-false-discoveries-persistence-tests-and-transaction-costs-digest)
- Publication decay (McLean & Pontiff, Journal of Finance, 2016): anomaly portfolio returns are 26% lower out-of-sample and 58% lower after publication. Jacobs & Müller (241 anomalies, 39 markets) find a reliable post-publication decline mainly in the US, of about 62-66%. — [McLean & Pontiff (Ivey PDF)](https://ivey.uwo.ca/media/3775549/pontiff.pdf); [Jacobs & Müller](https://www.wiwi.hu-berlin.de/en/Professorships/bwl/finance/seminars/papers-fin-acc-res-seminars/17s/jacobs.pdf)

### Inferences
- The reader's walk-forward / out-of-sample validation is the right defence. Bajgrowicz-Scaillet show that the best in-sample rule from a large search does not persist.
- Backtested edges should be haircut heavily, at least by roughly half, following McLean-Pontiff.

### Gaps
- No India-specific data-snooping-corrected study of intraday indicator rules was retrieved in this session.

## 3. Factor premia: momentum, value, low volatility, quality (India focus)

### Takeaway
In India, NSE factor indices since 2005 show momentum, low-volatility, quality and multifactor strategies beating the parent index by roughly 4-6 percentage points a year. These gains come with deep drawdowns (momentum fell about 68% in 2008) and multi-month to multi-year spells of underperformance. Momentum is also prone to sharp "crashes" after market rebounds.

### Cited Findings
- Momentum, Nifty200 Momentum 30:
  - NSE's 2026 momentum whitepaper reports 19.19% CAGR from April 2005 to 27 Feb 2026, versus 15.08% for the comparison parent index. This comes from a search-engine extract; the PDF timed out, and one summary labels the comparison as the Nifty 500 rather than the Nifty 200.
  - An older Value Research piece gives 19.9% a year since April 2005, versus 14.7% for the Nifty 200.
  — [NSE whitepaper 2026](https://www.niftyindices.com/docs/default-source/indices/nifty200-momentum-30/momentum-strategy-whitepaper_2026.pdf); [Value Research](https://www.valueresearchonline.com/stories/225617/two-thirds-momentum-index-changes-just-one-day/)
- Momentum drawdowns (NSE data analysed by a Substack author, Feb 2025): -67.9% in the 2008 GFC, -34.2% in the 2020 COVID crash, -14.8% in the 2022-23 correction. As of March 2025, the 5-year return was 154% vs 125% for the Nifty 50. — [Curious Investing Insights](https://curiousinvestinginsights.substack.com/p/momentum-or-mayhem-unpacking-the)
- Momentum recent weakness:
  - Value Research's factor-fund downturn review shows Nifty 200 Momentum 30 at -23.5% in its table (window not clear). — [Value Research](https://www.valueresearchonline.com/stories/224244/factor-funds-performance-review-market-downturn/)
  - Business Standard (Nov 2025) reported smart-beta funds underperforming the Nifty 50 over the prior year, with inflows slowing. — [Business Standard](https://www.business-standard.com/amp/markets/mutual-fund/smart-beta-funds-lose-traction-on-performance-slump-shows-data-125111001538_1.html)
  - An SBI Nifty200 Momentum 30 fund had a -14.22% drawdown from 28 Nov 2025 to 3 Apr 2026. — [Arthgyaan](https://arthgyaan.com/fund/sbi-nifty200-momentum-30-index-fund-direct-growth/153662)
- Momentum crashes, global (Daniel & Moskowitz, "Momentum Crashes", JFE 2016):
  - Momentum suffers infrequent, persistent strings of large losses in "panic" states, after market declines and when volatility is high. These crashes are partly forecastable.
  - In March-May 2009 the past-loser decile rose 163% while past winners rose only 8%. Similar crashes happened in July-August 1932.
  — [NBER w20439](https://www.nber.org/papers/w20439); [EconPapers](https://econpapers.repec.org/RePEc:eee:jfinec:v:122:y:2016:i:2:p:221-247); [Swedroe/ETF.com](https://www.etf.com/sections/index-investor-corner/swedroe-downside-momentum)
- Low volatility:
  - Nifty Alpha Low-Volatility 30 returned 19.0% CAGR (TRI) from 2005 to Sept 2020, versus 13.2% for the Nifty 100. — [NSE whitepaper 2020](https://www.niftyindices.com/docs/default-source/indices/nifty-alpha-low-volatility-30/nifty-alpha-low-volatility-30-whitepaper_2020.pdf)
  - Nifty100 Low Volatility 30's worst drawdown was -49.5% in 2008. — [NSE whitepaper 2018](https://archives.nseindia.com/content/indices/NIFTY100_Low_Vol30_White_paper_Jun2018.pdf)
- Quality and value (price returns 2009-2026, so dividends are excluded; secondary source):
  - Nifty200 Quality 30: 16.0% CAGR, -29.5% maximum drawdown.
  - Nifty500 Value 50: 15.2% CAGR, -66.2% maximum drawdown.
  — [smallcase blog](https://www.smallcase.com/blog/factor-investing-india-nifty-factor-indices/)
- Multifactor: Nifty500 Multifactor MQVLv 50 shows 21.11% CAGR since April 2005 (to Dec 2024; the column attribution is unclear in the extract). The whitepaper says the index had positive returns 97.9% of the time over rolling horizons. — [NSE whitepaper 2024](https://niftyindices.com/docs/default-source/indices/nifty500-multifactor-mqvlv-50/nifty500-multifactor-mqvlv-50-whitepaper_2024.pdf)

### Inferences
- The reader's monthly-rebalanced momentum portfolio and Nifty 500 swing portfolio sit in the best-documented category of retail-accessible edge: systematic factor tilts with low turnover. Even so, expect:
  - drawdowns of 35-70% in crises;
  - year-long periods of lagging the Nifty 50, as in 2025.
- Momentum can be combined with low volatility or quality (as in the multifactor indices) to soften drawdowns.
- NSE index figures are backtested before each index's launch date (Nifty200 Momentum 30 launched in 2020). The pre-launch history is simulated, so live results may be lower, in line with the McLean-Pontiff decay.

### Gaps
- No verified peak-to-trough figure was found for Nifty200 Momentum 30 from its Sept 2024 high into 2025.
- Recovery times (months to regain a peak) for the Indian factor indices were not found.
- No peer-reviewed Indian momentum-factor paper (e.g., the IIM-A Indian Fama-French factor library) was retrieved.

## 4. Volatility risk premium / option selling

### Takeaway
Systematic index put-writing has historically earned close to equity returns with about two-thirds of equity volatility and smaller maximum drawdowns. The return is compensation for crash risk, so losses cluster in crises. In India, Nifty option sellers earn a variance risk premium mostly as a reward for overnight risk. Independent evidence that Indian short straddles or condors make money after costs is thin and mixed.

### Cited Findings
- CBOE PutWrite (PUT), July 1986 to Aug 2023, vs the S&P 500:

  | Measure | PUT | S&P 500 |
  |---|---|---|
  | Annualised return | 9.40% | 9.91% |
  | Standard deviation | 10.26% | 15.38% |
  | Maximum drawdown | -32.66% | -50.96% |
  | Longest drawdown-to-recovery | 30 months | 66 months |

  — [Cboe insight](https://www.cboe.com/insights/posts/generating-income-and-managing-risk-cash-secured-put-writing-in-a-low-equity-return-environment)
- CBOE PUT factsheet (since Jan 2007):

  | Measure | PUT | S&P 500 TR |
  |---|---|---|
  | Annualised return | 6.7% | 10.7% |
  | Volatility | 10.9% | 15.5% |
  | Maximum drawdown | -32.7% | -50.9% |

  PUT's beta is 0.61. — [Cboe PUT factsheet](https://cdn.cboe.com/resources/indices/factsheet/CboeGlobalIndices_PUT-Index.pdf)
- Bondarenko (2006-2018): worst drawdown was -24.2% for weekly put-writing (WPUT), -32.7% for PUT and -50.9% for the S&P 500. The study attributes the higher risk-adjusted returns to the volatility risk premium. Note that this is Cboe-sponsored work. — [Cboe](https://www.cboe.com/insights/posts/white-paper-shows-volatility-risk-premium-facilitated-higher-risk-adjusted-returns-for-put-index)
- Neuberger Berman: independent asset-manager research on put-writing (older and promotional in part). — [NB](https://www.nb.com/documents/public/en-us/uncovering_the_equity_index_putwrite_strategy.pdf)
- India, Nifty options, 2017-2020 (emerging-market day/night study): short Nifty option strategies show positive, significant overnight returns and negative intraday returns. The variance risk premium earned by sellers is mainly a reward for overnight risk. The study also notes that implied volatility typically exceeds subsequent realised volatility. — [vLex abstract](https://law-journals-books.vlex.com/vid/the-asymmetry-in-day-1115554990)
- India, Nifty 50 straddles (University of Vaasa thesis): weekly short straddles produced fairly steady results while monthly ones were more volatile. Neither gave a risk-free return. India VIX had a weak role, and the sample was limited. — [Osuva/UWasa](https://osuva.uwasa.fi/handle/11111/19466)

### Inferences
- A weekly NIFTY iron condor fits the documented VRP edge. Being defined-risk, it caps the tail that hurt naked put-writing (PUT's -33%), but the wings cost part of the premium.
- The Indian evidence that the VRP sits overnight suggests that holding positions overnight, not intraday option selling, is where the premium is earned. This is consistent with intraday strategies failing.
- SEBI's late-2024/2025 F&O changes (fewer weekly expiries, larger contract sizes) reduced participation. Backtests run before these changes may not reflect current premium levels.

### Gaps
- No peer-reviewed, cost-inclusive long-history study of Nifty iron condors or short strangles was found.
- No figures for the BXM (buy-write) index were retrieved in this session.
- No India-specific numbers on worst losses (for example the March 2020 or June 2024 election-day gap) were found.

## 5. Calendar effects: turn-of-month (TOM)

### Takeaway
Several Indian studies find a statistically significant TOM effect in the Nifty and Sensex from 1994 to 2023. It is stronger in small caps and linked to month-end trading by domestic institutions. Evidence on whether it survives costs, or has weakened recently, is limited.

### Cited Findings
- Mangala & Sharma (2007), Nifty 1994-2005: significantly high mean daily returns just before the month starts and in the first few trading days of the month. — [IDEAS](https://ideas.repec.org/a/sae/padigm/v11y2007i2p9-15.html)
- Trivedi, Nifty 2004-2013: a TOM effect was present over the whole period; a 13th-Friday effect was not. — [EconBiz](https://econbiz.de/Record/an-empirical-study-of-calendar-anomalies-indian-stock-market-evidence-trivedi-jigna/10013211028)
- Review of Finance & Banking (2023), Nifty 50, Sensex and small-cap indices 2007-2023: TOM returns are significantly higher and the effect is stronger in smaller indices. Domestic institutional investors trade heavily near month-end; individuals do not. — [RFB](https://rfb.ase.ro/Vol15-2023/dec2a.asp); [IDEAS](https://ideas.repec.org/a/rfb/journl/v15y2023i2p101-118.html)
- Tadepalli, Jain & Metri (2022) studied how the TOM anomaly's strength changed across Indian market reforms using ARIMAX. — [IDEAS](https://ideas.repec.org/a/sae/busper/v10y2022i1p9-26.html)
- A GARCH study (1996-2021) found a September effect rather than a TOM effect, so results depend on the specification. — [Emerald](https://www.emerald.com/insight/content/doi/10.1108/XJM-08-2021-0204/full/pdf)

### Inferences
- A plausible mechanism (month-end institutional and SIP/salary flows) together with 30 years of Indian evidence supports the reader's validated TOM NIFTY result. Because the trade is only a few days a month, profits are small, and costs per round trip matter.
- Following McLean-Pontiff, expect weakening now that the effect is well publicised.

### Gaps
- No Indian TOM study was found that reports net-of-cost returns or performance after 2023.

## 6. Passive index investing / SIP returns in India and SPIVA India

### Takeaway
Nifty 50 TRI long-run CAGR is about 11-13.7% over 10-20 years, depending on the end date. Most active Indian large-cap funds lag their benchmark over 10 years (roughly 73-76% underperform). Buy-and-hold indexing is the baseline that any trading approach must beat after costs, tax and effort.

### Cited Findings
- Nifty 50 TRI CAGR (FundsIndia data via Finnovate, April 2026): 12.5% over 10 years, 10.7% over 15 years, 11.2% over 20 years. — [Finnovate](https://www.finnovate.in/learn/blog/indian-equity-returns-vs-gold-global-markets)
- An alternative series with data through 2025 (unclear whether TRI or price): 13.7% over 10 years, 10.9% over 15 years, 11.1% over 20 years. — [BMSMoney](https://bmsmoney.com/article/full/decades-of-nifty-50-performance-a-comprehensive-analysis-of-returns-from-1991-to-2024/)
- A secondary blog attributes a 20-year Nifty 50 TRI CAGR of about 12.44% to the NSE Nifty 50 whitepaper (2026). This could not be verified against the NSE document. — [NSE Nifty 50 whitepaper 2026](https://niftyindices.com/docs/default-source/indices/nifty-50/nifty-50-whitepaper_2026.pdf)
- NIFTY 2015-2025: more than 12% annualised. — [Angel One](https://www.angelone.in/news/market-updates/nifty50-2015-2025-recap-how-did-the-benchmark-deliver-over-12-annualised-returns)
- SPIVA India Year-End 2025 (from a search extract of the S&P page; the direct fetch was blocked): 84.0% of large-cap funds underperformed over 1 year, 92.0% over 3 years, 87.0% over 5 years and 75.6% over 10 years. That is about one in six funds beating the benchmark. — [S&P SPIVA India YE2025](https://www.spglobal.com/spdji/en/spiva/article/spiva-india-year-end-2025/)
- SPIVA India Mid-Year 2025, secondary reporting: about 73% of large-cap funds and about 82% of mid/small-cap funds underperformed over 10 years. S&P's own page shows a block of 35.9% / 52.6% / 68.3% / 86.8% over 1/3/5/10 years that appears to be ELSS. — [S&P SPIVA India MY2025](https://www.spglobal.com/spdji/en/spiva/article/spiva-india-mid-year-2025); [Angel One summary](https://www.angelone.in/news/mutual-funds/most-indian-equity-funds-underperform-s-p-indices-over-10-years)

### Inferences
- An index SIP returning about 11-12% a year with near-zero effort is the hurdle. A trading strategy must beat it after STT, brokerage, slippage and short-term capital gains tax (higher than the LTCG rate on long-held index funds).
- If about 75% of professional large-cap managers fail to beat the index over 10 years, a retail trader's discretionary stock picking is unlikely to do better. Systematic, low-cost factor tilts are the more realistic route to excess return.

### Gaps
- No exact year-end-2025 Nifty 50 TRI 10/15/20-year CAGR was obtained from an NSE primary document. Sources differ because of end dates and price-vs-TRI.
- No XIRR study of monthly Nifty SIPs (as distinct from lump-sum CAGR) was retrieved.
- The SPIVA PDF could not be fetched directly, so exhibit labels (large-cap vs ELSS) should be confirmed.
