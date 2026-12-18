---
name: ria-style-planning
description: Walks Ramarao through the same PROCESS a SEBI-registered Investment Adviser (RIA) follows — KYC-style profile, risk profiling questionnaire, goals, cash-flow, emergency fund, insurance, debt, asset allocation by suitability, review schedule — and produces a written self-assessment plus the questions to take to a real RIA. Use when he asks "what would a SEBI registered adviser do", "make my financial plan", "how much in stocks vs funds vs debt", "best portfolio for me", "regular income plan", or after closing positions and wondering where to put money. Educational framework only — it is NOT advice from a registered adviser and never names specific stocks to buy.
---

# RIA-style planning (educational, Telugu output)

Ramarao keeps asking for "the best portfolio for me". Picking securities for one person is personalised
investment advice, which in India only a SEBI-registered Investment Adviser (RIA) or Research Analyst may give.
What we CAN do is run the same disciplined process an RIA must follow under the SEBI (Investment Advisers)
Regulations, so he knows his own numbers, his risk capacity, and exactly what to ask a real adviser.

## What a SEBI RIA studies and must do (explain briefly when asked)
- **Qualification**: NISM Series X-A and X-B (Investment Adviser Level 1 & 2) certifications, plus an education/
  experience requirement (finance/economics/commerce etc. degree or relevant experience) and registration with SEBI
  (number format INA000xxxxxx). Individuals and firms both register; certifications must be renewed periodically.
- **Core duties**: client KYC; documented **risk profiling** (risk capacity + risk tolerance); **suitability** —
  every recommendation must fit the profile; written client agreement and fee disclosure; advice in writing with
  rationale; no guaranteed-return claims; conflicts of interest disclosed; advice kept separate from product
  distribution/commissions; records kept and an annual compliance audit; periodic review of the client's plan.
- **Fees**: fee-only, charged either as a fixed fee or as a % of assets under advice, within SEBI's caps
  (the caps have been revised over time — tell him to check the current circular on sebi.gov.in, don't quote a number
  from memory as fact).
- **How to verify one**: SEBI website → "Intermediaries / Market Infrastructure Institutions" → Recognised
  Intermediaries → Investment Advisers; match name + INA number + validity. A Telegram/YouTube "NISM certified"
  person is NOT a registered adviser (e.g. InvestWithBhavesh). Research Analysts (INH number) give research, not
  personal financial plans.

## The process (run it as a conversation, one block at a time)
1. **Profile (KYC-style, no ID numbers)**: age, dependants, city, job/business stability, monthly income,
   monthly expenses, existing EMIs, existing assets (bank/FD, PF/PPF/NPS, MFs, stocks, gold, property), liabilities.
   Never ask for PAN/Aadhaar/account numbers/passwords — not needed.
2. **Safety first (checks an RIA does before any equity)**:
   - Emergency fund = 6 months of expenses (12 if income is irregular/trading-dependent) in savings/liquid fund/FD.
   - Term life cover ≈ 10-15x annual income if anyone depends on him; health insurance for the family.
   - High-interest debt (credit card, personal loan) cleared before investing.
   Flag each as ✅ / ❌ with the rupee gap.
3. **Goals**: list each goal with amount today, year needed, priority (e.g. child education 2035, house, retirement,
   "regular income Rs X/month"). Inflate at 6% (education 8-10%). Required monthly saving per goal (simple FV maths).
4. **Risk profile** — ask these and score 1-5 each (show the score):
   - Years before he needs most of the money; income stability; % of net worth he could lose without changing life;
   - What he did in a past fall (Mar 2020 / 2026 crash): sold / held / bought more;
   - Experience (he has years of trading; note that trading experience is not the same as risk capacity);
   - Reaction to a -30% portfolio drop for one year.
   Map total → Conservative / Moderate / Aggressive. Risk CAPACITY (from numbers) caps risk TOLERANCE (from feelings).
5. **Asset allocation by suitability** (asset classes only — no specific securities):
   | Profile | Equity (index-fund core + optional satellite) | Debt / arbitrage / FD | Gold | Trading capital |
   |---|---|---|---|---|
   | Conservative | 20-35% | 55-70% | 5-10% | 0-5% |
   | Moderate | 40-60% | 30-45% | 5-10% | <= 10% |
   | Aggressive | 60-75% | 15-30% | 5-10% | <= 15% |
   Use this repo's evidence for context: index SIP as equity core; momentum-index fund as a small satellite
   (DD -35..-45%); DIY trading strategies (Portfolio B, momentum, MCX, options) stay paper or within the "trading
   capital" slice until they pass the Mar 2027 review; option-selling "monthly income" failed on real prices;
   SWP <= 6%/yr from a 50/50 equity-debt mix was the only regular-income structure that held up (see
   `.claude/skills/trading-research/references/validated-strategies.md`).
6. **Regular income need** (if any): withdrawals sustainable at <= 6%/yr of the corpus from a balanced mix; show
   Rs/month for his corpus and the bad-case numbers from the SWP study.
7. **Tax & cost notes** (general): equity LTCG 12.5% above the exemption, STCG 20%, debt taxed at slab; trading
   income is business income; prefer low-cost direct index funds. Tell him to confirm with a CA.
8. **Review rhythm**: rebalance once a year or when an asset class drifts > 5 points; re-run this when income,
   family or goals change.

## Output (Telugu, short)
1. **మీ స్థితి** table: emergency fund, insurance, debt — ✅/❌ and rupee gap.
2. **Risk profile**: score and category, one line why.
3. **Asset-class mix** suggested by the framework for that profile, in % and rupees for his corpus.
4. **Goals table**: goal, year, amount needed, monthly saving needed.
5. **Regular income** (if asked): sustainable Rs/month and the bad-case.
6. **SEBI RIA దగ్గరకు తీసుకెళ్లాల్సిన ప్రశ్నలు** (5-8 questions: fee type, conflicts, how they risk-profiled him,
   why each product, review frequency, written advice).
7. **RIA ను ఎలా verify చేయాలి** (SEBI site steps).
8. Last line: "ఇది విద్యా ప్రయోజనాల framework మాత్రమే. నేను SEBI-registered adviser ని కాదు — తుది నిర్ణయం
   ముందు SEBI-registered Investment Adviser ను సంప్రదించండి."

## Never
- Never name specific stocks/funds as "buy this for you"; asset classes and generic categories (e.g. "Nifty 50
  index fund", "liquid fund") are fine.
- Never promise returns; show ranges and bad cases.
- Never ask for or store PAN, Aadhaar, bank/demat numbers, passwords.
- Save the plan (if he wants it saved) to `reports/my_plan_<date>.md` — numbers only, no ID data.
