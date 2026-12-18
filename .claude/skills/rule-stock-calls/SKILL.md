---
name: rule-stock-calls
description: Daily "stock market call" sheet for Ramarao built ONLY from his own tested rules — Portfolio B (Nifty 500 52-week-high + accumulation, 15:15), the monthly momentum model, and Nicolas Darvas' box method (daily, 52-week-high boxes) — each shown with its validation status, entry level, stop level and box levels. Use when he asks for "stock calls", "RIA calls", "which stocks today", "Darvas stocks", "breakout stocks", "swing calls", or after closing positions. It reports what the RULES output, never personal buy/sell advice, and is not a SEBI RIA/RA service.
---

# Rule-based stock calls (Telugu output)

Ramarao wants calls like a SEBI adviser gives. Only a SEBI-registered RA (INH...) / RIA (INA...) may give
personalised calls, so this skill gives the next best honest thing: a daily sheet of **what his tested rules
say**, with each rule's evidence attached so he can see how much to trust it.

## Darvas method (from "How I Made $2,000,000 in the Stock Market", summarised in our words)
- Trade only leaders making **new 52-week highs**, ideally with rising volume and growing earnings ("techno-fundamental").
- **Box**: a high not exceeded for 3 days = box top; then a low not broken for 3 days = box bottom.
- **Buy** when price breaks above the box top. **Stop-loss** just under the breakout level; as new, higher boxes
  form, **raise the stop to each new box bottom**. Never lower a stop. Cut losses fast, let winners run.
- **Stay out in bad markets** (he sold out and waited when leaders stopped making boxes).
- He was lucky early and lost money on tips/"inside info" before writing his own rules — rules over opinions.

## Evidence (keep updated in `.claude/skills/trading-research/references/validated-strategies.md`)
| Rule | Status |
|---|---|
| Portfolio B (15:15 alert) | Paper; main validated swing rule; fragile (top 10 trades = 64% of profit) |
| Momentum top-30 monthly | Paper; rebalance last trading day of month; DD −35..−45% |
| Darvas daily (book) | **Not validated**: +2..4.5%/trade but random entries with the SAME trailing exit did as well (t vs random −2.1..+3.2, never ≥2 in both halves). The exit + bull market does the work, not the box entry |
| Darvas weekly | Beats random per trade but ~0.2%/week held — long-hold investing rule |

## Workflow
1. Make sure daily data is fresh (daily scanner updates `data/` after 15:30).
2. Portfolio B: read `logs/portfolio_b_preclose.log` (last 15:15 result) and `data/model_portfolio_b/state.json`.
3. Momentum: `data/model_portfolio_mom/state.json` (holdings, next rebalance date).
4. Darvas: `python -m trading.research.darvas_scan_today` → breakouts today + stocks inside a box near the top.
   Task `DarvasAlert` (15:00 live quotes, Mon-Fri) sends breakouts to Telegram; `DarvasEOD` (16:15) trails stops in the paper log `data/paper_trades/darvas_paper.csv`.
   WHEN TO BUY (rule): price above a 52w-high box top at 15:00 → buy before 15:25 (backtest used next OPEN); stop = box bottom (close basis),
   raised to each new box bottom; exit next open after a close below stop.
5. Market filter: NIFTY vs 200-DMA (printed by the scan).

## Output (Telugu, short)
1. **ఈ రోజు rules ఏం చెప్పాయి** — one table per rule: symbol, entry level (next open / box top), stop (box bottom
   or 2% under top), risk %, rule's validation status.
2. Market filter line (NIFTY above/below 200-DMA).
3. Position size **formula only** (risk ≤ 1% of capital ÷ (entry − stop)); never "put ₹X in this stock".
4. One verdict line: which rule is validated, which is watch-list only.
5. Last line: "ఇవి rules output మాత్రమే — నేను SEBI-registered RA/RIA ని కాదు. నేను licensed advisor ని కాదు."

## Never
- Never place, modify or cancel orders (Zerodha/Angel One are read-only/paper).
- Never present a non-validated rule (Darvas daily, tips, Telegram calls) as a buy call; label it "watch-list".
- Never promise returns or give targets that were not tested.
