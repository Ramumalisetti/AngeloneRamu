---
name: trading-research
description: Evidence-first workflow for building, testing and judging trading strategies in the AngeloneBacktest repo (NSE stocks, NIFTY/BANKNIFTY index and options, MCX gold/crude) — including institutional-footprint / smart-money volume signals, the in-sample/out-of-sample validation protocol, random-entry baselines, costs, and the list of strategies that already passed or failed. Use this whenever the user asks to create, backtest, compare or improve a strategy, scanner, indicator (Aroon, ADX, OBV, EFI, volume profile, VWAP, Supertrend, ICT/SMC), ML model or signal; asks "is this profitable", "how much can I make", "which strategy works", "catch 3% movers"; wants institutional or smart-money footprints analysed; wants Telegram/tipster signals graded; or wants daily signals changed — even if they never say "backtest".
---

# Trading research (AngeloneBacktest)

The user wants strategies that actually make money. Most ideas do not: in this repo ~40 strategies were
tested and only a handful survived. The job is to separate real edges from noise quickly and honestly,
then turn survivors into signals. Opinions, popularity and complexity are not evidence; a result on
data the rule was never tuned on is.

This is research, not investment advice. Never place orders, never present a backtest as a promise,
and say plainly when something loses money — the user benefits more from a clear "no edge" than from
an optimistic number.

## The validation protocol

Apply all of it to any new idea. Each step exists because skipping it produced a misleading result
earlier in this project.

1. **No look-ahead.** Decide on a bar's CLOSE, fill at the NEXT bar's OPEN. Use only completed bars for
   signals. A stop or target may only be checked against prices from AFTER it was set (bars that started
   after entry / after the stop moved, plus the live price). The live MCX trader once booked ₹988 of
   phantom losses by checking a stop against the low of a candle that formed before entry.
2. **Realistic costs** (see `references/data-and-caveats.md`). Intraday index trades cost ~20% of 1R,
   which alone kills most intraday ideas.
3. **Fix the split before looking.** Select on the older period only (index 2010-19, stocks 2015-20,
   MCX first 70% of sessions) and judge on the newer period. Decide selection thresholds in advance —
   for the NIFTY lab: PF ≥ 1.15, Sharpe ≥ 0.30, ≥ 30 in-sample trades, ≥ 60% of parameter variants
   profitable. Do not change the rules after seeing results; report near-misses separately instead.
4. **Robustness grid.** Re-run neighbouring parameter values. A real effect survives most variants and
   often strengthens smoothly (e.g. accumulation-day edge rises with the volume multiple 1.5x→3x).
   A single sharp peak is curve-fitting.
5. **Random-entry baseline** for stock signals: same universe, same trend condition, same exits,
   20 random seeds. A signal only matters if its average trade beats every seed in BOTH periods.
6. **Ablation.** When a setup has several components, drop each one and re-test. In this repo the
   Volume Profile filter made the lower-band setup worse; OBV made it better.
7. **Verify the engine.** After a run, check fills against the trade log (stop exits = stop − slippage,
   targets ≥ target, exits after entries, intraday trades close same day) and recompute one trade's P&L
   by hand. Surprising numbers are usually bugs (carry cost, unadjusted splits, off-by-one at data end).
8. **Report money, not just ratios.** Trades/yr, win %, PF, average trade, ₹ per lot or per ₹10L,
   worst drawdown in ₹, profitable years, and a one-line verdict. Expect live results 30-50% below
   a backtest.

ML is welcome but held to the same bar: walk-forward (retrain yearly on prior data only), purge the
label horizon, compare against the simple rule on the same years. So far ML here predicted *volatility*
well but never *direction*, and never beat the hand rules — say so if it happens again.

## Where things are

| Task | File |
|---|---|
| NIFTY index swing lab (8 strategies, selection rules, engine) | `trading/research/nifty_swing_strategies.py` |
| Aroon / Vortex / DMI-ADX, ML direction, ML meta-labeling | `trading/research/nifty_ai_lab.py` |
| Nifty 50 lower-band + EFI + OBV + Volume Profile (VAL/LVN) | `trading/research/efi_obv_vp_strategy.py` |
| Institutional footprint signals vs random baseline | `trading/research/institutional_footprint_lab.py` |
| 3% mover predictability (rules + ML) | `trading/research/mover_3pct_lab.py` |
| ICT / ORB / MCX intraday, 7-agent pipeline | `trading/research/backtest_7agent_ict_mcx.py` |
| Consolidated money table | `trading/research/final_results_summary.py` |
| Option-chain snapshot (OI, PCR, max pain, walls, IV, flow) | `trading/research/option_chain_snapshot.py` |
| Daily signals from validated strategies → Telegram | `trading/execution/daily_signals.py`, `daily_signals.bat` |
| Paper model portfolios (₹3L each, 1% risk/trade, 10 stocks, 3/sector; both started 2026-12-03): A = Accumulation Day + 20-EMA, B = Accumulation cluster 2-in-10 + 50-DMA (otherwise identical) | `trading/execution/model_portfolio.py` (`--variant B`), state in `data/model_portfolio/` and `data/model_portfolio_b/` |
| Data downloaders | `trading/research/download_{index_daily,stock_daily,mcx_history}.py` |

Data lives in `data/index_daily`, `data/stock_daily`, `data/mcx_history`, `data/option_chain`;
results in `data/backtests/<lab>/`.

## Reference files — read when relevant

- `references/institutional-footprint.md` — what institutional footprints are, how each signal is
  computed, and which ones survived testing. Read for any smart-money / volume / OI / flow question.
- `references/validated-strategies.md` — exact rules and numbers for every strategy that passed, plus
  the ones that failed and why. Read before proposing a "new" strategy (it may already be tested) and
  whenever the user asks how much money something makes.
- `references/data-and-caveats.md` — data sources, known data problems, cost model. Read before any
  new backtest or download.

## Adding a strategy to the daily signals

Only add strategies that passed the protocol. Use the tested parameters unchanged (tuning after the
fact invalidates the test); add informational warnings instead of untested filters. Reuse the backtest
function to derive the current open position so the live state matches the engine exactly, and keep
the DRREDDY-style reward/risk warning pattern for setups the rules allow but that look poor.

## Answer format for results

Lead with the verdict in one sentence, then a compact table (trades, win %, PF, ₹/yr, worst drawdown,
in- vs out-of-sample), then 2-4 bullets on what it means and what would change the conclusion, then
the caveats (sample size, survivorship, data gaps). Keep jargon explained in plain words — the user
reads in English as a second language and wants the practical meaning.
