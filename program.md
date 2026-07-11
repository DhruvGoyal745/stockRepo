# autoresearch — Stock Strategy Optimizer

This is an autoresearch experiment for stock market strategy optimization. The agent autonomously modifies the strategy parameters, backtests them, and keeps improvements.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `stocks-apr19`). The branch `autoresearch/<tag>` must not already exist.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**: The agent modifies ONE file. Read these for context:
   - `strategy.py` — **the file you modify**. All tunable parameters: weights, thresholds, indicator configs, scoring points.
   - `backtest.py` — **read-only**. The ground truth evaluation. Runs a walk-forward backtest and prints the key metric.
   - `technical.py`, `fundamental.py`, `sentiment.py` — read-only scoring logic that reads from `strategy.py`.
   - `analyze.py` — read-only pipeline orchestrator that reads from `strategy.py`.
   - `universe.py` — read-only stock universe.
4. **Run baseline backtest**: `python backtest.py > backtest.log 2>&1` and record the baseline sharpe_ratio.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row.
6. **Confirm and go**: Confirm setup looks good.

## The Ground Truth Metric

The metric is **sharpe_ratio** from `backtest.py`. Higher is better. The backtest:
- Uses NIFTY 50 stocks with 180 days of historical data
- Evaluates the strategy at every 5 trading days (walk-forward)
- Picks top N stocks by technical score at each evaluation date
- Measures actual forward returns over BACKTEST_HOLD_DAYS
- Computes Sharpe ratio, hit rate, average return, max drawdown

Run: `python backtest.py > backtest.log 2>&1`
Parse: `grep "^sharpe_ratio:" backtest.log`

## What You CAN Modify

**Only `strategy.py`.** Everything is fair game within that file:

- Composite weights (TECH_WEIGHT, FUND_WEIGHT, SENT_WEIGHT)
- Buy/watchlist thresholds (MIN_COMPOSITE_BUY, MIN_TECH_SCORE, etc.)
- Indicator parameters (EMA periods, RSI thresholds, MACD windows, etc.)
- Scoring points (how many points each signal adds/subtracts)
- Volume and history filters
- Trade parameters (target %, stop loss %)
- Any combination of the above

## What You CANNOT Modify

- `backtest.py` — read-only ground truth evaluation
- `technical.py`, `fundamental.py`, `sentiment.py` — read-only scoring logic
- `analyze.py` — read-only pipeline
- `universe.py` — read-only stock universe
- Do NOT install new packages

## Logging Results

When an experiment is done, log it to `results.tsv` (tab-separated).

Header and columns:

```
commit	sharpe_ratio	hit_rate	avg_return	status	description
```

1. git commit hash (short, 7 chars)
2. sharpe_ratio achieved (e.g. 1.234567) — use 0.000000 for crashes
3. hit_rate (e.g. 0.650000)
4. avg_return_pct (e.g. 2.340000)
5. status: `keep`, `discard`, or `crash`
6. short text description of what this experiment tried

Example:

```
commit	sharpe_ratio	hit_rate	avg_return	status	description
a1b2c3d	0.850000	0.550000	1.200000	keep	baseline
b2c3d4e	1.120000	0.620000	1.800000	keep	increase EMA short to 15 and reduce RSI oversold to 25
c3d4e5f	0.720000	0.480000	0.900000	discard	double all momentum points
d4e5f6g	0.000000	0.000000	0.000000	crash	negative BB period caused error
```

## The Experiment Loop

LOOP FOREVER:

1. Look at the git state and current `strategy.py` parameters
2. Form a hypothesis about what change might improve sharpe_ratio
3. Modify `strategy.py` with the experimental change
4. git commit
5. Run the backtest: `python backtest.py > backtest.log 2>&1`
6. Read out the results: `grep "^sharpe_ratio:\|^hit_rate:\|^avg_return_pct:" backtest.log`
7. If the grep output is empty, the run crashed. Run `tail -n 50 backtest.log` to read the error and attempt a fix.
8. Record the results in the tsv (NOTE: do not commit results.tsv, leave it untracked)
9. If sharpe_ratio improved (higher), you "advance" the branch, keeping the git commit
10. If sharpe_ratio is equal or worse, you git reset back to where you started

**Ideas to try** (not exhaustive — be creative):
- Adjust composite weights (maybe technical matters more or less)
- Change indicator periods (shorter EMA = more responsive, longer = smoother)
- Adjust scoring points (some signals may deserve more/less weight)
- Tighten or loosen thresholds (MIN_COMPOSITE_BUY, RSI_OVERSOLD, etc.)
- Change volume/momentum filters
- Try contrarian approaches (e.g., reward RSI overbought instead of oversold)
- Combine small tweaks that individually helped

**Simplicity criterion**: All else being equal, simpler parameter changes are better. A tiny sharpe improvement from 20 parameter changes at once? Hard to learn from. A meaningful improvement from changing 1-2 parameters? Great — you understand what drove it.

**Crashes**: If `strategy.py` has an invalid value (e.g., negative period), fix the obvious bug and re-run. If the idea is fundamentally broken, log "crash" and move on.

**NEVER STOP**: Once the experiment loop has begun, do NOT pause to ask the human if you should continue. The human might be asleep. You are autonomous. If you run out of ideas, re-read `strategy.py` and `technical.py` for angles, try combining near-misses, try more radical changes. The loop runs until the human interrupts you, period.

# Run every 2 hours, quick mode (NIFTY 50 only)
python analyze.py --loop --interval 2 --quick

# Quick one-time run
python analyze.py --quick --top 10
```

### What the loop does:

1. **Run analysis** — full 5-stage pipeline (universe → technical → fundamental → sentiment → scoring)
2. **Generate report** — saved to `reports/{date}_analysis.txt`
3. **Log picks** — appended to `results.csv` for historical tracking
4. **Print tracking stats** — win rate, avg return, etc. once enough closed trades exist
5. **Wait** — sleep for `--interval` hours (default 4), then repeat
6. **Press Ctrl+C** to stop at any time

### Tracking columns in `results.csv`:

`date, symbol, company_name, composite, tech_score, fund_score, sent_score, entry_price, target, stop_loss, action, status, actual_return, days_held`

After 20+ closed trades, aggregate stats are computed automatically:
- Win rate, average return, average holding period

### Refining the model

Once tracking stats accumulate, use them to adjust:
- Composite score weights (`TECH_WEIGHT`, `FUND_WEIGHT`, `SENT_WEIGHT` in `analyze.py`)
- Threshold values (`BUY_COMPOSITE`, `MIN_COMPOSITE`, `MIN_TECH`)
- Individual indicator weights inside `technical.py` and `fundamental.py`

---

## File Structure

```
stock_agent/
├── program.md          — this file (agent instructions)
├── universe.py         — stock universe (NIFTY 50/100/Midcap tickers)
├── analyze.py          — main analysis pipeline
├── technical.py        — technical indicator calculations
├── fundamental.py      — fundamental data fetching & scoring
├── sentiment.py        — sentiment analysis
├── report.py           — report generation
├── results.csv         — trade log
└── reports/            — generated analysis reports
```
