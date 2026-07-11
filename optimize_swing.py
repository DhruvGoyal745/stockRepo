"""Auto-research / parameter optimizer for the swing strategy.

Approach:
  1. Load all data ONCE (cached in backtest_swing module)
  2. Define a search space over the most-impactful Params
  3. Random-search (faster than grid; explores space well for small budget)
  4. For each trial: run backtest_swing.backtest(params), score it
  5. Track best params + per-trial log

Score function (multi-objective): we want HIGH expectancy AND HIGH hit-rate AND LOW drawdown.
We optimize for "expectancy * hit_rate / sqrt(|mdd|)" — penalizes drawdown.
"""
from __future__ import annotations
import sys
import json
import random
import time
from dataclasses import asdict, replace

from backtest_swing import Params, backtest, load_all_history, _CACHE
from universe import get_universe

N_TRIALS = 50           # random-search budget
REBAL_DAYS = 20         # backtest cadence (every ~month)
SEED = 42

# Search space — (low, high, type)
SPACE = {
    "stop_atr_mult":      (1.0, 3.0, float),
    "target_atr_mult":    (1.5, 5.0, float),
    "timeout_days":       (5, 40, int),
    "top_n":              (2, 6, int),
    "ma200_min_rise_pct": (0.0, 2.0, float),
    "breakout_pct_of_52wh": (93.0, 99.0, float),
    "breakout_vol_ratio":   (1.0, 2.0, float),
    "min_turnover_cr":      (3.0, 20.0, float),
    "w_mom":   (0.1, 0.5, float),
    "w_rs60":  (0.1, 0.5, float),
    "w_rs20":  (0.05, 0.4, float),
    "w_setup": (0.05, 0.4, float),
}


def sample_params(rng: random.Random) -> Params:
    p = Params()
    overrides = {}
    for name, (lo, hi, t) in SPACE.items():
        if t is int:
            overrides[name] = rng.randint(int(lo), int(hi))
        else:
            overrides[name] = round(rng.uniform(lo, hi), 3)
    # Ensure target > stop in ATR multiples (R:R >= 1.2)
    if overrides["target_atr_mult"] <= overrides["stop_atr_mult"] * 1.2:
        overrides["target_atr_mult"] = round(overrides["stop_atr_mult"] * 1.5, 3)
    # Normalize weights so they sum to ~1
    wsum = overrides["w_mom"] + overrides["w_rs60"] + overrides["w_rs20"] + overrides["w_setup"]
    for k in ("w_mom", "w_rs60", "w_rs20", "w_setup"):
        overrides[k] = round(overrides[k] / wsum, 3)
    return replace(p, **overrides)


def score_result(r: dict) -> float:
    """Combined fitness. Higher is better. Penalize blowups, reward consistency."""
    if r.get("trades", 0) < 30:
        return -999.0  # not enough data
    exp = r["expectancy_pct"]
    hit = r["hit_rate_pct"] / 100
    mdd = abs(r["max_drawdown_pct"]) + 1
    sharpe = r["sharpe_like"]
    # Multi-objective: expectancy weighted by hit consistency, divided by drawdown penalty
    fitness = exp * (0.5 + hit) * (1 + sharpe) / (mdd ** 0.4)
    return round(fitness, 4)


def main():
    rng = random.Random(SEED)

    # Load data once
    tickers = get_universe()
    load_all_history(tickers, days=1500)
    print(f"Cached {len(_CACHE)} tickers\n")

    print(f"Running {N_TRIALS} random-search trials (rebal={REBAL_DAYS}d)...\n", flush=True)
    print(f"{'#':>3} {'fit':>6} {'trades':>7} {'hit%':>6} {'avg%':>6} "
          f"{'sharpe':>7} {'mdd%':>7} {'eqX':>6}  params (key)")
    print("-" * 110)

    results = []
    started = time.time()
    for i in range(1, N_TRIALS + 1):
        p = sample_params(rng)
        r = backtest(p, rebal_days=REBAL_DAYS)
        if "error" in r:
            print(f"{i:>3}  err  {r}")
            continue
        fit = score_result(r)
        key = (f"stop={p.stop_atr_mult} tgt={p.target_atr_mult} "
               f"to={p.timeout_days}d topN={p.top_n} "
               f"ma200rise={p.ma200_min_rise_pct} liq={p.min_turnover_cr}cr "
               f"w=({p.w_mom},{p.w_rs60},{p.w_rs20},{p.w_setup})")
        print(f"{i:>3} {fit:>6.2f} {r['trades']:>7} {r['hit_rate_pct']:>6.1f} "
              f"{r['avg_return_pct']:>+6.2f} {r['sharpe_like']:>7.3f} "
              f"{r['max_drawdown_pct']:>+7.1f} {r['final_equity_x']:>6.2f}  {key}", flush=True)
        results.append({
            "fit": fit,
            "params": asdict(p),
            "metrics": {k: v for k, v in r.items() if k != "trade_log"},
        })

    print(f"\nFinished {len(results)} trials in {time.time()-started:.0f}s")
    results.sort(key=lambda x: x["fit"], reverse=True)

    # Save full log
    with open("optimization_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    # Show top 5
    print("\n" + "=" * 100)
    print("TOP 5 PARAMETER SETS BY FITNESS")
    print("=" * 100)
    for rank, item in enumerate(results[:5], 1):
        m = item["metrics"]
        p = item["params"]
        print(f"\n#{rank}  fit={item['fit']}")
        print(f"   trades={m['trades']}  hit_rate={m['hit_rate_pct']:.1f}%  "
              f"avg={m['avg_return_pct']:+.2f}%  sharpe={m['sharpe_like']:.3f}  "
              f"mdd={m['max_drawdown_pct']:+.1f}%  final_eq={m['final_equity_x']:.2f}x")
        print(f"   stop={p['stop_atr_mult']}  target={p['target_atr_mult']}  "
              f"timeout={p['timeout_days']}d  top_n={p['top_n']}")
        print(f"   liquidity={p['min_turnover_cr']}cr  ma200_rise={p['ma200_min_rise_pct']}%  "
              f"breakout(52wH={p['breakout_pct_of_52wh']}, vol={p['breakout_vol_ratio']}x)")
        print(f"   weights: mom={p['w_mom']} rs60={p['w_rs60']} rs20={p['w_rs20']} setup={p['w_setup']}")
        print(f"   exits: STOP={m['stop_count']}  TARGET={m['target_count']}  TIMEOUT={m['timeout_count']}")

    # Save best params for swing_scanner.py to consume
    best = results[0]
    with open("best_params.json", "w") as f:
        json.dump(best, f, indent=2, default=str)
    print(f"\nBest params saved to best_params.json")


if __name__ == "__main__":
    main()
