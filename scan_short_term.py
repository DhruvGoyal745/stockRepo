"""Universe-wide short-term opportunity scanner.

Combines:
- 3-month historical statistics (median, win rate)
- Recency penalties from fixed predict.py (downtrend, distribution, parabolic, gap-down)
- Short-term momentum filter (positive 5d/10d trend, RSI not overbought)

Outputs top short-term BUY candidates with no broken signals.
"""
import sys
import io
import time
import numpy as np
import pandas as pd
import yfinance as yf

# Force UTF-8 stdout for Windows console (avoid Rs ₹ crashes)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from universe import get_universe
from predict import analyze_one, adjusted_forecast

MIN_PRICE = 50
MIN_FORECAST = 4.0      # require >=+4% adjusted forecast
MIN_WIN_RATE = 55.0     # historical 3M win rate
MAX_VOL = 50.0          # cap volatility
TOP_N = 25


def passes_short_term_filter(s):
    """Reject anything with active red flags or weak setup."""
    if s["price"] < MIN_PRICE:
        return False, "price<min"
    if s["vol_annualized"] > MAX_VOL:
        return False, "too volatile"
    if s["win_rate"] < MIN_WIN_RATE:
        return False, "low win rate"

    # Hard rejects from recency signals
    if s.get("roc10", 0) < -3:
        return False, "10d downtrend"
    if s.get("roc5", 0) < -3:
        return False, "5d downtrend"
    if s.get("roc60", 0) < -5:
        return False, "60d downtrend"
    if s.get("dd_from_90d_peak", 0) < -12:
        return False, ">12% off 90d peak"
    if s.get("distribution_days", 0) >= 2:
        return False, "distribution"
    if s.get("biggest_down_day", 0) < -5:
        return False, "gap-down"
    if s.get("roc20", 0) > 30:
        return False, "parabolic"
    if s.get("rsi", 50) > 78:
        return False, "overbought"
    if s.get("rsi", 50) < 25:
        return False, "deeply oversold (falling knife)"

    # Must be in uptrend
    if not s["above_50ma"]:
        return False, "below 50MA"

    fc = adjusted_forecast(s)
    if fc < MIN_FORECAST:
        return False, f"forecast {fc:+.1f}%"

    return True, "OK"


def main():
    tickers = get_universe()
    print(f"Scanning {len(tickers)} tickers...\n")

    results = []
    rejected = {}
    started = time.time()

    for i, t in enumerate(tickers, 1):
        if i % 25 == 0:
            print(f"  ...{i}/{len(tickers)} processed ({time.time()-started:.0f}s elapsed)")
        try:
            s = analyze_one(t)
        except Exception:
            continue
        if not s:
            continue
        ok, reason = passes_short_term_filter(s)
        if ok:
            s["forecast"] = adjusted_forecast(s)
            results.append(s)
        else:
            rejected[reason] = rejected.get(reason, 0) + 1

    print(f"\nProcessed {len(tickers)} in {time.time()-started:.0f}s")
    print(f"Passed filter: {len(results)}")
    print(f"Reject reasons: {dict(sorted(rejected.items(), key=lambda x:-x[1])[:10])}\n")

    # Rank by forecast
    results.sort(key=lambda r: r["forecast"], reverse=True)

    # Save full ranked CSV
    df = pd.DataFrame(results)
    df.to_csv("short_term_picks.csv", index=False)
    print(f"Saved {len(results)} candidates to short_term_picks.csv\n")

    print("=" * 130)
    print(f"TOP {TOP_N} SHORT-TERM PICKS (positive momentum + healthy 3M base + no red flags)")
    print("=" * 130)
    print(f"{'#':>3} {'Ticker':<14} {'Price':>10} {'Forecast':>9} {'Win%':>6} "
          f"{'5d%':>6} {'10d%':>7} {'20d%':>7} {'60d%':>7} {'DD90':>7} {'RSI':>5} {'52wH%':>6}")
    print("-" * 130)
    for i, s in enumerate(results[:TOP_N], 1):
        print(f"{i:>3} {s['ticker']:<14} Rs{s['price']:>8,.0f} "
              f"{s['forecast']:>+8.1f}% {s['win_rate']:>5.1f}% "
              f"{s['roc5']:>+5.1f}% {s['roc10']:>+6.1f}% {s['roc20']:>+6.1f}% "
              f"{s.get('roc60',0):>+6.1f}% {s.get('dd_from_90d_peak',0):>+6.1f}% "
              f"{s['rsi']:>5.1f} {s['pct_of_52w_high']:>5.1f}%")
    print("-" * 130)


if __name__ == "__main__":
    main()
