"""
Stock Market Analysis Agent — Main Pipeline
Analyzes Indian stocks (NSE) using technical, fundamental, and sentiment analysis.

Usage:
    cd stock_agent
    python analyze.py                   # Full analysis (all ~125 stocks)
    python analyze.py --top 10          # Show only top 10 picks
    python analyze.py --quick           # Quick mode: NIFTY 50 only
    python analyze.py --loop            # Autonomous loop (every 4 hours)
    python analyze.py --loop --interval 2  # Loop every 2 hours
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime

import yfinance as yf
import pandas as pd

from universe import get_universe, get_sector, NIFTY_50
from technical import compute_indicators, score_technical, filter_by_volume
from fundamental import fetch_fundamentals, score_fundamental
from sentiment import get_market_sentiment, get_stock_sentiment
from report import generate_report, save_report
from strategy import (TECH_WEIGHT, FUND_WEIGHT, SENT_WEIGHT,
                      MIN_COMPOSITE_WATCHLIST, MIN_COMPOSITE_BUY, MIN_TECH_SCORE)


def analyze_stock(ticker, market_adj):
    """
    Run the full analysis pipeline on a single stock.
    Returns a result dict or None if the stock should be filtered out.
    """
    result = {"ticker": ticker, "sector": get_sector(ticker)}

    try:
        stock = yf.Ticker(ticker)

        # 1. Fetch price history (1 year)
        df = stock.history(period="1y", interval="1d")
        if df is None or len(df) < 60:
            return None

        # 2. Volume filter
        if not filter_by_volume(df):
            return None

        current_price = df["Close"].iloc[-1]
        if hasattr(current_price, 'item'):
            current_price = current_price.item()
        result["price"] = round(current_price, 2)

        # 3. Technical analysis
        df = compute_indicators(df)
        tech_result = score_technical(df)
        if tech_result[0] is None:
            return None
        tech_score, tech_signals, support, resistance = tech_result
        result["tech_score"] = tech_score
        result["tech_signals"] = tech_signals
        result["support"] = round(support, 2) if support else None
        result["resistance"] = round(resistance, 2) if resistance else None

        # 4. Fundamental analysis
        fundamentals = fetch_fundamentals(stock)
        result["company_name"] = fundamentals.get("company_name", "N/A")
        if result["sector"] == "Other" and fundamentals.get("sector"):
            result["sector"] = fundamentals["sector"]

        fund_score, fund_signals, red_flags = score_fundamental(fundamentals)
        result["fund_score"] = fund_score
        result["fund_signals"] = fund_signals
        result["red_flags"] = red_flags

        # 5. Sentiment analysis (stock-level)
        sent_score, sent_signals = get_stock_sentiment(stock)
        # Apply market-level adjustment
        sent_score = max(0, min(100, sent_score + market_adj))
        result["sent_score"] = sent_score
        result["sent_signals"] = sent_signals

        # 6. Composite score
        composite = (TECH_WEIGHT * tech_score +
                     FUND_WEIGHT * fund_score +
                     SENT_WEIGHT * sent_score)
        result["composite"] = round(composite, 1)

        # 7. Disqualification checks
        has_critical_red_flags = False
        for flag in red_flags:
            if "Negative free cash flow" in flag and "High debt" in str(red_flags):
                has_critical_red_flags = True
        result["disqualified"] = has_critical_red_flags

        return result

    except Exception as e:
        print(f"  [ERROR] {ticker}: {e}")
        return None


def run_analysis(quick=False, top_n=None):
    """Run the full stock analysis pipeline."""
    print("=" * 60)
    print("STOCK MARKET ANALYSIS AGENT — INDIAN MARKETS (NSE)")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 60)
    print()

    # --- Stage 0: Market sentiment ---
    print("[1/5] Analyzing market sentiment...")
    market_adj, market_signals = get_market_sentiment()
    for sig in market_signals:
        print(f"  {sig}")
    print(f"  Market sentiment adjustment: {market_adj:+d}")
    print()

    # --- Stage 1: Universe selection ---
    universe = NIFTY_50 if quick else get_universe()
    print(f"[2/5] Stock universe: {len(universe)} stocks {'(NIFTY 50 only — quick mode)' if quick else ''}")
    print()

    # --- Stages 2-4: Analyze each stock ---
    print(f"[3/5] Analyzing stocks (technical + fundamental + sentiment)...")
    results = []
    total = len(universe)
    for i, ticker in enumerate(universe, 1):
        pct = i / total * 100
        print(f"\r  Analyzing {ticker:20s} ({i}/{total}, {pct:.0f}%)", end="", flush=True)
        result = analyze_stock(ticker, market_adj)
        if result:
            results.append(result)
    print(f"\r  Analyzed {total} stocks, {len(results)} passed filters.{' ' * 30}")
    print()

    # --- Stage 5: Rank and filter ---
    print("[4/5] Ranking stocks by composite score...")
    results.sort(key=lambda x: x["composite"], reverse=True)

    # Separate into picks and watchlist
    picks = []
    watchlist = []
    for r in results:
        if r.get("disqualified"):
            continue
        if r["composite"] >= MIN_COMPOSITE_BUY and r["tech_score"] >= MIN_TECH_SCORE:
            picks.append(r)
        elif r["composite"] >= MIN_COMPOSITE_WATCHLIST:
            r["reason"] = r["tech_signals"][0] if r.get("tech_signals") else "Near threshold"
            watchlist.append(r)

    if top_n:
        picks = picks[:top_n]

    print(f"  Top picks: {len(picks)}")
    print(f"  Watchlist: {len(watchlist)}")
    print()

    # --- Risk warnings ---
    risk_warnings = []
    if market_adj < -5:
        risk_warnings.append("Broad market sentiment is negative — reduce position sizes")
    risk_warnings.append("Upcoming events (RBI policy, quarterly earnings) may cause volatility")
    risk_warnings.append("Always use stop losses — no prediction model is 100% accurate")

    # --- Generate report ---
    print("[5/5] Generating report...")
    report = generate_report(picks, watchlist, market_signals, risk_warnings)

    # Print to console
    print()
    print(report)

    # Save to file
    filepath = save_report(report)
    print(f"\nReport saved to: {filepath}")

    # Log picks to results.csv for tracking
    log_picks_to_csv(picks)

    return picks, watchlist


RESULTS_CSV = "results.csv"
RESULTS_COLUMNS = ["date", "symbol", "company_name", "composite", "tech_score",
                   "fund_score", "sent_score", "entry_price", "target", "stop_loss",
                   "action", "status", "actual_return", "days_held"]


def log_picks_to_csv(picks):
    """Append today's picks to results.csv for historical tracking."""
    file_exists = os.path.exists(RESULTS_CSV)
    date_str = datetime.now().strftime("%Y-%m-%d")

    with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULTS_COLUMNS)
        if not file_exists:
            writer.writeheader()
        for pick in picks:
            price = pick.get("price", 0)
            target = round(price * 1.10, 2) if price else 0
            stop_loss = round(price * 0.95, 2) if price else 0
            action = "BUY" if pick["composite"] >= 70 else "WATCH"
            writer.writerow({
                "date": date_str,
                "symbol": pick["ticker"],
                "company_name": pick.get("company_name", "N/A"),
                "composite": pick["composite"],
                "tech_score": pick["tech_score"],
                "fund_score": pick["fund_score"],
                "sent_score": pick["sent_score"],
                "entry_price": price,
                "target": target,
                "stop_loss": stop_loss,
                "action": action,
                "status": "open",
                "actual_return": "",
                "days_held": "",
            })
    if picks:
        print(f"Logged {len(picks)} picks to {RESULTS_CSV}")


def print_tracking_stats():
    """Print aggregate stats from past results if enough data exists."""
    if not os.path.exists(RESULTS_CSV):
        return
    try:
        df = pd.read_csv(RESULTS_CSV)
        closed = df[df["status"] == "closed"]
        total = len(df)
        print(f"\n{'=' * 60}")
        print(f"CUMULATIVE TRACKING STATS ({total} total picks logged)")
        print(f"{'=' * 60}")
        if len(closed) >= 5:
            wins = closed[closed["actual_return"].astype(float) > 0]
            win_rate = len(wins) / len(closed) * 100
            avg_return = closed["actual_return"].astype(float).mean()
            avg_days = closed["days_held"].astype(float).mean()
            print(f"  Closed trades: {len(closed)}")
            print(f"  Win rate:      {win_rate:.1f}%")
            print(f"  Avg return:    {avg_return:.2f}%")
            print(f"  Avg hold:      {avg_days:.1f} days")
        else:
            print(f"  Open picks: {len(df[df['status'] == 'open'])}")
            print(f"  Need {5 - len(closed)} more closed trades for full stats.")
        print()
    except Exception:
        pass


def is_market_hours():
    """Check if Indian market is open (Mon-Fri, 9:15 AM - 3:30 PM IST)."""
    try:
        from datetime import timezone, timedelta
        ist = timezone(timedelta(hours=5, minutes=30))
        now = datetime.now(ist)
        if now.weekday() >= 5:  # Sat/Sun
            return False
        market_open = now.replace(hour=9, minute=15, second=0, microsecond=0)
        market_close = now.replace(hour=15, minute=30, second=0, microsecond=0)
        return market_open <= now <= market_close
    except Exception:
        return True  # assume open if can't determine


def run_loop(interval_hours, quick=False, top_n=None):
    """
    Run analysis in a continuous loop.
    Analyzes every `interval_hours` hours. Prints countdown between runs.
    Press Ctrl+C to stop.
    """
    run_count = 0
    interval_secs = interval_hours * 3600

    print("=" * 60)
    print("AUTONOMOUS STOCK ANALYSIS — LOOP MODE")
    print(f"Interval: every {interval_hours} hour(s)")
    print("Press Ctrl+C to stop at any time.")
    print("=" * 60)
    print()

    try:
        while True:
            run_count += 1
            print(f"\n{'#' * 60}")
            print(f"# RUN #{run_count} — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"{'#' * 60}\n")

            market_open = is_market_hours()
            if not market_open:
                print("[INFO] Indian market is currently closed.")
                print("[INFO] Running analysis anyway (using last available data).\n")

            start = time.time()
            run_analysis(quick=quick, top_n=top_n)
            elapsed = time.time() - start
            print(f"Analysis completed in {elapsed:.1f}s")

            print_tracking_stats()

            # Countdown to next run
            next_run = datetime.now().timestamp() + interval_secs
            next_run_str = datetime.fromtimestamp(next_run).strftime("%H:%M:%S")
            print(f"\nNext run at {next_run_str} (in {interval_hours}h). Waiting...")
            print("Press Ctrl+C to stop.\n")

            # Sleep in small intervals so Ctrl+C is responsive
            remaining = interval_secs
            while remaining > 0:
                chunk = min(remaining, 60)
                time.sleep(chunk)
                remaining -= chunk
                mins_left = remaining / 60
                if remaining > 0 and int(remaining) % 600 == 0:
                    print(f"  ... {mins_left:.0f} min until next run", flush=True)

    except KeyboardInterrupt:
        print(f"\n\nStopped after {run_count} run(s). Results saved to {RESULTS_CSV}.")
        print_tracking_stats()


def main():
    parser = argparse.ArgumentParser(description="Stock Market Analysis Agent — Indian Markets")
    parser.add_argument("--quick", action="store_true", help="Quick mode: analyze NIFTY 50 only")
    parser.add_argument("--top", type=int, default=None, help="Show only top N picks")
    parser.add_argument("--loop", action="store_true", help="Run continuously in a loop")
    parser.add_argument("--interval", type=float, default=4.0, help="Hours between runs in loop mode (default: 4)")
    args = parser.parse_args()

    if args.loop:
        run_loop(args.interval, quick=args.quick, top_n=args.top)
    else:
        start = time.time()
        run_analysis(quick=args.quick, top_n=args.top)
        elapsed = time.time() - start
        print(f"Total analysis time: {elapsed:.1f}s")
        print_tracking_stats()


if __name__ == "__main__":
    main()
