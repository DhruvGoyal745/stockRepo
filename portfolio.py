"""
Virtual Portfolio Simulator — Daily stock trading with virtual money.

Starts with a virtual cash balance, analyzes stocks daily using the
strategy scoring engine, makes BUY/SELL decisions, and tracks P&L.

Usage:
    python portfolio.py                  # Run daily analysis & trade
    python portfolio.py --status         # Show current portfolio
    python portfolio.py --reset          # Reset portfolio to starting cash
    python portfolio.py --history        # Show trade history
"""

import argparse
import json
import os
import sys
from datetime import datetime

import yfinance as yf

from strategy import (
    TECH_WEIGHT, FUND_WEIGHT, SENT_WEIGHT,
    MIN_COMPOSITE_BUY, MIN_TECH_SCORE,
    STOP_LOSS_PCT, TARGET_RETURN_PCT,
)

PORTFOLIO_FILE = "portfolio.json"
STARTING_CASH = 1_000_000  # ₹10 lakh

# --- Position sizing ---
MAX_POSITIONS = 10           # max stocks to hold at once
MAX_POSITION_PCT = 15.0      # max % of portfolio in one stock
MIN_POSITION_PCT = 5.0       # min % of portfolio to allocate


def load_portfolio():
    """Load portfolio state from disk."""
    if os.path.exists(PORTFOLIO_FILE):
        with open(PORTFOLIO_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return create_portfolio()


def create_portfolio():
    """Create a fresh portfolio."""
    return {
        "cash": STARTING_CASH,
        "starting_cash": STARTING_CASH,
        "positions": {},       # ticker -> {qty, avg_price, entry_date, entry_composite}
        "trade_history": [],   # list of completed trades
        "daily_values": [],    # date -> total portfolio value
        "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "last_updated": None,
    }


def save_portfolio(portfolio):
    """Persist portfolio to disk."""
    portfolio["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    with open(PORTFOLIO_FILE, "w", encoding="utf-8") as f:
        json.dump(portfolio, f, indent=2, ensure_ascii=False)


def get_live_price(ticker):
    """Fetch current market price for a ticker."""
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period="5d", interval="1d")
        if df is not None and len(df) > 0:
            price = df["Close"].iloc[-1]
            return round(price.item() if hasattr(price, "item") else float(price), 2)
    except Exception:
        pass
    return None


def portfolio_value(portfolio):
    """Calculate total portfolio value (cash + holdings)."""
    total = portfolio["cash"]
    for ticker, pos in portfolio["positions"].items():
        price = get_live_price(ticker)
        if price:
            total += price * pos["qty"]
        else:
            # Use last known price if live fetch fails
            total += pos["avg_price"] * pos["qty"]
    return round(total, 2)


def analyze_for_trading():
    """Run the analysis pipeline and return scored stocks."""
    from analyze import analyze_stock
    from sentiment import get_market_sentiment
    from universe import get_universe

    market_adj, market_signals = get_market_sentiment()
    universe = get_universe()

    results = []
    total = len(universe)
    for i, ticker in enumerate(universe, 1):
        pct = i / total * 100
        print(f"\r  Scanning {ticker:20s} ({i}/{total}, {pct:.0f}%)", end="", flush=True)
        result = analyze_stock(ticker, market_adj)
        if result and not result.get("disqualified"):
            results.append(result)
    print(f"\r  Scanned {total} stocks, {len(results)} passed filters.{' ' * 30}")

    results.sort(key=lambda x: x["composite"], reverse=True)
    return results, market_signals


def decide_sells(portfolio, results):
    """Decide which positions to sell based on current analysis."""
    sells = []
    results_by_ticker = {r["ticker"]: r for r in results}

    for ticker, pos in list(portfolio["positions"].items()):
        price = get_live_price(ticker)
        if price is None:
            continue

        entry = pos["avg_price"]
        pnl_pct = (price - entry) / entry * 100
        reason = None

        # Stop loss hit
        if pnl_pct <= -STOP_LOSS_PCT:
            reason = f"STOP LOSS hit ({pnl_pct:+.1f}%)"

        # Target hit
        elif pnl_pct >= TARGET_RETURN_PCT:
            reason = f"TARGET hit ({pnl_pct:+.1f}%)"

        # Score degraded — stock no longer qualifies
        elif ticker in results_by_ticker:
            r = results_by_ticker[ticker]
            if r["composite"] < 55 or r["tech_score"] < 40:
                reason = f"Score degraded (composite={r['composite']}, tech={r['tech_score']})"
        else:
            # Stock didn't even pass filters anymore
            reason = "Dropped from analysis (failed filters)"

        # Holding too long (> 30 trading days ≈ 6 weeks)
        if reason is None:
            entry_date = datetime.strptime(pos["entry_date"], "%Y-%m-%d")
            days_held = (datetime.now() - entry_date).days
            if days_held > 45:
                reason = f"Max holding period exceeded ({days_held} days)"

        if reason:
            sells.append((ticker, price, pnl_pct, reason))

    return sells


def decide_buys(portfolio, results):
    """Decide which new stocks to buy."""
    buys = []
    total_value = portfolio_value(portfolio)
    current_positions = set(portfolio["positions"].keys())
    num_positions = len(current_positions)

    if num_positions >= MAX_POSITIONS:
        return buys

    slots_available = MAX_POSITIONS - num_positions
    max_alloc = total_value * (MAX_POSITION_PCT / 100)
    min_alloc = total_value * (MIN_POSITION_PCT / 100)

    for r in results:
        if len(buys) >= slots_available:
            break
        if r["ticker"] in current_positions:
            continue

        # Only buy strong signals
        if r["composite"] < MIN_COMPOSITE_BUY or r["tech_score"] < MIN_TECH_SCORE:
            continue

        price = r["price"]
        if price is None or price <= 0:
            continue

        # Size the position
        alloc = min(max_alloc, portfolio["cash"] * 0.90)  # never use >90% of remaining cash
        alloc = max(min_alloc, alloc)

        if alloc > portfolio["cash"]:
            continue  # not enough cash

        qty = int(alloc / price)
        if qty < 1:
            continue

        buys.append({
            "ticker": r["ticker"],
            "company": r.get("company_name", "N/A"),
            "price": price,
            "qty": qty,
            "cost": round(qty * price, 2),
            "composite": r["composite"],
            "tech_score": r["tech_score"],
            "fund_score": r["fund_score"],
            "sent_score": r["sent_score"],
        })

    return buys


def execute_sells(portfolio, sells):
    """Execute sell orders and update portfolio."""
    for ticker, price, pnl_pct, reason in sells:
        pos = portfolio["positions"][ticker]
        qty = pos["qty"]
        proceeds = round(qty * price, 2)
        cost = round(qty * pos["avg_price"], 2)
        pnl = round(proceeds - cost, 2)

        portfolio["cash"] += proceeds

        # Log trade
        portfolio["trade_history"].append({
            "ticker": ticker,
            "action": "SELL",
            "qty": qty,
            "price": price,
            "proceeds": proceeds,
            "cost_basis": cost,
            "pnl": pnl,
            "pnl_pct": round(pnl_pct, 2),
            "reason": reason,
            "entry_date": pos["entry_date"],
            "exit_date": datetime.now().strftime("%Y-%m-%d"),
            "days_held": (datetime.now() - datetime.strptime(pos["entry_date"], "%Y-%m-%d")).days,
        })

        del portfolio["positions"][ticker]

        sign = "+" if pnl >= 0 else ""
        print(f"  SELL  {ticker:20s}  {qty:>5} shares @ ₹{price:>10,.2f}  "
              f"P&L: {sign}₹{pnl:>10,.2f} ({pnl_pct:+.1f}%)  [{reason}]")


def execute_buys(portfolio, buys):
    """Execute buy orders and update portfolio."""
    for b in buys:
        ticker = b["ticker"]
        qty = b["qty"]
        price = b["price"]
        cost = b["cost"]

        if cost > portfolio["cash"]:
            continue

        portfolio["cash"] -= cost
        portfolio["positions"][ticker] = {
            "qty": qty,
            "avg_price": price,
            "entry_date": datetime.now().strftime("%Y-%m-%d"),
            "entry_composite": b["composite"],
        }

        print(f"  BUY   {b['ticker']:20s}  {qty:>5} shares @ ₹{price:>10,.2f}  "
              f"Cost: ₹{cost:>10,.2f}  [Composite: {b['composite']}, Tech: {b['tech_score']}]")


def print_portfolio_status(portfolio):
    """Print current portfolio status."""
    print()
    print("=" * 80)
    print("VIRTUAL PORTFOLIO STATUS")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 80)
    print()

    starting = portfolio["starting_cash"]
    cash = portfolio["cash"]
    positions = portfolio["positions"]

    # Holdings table
    holdings_value = 0
    unrealized_pnl = 0

    if positions:
        print(f"{'Stock':<20} {'Qty':>6} {'Avg Price':>12} {'CMP':>12} "
              f"{'Value':>14} {'P&L':>14} {'P&L%':>8} {'Days':>5}")
        print("-" * 95)

        for ticker, pos in sorted(positions.items()):
            price = get_live_price(ticker)
            if price is None:
                price = pos["avg_price"]

            qty = pos["qty"]
            avg = pos["avg_price"]
            value = round(qty * price, 2)
            cost = round(qty * avg, 2)
            pnl = round(value - cost, 2)
            pnl_pct = (price - avg) / avg * 100
            days = (datetime.now() - datetime.strptime(pos["entry_date"], "%Y-%m-%d")).days

            holdings_value += value
            unrealized_pnl += pnl

            sign = "+" if pnl >= 0 else ""
            print(f"{ticker:<20} {qty:>6} {avg:>12,.2f} {price:>12,.2f} "
                  f"₹{value:>12,.2f} {sign}₹{pnl:>11,.2f} {pnl_pct:>+7.1f}% {days:>5}")

        print("-" * 95)
    else:
        print("  No open positions.")
        print()

    total_value = cash + holdings_value
    total_pnl = total_value - starting
    total_pnl_pct = (total_pnl / starting) * 100

    print()
    print(f"  Cash:              ₹{cash:>14,.2f}")
    print(f"  Holdings Value:    ₹{holdings_value:>14,.2f}")
    print(f"  Unrealized P&L:    ₹{unrealized_pnl:>14,.2f}")
    print(f"                     {'─' * 18}")
    print(f"  Total Value:       ₹{total_value:>14,.2f}")
    print(f"  Starting Capital:  ₹{starting:>14,.2f}")
    print(f"  Total P&L:         ₹{total_pnl:>14,.2f} ({total_pnl_pct:+.2f}%)")
    print()

    # Record daily value
    today = datetime.now().strftime("%Y-%m-%d")
    daily = portfolio.get("daily_values", [])
    if not daily or daily[-1]["date"] != today:
        daily.append({"date": today, "value": total_value})
        portfolio["daily_values"] = daily

    return total_value


def print_trade_history(portfolio):
    """Print completed trade history."""
    trades = portfolio.get("trade_history", [])
    if not trades:
        print("\n  No completed trades yet.\n")
        return

    print()
    print("=" * 100)
    print("TRADE HISTORY")
    print("=" * 100)
    print()
    print(f"{'Date':<12} {'Stock':<18} {'Qty':>6} {'Entry':>10} {'Exit':>10} "
          f"{'P&L':>12} {'P&L%':>8} {'Days':>5}  Reason")
    print("-" * 100)

    total_pnl = 0
    wins = 0
    losses = 0

    for t in trades:
        pnl = t["pnl"]
        total_pnl += pnl
        if pnl >= 0:
            wins += 1
        else:
            losses += 1

        sign = "+" if pnl >= 0 else ""
        print(f"{t['exit_date']:<12} {t['ticker']:<18} {t['qty']:>6} "
              f"₹{t.get('cost_basis', 0) / t['qty']:>9,.2f} ₹{t['price']:>9,.2f} "
              f"{sign}₹{pnl:>10,.2f} {t['pnl_pct']:>+7.1f}% {t['days_held']:>5}  {t['reason']}")

    print("-" * 100)
    total_trades = wins + losses
    win_rate = (wins / total_trades * 100) if total_trades > 0 else 0
    sign = "+" if total_pnl >= 0 else ""
    print(f"  Total trades: {total_trades}  |  Wins: {wins}  |  Losses: {losses}  "
          f"|  Win rate: {win_rate:.1f}%  |  Net P&L: {sign}₹{total_pnl:,.2f}")
    print()


def print_daily_values(portfolio):
    """Print daily portfolio value history."""
    daily = portfolio.get("daily_values", [])
    if not daily:
        print("\n  No daily values recorded yet.\n")
        return

    print()
    print("PORTFOLIO VALUE HISTORY")
    print("-" * 40)
    starting = portfolio["starting_cash"]
    for d in daily:
        val = d["value"]
        pnl_pct = (val - starting) / starting * 100
        sign = "+" if pnl_pct >= 0 else ""
        print(f"  {d['date']}  ₹{val:>14,.2f}  {sign}{pnl_pct:.2f}%")
    print()


def run_daily_trading():
    """Main daily trading loop — analyze, sell losers, buy winners."""
    portfolio = load_portfolio()

    print()
    print("=" * 80)
    print("VIRTUAL PORTFOLIO — DAILY TRADING SESSION")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"Starting Capital: ₹{portfolio['starting_cash']:,.2f}")
    print("=" * 80)
    print()

    # Step 1: Analyze all stocks
    print("[1/4] Analyzing stock market...")
    results, market_signals = analyze_for_trading()
    print()

    for sig in market_signals:
        print(f"  {sig}")
    print()

    # Step 2: Check existing positions — decide sells
    print("[2/4] Reviewing open positions...")
    sells = decide_sells(portfolio, results)
    if sells:
        execute_sells(portfolio, sells)
    else:
        print("  No positions to sell today.")
    print()

    # Step 3: Find new buys
    print("[3/4] Finding new opportunities...")
    buys = decide_buys(portfolio, results)
    if buys:
        execute_buys(portfolio, buys)
    else:
        print("  No new buys today (fully invested or no qualifying stocks).")
    print()

    # Step 4: Portfolio status
    print("[4/4] Portfolio summary...")
    print_portfolio_status(portfolio)

    save_portfolio(portfolio)
    print(f"Portfolio saved to {PORTFOLIO_FILE}")


def main():
    parser = argparse.ArgumentParser(description="Virtual Portfolio Simulator")
    parser.add_argument("--status", action="store_true", help="Show current portfolio")
    parser.add_argument("--reset", action="store_true", help="Reset portfolio")
    parser.add_argument("--history", action="store_true", help="Show trade history")
    parser.add_argument("--values", action="store_true", help="Show daily value history")
    args = parser.parse_args()

    if args.reset:
        portfolio = create_portfolio()
        save_portfolio(portfolio)
        print(f"Portfolio reset. Starting cash: ₹{STARTING_CASH:,.2f}")
        return

    if args.status:
        portfolio = load_portfolio()
        print_portfolio_status(portfolio)
        save_portfolio(portfolio)
        return

    if args.history:
        portfolio = load_portfolio()
        print_trade_history(portfolio)
        return

    if args.values:
        portfolio = load_portfolio()
        print_daily_values(portfolio)
        return

    # Default: run daily trading session
    run_daily_trading()


if __name__ == "__main__":
    main()
