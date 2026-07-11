"""
One-shot rebalance: sell all negative positions and reinvest cash
into the top-scored stocks not currently held.
"""

from datetime import datetime

from portfolio import (
    load_portfolio, save_portfolio, get_live_price, portfolio_value,
    analyze_for_trading, execute_buys, print_portfolio_status,
    MAX_POSITIONS, MAX_POSITION_PCT, MIN_POSITION_PCT,
)
from strategy import MIN_COMPOSITE_BUY, MIN_TECH_SCORE


def force_sell_negatives(portfolio):
    """Sell every position currently in the red."""
    sells = []
    for ticker, pos in list(portfolio["positions"].items()):
        price = get_live_price(ticker)
        if price is None:
            continue
        entry = pos["avg_price"]
        pnl_pct = (price - entry) / entry * 100
        if pnl_pct < 0:
            sells.append((ticker, price, pnl_pct, "Forced rebalance: negative P&L"))

    for ticker, price, pnl_pct, reason in sells:
        pos = portfolio["positions"][ticker]
        qty = pos["qty"]
        proceeds = round(qty * price, 2)
        cost = round(qty * pos["avg_price"], 2)
        pnl = round(proceeds - cost, 2)

        portfolio["cash"] += proceeds
        portfolio["trade_history"].append({
            "ticker": ticker, "action": "SELL", "qty": qty, "price": price,
            "proceeds": proceeds, "cost_basis": cost, "pnl": pnl,
            "pnl_pct": round(pnl_pct, 2), "reason": reason,
            "entry_date": pos["entry_date"],
            "exit_date": datetime.now().strftime("%Y-%m-%d"),
            "days_held": (datetime.now() - datetime.strptime(pos["entry_date"], "%Y-%m-%d")).days,
        })
        del portfolio["positions"][ticker]

        sign = "+" if pnl >= 0 else ""
        print(f"  SELL  {ticker:20s}  {qty:>5} @ ₹{price:>10,.2f}  "
              f"P&L: {sign}₹{pnl:>10,.2f} ({pnl_pct:+.1f}%)  [{reason}]")
    return sells


def reinvest(portfolio, results):
    """Buy the highest-ranked stocks not currently held."""
    held = set(portfolio["positions"].keys())
    total_value = portfolio_value(portfolio)
    slots = MAX_POSITIONS - len(held)
    if slots <= 0:
        return []

    max_alloc = total_value * (MAX_POSITION_PCT / 100)
    min_alloc = total_value * (MIN_POSITION_PCT / 100)

    buys = []
    for r in results:
        if len(buys) >= slots:
            break
        if r["ticker"] in held:
            continue
        if r["composite"] < MIN_COMPOSITE_BUY or r["tech_score"] < MIN_TECH_SCORE:
            continue
        price = r["price"]
        if not price or price <= 0:
            continue

        # Use min(max_alloc, 90% of remaining cash) so we can fit multiple buys
        alloc = min(max_alloc, portfolio["cash"] * 0.95)
        if alloc < min_alloc:
            continue
        qty = int(alloc / price)
        if qty < 1:
            continue
        cost = round(qty * price, 2)
        if cost > portfolio["cash"]:
            continue

        buys.append({
            "ticker": r["ticker"],
            "company": r.get("company_name", "N/A"),
            "price": price, "qty": qty, "cost": cost,
            "composite": r["composite"], "tech_score": r["tech_score"],
            "fund_score": r["fund_score"], "sent_score": r["sent_score"],
        })

        portfolio["cash"] -= cost
        portfolio["positions"][r["ticker"]] = {
            "qty": qty, "avg_price": price,
            "entry_date": datetime.now().strftime("%Y-%m-%d"),
            "entry_composite": r["composite"],
        }
        print(f"  BUY   {r['ticker']:20s}  {qty:>5} @ ₹{price:>10,.2f}  "
              f"Cost: ₹{cost:>10,.2f}  [Comp: {r['composite']}, Tech: {r['tech_score']}]")

    return buys


def main():
    portfolio = load_portfolio()
    print("=" * 80)
    print(f"FORCED REBALANCE — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 80)

    print("\n[1/3] Selling negative positions...")
    sells = force_sell_negatives(portfolio)
    if not sells:
        print("  No negative positions to sell.")

    print("\n[2/3] Re-analyzing market for best opportunities...")
    results, market = analyze_for_trading()
    print(f"  Top 10 ranked picks:")
    for r in results[:10]:
        held = " (HELD)" if r["ticker"] in portfolio["positions"] else ""
        print(f"    {r['ticker']:20s}  Comp: {r['composite']:5.1f}  "
              f"Tech: {r['tech_score']:5.1f}  Fund: {r['fund_score']:5.1f}  "
              f"Sent: {r['sent_score']:5.1f}{held}")

    print("\n[3/3] Reinvesting cash in top picks...")
    buys = reinvest(portfolio, results)
    if not buys:
        print("  No qualifying new picks.")

    save_portfolio(portfolio)
    print_portfolio_status(portfolio)
    print("Portfolio saved to portfolio.json\n")


if __name__ == "__main__":
    main()
