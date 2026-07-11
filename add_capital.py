"""Add fresh capital and invest in top-ranked new picks."""
import json
from datetime import datetime
from portfolio import (
    load_portfolio, save_portfolio, analyze_for_trading,
    portfolio_value, MAX_POSITION_PCT, MIN_POSITION_PCT,
)

ADD_AMOUNT = 120_000

p = load_portfolio()
print(f"Cash before: Rs {p['cash']:,.2f}")
p["cash"] += ADD_AMOUNT
p["starting_cash"] += ADD_AMOUNT  # bump cost basis so P&L stays meaningful
print(f"Added: Rs {ADD_AMOUNT:,.2f}")
print(f"Cash after: Rs {p['cash']:,.2f}")
print(f"New starting capital: Rs {p['starting_cash']:,.2f}")
print()

print("Analyzing market for best new picks...")
results, _ = analyze_for_trading()
held = set(p["positions"].keys())

total_value = portfolio_value(p)
max_alloc = total_value * (MAX_POSITION_PCT / 100)
min_alloc = total_value * (MIN_POSITION_PCT / 100)
print(f"\nTotal portfolio value: Rs {total_value:,.2f}")
print(f"Max per position (15%): Rs {max_alloc:,.2f}")
print(f"Min per position  (5%): Rs {min_alloc:,.2f}\n")

# Pick best new opportunities not currently held
candidates = [r for r in results if r["ticker"] not in held and r["composite"] >= 65 and r["tech_score"] >= 55]

print(f"Top 5 new candidates (not held):")
for r in candidates[:5]:
    print(f"  {r['ticker']:<14} Comp: {r['composite']:5.1f}  Tech: {r['tech_score']:5.1f}  Price: Rs{r['price']:>9,.2f}")
print()

bought = []
for r in candidates:
    if p["cash"] < min_alloc:
        break
    alloc = min(max_alloc, p["cash"] * 0.97)
    if alloc < min_alloc:
        continue
    qty = int(alloc / r["price"])
    if qty < 1:
        continue
    cost = round(qty * r["price"], 2)
    if cost > p["cash"]:
        continue

    p["cash"] -= cost
    p["positions"][r["ticker"]] = {
        "qty": qty,
        "avg_price": r["price"],
        "entry_date": datetime.now().strftime("%Y-%m-%d"),
        "entry_composite": r["composite"],
    }
    bought.append((r["ticker"], qty, r["price"], cost, r["composite"]))
    print(f"  BUY  {r['ticker']:<14} {qty:>4} @ Rs{r['price']:>9,.2f}  Cost: Rs{cost:>11,.2f}  [Comp {r['composite']:.1f}]")

if not bought:
    print("  No new buys — cash too small or no qualifying candidates.")

save_portfolio(p)
print(f"\nFinal cash: Rs {p['cash']:,.2f}")
print(f"Positions held: {len(p['positions'])}")
print("Saved.")
