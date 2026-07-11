"""Add fresh capital and buy a specific ticker."""
import sys
from datetime import datetime
import yfinance as yf

from portfolio import load_portfolio, save_portfolio, portfolio_value

ADD = 60_000
TICKER = "BSE.NS"

p = load_portfolio()
print(f"Cash before:    Rs {p['cash']:,.2f}")
p["cash"] += ADD
p["starting_cash"] += ADD
print(f"Added:          Rs {ADD:,.2f}")
print(f"Cash after:     Rs {p['cash']:,.2f}")
print(f"New starting:   Rs {p['starting_cash']:,.2f}")

# Get live price
df = yf.Ticker(TICKER).history(period="5d", interval="1d")
price = round(float(df["Close"].iloc[-1]), 2)
print(f"\n{TICKER} live price: Rs {price:,.2f}")

# Position sizing - use up to ~95% of available cash
budget = round(p["cash"] * 0.97, 2)
qty = int(budget / price)
cost = round(qty * price, 2)

if qty < 1 or cost > p["cash"]:
    print("ERROR: not enough cash for even 1 share.")
    sys.exit(1)

p["cash"] -= cost
p["positions"][TICKER] = {
    "qty": qty,
    "avg_price": price,
    "entry_date": datetime.now().strftime("%Y-%m-%d"),
    "entry_composite": 66.0,  # from earlier scan
}

print(f"\nBUY  {TICKER:<14} {qty} @ Rs{price:,.2f}  Cost: Rs{cost:,.2f}")

save_portfolio(p)
total = portfolio_value(p)
print(f"\nFinal cash:     Rs {p['cash']:,.2f}")
print(f"Total holdings: {len(p['positions'])}")
print(f"Total value:    Rs {total:,.2f}")
print("Saved.")
