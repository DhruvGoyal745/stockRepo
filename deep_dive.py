"""Deep-dive on a single ticker."""
import sys
import yfinance as yf
from analyze import analyze_stock
from sentiment import get_market_sentiment

ticker = sys.argv[1] if len(sys.argv) > 1 else "AUBANK.NS"

print(f"\n{'=' * 70}\nDEEP DIVE: {ticker}\n{'=' * 70}\n")

market_adj, _ = get_market_sentiment()
r = analyze_stock(ticker, market_adj)

if not r:
    print("No data.")
    sys.exit(1)

print(f"Company:        {r.get('company_name', 'N/A')}")
print(f"Sector:         {r.get('sector', 'N/A')}")
print(f"Current Price:  Rs {r.get('price', 0):,.2f}")
print(f"\n--- SCORES ---")
print(f"Composite:      {r['composite']:.1f}")
print(f"Technical:      {r['tech_score']:.1f}")
print(f"Fundamental:    {r['fund_score']:.1f}")
print(f"Sentiment:      {r['sent_score']:.1f}")

print(f"\n--- TECHNICAL SIGNALS ---")
for s in r.get("tech_signals", []):
    print(f"  - {s}")

print(f"\n--- FUNDAMENTAL SIGNALS ---")
for s in r.get("fund_signals", []):
    print(f"  - {s}")

print(f"\n--- SENTIMENT SIGNALS ---")
for s in r.get("sent_signals", []):
    print(f"  - {s}")

# Yahoo Finance recommendation
print(f"\n--- YAHOO ANALYST DATA ---")
try:
    info = yf.Ticker(ticker).info
    print(f"  Recommendation:    {info.get('recommendationKey', 'N/A')}")
    print(f"  # of analysts:     {info.get('numberOfAnalystOpinions', 'N/A')}")
    print(f"  Mean target:       Rs {info.get('targetMeanPrice', 0)}")
    print(f"  High target:       Rs {info.get('targetHighPrice', 0)}")
    print(f"  Low target:        Rs {info.get('targetLowPrice', 0)}")
    print(f"  52W high:          Rs {info.get('fiftyTwoWeekHigh', 0)}")
    print(f"  52W low:           Rs {info.get('fiftyTwoWeekLow', 0)}")
    print(f"  PE (trailing):     {info.get('trailingPE', 'N/A')}")
    print(f"  PE (forward):      {info.get('forwardPE', 'N/A')}")
    print(f"  ROE:               {info.get('returnOnEquity', 0) * 100:.1f}%" if info.get('returnOnEquity') else "  ROE: N/A")
    print(f"  Profit margin:     {info.get('profitMargins', 0) * 100:.1f}%" if info.get('profitMargins') else "  Profit margin: N/A")
except Exception as e:
    print(f"  Error: {e}")
