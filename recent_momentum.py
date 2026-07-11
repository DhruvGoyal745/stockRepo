"""Quick recent-momentum check for a list of tickers."""
import sys
import yfinance as yf

tickers = sys.argv[1:] if len(sys.argv) > 1 else [
    "PERSISTENT.NS","TRENT.NS","COFORGE.NS","LUPIN.NS","BPCL.NS",
    "SUZLON.NS","ICICIGI.NS","HAL.NS","MPHASIS.NS","ULTRACEMCO.NS",
    "ICICIBANK.NS","KOTAKBANK.NS","LICI.NS","ADANIENT.NS","OFSS.NS",
]

print(f"{'Ticker':<14} {'Price':>10}  {'1d%':>7} {'5d%':>7} {'10d%':>7} {'20d%':>7}  Status")
print("-" * 80)
for t in tickers:
    df = yf.Ticker(t).history(period="35d", interval="1d")
    if df is None or len(df) < 22:
        continue
    cur = df["Close"].iloc[-1]
    d1 = (cur - df["Close"].iloc[-2]) / df["Close"].iloc[-2] * 100
    d5 = (cur - df["Close"].iloc[-6]) / df["Close"].iloc[-6] * 100
    d10 = (cur - df["Close"].iloc[-11]) / df["Close"].iloc[-11] * 100
    d20 = (cur - df["Close"].iloc[-21]) / df["Close"].iloc[-21] * 100

    if d10 < -8:
        status = "DOWNTREND"
    elif d10 < -3:
        status = "Weak"
    elif d10 > 5:
        status = "Strong uptrend"
    elif d10 > 0:
        status = "Uptrend"
    else:
        status = "Sideways"

    print(f"{t:<14} Rs{cur:>8,.0f}  {d1:>+6.1f}% {d5:>+6.1f}% {d10:>+6.1f}% {d20:>+6.1f}%  {status}")
