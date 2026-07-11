import sys
import yfinance as yf

t = sys.argv[1] if len(sys.argv) > 1 else "MUTHOOTFIN.NS"
df = yf.Ticker(t).history(period="120d", interval="1d")
if df is None or df.empty:
    print(f"No data for {t}")
    sys.exit(0)

print(f"\n=== {t} ===")
print("Last 20 sessions:")
print(df[["Open","High","Low","Close","Volume"]].tail(20).to_string())

cur = df["Close"].iloc[-1]
peak = df["Close"].max()
peak_date = df["Close"].idxmax().strftime("%Y-%m-%d")

print(f"\nCurrent: Rs{cur:,.2f}")
for n in [1, 5, 10, 20, 30, 60, 90]:
    if len(df) > n:
        past = df["Close"].iloc[-(n+1)]
        chg = (cur - past) / past * 100
        print(f"  {n}d ago: Rs{past:,.2f}   change: {chg:+.2f}%")

print(f"\n120d peak: Rs{peak:,.2f} on {peak_date}")
print(f"From peak: {(cur/peak - 1)*100:+.2f}%")
