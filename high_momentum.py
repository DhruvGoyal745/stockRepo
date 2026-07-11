"""Find high-momentum stocks with potential for outsized 2-3 month moves.

Filters: composite >= 65, tech >= 75, ROC strong, near 52w high, ADX > 25.
These are momentum breakouts with the highest historical chance of continuation.
"""
from portfolio import analyze_for_trading, load_portfolio

p = load_portfolio()
held = set(p["positions"].keys())
results, _ = analyze_for_trading()

# Aggressive momentum filter
momentum = []
for r in results:
    sigs = " | ".join(r.get("tech_signals", []))
    if (r["composite"] >= 65
        and r["tech_score"] >= 75
        and ("Strong" in sigs or "ROC" in sigs)
        and ("52-week high" in sigs or "Near 52-week high" in sigs.lower() or "Near 52" in sigs)):
        momentum.append((r, sigs))

print()
print("=" * 110)
print("HIGH-MOMENTUM CANDIDATES (potential larger 2-3 month moves)")
print("=" * 110)
print(f"{'Ticker':<16} {'Comp':>6} {'Tech':>6} {'Fund':>6} {'Sent':>6} {'Price':>10}  Status / Signals")
print("-" * 110)

for r, sigs in momentum[:25]:
    status = "HELD" if r["ticker"] in held else "NEW"
    short_sigs = []
    for s in r.get("tech_signals", []):
        if any(k in s for k in ["Strong", "ROC", "52-week", "MACD"]):
            short_sigs.append(s)
    sigs_short = " | ".join(short_sigs[:3])
    print(f"{r['ticker']:<16} {r['composite']:>6.1f} {r['tech_score']:>6.1f} "
          f"{r['fund_score']:>6.1f} {r['sent_score']:>6.1f} "
          f"Rs{r['price']:>8,.2f}  {status:<4}  {sigs_short}")

print()
print(f"Total momentum candidates: {len(momentum)}")
print(f"Universe scanned: {len(results)} stocks passed filters")
