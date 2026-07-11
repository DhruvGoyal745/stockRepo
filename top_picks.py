"""Quick: show top 15 picks vs current holdings."""
from portfolio import analyze_for_trading, load_portfolio

p = load_portfolio()
held = set(p["positions"].keys())
results, _ = analyze_for_trading()

print()
print("=" * 90)
print("TOP 15 RANKED PICKS (current strategy)")
print("=" * 90)
print(f"{'Ticker':<18} {'Comp':>6} {'Tech':>6} {'Fund':>6} {'Sent':>6} {'Price':>12}  Status")
print("-" * 90)
for x in results[:15]:
    status = "HELD" if x["ticker"] in held else ""
    print(f"{x['ticker']:<18} {x['composite']:>6.1f} {x['tech_score']:>6.1f} "
          f"{x['fund_score']:>6.1f} {x['sent_score']:>6.1f} "
          f"Rs{x['price']:>10,.2f}  {status}")

print()
print("=== CURRENT HOLDINGS RANKED ===")
held_results = [r for r in results if r["ticker"] in held]
held_results.sort(key=lambda r: r["composite"], reverse=True)
for r in held_results:
    print(f"  {r['ticker']:<18} Comp:{r['composite']:5.1f}")
missing = held - {r["ticker"] for r in results}
for t in missing:
    print(f"  {t:<18} (DROPPED FROM RANKINGS)")
