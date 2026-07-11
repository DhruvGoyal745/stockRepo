"""Find low-priced smallcap stocks with high-quality momentum setups.

Criteria:
- Price < Rs 500 (low ticket size)
- Composite >= 60
- Tech score >= 70
- Strong trend (ADX in signals) OR strong momentum (ROC)
"""
from portfolio import analyze_for_trading, load_portfolio
from universe import NIFTY_SMALLCAP

p = load_portfolio()
held = set(p["positions"].keys())
results, _ = analyze_for_trading()

smallcap_set = set(NIFTY_SMALLCAP)
candidates = []
for r in results:
    if r["ticker"] not in smallcap_set:
        continue
    if r["price"] is None or r["price"] >= 500:
        continue
    if r["composite"] < 60 or r["tech_score"] < 70:
        continue
    sigs = " | ".join(r.get("tech_signals", []))
    is_momentum = ("Strong" in sigs) or ("ROC" in sigs and "weak" not in sigs.lower())
    if not is_momentum:
        continue
    candidates.append(r)

candidates.sort(key=lambda r: r["composite"], reverse=True)

print()
print("=" * 110)
print("LOW-PRICE SMALLCAP MOMENTUM PICKS  (Price < Rs 500, Tech >= 70, strong trend/momentum)")
print("=" * 110)
print(f"{'Ticker':<16} {'Comp':>6} {'Tech':>6} {'Fund':>6} {'Sent':>6} {'Price':>9}  Signals")
print("-" * 110)

for r in candidates[:20]:
    short = []
    for s in r.get("tech_signals", []):
        if any(k in s for k in ["Strong", "ROC", "52-week", "MACD", "EMA"]):
            short.append(s)
    print(f"{r['ticker']:<16} {r['composite']:>6.1f} {r['tech_score']:>6.1f} "
          f"{r['fund_score']:>6.1f} {r['sent_score']:>6.1f} "
          f"Rs{r['price']:>7,.2f}  {' | '.join(short[:3])}")

print(f"\nTotal candidates: {len(candidates)}")
