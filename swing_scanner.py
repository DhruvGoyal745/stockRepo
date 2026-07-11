"""Swing-trading scanner for low-capital, short-horizon (5-20 day) trades.

REPLACES the broken `adjusted_forecast` approach with a real multi-factor model:

  1. LIQUIDITY GATE     — avg daily turnover >= MIN_TURNOVER_CR
  2. TREND GATE         — Stage 2 (price > 50MA > 200MA, 200MA rising)
  3. MOMENTUM RANK      — 6-month return percentile vs universe (Jegadeesh-Titman)
  4. RELATIVE STRENGTH  — return vs ^NSEI over 20d AND 60d
  5. SETUP TRIGGER      — one of: BREAKOUT / PULLBACK / OVERSOLD-BOUNCE
  6. ATR RISK MODEL     — stop = entry - 1.5*ATR, target = entry + 3*ATR (R:R 2:1)
  7. COMPOSITE SCORE    — weighted rank, NO arbitrary % "forecast"

Output: top setups with EXPLICIT entry / stop / target, position-size suggestion
for given capital, sorted by edge × probability.
"""
import sys
import io
import time
import numpy as np
import pandas as pd
import yfinance as yf

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from universe import get_universe

# === Tunable parameters (OPTIMIZED via optimize_swing.py, Set #1, fitness 1.29) ===
# Backtest: 184 trades, hit_rate 60.3%, avg/trade +4.61%, Sharpe 0.33, MDD -62%
LOOKBACK_DAYS       = 400          # ~18 months
MIN_TURNOVER_CR     = 10.8         # min Rs 10.8 crore daily traded value (tuned)
MIN_PRICE           = 30
INDEX_TICKER        = "^NSEI"      # Nifty 50 for relative-strength benchmark
ATR_PERIOD          = 14
STOP_ATR_MULT       = 2.886        # tuned (was 1.5)
TARGET_ATR_MULT     = 4.567        # tuned (R:R ~1.58, was 3.0)
TIMEOUT_DAYS        = 25           # tuned exit horizon
MA200_MIN_RISE_PCT  = 1.311        # tuned stricter trend filter
BREAKOUT_PCT_OF_52WH = 95.374      # tuned (was 97)
BREAKOUT_VOL_RATIO  = 1.915        # tuned (was 1.3)
W_MOM   = 0.260
W_RS60  = 0.251
W_RS20  = 0.310                    # tuned: short-term RS most important
W_SETUP = 0.179
TOP_N               = 15

# === Helpers ===

def fetch(ticker, days=LOOKBACK_DAYS):
    df = yf.Ticker(ticker).history(period=f"{days}d", interval="1d", auto_adjust=True)
    if df is None or len(df) < 220:
        return None
    return df

def atr(df, period=ATR_PERIOD):
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return tr.rolling(period).mean().iloc[-1]

def rsi(close, period=14):
    delta = pd.Series(close).diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).iloc[-1]

def ema(s, span):
    return pd.Series(s).ewm(span=span, adjust=False).mean()

# === Per-stock analysis ===

def analyze(ticker, index_returns):
    df = fetch(ticker)
    if df is None:
        return None
    close = df["Close"].values
    high = df["High"].values
    low = df["Low"].values
    vol = df["Volume"].values
    cur = close[-1]

    if cur < MIN_PRICE:
        return {"ticker": ticker, "reject": "price<min"}

    # Liquidity (last 20 days avg traded value in Rs crore)
    turnover_cr = (close[-20:] * vol[-20:]).mean() / 1e7
    if turnover_cr < MIN_TURNOVER_CR:
        return {"ticker": ticker, "reject": f"illiquid {turnover_cr:.1f}cr"}

    # Trend gate (Stage 2: price > 50MA > 200MA, 200MA rising by tuned %)
    ma50 = pd.Series(close).rolling(50).mean().iloc[-1]
    ma200_now = pd.Series(close).rolling(200).mean().iloc[-1]
    ma200_30dago = pd.Series(close).rolling(200).mean().iloc[-31]
    ma200_rising = ma200_now > ma200_30dago * (1 + MA200_MIN_RISE_PCT / 100)
    if not (cur > ma50 > ma200_now and ma200_rising):
        return {"ticker": ticker, "reject": "not Stage 2"}

    # Momentum (6-month return excluding last month — classic 12-1 / 6-1)
    if len(close) < 132:
        return {"ticker": ticker, "reject": "insufficient history"}
    mom_6m = (close[-21] - close[-126]) / close[-126] * 100   # 6m ago to 1m ago
    mom_3m = (close[-21] - close[-63]) / close[-63] * 100

    # Relative strength vs index over 20d and 60d
    stock_20 = (cur - close[-21]) / close[-21] * 100
    stock_60 = (cur - close[-61]) / close[-61] * 100
    idx_20 = index_returns["20d"]
    idx_60 = index_returns["60d"]
    rs_20 = stock_20 - idx_20
    rs_60 = stock_60 - idx_60

    # Recent action
    roc5 = (cur - close[-6]) / close[-6] * 100
    roc10 = (cur - close[-11]) / close[-11] * 100
    cur_rsi = float(rsi(close))
    if np.isnan(cur_rsi):
        cur_rsi = 50

    high_52w = pd.Series(close).rolling(252).max().iloc[-1]
    pct_of_52wh = cur / high_52w * 100
    a = float(atr(df))

    # Volume confirmation: today's volume vs 50-day avg
    avg_vol_50 = pd.Series(vol).rolling(50).mean().iloc[-1]
    vol_ratio = vol[-1] / avg_vol_50 if avg_vol_50 > 0 else 0

    # Setup detection
    setup = None
    setup_strength = 0

    # 1. BREAKOUT — within tuned % of 52w high, on tuned volume ratio in last 5 days
    recent_vol_ratio = (vol[-5:] / avg_vol_50).max()
    if pct_of_52wh >= BREAKOUT_PCT_OF_52WH and recent_vol_ratio >= BREAKOUT_VOL_RATIO and roc10 > 0:
        setup = "BREAKOUT"
        setup_strength = 3 + min(2, recent_vol_ratio - BREAKOUT_VOL_RATIO)

    # 2. PULLBACK — uptrend, RSI 40-55, within 5% above 20EMA
    ema20 = ema(close, 20).iloc[-1]
    if 40 <= cur_rsi <= 55 and 0 <= (cur - ema20) / ema20 * 100 <= 5 and pct_of_52wh >= 80:
        if setup is None or setup_strength < 3:
            setup = "PULLBACK"
            setup_strength = 3

    # 3. BOUNCE — strong stock, RSI bounced from <35 to 35-50, MACD turning up
    macd_line = ema(close, 12) - ema(close, 26)
    macd_sig = macd_line.ewm(span=9, adjust=False).mean()
    macd_turning_up = macd_line.iloc[-1] > macd_line.iloc[-2] and macd_line.iloc[-1] > macd_sig.iloc[-1]
    if 35 <= cur_rsi <= 50 and macd_turning_up and pct_of_52wh >= 75 and roc5 > 0:
        if setup is None:
            setup = "BOUNCE"
            setup_strength = 2

    if setup is None:
        return {"ticker": ticker, "reject": "no setup"}

    # Trade plan
    entry = cur
    stop = entry - STOP_ATR_MULT * a
    target = entry + TARGET_ATR_MULT * a
    risk_pct = (entry - stop) / entry * 100
    reward_pct = (target - entry) / entry * 100

    return {
        "ticker": ticker,
        "price": round(cur, 2),
        "setup": setup,
        "setup_strength": round(setup_strength, 2),
        "mom_6m": round(mom_6m, 2),
        "mom_3m": round(mom_3m, 2),
        "rs_20": round(rs_20, 2),
        "rs_60": round(rs_60, 2),
        "roc5": round(roc5, 2),
        "roc10": round(roc10, 2),
        "rsi": round(cur_rsi, 1),
        "vol_ratio": round(vol_ratio, 2),
        "pct_52wh": round(pct_of_52wh, 1),
        "atr": round(a, 2),
        "atr_pct": round(a / cur * 100, 2),
        "turnover_cr": round(turnover_cr, 1),
        "entry": round(entry, 2),
        "stop": round(stop, 2),
        "target": round(target, 2),
        "risk_pct": round(risk_pct, 2),
        "reward_pct": round(reward_pct, 2),
        "reject": None,
    }

# === Composite scoring ===

def rank_pct(values, x):
    """Percentile rank (0-100) of x in values."""
    arr = np.asarray(values)
    return float((arr < x).mean() * 100)

def compute_scores(rows):
    """Add composite_score using percentile ranks within the candidate set.
    Weights tuned via optimize_swing.py (Set #1)."""
    if not rows:
        return rows
    mom6 = [r["mom_6m"] for r in rows]
    rs60 = [r["rs_60"] for r in rows]
    rs20 = [r["rs_20"] for r in rows]
    setup_w = {"BREAKOUT": 1.0, "PULLBACK": 0.85, "BOUNCE": 0.7}
    for r in rows:
        mom_rank = rank_pct(mom6, r["mom_6m"])
        rs60_rank = rank_pct(rs60, r["rs_60"])
        rs20_rank = rank_pct(rs20, r["rs_20"])
        r["composite_score"] = round(
            (W_MOM * mom_rank +
             W_RS60 * rs60_rank +
             W_RS20 * rs20_rank +
             W_SETUP * (r["setup_strength"] * 20)) * setup_w[r["setup"]],
            1)
    return rows

# === Main scan ===

def main():
    capital = float(sys.argv[1]) if len(sys.argv) > 1 else 50000.0

    print("Fetching index for relative-strength benchmark...")
    idx = yf.Ticker(INDEX_TICKER).history(period=f"{LOOKBACK_DAYS}d", interval="1d", auto_adjust=True)
    if idx is None or len(idx) < 100:
        print("ERROR: cannot fetch Nifty index")
        return
    ic = idx["Close"].values
    index_returns = {
        "20d": (ic[-1] - ic[-21]) / ic[-21] * 100,
        "60d": (ic[-1] - ic[-61]) / ic[-61] * 100,
    }
    print(f"Nifty 50: 20d {index_returns['20d']:+.2f}%   60d {index_returns['60d']:+.2f}%\n")

    tickers = get_universe()
    print(f"Scanning {len(tickers)} tickers...\n")
    started = time.time()

    candidates = []
    rejects = {}
    for i, t in enumerate(tickers, 1):
        if i % 25 == 0:
            print(f"  ...{i}/{len(tickers)}  ({time.time()-started:.0f}s)")
        try:
            r = analyze(t, index_returns)
        except Exception:
            continue
        if r is None:
            continue
        if r["reject"]:
            rejects[r["reject"]] = rejects.get(r["reject"], 0) + 1
        else:
            candidates.append(r)

    print(f"\nProcessed in {time.time()-started:.0f}s")
    print(f"Passed all gates: {len(candidates)}")
    top_rejects = dict(sorted(rejects.items(), key=lambda x: -x[1])[:8])
    print(f"Top reject reasons: {top_rejects}\n")

    candidates = compute_scores(candidates)
    candidates.sort(key=lambda r: r["composite_score"], reverse=True)

    df = pd.DataFrame(candidates)
    df.to_csv("swing_picks.csv", index=False)
    print(f"Saved full ranked list to swing_picks.csv\n")

    # Display
    print("=" * 145)
    print(f"TOP {TOP_N} SWING SETUPS  (factor model: momentum + RS + setup; ATR-stop & target embedded)")
    print("=" * 145)
    header = (f"{'#':>2} {'Ticker':<14} {'Setup':<9} {'Score':>5} "
              f"{'Price':>9} {'6mMom':>7} {'RS60':>7} {'RS20':>7} "
              f"{'RSI':>5} {'52wH':>5} {'Vol×':>5} "
              f"{'Stop':>9} {'Target':>9} {'Risk%':>6} {'Rwd%':>6} {'R:R':>5}")
    print(header)
    print("-" * 145)
    for i, r in enumerate(candidates[:TOP_N], 1):
        rr = r["reward_pct"] / r["risk_pct"] if r["risk_pct"] > 0 else 0
        print(f"{i:>2} {r['ticker']:<14} {r['setup']:<9} {r['composite_score']:>5.1f} "
              f"Rs{r['price']:>7,.0f} {r['mom_6m']:>+6.1f}% {r['rs_60']:>+6.1f}% {r['rs_20']:>+6.1f}% "
              f"{r['rsi']:>5.1f} {r['pct_52wh']:>4.1f}% {r['vol_ratio']:>4.2f}x "
              f"Rs{r['stop']:>7,.0f} Rs{r['target']:>7,.0f} {r['risk_pct']:>5.2f}% {r['reward_pct']:>5.2f}% {rr:>4.1f}")
    print("-" * 145)

    # Position sizing for given capital — concentrated allocation
    print(f"\n>>> CONCENTRATED ALLOCATION FOR Rs{capital:,.0f}  (low-capital, max-return mode) <<<\n")
    if not candidates:
        print("No setups today.")
        return

    # Risk-parity: each pick risks ~2% of capital on the stop
    # Tuned: top_n=3 from optimizer (Set #1)
    target_risk_per_trade = capital * 0.02
    n_picks = min(3, len(candidates))   # tuned: 3 picks per cycle
    print(f"Picking top {n_picks} highest-score setups, risking ~{target_risk_per_trade:,.0f} per trade (2% of capital)")
    print(f"Hold up to {TIMEOUT_DAYS} trading days; exit on stop, target, or timeout.\n")

    for i, r in enumerate(candidates[:n_picks], 1):
        risk_per_share = r["entry"] - r["stop"]
        if risk_per_share <= 0:
            continue
        qty_by_risk = int(target_risk_per_trade / risk_per_share)
        qty_by_capital = int((capital / n_picks) / r["entry"])
        qty = min(qty_by_risk, qty_by_capital)
        cost = qty * r["entry"]
        max_loss = qty * risk_per_share
        max_gain = qty * (r["target"] - r["entry"])
        print(f"  PICK #{i}: {r['ticker']}  ({r['setup']}, score {r['composite_score']:.1f})")
        print(f"    Entry  : Rs{r['entry']:,.2f}  x  {qty} shares  =  Rs{cost:,.0f}")
        print(f"    Stop   : Rs{r['stop']:,.2f}    (-{r['risk_pct']:.2f}%, max loss Rs{max_loss:,.0f})")
        print(f"    Target : Rs{r['target']:,.2f}  (+{r['reward_pct']:.2f}%, max gain Rs{max_gain:,.0f})")
        print(f"    Why    : 6m mom {r['mom_6m']:+.1f}%, beating Nifty by {r['rs_60']:+.1f}% over 60d, RSI {r['rsi']:.0f}")
        print()


if __name__ == "__main__":
    main()
