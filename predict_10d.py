"""Scan entire universe for best 10-day expected return.

For each stock:
1. Fetch 2 years of price history
2. Compute rolling 10-day returns
3. Calculate median, mean, win rate, P25/P75/P10/P90
4. Filter for current bullish setup (above 50-MA)
5. Rank by adjusted forecast = median + trend bonus - overbought penalty
"""
import numpy as np
import pandas as pd
import yfinance as yf
import warnings
warnings.filterwarnings("ignore")

from universe import get_universe

HOLD_DAYS = 10
WINDOW_DAYS = 730
MIN_PRICE = 50  # filter out penny stocks


def analyze_one(ticker):
    try:
        df = yf.Ticker(ticker).history(period=f"{WINDOW_DAYS}d", interval="1d")
        if df is None or len(df) < HOLD_DAYS + 250:
            return None
        close = df["Close"].values
        high = df["High"].values
        low = df["Low"].values
        cur = close[-1]
        if cur < MIN_PRICE:
            return None

        # 10-day rolling returns
        rets = []
        for i in range(len(close) - HOLD_DAYS):
            r = (close[i + HOLD_DAYS] - close[i]) / close[i] * 100
            rets.append(r)
        rets = np.array(rets)
        if len(rets) < 100:
            return None

        # Current trend state
        ma50 = pd.Series(close).rolling(50).mean().iloc[-1]
        ma200 = pd.Series(close).rolling(200).mean().iloc[-1]
        ma20 = pd.Series(close).rolling(20).mean().iloc[-1]
        high52 = pd.Series(close).rolling(252).max().iloc[-1]

        # RSI 14
        delta = pd.Series(close).diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = -delta.where(delta < 0, 0).rolling(14).mean()
        rs = gain / loss
        rsi = (100 - 100 / (1 + rs)).iloc[-1]

        # 10-day momentum (current)
        roc10 = (cur - close[-11]) / close[-11] * 100

        # Volume confirmation
        vol_avg20 = df["Volume"].iloc[-20:].mean()
        vol_avg60 = df["Volume"].iloc[-60:].mean()
        vol_ratio = vol_avg20 / vol_avg60 if vol_avg60 > 0 else 1.0

        above_50 = cur > ma50
        above_200 = cur > ma200
        above_20 = cur > ma20
        pct_52wh = cur / high52 * 100

        # Adjustments
        base = float(np.median(rets))
        trend_adj = 0
        if above_50: trend_adj += 0.4
        if above_200: trend_adj += 0.3
        if above_20: trend_adj += 0.2
        if 50 <= rsi <= 65: trend_adj += 0.5  # healthy momentum zone
        if rsi > 75: trend_adj -= 0.8  # overbought penalty
        if rsi < 30: trend_adj += 0.3  # oversold bounce
        if vol_ratio > 1.3: trend_adj += 0.3  # rising volume
        if pct_52wh > 98: trend_adj -= 0.4  # near 52w resistance
        if roc10 > 8: trend_adj -= 0.3  # already ran up
        if roc10 < -5 and above_50: trend_adj += 0.4  # pullback to support

        forecast = base + trend_adj

        return {
            "ticker": ticker,
            "price": round(cur, 2),
            "median_10d": round(base, 2),
            "mean_10d": round(rets.mean(), 2),
            "p25": round(np.percentile(rets, 25), 2),
            "p75": round(np.percentile(rets, 75), 2),
            "p10": round(np.percentile(rets, 10), 2),
            "p90": round(np.percentile(rets, 90), 2),
            "win_rate": round((rets > 0).mean() * 100, 1),
            "vol_10d": round(rets.std(), 2),
            "rsi": round(float(rsi), 1),
            "roc10": round(roc10, 2),
            "vol_ratio": round(vol_ratio, 2),
            "pct_52wh": round(pct_52wh, 1),
            "above_50ma": above_50,
            "above_200ma": above_200,
            "forecast": round(forecast, 2),
        }
    except Exception:
        return None


def main():
    tickers = get_universe()
    print(f"Scanning {len(tickers)} stocks for 10-day forecast...\n")

    results = []
    for i, t in enumerate(tickers, 1):
        if i % 25 == 0:
            print(f"  Progress: {i}/{len(tickers)}")
        r = analyze_one(t)
        if r:
            results.append(r)

    # Filter: only bullish setups with positive forecast
    candidates = [r for r in results if r["above_50ma"] and r["forecast"] > 0]
    candidates.sort(key=lambda r: r["forecast"], reverse=True)

    print()
    print("=" * 140)
    print(f"TOP 20 STOCKS BY 10-DAY FORECAST  ({len(candidates)}/{len(results)} passed bullish filter)")
    print("=" * 140)
    print(f"{'Rank':<5} {'Ticker':<14} {'Price':>9} | {'Median':>7} {'Mean':>7} {'P10':>7} {'P90':>7} | {'Win%':>5} | {'RSI':>5} {'ROC10':>6} {'Vol':>5} | {'Fcst':>6}")
    print("-" * 140)
    for i, r in enumerate(candidates[:20], 1):
        print(f"#{i:<4} {r['ticker']:<14} Rs{r['price']:>7,.0f} | "
              f"{r['median_10d']:>+6.1f}% {r['mean_10d']:>+6.1f}% "
              f"{r['p10']:>+6.1f}% {r['p90']:>+6.1f}% | "
              f"{r['win_rate']:>4.1f}% | "
              f"{r['rsi']:>5.1f} {r['roc10']:>+5.1f}% {r['vol_ratio']:>4.2f}x | "
              f"{r['forecast']:>+5.2f}%")

    print()
    print("Notes:")
    print("  - Median = historical median 10-day return from random starting point")
    print("  - Win% = fraction of 10-day windows that were positive")
    print("  - RSI 50-65 = healthy momentum, >75 = overbought")
    print("  - Vol ratio = current 20d / 60d avg volume")
    print("  - Forecast = median + adjustments for trend/RSI/volume/position")


if __name__ == "__main__":
    main()
