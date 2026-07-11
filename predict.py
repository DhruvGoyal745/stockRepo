"""Per-stock historical analysis & prediction.

For each candidate stock:
1. Fetch 2 years of price history
2. Compute realized return distributions for 63-day rolling windows
3. Calculate: median return, P25/P75, win rate, max drawdown, volatility
4. Compute current technical setup vs historical conditions
5. Output evidence-based 2-3 month forecast
"""
import sys
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime

HOLD_DAYS = 63   # ~3 months
WINDOW_DAYS = 730  # 2 years

def fetch_history(ticker, days=WINDOW_DAYS):
    df = yf.Ticker(ticker).history(period=f"{days}d", interval="1d")
    if df is None or len(df) < HOLD_DAYS + 30:
        return None
    return df

def rolling_returns(df, hold=HOLD_DAYS):
    close = df["Close"].values
    returns = []
    for i in range(len(close) - hold):
        r = (close[i+hold] - close[i]) / close[i] * 100
        returns.append(r)
    return np.array(returns)

def max_drawdown(series):
    cummax = np.maximum.accumulate(series)
    dd = (series - cummax) / cummax * 100
    return dd.min()

def annualized_vol(close):
    rets = pd.Series(close).pct_change().dropna()
    return rets.std() * np.sqrt(252) * 100

def rsi(close, period=14):
    s = pd.Series(close)
    delta = s.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).iloc[-1]

def analyze_one(ticker):
    df = fetch_history(ticker)
    if df is None:
        return None
    rets = rolling_returns(df)
    if len(rets) < 50:
        return None
    close = df["Close"].values
    volume = df["Volume"].values
    ma200 = pd.Series(close).rolling(200).mean().iloc[-1]
    ma50 = pd.Series(close).rolling(50).mean().iloc[-1]
    cur = close[-1]
    high52 = pd.Series(close).rolling(252).max().iloc[-1]
    low52 = pd.Series(close).rolling(252).min().iloc[-1]
    vol = annualized_vol(close)
    mdd = max_drawdown(close)

    # Recent momentum (rate-of-change)
    roc5 = (cur - close[-6]) / close[-6] * 100 if len(close) > 6 else 0.0
    roc10 = (cur - close[-11]) / close[-11] * 100 if len(close) > 11 else 0.0
    roc20 = (cur - close[-21]) / close[-21] * 100 if len(close) > 21 else 0.0
    roc60 = (cur - close[-61]) / close[-61] * 100 if len(close) > 61 else 0.0
    roc90 = (cur - close[-91]) / close[-91] * 100 if len(close) > 91 else 0.0

    # Drawdown from 90-day peak (catch slow downtrends)
    peak_90 = pd.Series(close[-90:]).max() if len(close) >= 90 else cur
    dd_from_90d_peak = (cur - peak_90) / peak_90 * 100

    # Recent RSI
    cur_rsi = rsi(close)

    # Distribution-day detection: high-volume down days in last 10 sessions
    avg_vol_50 = pd.Series(volume).rolling(50).mean().iloc[-1]
    distribution_days = 0
    biggest_down_day = 0.0
    for i in range(max(1, len(close) - 10), len(close)):
        day_ret = (close[i] - close[i-1]) / close[i-1] * 100
        if day_ret < -2 and volume[i] > 1.3 * avg_vol_50:
            distribution_days += 1
        if day_ret < biggest_down_day:
            biggest_down_day = day_ret

    return {
        "ticker": ticker,
        "price": round(cur, 2),
        "median_3m_return": round(np.median(rets), 2),
        "mean_3m_return": round(rets.mean(), 2),
        "p25_3m": round(np.percentile(rets, 25), 2),
        "p75_3m": round(np.percentile(rets, 75), 2),
        "p10_3m": round(np.percentile(rets, 10), 2),
        "p90_3m": round(np.percentile(rets, 90), 2),
        "win_rate": round((rets > 0).mean() * 100, 1),
        "best_3m": round(rets.max(), 2),
        "worst_3m": round(rets.min(), 2),
        "vol_annualized": round(vol, 1),
        "max_drawdown_pct": round(mdd, 1),
        "above_200ma": cur > ma200,
        "above_50ma": cur > ma50,
        "pct_of_52w_high": round(cur / high52 * 100, 1),
        "pct_above_52w_low": round((cur - low52) / low52 * 100, 1),
        "roc5": round(roc5, 2),
        "roc10": round(roc10, 2),
        "roc20": round(roc20, 2),
        "roc60": round(roc60, 2),
        "roc90": round(roc90, 2),
        "dd_from_90d_peak": round(dd_from_90d_peak, 2),
        "rsi": round(float(cur_rsi), 1) if not np.isnan(cur_rsi) else 50.0,
        "distribution_days": distribution_days,
        "biggest_down_day": round(biggest_down_day, 2),
        "samples": len(rets),
    }

def adjusted_forecast(stats):
    """Apply current-state adjustment to historical baseline."""
    base = stats["median_3m_return"]
    # Trend bonus: above 200-MA historically gives +2-4% edge
    trend_adj = 0
    if stats["above_200ma"]:
        trend_adj += 2
    if stats["above_50ma"]:
        trend_adj += 1
    # Overbought / position penalty
    pos_adj = 0
    if stats["pct_of_52w_high"] > 95:
        pos_adj -= 3  # already at top, less room
    elif stats["pct_of_52w_high"] < 75:
        pos_adj += 2  # mean-reversion potential

    # Recency penalty: punish broken short-term trend
    recency_adj = 0
    roc10 = stats.get("roc10", 0)
    roc20 = stats.get("roc20", 0)
    roc60 = stats.get("roc60", 0)
    roc90 = stats.get("roc90", 0)
    dd90 = stats.get("dd_from_90d_peak", 0)

    if roc10 < -10:
        recency_adj -= 8   # severe recent breakdown
    elif roc10 < -7:
        recency_adj -= 5
    elif roc10 < -4:
        recency_adj -= 2
    elif 0 < roc10 < 4 and roc20 > 5:
        recency_adj += 1   # healthy uptrend continuation
    # Cap chase-risk if 20-day return is parabolic
    if roc20 > 30:
        recency_adj -= 4
    elif roc20 > 20:
        recency_adj -= 2

    # Longer-horizon downtrend penalties (catch slow bleeds like MUTHOOTFIN)
    if roc60 < -10:
        recency_adj -= 5
    elif roc60 < -5:
        recency_adj -= 2
    if roc90 < -10:
        recency_adj -= 4
    elif roc90 < -5:
        recency_adj -= 2
    if dd90 < -15:
        recency_adj -= 4   # >15% off 90d peak = clear downtrend
    elif dd90 < -10:
        recency_adj -= 2

    # Distribution-day penalty (institutional selling)
    dd_count = stats.get("distribution_days", 0)
    if dd_count >= 2:
        recency_adj -= 4
    elif dd_count == 1:
        recency_adj -= 2
    if stats.get("biggest_down_day", 0) < -5:
        recency_adj -= 3   # gap-down/crash day in last 10 sessions

    # RSI extremes
    r = stats.get("rsi", 50)
    if r < 30:
        recency_adj += 2   # oversold bounce potential
    elif r > 75:
        recency_adj -= 2   # overbought

    return round(base + trend_adj + pos_adj + recency_adj, 2)

def print_row(s):
    fc = adjusted_forecast(s)
    flags = ""
    if s.get("roc10", 0) < -7:
        flags += " [DOWNTREND]"
    if s.get("distribution_days", 0) >= 2:
        flags += " [DISTRIB]"
    if s.get("biggest_down_day", 0) < -5:
        flags += " [GAP-DOWN]"
    if s.get("roc20", 0) > 30:
        flags += " [PARABOLIC]"
    print(f"{s['ticker']:<14} Rs{s['price']:>8,.2f} | "
          f"Med:{s['median_3m_return']:>+6.1f}% | "
          f"Win:{s['win_rate']:>5.1f}% | "
          f"Vol:{s['vol_annualized']:>5.1f}% | "
          f"52wH:{s['pct_of_52w_high']:>5.1f}% | "
          f"10d:{s.get('roc10',0):>+6.1f}% 20d:{s.get('roc20',0):>+6.1f}% | "
          f"RSI:{s.get('rsi',50):>5.1f} | "
          f"Forecast: {fc:+5.1f}%{flags}")

def main():
    if len(sys.argv) > 1:
        tickers = sys.argv[1:]
    else:
        # Default: top picks identified earlier
        tickers = [
            "AUBANK.NS", "WELCORP.NS", "GSPL.NS", "ENGINERSIN.NS", "IDBI.NS",
            "OIL.NS", "COALINDIA.NS", "BSE.NS", "ADANIPORTS.NS", "GLENMARK.NS",
            "DRREDDY.NS", "ICICIBANK.NS", "OFSS.NS", "NESTLEIND.NS", "TRENT.NS",
            "ADANIENT.NS", "LUPIN.NS",
        ]

    print(f"\n{'=' * 140}")
    print(f"DATA-DRIVEN 3-MONTH FORECAST  (based on {WINDOW_DAYS} days of history, {HOLD_DAYS}-day rolling windows)")
    print(f"{'=' * 140}")
    print(f"{'Ticker':<14} {'Price':>10} | {'Hist Distribution':<55} | {'WinR':<7} | {'Vol':<7} | {'52wH':<7} | Adjusted Forecast")
    print("-" * 140)

    results = []
    for t in tickers:
        s = analyze_one(t)
        if s:
            results.append(s)
            print_row(s)

    print("-" * 140)
    print()
    print("RANKING BY ADJUSTED FORECAST:")
    results.sort(key=lambda r: adjusted_forecast(r), reverse=True)
    for i, s in enumerate(results, 1):
        fc = adjusted_forecast(s)
        risk = "HIGH" if s["vol_annualized"] > 35 else ("MED" if s["vol_annualized"] > 25 else "LOW")
        print(f"  #{i:>2} {s['ticker']:<14} Forecast {fc:+5.1f}%  | Worst case (P10): {s['p10_3m']:+5.1f}% | Best case (P90): {s['p90_3m']:+5.1f}% | Vol risk: {risk}")

if __name__ == "__main__":
    main()
