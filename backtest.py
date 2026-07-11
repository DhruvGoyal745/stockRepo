"""
Backtest engine — THE GROUND TRUTH METRIC (like evaluate_bpb in the original autoresearch).

This file is READ-ONLY for the agent. It evaluates strategy.py against historical data
and produces a single metric: the Sharpe-like ratio of the strategy's picks.

The agent modifies strategy.py, then runs:
    python backtest.py > backtest.log 2>&1

And parses the output for the key metrics.

Output format:
---
sharpe_ratio:     1.234
hit_rate:         0.650
avg_return_pct:   2.340
total_picks:      45
profitable_picks: 29
max_drawdown_pct: -4.560
---
"""

import sys
import importlib
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")


def load_strategy():
    """Import strategy module fresh (in case it was modified)."""
    if "strategy" in sys.modules:
        del sys.modules["strategy"]
    import strategy
    return strategy


def get_historical_data(tickers, lookback_days):
    """Download historical data for all tickers."""
    end = datetime.now()
    # Extra buffer for indicator warmup
    start = end - timedelta(days=lookback_days + 90)

    data = {}
    for ticker in tickers:
        try:
            df = yf.download(ticker, start=start, end=end, interval="1d", progress=False)
            if df is not None and len(df) >= 60:
                # Flatten multi-level columns if present
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                data[ticker] = df
        except Exception:
            continue
    return data


def compute_technical_score(df, strategy):
    """Compute technical score using strategy parameters. Mirrors technical.py logic."""
    import ta

    if len(df) < strategy.MIN_HISTORY_DAYS:
        return None

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"]

    # Compute indicators
    ema_short = ta.trend.ema_indicator(close, window=strategy.EMA_SHORT)
    ema_long = ta.trend.ema_indicator(close, window=strategy.EMA_LONG)
    sma_trend = ta.trend.sma_indicator(close, window=strategy.SMA_TREND)

    macd_obj = ta.trend.MACD(close, window_slow=strategy.MACD_SLOW,
                              window_fast=strategy.MACD_FAST,
                              window_sign=strategy.MACD_SIGNAL)
    macd_hist = macd_obj.macd_diff()

    adx_obj = ta.trend.ADXIndicator(high, low, close, window=strategy.ADX_PERIOD)
    adx = adx_obj.adx()
    di_plus = adx_obj.adx_pos()
    di_minus = adx_obj.adx_neg()

    rsi = ta.momentum.rsi(close, window=strategy.RSI_PERIOD)
    roc = ta.momentum.roc(close, window=strategy.ROC_PERIOD)

    bb = ta.volatility.BollingerBands(close, window=strategy.BB_PERIOD, window_dev=strategy.BB_STD)
    bb_upper = bb.bollinger_hband()
    bb_lower = bb.bollinger_lband()
    bb_width = bb.bollinger_wband()

    vol_sma = volume.rolling(window=20).mean()
    vol_ratio = volume / vol_sma

    high_52w = high.rolling(window=252, min_periods=50).max()
    low_52w = low.rolling(window=252, min_periods=50).min()

    # Score the latest row
    score = strategy.TECH_SCORE_BASELINE

    if pd.notna(ema_short.iloc[-1]) and pd.notna(ema_long.iloc[-1]):
        if ema_short.iloc[-1] > ema_long.iloc[-1]:
            score += strategy.PTS_EMA_BULLISH
        else:
            score += strategy.PTS_EMA_BEARISH

    if pd.notna(sma_trend.iloc[-1]):
        if close.iloc[-1] > sma_trend.iloc[-1]:
            score += strategy.PTS_ABOVE_200SMA
        else:
            score += strategy.PTS_BELOW_200SMA

    if pd.notna(macd_hist.iloc[-1]):
        if macd_hist.iloc[-1] > 0:
            score += strategy.PTS_MACD_POSITIVE
            if len(macd_hist) >= 2 and pd.notna(macd_hist.iloc[-2]) and macd_hist.iloc[-2] <= 0:
                score += strategy.PTS_MACD_CROSSOVER
        else:
            score += strategy.PTS_MACD_NEGATIVE

    if pd.notna(adx.iloc[-1]) and adx.iloc[-1] > strategy.ADX_TREND_THRESHOLD:
        if pd.notna(di_plus.iloc[-1]) and pd.notna(di_minus.iloc[-1]):
            if di_plus.iloc[-1] > di_minus.iloc[-1]:
                score += strategy.PTS_ADX_UPTREND
            else:
                score += strategy.PTS_ADX_DOWNTREND

    if pd.notna(rsi.iloc[-1]):
        r = rsi.iloc[-1]
        if r < strategy.RSI_OVERSOLD:
            score += strategy.PTS_RSI_OVERSOLD
        elif r < 40:
            score += strategy.PTS_RSI_NEAR_OVERSOLD
        elif r > strategy.RSI_OVERBOUGHT:
            score += strategy.PTS_RSI_OVERBOUGHT
        elif 50 < r < 65:
            score += strategy.PTS_RSI_HEALTHY

    if pd.notna(roc.iloc[-1]):
        if roc.iloc[-1] > 5:
            score += strategy.PTS_ROC_STRONG
        elif roc.iloc[-1] > 0:
            score += strategy.PTS_ROC_POSITIVE
        elif roc.iloc[-1] < -5:
            score += strategy.PTS_ROC_WEAK

    if pd.notna(bb_lower.iloc[-1]) and pd.notna(bb_upper.iloc[-1]):
        c = close.iloc[-1]
        if c <= bb_lower.iloc[-1] * 1.01:
            score += strategy.PTS_BB_LOWER
        elif c >= bb_upper.iloc[-1] * 0.99:
            score += strategy.PTS_BB_UPPER

    if pd.notna(bb_width.iloc[-1]):
        bb_pct = bb_width.rank(pct=True).iloc[-1]
        if bb_pct < 0.2:
            score += strategy.PTS_BB_SQUEEZE

    if pd.notna(vol_ratio.iloc[-1]):
        if vol_ratio.iloc[-1] > strategy.VOLUME_SPIKE_THRESHOLD:
            score += strategy.PTS_VOLUME_SPIKE
        elif vol_ratio.iloc[-1] < strategy.VOLUME_LOW_THRESHOLD:
            score += strategy.PTS_VOLUME_LOW

    if pd.notna(high_52w.iloc[-1]) and pd.notna(low_52w.iloc[-1]):
        h52 = high_52w.iloc[-1]
        l52 = low_52w.iloc[-1]
        if h52 > l52:
            pos = (close.iloc[-1] - l52) / (h52 - l52)
            if pos > 0.9:
                score += strategy.PTS_NEAR_52W_HIGH
            elif pos < 0.3:
                score += strategy.PTS_NEAR_52W_LOW

    return max(0, min(100, score))


def compute_fundamental_score_simple(ticker_obj, strategy):
    """Simplified fundamental score using strategy parameters."""
    try:
        info = ticker_obj.info
    except Exception:
        return strategy.FUND_SCORE_BASELINE, []

    score = strategy.FUND_SCORE_BASELINE
    red_flags = []

    pe = info.get("trailingPE")
    if pe is not None:
        if 0 < pe < strategy.PE_CHEAP:
            score += strategy.PTS_PE_CHEAP
        elif pe < strategy.PE_FAIR:
            score += strategy.PTS_PE_FAIR
        elif pe < strategy.PE_EXPENSIVE:
            score += strategy.PTS_PE_PREMIUM
        elif pe >= strategy.PE_EXPENSIVE:
            score += strategy.PTS_PE_EXPENSIVE
        elif pe < 0:
            score += strategy.PTS_PE_NEGATIVE

    roe = info.get("returnOnEquity")
    if roe is not None:
        if roe > strategy.ROE_EXCELLENT:
            score += strategy.PTS_ROE_EXCELLENT
        elif roe > strategy.ROE_GOOD:
            score += strategy.PTS_ROE_GOOD
        elif roe > strategy.ROE_OK:
            score += strategy.PTS_ROE_OK
        elif roe < strategy.ROE_WEAK:
            score += strategy.PTS_ROE_WEAK

    de = info.get("debtToEquity")
    if de is not None:
        de_ratio = de / 100 if de > 10 else de
        if de_ratio < strategy.DE_LOW:
            score += strategy.PTS_DE_LOW
        elif de_ratio < strategy.DE_OK:
            score += strategy.PTS_DE_OK
        elif de_ratio > strategy.DE_HIGH:
            score += strategy.PTS_DE_HIGH
            red_flags.append("High debt")

    fcf = info.get("freeCashflow")
    if fcf is not None:
        if fcf > 0:
            score += strategy.PTS_FCF_POSITIVE
        else:
            score += strategy.PTS_FCF_NEGATIVE
            red_flags.append("Negative free cash flow")

    return max(0, min(100, score)), red_flags


def run_backtest():
    """
    Walk-forward backtest: simulate running the strategy at multiple points in the past,
    then measure actual forward returns of the picks.

    This is the ground truth evaluation — like evaluate_bpb() in the original autoresearch.
    """
    strategy = load_strategy()

    print("=" * 60)
    print("BACKTEST — Strategy Evaluation")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"Lookback: {strategy.BACKTEST_LOOKBACK_DAYS} days")
    print(f"Hold period: {strategy.BACKTEST_HOLD_DAYS} days")
    print(f"Top N picks per period: {strategy.BACKTEST_TOP_N}")
    print("=" * 60)
    print()

    # Use full universe for backtesting
    from universe import get_universe, NIFTY_50
    tickers = get_universe() if strategy.BACKTEST_LOOKBACK_DAYS >= 360 else NIFTY_50

    print(f"Downloading data for {len(tickers)} stocks...")
    all_data = get_historical_data(tickers, strategy.BACKTEST_LOOKBACK_DAYS)
    print(f"Got data for {len(all_data)} stocks.")
    print()

    if len(all_data) < 10:
        print("ERROR: Not enough data to backtest. Need at least 10 stocks.")
        sys.exit(1)

    # Determine evaluation dates: every 5 trading days within the lookback window
    # Use any stock's index as reference
    ref_ticker = list(all_data.keys())[0]
    ref_dates = all_data[ref_ticker].index
    eval_start_idx = len(ref_dates) - strategy.BACKTEST_LOOKBACK_DAYS
    if eval_start_idx < 60:
        eval_start_idx = 60

    eval_dates = ref_dates[eval_start_idx::5]  # every 5 trading days

    # We need BACKTEST_HOLD_DAYS of forward data, so stop early
    max_eval_idx = len(ref_dates) - strategy.BACKTEST_HOLD_DAYS - 1
    eval_dates = [d for d in eval_dates if ref_dates.get_loc(d) < max_eval_idx]

    if len(eval_dates) == 0:
        print("ERROR: No valid evaluation dates.")
        sys.exit(1)

    print(f"Evaluating strategy on {len(eval_dates)} dates...")
    print()

    all_returns = []
    pick_count = 0

    for eval_date in eval_dates:
        # Score all stocks as of eval_date
        scores = []
        for ticker, df in all_data.items():
            # Slice data up to eval_date
            df_slice = df.loc[:eval_date]
            if len(df_slice) < strategy.MIN_HISTORY_DAYS:
                continue

            # Volume filter
            avg_vol = df_slice["Volume"].tail(20).mean()
            if avg_vol < strategy.MIN_AVG_VOLUME:
                continue

            tech_score = compute_technical_score(df_slice, strategy)
            if tech_score is None or tech_score < strategy.MIN_TECH_SCORE:
                continue

            # Simplified composite (skip fundamentals in backtest for speed,
            # or use a cached version)
            composite = tech_score  # technical-only for backtest speed
            scores.append((ticker, composite, tech_score))

        # Rank and pick top N
        scores.sort(key=lambda x: x[1], reverse=True)
        top_picks = scores[:strategy.BACKTEST_TOP_N]

        if not top_picks:
            continue

        # Measure forward returns
        for ticker, composite, tech_score in top_picks:
            df = all_data[ticker]
            try:
                entry_idx = df.index.get_loc(eval_date)
                exit_idx = entry_idx + strategy.BACKTEST_HOLD_DAYS
                if exit_idx >= len(df):
                    continue

                entry_price = df["Close"].iloc[entry_idx]
                exit_price = df["Close"].iloc[exit_idx]

                # Handle potential Series values
                if hasattr(entry_price, 'item'):
                    entry_price = entry_price.item()
                if hasattr(exit_price, 'item'):
                    exit_price = exit_price.item()

                ret = (exit_price - entry_price) / entry_price * 100
                all_returns.append(ret)
                pick_count += 1
            except Exception:
                continue

    if len(all_returns) == 0:
        print("ERROR: No picks generated during backtest period.")
        print("---")
        print("sharpe_ratio:     0.000")
        print("hit_rate:         0.000")
        print("avg_return_pct:   0.000")
        print("total_picks:      0")
        print("profitable_picks: 0")
        print("max_drawdown_pct: 0.000")
        print("---")
        sys.exit(1)

    returns = np.array(all_returns)
    avg_ret = returns.mean()
    std_ret = returns.std() if len(returns) > 1 else 1.0

    # Sharpe-like ratio (annualized assuming ~25 trades per year)
    sharpe = (avg_ret / std_ret) * np.sqrt(25) if std_ret > 0 else 0.0

    hit_rate = np.sum(returns > 0) / len(returns)
    profitable = int(np.sum(returns > 0))

    # Simple max drawdown from cumulative returns
    cumulative = np.cumsum(returns)
    running_max = np.maximum.accumulate(cumulative)
    drawdowns = cumulative - running_max
    max_dd = drawdowns.min() if len(drawdowns) > 0 else 0.0

    # Print results in parseable format
    print()
    print(f"Backtest complete: {pick_count} picks over {len(eval_dates)} evaluation dates.")
    print()
    print("---")
    print(f"sharpe_ratio:     {sharpe:.6f}")
    print(f"hit_rate:         {hit_rate:.6f}")
    print(f"avg_return_pct:   {avg_ret:.6f}")
    print(f"total_picks:      {pick_count}")
    print(f"profitable_picks: {profitable}")
    print(f"max_drawdown_pct: {max_dd:.6f}")
    print("---")


if __name__ == "__main__":
    run_backtest()
