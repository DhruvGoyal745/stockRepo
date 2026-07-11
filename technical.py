"""
Technical analysis — compute indicators and score stocks.
Uses the `ta` library for indicator calculations on yfinance OHLCV data.
All parameters are imported from strategy.py (the file the agent modifies).
"""

import pandas as pd
import numpy as np
import ta

from strategy import (
    EMA_SHORT, EMA_LONG, SMA_TREND,
    MACD_FAST, MACD_SLOW, MACD_SIGNAL,
    ADX_PERIOD, ADX_TREND_THRESHOLD,
    RSI_PERIOD, RSI_OVERSOLD, RSI_OVERBOUGHT,
    STOCH_RSI_PERIOD, STOCH_RSI_SMOOTH1, STOCH_RSI_SMOOTH2,
    ROC_PERIOD, BB_PERIOD, BB_STD, ATR_PERIOD,
    VOLUME_SPIKE_THRESHOLD, VOLUME_LOW_THRESHOLD,
    TECH_SCORE_BASELINE,
    PTS_EMA_BULLISH, PTS_EMA_BEARISH,
    PTS_ABOVE_200SMA, PTS_BELOW_200SMA,
    PTS_MACD_POSITIVE, PTS_MACD_CROSSOVER, PTS_MACD_NEGATIVE,
    PTS_ADX_UPTREND, PTS_ADX_DOWNTREND,
    PTS_RSI_OVERSOLD, PTS_RSI_NEAR_OVERSOLD, PTS_RSI_OVERBOUGHT, PTS_RSI_HEALTHY,
    PTS_ROC_STRONG, PTS_ROC_POSITIVE, PTS_ROC_WEAK,
    PTS_BB_LOWER, PTS_BB_UPPER, PTS_BB_SQUEEZE,
    PTS_VOLUME_SPIKE, PTS_VOLUME_LOW,
    PTS_NEAR_52W_HIGH, PTS_NEAR_52W_LOW,
    MIN_AVG_VOLUME, MIN_HISTORY_DAYS,
)


def compute_indicators(df):
    """
    Compute all technical indicators on a DataFrame with OHLCV columns.
    Returns the DataFrame with indicator columns added.
    """
    if len(df) < MIN_HISTORY_DAYS:
        return df

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"]

    # --- Trend ---
    df["EMA_20"] = ta.trend.ema_indicator(close, window=EMA_SHORT)
    df["EMA_50"] = ta.trend.ema_indicator(close, window=EMA_LONG)
    df["SMA_200"] = ta.trend.sma_indicator(close, window=SMA_TREND)

    macd = ta.trend.MACD(close, window_slow=MACD_SLOW, window_fast=MACD_FAST, window_sign=MACD_SIGNAL)
    df["MACD"] = macd.macd()
    df["MACD_signal"] = macd.macd_signal()
    df["MACD_hist"] = macd.macd_diff()

    adx = ta.trend.ADXIndicator(high, low, close, window=ADX_PERIOD)
    df["ADX"] = adx.adx()
    df["DI_plus"] = adx.adx_pos()
    df["DI_minus"] = adx.adx_neg()

    # --- Momentum ---
    df["RSI"] = ta.momentum.rsi(close, window=RSI_PERIOD)
    stoch_rsi = ta.momentum.StochRSIIndicator(close, window=STOCH_RSI_PERIOD, smooth1=STOCH_RSI_SMOOTH1, smooth2=STOCH_RSI_SMOOTH2)
    df["StochRSI_K"] = stoch_rsi.stochrsi_k()
    df["StochRSI_D"] = stoch_rsi.stochrsi_d()
    df["ROC"] = ta.momentum.roc(close, window=ROC_PERIOD)

    # --- Volatility ---
    bb = ta.volatility.BollingerBands(close, window=BB_PERIOD, window_dev=BB_STD)
    df["BB_upper"] = bb.bollinger_hband()
    df["BB_lower"] = bb.bollinger_lband()
    df["BB_mid"] = bb.bollinger_mavg()
    df["BB_width"] = bb.bollinger_wband()

    df["ATR"] = ta.volatility.average_true_range(high, low, close, window=ATR_PERIOD)

    # --- Volume ---
    df["Vol_SMA_20"] = volume.rolling(window=20).mean()
    df["Vol_ratio"] = volume / df["Vol_SMA_20"]

    # --- Support / Resistance ---
    df["High_52w"] = high.rolling(window=252, min_periods=50).max()
    df["Low_52w"] = low.rolling(window=252, min_periods=50).min()

    return df


def score_technical(df):
    """
    Score a stock 0–100 based on technical indicators.
    Higher = more bullish setup.
    Returns (score, signals_list) or (None, []) if insufficient data.
    """
    if len(df) < MIN_HISTORY_DAYS or df["EMA_20"].isna().all():
        return None, []

    latest = df.iloc[-1]
    signals = []
    score = TECH_SCORE_BASELINE

    # --- Trend signals ---
    # EMA crossover
    if pd.notna(latest.get("EMA_20")) and pd.notna(latest.get("EMA_50")):
        if latest["EMA_20"] > latest["EMA_50"]:
            score += PTS_EMA_BULLISH
            signals.append("EMA 20 > EMA 50 (bullish)")
        else:
            score += PTS_EMA_BEARISH
            signals.append("EMA 20 < EMA 50 (bearish)")

    # Price above/below 200 SMA
    if pd.notna(latest.get("SMA_200")):
        if latest["Close"] > latest["SMA_200"]:
            score += PTS_ABOVE_200SMA
            signals.append("Price above 200-SMA")
        else:
            score += PTS_BELOW_200SMA
            signals.append("Price below 200-SMA")

    # MACD
    if pd.notna(latest.get("MACD_hist")):
        if latest["MACD_hist"] > 0:
            score += PTS_MACD_POSITIVE
            signals.append("MACD histogram positive")
            # Check if just crossed above signal
            if len(df) >= 2:
                prev = df.iloc[-2]
                if pd.notna(prev.get("MACD_hist")) and prev["MACD_hist"] <= 0:
                    score += PTS_MACD_CROSSOVER
                    signals.append("MACD bullish crossover (recent)")
        else:
            score += PTS_MACD_NEGATIVE
            signals.append("MACD histogram negative")

    # ADX — trend strength
    is_trending = False
    if pd.notna(latest.get("ADX")):
        if latest["ADX"] > ADX_TREND_THRESHOLD:
            is_trending = True
            if pd.notna(latest.get("DI_plus")) and pd.notna(latest.get("DI_minus")):
                if latest["DI_plus"] > latest["DI_minus"]:
                    score += PTS_ADX_UPTREND
                    signals.append(f"Strong uptrend (ADX={latest['ADX']:.0f}, +DI > -DI)")
                else:
                    score += PTS_ADX_DOWNTREND
                    signals.append(f"Strong downtrend (ADX={latest['ADX']:.0f}, -DI > +DI)")

    # --- Momentum signals ---
    # RSI
    if pd.notna(latest.get("RSI")):
        rsi = latest["RSI"]
        if rsi < RSI_OVERSOLD:
            score += PTS_RSI_OVERSOLD
            signals.append(f"RSI oversold ({rsi:.0f})")
        elif rsi < 40:
            score += PTS_RSI_NEAR_OVERSOLD
            signals.append(f"RSI near oversold ({rsi:.0f})")
        elif rsi > RSI_OVERBOUGHT:
            score += PTS_RSI_OVERBOUGHT
            signals.append(f"RSI overbought ({rsi:.0f})")
        elif 50 < rsi < 65:
            score += PTS_RSI_HEALTHY
            signals.append(f"RSI healthy ({rsi:.0f})")

    # ROC (Rate of Change)
    if pd.notna(latest.get("ROC")):
        if latest["ROC"] > 5:
            score += PTS_ROC_STRONG
            signals.append(f"Strong 10-day momentum (ROC={latest['ROC']:.1f}%)")
        elif latest["ROC"] > 0:
            score += PTS_ROC_POSITIVE
        elif latest["ROC"] < -5:
            score += PTS_ROC_WEAK
            signals.append(f"Weak 10-day momentum (ROC={latest['ROC']:.1f}%)")

    # --- Volatility / Bollinger ---
    if pd.notna(latest.get("BB_lower")) and pd.notna(latest.get("BB_upper")):
        close = latest["Close"]
        if close <= latest["BB_lower"] * 1.01:
            score += PTS_BB_LOWER
            signals.append("Price near lower Bollinger Band (potential bounce)")
        elif close >= latest["BB_upper"] * 0.99:
            score += PTS_BB_UPPER
            signals.append("Price near upper Bollinger Band (potential pullback)")

    # Bollinger squeeze (low volatility → breakout potential)
    if pd.notna(latest.get("BB_width")):
        bb_width_pct = df["BB_width"].rank(pct=True).iloc[-1]
        if bb_width_pct < 0.2:
            score += PTS_BB_SQUEEZE
            signals.append("Bollinger squeeze (low volatility, breakout potential)")

    # --- Volume ---
    if pd.notna(latest.get("Vol_ratio")):
        if latest["Vol_ratio"] > VOLUME_SPIKE_THRESHOLD:
            score += PTS_VOLUME_SPIKE
            signals.append(f"Volume spike ({latest['Vol_ratio']:.1f}x average)")
        elif latest["Vol_ratio"] < VOLUME_LOW_THRESHOLD:
            score += PTS_VOLUME_LOW
            signals.append("Low volume (weak conviction)")

    # --- 52-week position ---
    if pd.notna(latest.get("High_52w")) and pd.notna(latest.get("Low_52w")):
        h52 = latest["High_52w"]
        l52 = latest["Low_52w"]
        if h52 > l52:
            position = (latest["Close"] - l52) / (h52 - l52)
            if position > 0.9:
                score += PTS_NEAR_52W_HIGH
                signals.append(f"Near 52-week high ({position:.0%})")
            elif position < 0.3:
                score += PTS_NEAR_52W_LOW
                signals.append(f"Near 52-week low ({position:.0%}), potential value")

    # Clamp to 0–100
    score = max(0, min(100, score))

    # Support / resistance levels for report
    support = None
    resistance = None
    if pd.notna(latest.get("EMA_50")):
        support = latest["EMA_50"]
    if pd.notna(latest.get("High_52w")):
        resistance = latest["High_52w"]

    return score, signals, support, resistance


def filter_by_volume(df):
    """Return True if stock has sufficient average daily volume."""
    if len(df) < 20:
        return False
    avg_vol = df["Volume"].tail(20).mean()
    return avg_vol >= MIN_AVG_VOLUME
