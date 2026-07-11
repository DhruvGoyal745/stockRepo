"""
Sentiment analysis — market-level and stock-level signals.
Uses yfinance data for VIX, NIFTY trend, and analyst recommendations.
All scoring parameters imported from strategy.py.
"""

import yfinance as yf
import pandas as pd

from strategy import (
    SENT_SCORE_BASELINE,
    PTS_NIFTY_BULLISH, PTS_NIFTY_BEARISH,
    VIX_VERY_LOW, VIX_LOW, VIX_NORMAL, VIX_HIGH,
    PTS_VIX_VERY_LOW, PTS_VIX_LOW, PTS_VIX_NORMAL, PTS_VIX_HIGH, PTS_VIX_VERY_HIGH,
    ANALYST_BUY_THRESHOLD, ANALYST_MIXED_THRESHOLD,
    PTS_ANALYST_BUY, PTS_ANALYST_MIXED, PTS_ANALYST_SELL,
    TARGET_STRONG_UPSIDE, TARGET_GOOD_UPSIDE,
    PTS_TARGET_STRONG, PTS_TARGET_GOOD, PTS_TARGET_SLIGHT, PTS_TARGET_BELOW,
    EMA_LONG,
)


def get_market_sentiment():
    """
    Assess broad Indian market sentiment.
    Returns (score_adjustment, signals_list).
    score_adjustment: -20 to +20 added to all stock sentiment scores.
    """
    signals = []
    adjustment = 0

    # NIFTY 50 trend
    try:
        nifty = yf.download("^NSEI", period="3mo", interval="1d", progress=False)
        if len(nifty) >= 50:
            close = nifty["Close"].iloc[-1]
            ema50 = nifty["Close"].ewm(span=EMA_LONG, adjust=False).mean().iloc[-1]
            # Handle possible Series
            if hasattr(close, 'item'):
                close = close.item()
            if hasattr(ema50, 'item'):
                ema50 = ema50.item()

            if close > ema50:
                adjustment += PTS_NIFTY_BULLISH
                signals.append(f"NIFTY 50 above {EMA_LONG}-EMA (bullish trend) — {close:,.0f}")
            else:
                adjustment += PTS_NIFTY_BEARISH
                signals.append(f"NIFTY 50 below {EMA_LONG}-EMA (bearish trend) — {close:,.0f}")
    except Exception as e:
        signals.append(f"NIFTY data unavailable: {e}")

    # India VIX
    try:
        vix = yf.download("^INDIAVIX", period="5d", interval="1d", progress=False)
        if len(vix) > 0:
            vix_val = vix["Close"].iloc[-1]
            if hasattr(vix_val, 'item'):
                vix_val = vix_val.item()

            if vix_val < VIX_VERY_LOW:
                adjustment += PTS_VIX_VERY_LOW
                signals.append(f"India VIX very low ({vix_val:.1f}) — complacent/bullish")
            elif vix_val < VIX_LOW:
                adjustment += PTS_VIX_LOW
                signals.append(f"India VIX low ({vix_val:.1f}) — calm market")
            elif vix_val < VIX_NORMAL:
                adjustment += PTS_VIX_NORMAL
                signals.append(f"India VIX normal ({vix_val:.1f})")
            elif vix_val < VIX_HIGH:
                adjustment += PTS_VIX_HIGH
                signals.append(f"India VIX elevated ({vix_val:.1f}) — caution")
            else:
                adjustment += PTS_VIX_VERY_HIGH
                signals.append(f"India VIX high ({vix_val:.1f}) — fear in market")
    except Exception as e:
        signals.append(f"VIX data unavailable: {e}")

    return adjustment, signals


def get_stock_sentiment(ticker_obj):
    """
    Stock-level sentiment signals from yfinance.
    Returns (score, signals_list).
    """
    score = SENT_SCORE_BASELINE
    signals = []

    # Analyst recommendations
    try:
        recs = ticker_obj.recommendations
        if recs is not None and len(recs) > 0:
            # Get latest few months
            recent = recs.tail(10)
            if "To Grade" in recent.columns:
                grades = recent["To Grade"].str.lower()
            elif "strongBuy" in recent.columns:
                # New yfinance format: summary columns
                latest = recs.iloc[-1]
                total = sum(latest.get(k, 0) for k in ["strongBuy", "buy", "hold", "sell", "strongSell"])
                if total > 0:
                    buy_pct = (latest.get("strongBuy", 0) + latest.get("buy", 0)) / total
                    if buy_pct > ANALYST_BUY_THRESHOLD:
                        score += PTS_ANALYST_BUY
                        signals.append(f"Analyst consensus: Buy ({buy_pct:.0%} bullish)")
                    elif buy_pct > ANALYST_MIXED_THRESHOLD:
                        score += PTS_ANALYST_MIXED
                        signals.append(f"Analyst consensus: Mixed ({buy_pct:.0%} bullish)")
                    else:
                        score += PTS_ANALYST_SELL
                        signals.append(f"Analyst consensus: Sell ({buy_pct:.0%} bullish)")
    except Exception:
        pass

    # Target price vs current
    try:
        info = ticker_obj.info
        target = info.get("targetMeanPrice")
        current = info.get("currentPrice") or info.get("regularMarketPrice")
        if target and current and current > 0:
            upside = (target - current) / current * 100
            if upside > TARGET_STRONG_UPSIDE:
                score += PTS_TARGET_STRONG
                signals.append(f"Analyst target ₹{target:,.0f} ({upside:+.0f}% upside)")
            elif upside > TARGET_GOOD_UPSIDE:
                score += PTS_TARGET_GOOD
                signals.append(f"Analyst target ₹{target:,.0f} ({upside:+.0f}% upside)")
            elif upside > 0:
                score += PTS_TARGET_SLIGHT
                signals.append(f"Analyst target ₹{target:,.0f} ({upside:+.0f}% upside)")
            else:
                score += PTS_TARGET_BELOW
                signals.append(f"Analyst target ₹{target:,.0f} ({upside:+.0f}% — above target)")
    except Exception:
        pass

    score = max(0, min(100, score))
    return score, signals
