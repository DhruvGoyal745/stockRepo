"""
Strategy configuration — THE FILE THE AGENT MODIFIES.

This contains all tunable parameters for the stock analysis pipeline.
The autoresearch loop modifies this file, runs a backtest, checks if
the metric improved, and keeps or discards the change.

DO NOT hardcode strategy parameters elsewhere. Import from here.
"""

# ============================================================
# Composite score weights (must sum to 1.0)
# ============================================================
TECH_WEIGHT = 0.45
FUND_WEIGHT = 0.30
SENT_WEIGHT = 0.25

# ============================================================
# Thresholds
# ============================================================
MIN_COMPOSITE_WATCHLIST = 55   # minimum composite for watchlist
MIN_COMPOSITE_BUY = 65        # minimum composite for buy signal
MIN_TECH_SCORE = 55           # minimum technical score to qualify
MIN_AVG_VOLUME = 200_000      # minimum 20-day average volume
MIN_HISTORY_DAYS = 60         # minimum price history needed

# ============================================================
# Technical indicator parameters
# ============================================================
EMA_SHORT = 10
EMA_LONG = 30
SMA_TREND = 200

MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9

ADX_PERIOD = 14
ADX_TREND_THRESHOLD = 25      # ADX above this = trending market

RSI_PERIOD = 14
RSI_OVERSOLD = 30
RSI_OVERBOUGHT = 70

STOCH_RSI_PERIOD = 14
STOCH_RSI_SMOOTH1 = 3
STOCH_RSI_SMOOTH2 = 3

ROC_PERIOD = 5

BB_PERIOD = 20
BB_STD = 2

ATR_PERIOD = 14

VOLUME_SPIKE_THRESHOLD = 1.5  # volume ratio above this = spike
VOLUME_LOW_THRESHOLD = 0.5    # volume ratio below this = weak

# ============================================================
# Technical scoring weights (points added/subtracted from baseline 50)
# ============================================================
TECH_SCORE_BASELINE = 50

# Trend
PTS_EMA_BULLISH = 8
PTS_EMA_BEARISH = -5
PTS_ABOVE_200SMA = 0
PTS_BELOW_200SMA = 0
PTS_MACD_POSITIVE = 10
PTS_MACD_CROSSOVER = 8
PTS_MACD_NEGATIVE = -8
PTS_ADX_UPTREND = 8
PTS_ADX_DOWNTREND = -5

# Momentum
PTS_RSI_OVERSOLD = 5
PTS_RSI_NEAR_OVERSOLD = 3
PTS_RSI_OVERBOUGHT = -12
PTS_RSI_HEALTHY = 2
PTS_ROC_STRONG = 8
PTS_ROC_POSITIVE = 3
PTS_ROC_WEAK = -5

# Volatility
PTS_BB_LOWER = 10
PTS_BB_UPPER = -3
PTS_BB_SQUEEZE = 3

# Volume
PTS_VOLUME_SPIKE = 15
PTS_VOLUME_LOW = -10

# 52-week position
PTS_NEAR_52W_HIGH = 15
PTS_NEAR_52W_LOW = -5

# ============================================================
# Fundamental scoring weights
# ============================================================
FUND_SCORE_BASELINE = 50

# P/E thresholds and points
PE_CHEAP = 15
PE_FAIR = 25
PE_EXPENSIVE = 40
PTS_PE_CHEAP = 8
PTS_PE_FAIR = 4
PTS_PE_PREMIUM = -2
PTS_PE_EXPENSIVE = -5
PTS_PE_NEGATIVE = -8

# PEG
PEG_UNDERVALUED = 1.0
PEG_FAIR = 2.0
PTS_PEG_UNDER = 6
PTS_PEG_FAIR = 2
PTS_PEG_OVER = -3

# P/B
PB_REASONABLE = 2.0
PB_HIGH = 5.0
PTS_PB_REASONABLE = 4
PTS_PB_HIGH = -3

# ROE thresholds (as decimal)
ROE_EXCELLENT = 0.20
ROE_GOOD = 0.15
ROE_OK = 0.10
ROE_WEAK = 0.05
PTS_ROE_EXCELLENT = 8
PTS_ROE_GOOD = 5
PTS_ROE_OK = 2
PTS_ROE_WEAK = -4

# Margins
MARGIN_HEALTHY = 0.15
MARGIN_OK = 0.05
PTS_MARGIN_HEALTHY = 5
PTS_MARGIN_OK = 2
PTS_MARGIN_NEGATIVE = -6

# Revenue growth
GROWTH_STRONG = 0.20
GROWTH_GOOD = 0.10
GROWTH_DECLINING = -0.05
PTS_GROWTH_STRONG = 6
PTS_GROWTH_GOOD = 3
PTS_GROWTH_POSITIVE = 1
PTS_GROWTH_DECLINING = -5

# Debt
DE_LOW = 0.5
DE_OK = 1.0
DE_HIGH = 2.0
PTS_DE_LOW = 5
PTS_DE_OK = 2
PTS_DE_HIGH = -5

# Current ratio
CR_STRONG = 2.0
CR_OK = 1.5
CR_RISK = 1.0
PTS_CR_STRONG = 3
PTS_CR_OK = 1
PTS_CR_RISK = -4

# FCF
PTS_FCF_POSITIVE = 4
PTS_FCF_NEGATIVE = -4

# ============================================================
# Sentiment scoring
# ============================================================
SENT_SCORE_BASELINE = 50

# Market-level adjustments
PTS_NIFTY_BULLISH = 8
PTS_NIFTY_BEARISH = -8

VIX_VERY_LOW = 13
VIX_LOW = 16
VIX_NORMAL = 20
VIX_HIGH = 25
PTS_VIX_VERY_LOW = 5
PTS_VIX_LOW = 3
PTS_VIX_NORMAL = 0
PTS_VIX_HIGH = -5
PTS_VIX_VERY_HIGH = -10

# Analyst consensus
ANALYST_BUY_THRESHOLD = 0.6
ANALYST_MIXED_THRESHOLD = 0.4
PTS_ANALYST_BUY = 8
PTS_ANALYST_MIXED = 3
PTS_ANALYST_SELL = -5

# Target price upside thresholds
TARGET_STRONG_UPSIDE = 20
TARGET_GOOD_UPSIDE = 10
PTS_TARGET_STRONG = 8
PTS_TARGET_GOOD = 5
PTS_TARGET_SLIGHT = 2
PTS_TARGET_BELOW = -5

# ============================================================
# Trade parameters
# ============================================================
TARGET_RETURN_PCT = 100.0     # target: 100% upside (double)
STOP_LOSS_PCT = 15.0          # stop loss: 15% downside (3-month hold)
HOLDING_PERIOD_DAYS = "3 months"  # expected holding period

# ============================================================
# Backtest parameters (used by backtest.py, DO NOT MODIFY)
# ============================================================
BACKTEST_LOOKBACK_DAYS = 1500  # days of history for backtest
BACKTEST_HOLD_DAYS = 63       # ~3 months hold
BACKTEST_TOP_N = 3            # evaluate top N picks per period
