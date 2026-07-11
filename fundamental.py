"""
Fundamental analysis — fetch company financials and score them.
Uses yfinance's .info property for fundamental data.
All scoring parameters imported from strategy.py.
"""

from strategy import (
    FUND_SCORE_BASELINE,
    PE_CHEAP, PE_FAIR, PE_EXPENSIVE,
    PTS_PE_CHEAP, PTS_PE_FAIR, PTS_PE_PREMIUM, PTS_PE_EXPENSIVE, PTS_PE_NEGATIVE,
    PEG_UNDERVALUED, PEG_FAIR, PTS_PEG_UNDER, PTS_PEG_FAIR, PTS_PEG_OVER,
    PB_REASONABLE, PB_HIGH, PTS_PB_REASONABLE, PTS_PB_HIGH,
    ROE_EXCELLENT, ROE_GOOD, ROE_OK, ROE_WEAK,
    PTS_ROE_EXCELLENT, PTS_ROE_GOOD, PTS_ROE_OK, PTS_ROE_WEAK,
    MARGIN_HEALTHY, MARGIN_OK, PTS_MARGIN_HEALTHY, PTS_MARGIN_OK, PTS_MARGIN_NEGATIVE,
    GROWTH_STRONG, GROWTH_GOOD, GROWTH_DECLINING,
    PTS_GROWTH_STRONG, PTS_GROWTH_GOOD, PTS_GROWTH_POSITIVE, PTS_GROWTH_DECLINING,
    DE_LOW, DE_OK, DE_HIGH, PTS_DE_LOW, PTS_DE_OK, PTS_DE_HIGH,
    CR_STRONG, CR_OK, CR_RISK, PTS_CR_STRONG, PTS_CR_OK, PTS_CR_RISK,
    PTS_FCF_POSITIVE, PTS_FCF_NEGATIVE,
)


def fetch_fundamentals(ticker_obj):
    """
    Extract fundamental metrics from a yfinance Ticker object.
    Returns a dict of metrics (values may be None if unavailable).
    """
    try:
        info = ticker_obj.info
    except Exception:
        return {}

    def safe_get(key, default=None):
        val = info.get(key, default)
        if val is None or val == "":
            return default
        return val

    return {
        "company_name": safe_get("longName", safe_get("shortName", "N/A")),
        "sector": safe_get("sector", "N/A"),
        "industry": safe_get("industry", "N/A"),
        "market_cap": safe_get("marketCap"),
        "pe_trailing": safe_get("trailingPE"),
        "pe_forward": safe_get("forwardPE"),
        "pb_ratio": safe_get("priceToBook"),
        "peg_ratio": safe_get("pegRatio"),
        "ev_ebitda": safe_get("enterpriseToEbitda"),
        "roe": safe_get("returnOnEquity"),
        "profit_margin": safe_get("profitMargins"),
        "revenue_growth": safe_get("revenueGrowth"),
        "debt_to_equity": safe_get("debtToEquity"),
        "current_ratio": safe_get("currentRatio"),
        "free_cash_flow": safe_get("freeCashflow"),
        "dividend_yield": safe_get("dividendYield"),
        "recommendation": safe_get("recommendationKey"),
        "target_mean_price": safe_get("targetMeanPrice"),
        "current_price": safe_get("currentPrice", safe_get("regularMarketPrice")),
    }


def score_fundamental(metrics):
    """
    Score a stock 0–100 based on fundamentals.
    Returns (score, signals_list, red_flags_list).
    """
    score = FUND_SCORE_BASELINE
    signals = []
    red_flags = []

    # --- Valuation ---
    pe = metrics.get("pe_trailing")
    if pe is not None:
        if 0 < pe < PE_CHEAP:
            score += PTS_PE_CHEAP
            signals.append(f"P/E {pe:.1f} (attractively valued)")
        elif PE_CHEAP <= pe < PE_FAIR:
            score += PTS_PE_FAIR
            signals.append(f"P/E {pe:.1f} (fairly valued)")
        elif PE_FAIR <= pe < PE_EXPENSIVE:
            score += PTS_PE_PREMIUM
            signals.append(f"P/E {pe:.1f} (premium)")
        elif pe >= PE_EXPENSIVE:
            score += PTS_PE_EXPENSIVE
            signals.append(f"P/E {pe:.1f} (expensive)")
        elif pe < 0:
            score += PTS_PE_NEGATIVE
            red_flags.append(f"Negative P/E (loss-making)")

    peg = metrics.get("peg_ratio")
    if peg is not None:
        if 0 < peg < PEG_UNDERVALUED:
            score += PTS_PEG_UNDER
            signals.append(f"PEG {peg:.2f} (undervalued vs growth)")
        elif PEG_UNDERVALUED <= peg < PEG_FAIR:
            score += PTS_PEG_FAIR
            signals.append(f"PEG {peg:.2f} (fair)")
        elif peg >= PEG_FAIR:
            score += PTS_PEG_OVER

    pb = metrics.get("pb_ratio")
    if pb is not None:
        if 0 < pb < PB_REASONABLE:
            score += PTS_PB_REASONABLE
            signals.append(f"P/B {pb:.1f} (reasonable)")
        elif pb >= PB_HIGH:
            score += PTS_PB_HIGH
            signals.append(f"P/B {pb:.1f} (elevated)")

    # --- Profitability ---
    roe = metrics.get("roe")
    if roe is not None:
        roe_pct = roe * 100
        if roe > ROE_EXCELLENT:
            score += PTS_ROE_EXCELLENT
            signals.append(f"ROE {roe_pct:.1f}% (excellent)")
        elif roe > ROE_GOOD:
            score += PTS_ROE_GOOD
            signals.append(f"ROE {roe_pct:.1f}% (good)")
        elif roe > ROE_OK:
            score += PTS_ROE_OK
        elif roe < ROE_WEAK:
            score += PTS_ROE_WEAK
            signals.append(f"ROE {roe_pct:.1f}% (weak)")

    margin = metrics.get("profit_margin")
    if margin is not None:
        margin_pct = margin * 100
        if margin > MARGIN_HEALTHY:
            score += PTS_MARGIN_HEALTHY
            signals.append(f"Net margin {margin_pct:.1f}% (healthy)")
        elif margin > MARGIN_OK:
            score += PTS_MARGIN_OK
        elif margin < 0:
            score += PTS_MARGIN_NEGATIVE
            red_flags.append(f"Negative net margin ({margin_pct:.1f}%)")

    rev_growth = metrics.get("revenue_growth")
    if rev_growth is not None:
        g_pct = rev_growth * 100
        if rev_growth > GROWTH_STRONG:
            score += PTS_GROWTH_STRONG
            signals.append(f"Revenue growth {g_pct:.0f}% YoY (strong)")
        elif rev_growth > GROWTH_GOOD:
            score += PTS_GROWTH_GOOD
            signals.append(f"Revenue growth {g_pct:.0f}% YoY")
        elif rev_growth > 0:
            score += PTS_GROWTH_POSITIVE
        elif rev_growth < GROWTH_DECLINING:
            score += PTS_GROWTH_DECLINING
            signals.append(f"Revenue declining {g_pct:.0f}% YoY")

    # --- Financial Health ---
    de = metrics.get("debt_to_equity")
    if de is not None:
        de_ratio = de / 100 if de > 10 else de  # yfinance sometimes returns as %
        if de_ratio < DE_LOW:
            score += PTS_DE_LOW
            signals.append(f"Low debt (D/E={de_ratio:.2f})")
        elif de_ratio < DE_OK:
            score += PTS_DE_OK
        elif de_ratio > DE_HIGH:
            score += PTS_DE_HIGH
            red_flags.append(f"High debt (D/E={de_ratio:.2f})")

    cr = metrics.get("current_ratio")
    if cr is not None:
        if cr > CR_STRONG:
            score += PTS_CR_STRONG
        elif cr > CR_OK:
            score += PTS_CR_OK
        elif cr < CR_RISK:
            score += PTS_CR_RISK
            red_flags.append(f"Current ratio {cr:.2f} (liquidity risk)")

    fcf = metrics.get("free_cash_flow")
    if fcf is not None:
        if fcf > 0:
            score += PTS_FCF_POSITIVE
            signals.append("Positive free cash flow")
        else:
            score += PTS_FCF_NEGATIVE
            red_flags.append("Negative free cash flow")

    # Clamp
    score = max(0, min(100, score))
    return score, signals, red_flags
