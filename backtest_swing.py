"""Walk-forward backtest for the swing_scanner factor model.

For each historical "scan date" in [start, end] stepping by REBAL_DAYS:
  1. Treat that date as 'today' — slice each ticker's history up to that date
  2. Run the same factor model (Stage 2 trend, momentum, RS, setup, ATR risk)
  3. Take top-N candidates with highest composite_score
  4. Simulate the trade: enter at close, exit at stop/target/timeout
  5. Record per-trade return

Outputs aggregate metrics: hit_rate, avg_return, sharpe-like, expectancy, drawdown.

Designed to be DETERMINISTIC + parameterizable so optimizer can sweep params.
"""
from __future__ import annotations
import sys
import io
import time
import math
import json
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yfinance as yf

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from universe import get_universe

# ============================================================
# Default parameters (the optimizer will sweep over these)
# ============================================================
@dataclass
class Params:
    # Universe filters
    min_price: float = 30.0
    min_turnover_cr: float = 5.0
    # Trend
    ma200_min_rise_pct: float = 0.5     # 200MA must be >+0.5% over last 30d
    # Setup detection
    breakout_pct_of_52wh: float = 97.0  # within 3% of 52w high
    breakout_vol_ratio: float = 1.3
    pullback_rsi_low: float = 40.0
    pullback_rsi_high: float = 55.0
    pullback_max_above_ema20_pct: float = 5.0
    pullback_min_pct_of_52wh: float = 80.0
    bounce_rsi_low: float = 35.0
    bounce_rsi_high: float = 50.0
    bounce_min_pct_of_52wh: float = 75.0
    # Risk
    atr_period: int = 14
    stop_atr_mult: float = 1.5
    target_atr_mult: float = 3.0
    timeout_days: int = 20             # exit at market if neither stop/target hit
    # Picking
    top_n: int = 3                     # picks per rebal date
    # Scoring weights
    w_mom: float = 0.30
    w_rs60: float = 0.30
    w_rs20: float = 0.20
    w_setup: float = 0.20
    setup_w_breakout: float = 1.0
    setup_w_pullback: float = 0.85
    setup_w_bounce: float = 0.7

# ============================================================
# Data loader (cached) — loads ALL tickers once, slices later
# ============================================================
_CACHE: Dict[str, pd.DataFrame] = {}
_INDEX_CACHE: Optional[pd.DataFrame] = None

def load_all_history(tickers: List[str], days: int = 1500):
    """Load and cache OHLCV for all tickers. Cached to disk between runs."""
    global _INDEX_CACHE
    import pickle, os
    cache_path = f"_pricedata_cache_{days}d.pkl"
    if os.path.exists(cache_path):
        print(f"Loading cached prices from {cache_path}...", flush=True)
        with open(cache_path, "rb") as f:
            data = pickle.load(f)
            _CACHE.update(data["tickers"])
            _INDEX_CACHE = data["index"]
        print(f"Loaded {len(_CACHE)} tickers from cache\n", flush=True)
        return

    print(f"Downloading {days}-day history for {len(tickers)} tickers + index...", flush=True)
    started = time.time()
    failed = 0
    for i, t in enumerate(tickers, 1):
        if t in _CACHE:
            continue
        try:
            df = yf.Ticker(t).history(period=f"{days}d", interval="1d", auto_adjust=True)
            if df is not None and len(df) > 250:
                _CACHE[t] = df
            else:
                failed += 1
        except Exception:
            failed += 1
        if i % 50 == 0:
            print(f"  {i}/{len(tickers)} loaded ({time.time()-started:.0f}s)", flush=True)

    _INDEX_CACHE = yf.Ticker("^NSEI").history(period=f"{days}d", interval="1d", auto_adjust=True)
    print(f"Downloaded {len(_CACHE)} tickers ({failed} failed) in {time.time()-started:.0f}s", flush=True)
    with open(cache_path, "wb") as f:
        pickle.dump({"tickers": dict(_CACHE), "index": _INDEX_CACHE}, f)
    print(f"Cached to {cache_path}\n", flush=True)


# ============================================================
# Indicator helpers (work on numpy slices)
# ============================================================
def _rsi(close: np.ndarray, period: int = 14) -> float:
    s = pd.Series(close)
    delta = s.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    v = (100 - 100 / (1 + rs)).iloc[-1]
    return float(v) if not np.isnan(v) else 50.0

def _atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> float:
    hi = pd.Series(high); lo = pd.Series(low); cl = pd.Series(close)
    prev = cl.shift(1)
    tr = pd.concat([(hi - lo), (hi - prev).abs(), (lo - prev).abs()], axis=1).max(axis=1)
    return float(tr.rolling(period).mean().iloc[-1])

def _ema(close: np.ndarray, span: int) -> np.ndarray:
    return pd.Series(close).ewm(span=span, adjust=False).mean().values


# ============================================================
# Per-stock analysis at a given as-of date
# ============================================================
def analyze_at(df: pd.DataFrame, asof_idx: int, p: Params,
               idx_ret_20: float, idx_ret_60: float):
    """asof_idx is the index in df representing the trade-decision day (close)."""
    if asof_idx < 220:
        return None
    sub_close = df["Close"].values[: asof_idx + 1]
    sub_high  = df["High"].values [: asof_idx + 1]
    sub_low   = df["Low"].values  [: asof_idx + 1]
    sub_vol   = df["Volume"].values[: asof_idx + 1]
    cur = sub_close[-1]
    if cur < p.min_price:
        return None

    # Liquidity
    turnover_cr = (sub_close[-20:] * sub_vol[-20:]).mean() / 1e7
    if turnover_cr < p.min_turnover_cr:
        return None

    # Trend gate
    ma50 = pd.Series(sub_close).rolling(50).mean().iloc[-1]
    s200 = pd.Series(sub_close).rolling(200).mean()
    ma200_now = s200.iloc[-1]
    ma200_30dago = s200.iloc[-31] if len(s200) > 31 else np.nan
    if np.isnan(ma200_now) or np.isnan(ma200_30dago):
        return None
    ma200_rising = ma200_now > ma200_30dago * (1 + p.ma200_min_rise_pct / 100)
    if not (cur > ma50 > ma200_now and ma200_rising):
        return None

    # Momentum (6-1 month)
    if len(sub_close) < 132:
        return None
    mom_6m = (sub_close[-21] - sub_close[-126]) / sub_close[-126] * 100

    # Relative strength
    stock_20 = (cur - sub_close[-21]) / sub_close[-21] * 100
    stock_60 = (cur - sub_close[-61]) / sub_close[-61] * 100
    rs_20 = stock_20 - idx_ret_20
    rs_60 = stock_60 - idx_ret_60

    # Setup
    high_52w = pd.Series(sub_close[-252:]).max()
    pct_of_52wh = cur / high_52w * 100
    avg_vol_50 = pd.Series(sub_vol).rolling(50).mean().iloc[-1]
    recent_vol_ratio = float((sub_vol[-5:] / avg_vol_50).max()) if avg_vol_50 > 0 else 0.0
    cur_rsi = _rsi(sub_close)
    ema20 = _ema(sub_close, 20)[-1]
    roc5 = (cur - sub_close[-6]) / sub_close[-6] * 100
    roc10 = (cur - sub_close[-11]) / sub_close[-11] * 100

    macd_line = pd.Series(_ema(sub_close, 12) - _ema(sub_close, 26))
    macd_sig = macd_line.ewm(span=9, adjust=False).mean()
    macd_turn = macd_line.iloc[-1] > macd_line.iloc[-2] and macd_line.iloc[-1] > macd_sig.iloc[-1]

    setup = None
    setup_strength = 0.0

    if pct_of_52wh >= p.breakout_pct_of_52wh and recent_vol_ratio >= p.breakout_vol_ratio and roc10 > 0:
        setup = "BREAKOUT"
        setup_strength = 3.0 + min(2.0, recent_vol_ratio - p.breakout_vol_ratio)

    if (p.pullback_rsi_low <= cur_rsi <= p.pullback_rsi_high
            and 0 <= (cur - ema20) / ema20 * 100 <= p.pullback_max_above_ema20_pct
            and pct_of_52wh >= p.pullback_min_pct_of_52wh):
        if setup is None or setup_strength < 3:
            setup = "PULLBACK"
            setup_strength = 3.0

    if (p.bounce_rsi_low <= cur_rsi <= p.bounce_rsi_high
            and macd_turn and pct_of_52wh >= p.bounce_min_pct_of_52wh and roc5 > 0):
        if setup is None:
            setup = "BOUNCE"
            setup_strength = 2.0

    if setup is None:
        return None

    a = _atr(sub_high, sub_low, sub_close, p.atr_period)
    if not (a > 0 and not math.isnan(a)):
        return None

    return {
        "price": cur, "setup": setup, "setup_strength": setup_strength,
        "mom_6m": mom_6m, "rs_20": rs_20, "rs_60": rs_60,
        "atr": a,
        "stop": cur - p.stop_atr_mult * a,
        "target": cur + p.target_atr_mult * a,
    }


# ============================================================
# Trade simulation
# ============================================================
def simulate_trade(df: pd.DataFrame, entry_idx: int, entry: float,
                   stop: float, target: float, timeout_days: int):
    """Walk forward, exit on first stop/target hit OR after timeout_days."""
    n = len(df)
    last_idx = min(entry_idx + timeout_days, n - 1)
    for j in range(entry_idx + 1, last_idx + 1):
        hi = df["High"].iloc[j]
        lo = df["Low"].iloc[j]
        # Conservative: assume stop hit first if both touched
        if lo <= stop:
            ret = (stop - entry) / entry * 100
            return ret, j - entry_idx, "STOP"
        if hi >= target:
            ret = (target - entry) / entry * 100
            return ret, j - entry_idx, "TARGET"
    # Timeout
    exit_price = df["Close"].iloc[last_idx]
    ret = (exit_price - entry) / entry * 100
    return ret, last_idx - entry_idx, "TIMEOUT"


# ============================================================
# Backtest
# ============================================================
def backtest(p: Params, start_idx_offset: int = 220, end_offset: int = 30,
             rebal_days: int = 10, top_n: Optional[int] = None,
             verbose: bool = False) -> Dict:
    """Run walk-forward backtest. Uses cached data."""
    if top_n is None:
        top_n = p.top_n
    if _INDEX_CACHE is None or len(_INDEX_CACHE) < 250:
        return {"error": "no index data"}

    idx_close = _INDEX_CACHE["Close"].values
    idx_dates = _INDEX_CACHE.index

    n = len(idx_close)
    trades: List[Dict] = []

    for asof in range(start_idx_offset, n - end_offset, rebal_days):
        idx_ret_20 = (idx_close[asof] - idx_close[asof - 20]) / idx_close[asof - 20] * 100
        idx_ret_60 = (idx_close[asof] - idx_close[asof - 60]) / idx_close[asof - 60] * 100
        asof_date = idx_dates[asof]

        candidates = []
        for ticker, df in _CACHE.items():
            # Find equivalent index in this ticker's df
            try:
                t_idx = df.index.get_indexer([asof_date], method="nearest")[0]
            except Exception:
                continue
            if t_idx < 220 or t_idx >= len(df) - 1:
                continue
            r = analyze_at(df, t_idx, p, idx_ret_20, idx_ret_60)
            if r is None:
                continue
            r["ticker"] = ticker
            r["entry_idx"] = t_idx
            candidates.append(r)

        if not candidates:
            continue

        # Score using percentile ranks among today's pool
        mom = np.array([c["mom_6m"] for c in candidates])
        rs60 = np.array([c["rs_60"] for c in candidates])
        rs20 = np.array([c["rs_20"] for c in candidates])
        setup_w = {"BREAKOUT": p.setup_w_breakout, "PULLBACK": p.setup_w_pullback, "BOUNCE": p.setup_w_bounce}
        for c in candidates:
            mr = float((mom < c["mom_6m"]).mean() * 100)
            r60 = float((rs60 < c["rs_60"]).mean() * 100)
            r20 = float((rs20 < c["rs_20"]).mean() * 100)
            c["score"] = (p.w_mom * mr + p.w_rs60 * r60 + p.w_rs20 * r20
                          + p.w_setup * (c["setup_strength"] * 20)) * setup_w[c["setup"]]

        candidates.sort(key=lambda x: x["score"], reverse=True)
        for c in candidates[:top_n]:
            df = _CACHE[c["ticker"]]
            ret, days, reason = simulate_trade(df, c["entry_idx"], c["price"], c["stop"], c["target"], p.timeout_days)
            trades.append({
                "asof": str(asof_date.date()),
                "ticker": c["ticker"],
                "setup": c["setup"],
                "score": c["score"],
                "entry": c["price"],
                "stop": c["stop"],
                "target": c["target"],
                "ret": ret,
                "days": days,
                "exit_reason": reason,
            })
            if verbose:
                print(f"  {asof_date.date()} {c['ticker']:<14} {c['setup']:<9} ret={ret:+.2f}% {reason}")

    if not trades:
        return {"trades": 0, "error": "no trades"}

    rets = np.array([t["ret"] for t in trades])
    wins = rets[rets > 0]
    losses = rets[rets <= 0]
    hit_rate = (rets > 0).mean() * 100
    avg = rets.mean()
    expectancy = avg
    win_avg = wins.mean() if len(wins) else 0
    loss_avg = losses.mean() if len(losses) else 0
    # "Sharpe-like": mean / std of per-trade returns
    sharpe_like = avg / rets.std() if rets.std() > 0 else 0.0
    # Equity curve (compounded)
    eq = np.cumprod(1 + rets / 100)
    peak = np.maximum.accumulate(eq)
    mdd = ((eq - peak) / peak).min() * 100

    return {
        "trades": len(trades),
        "hit_rate_pct": round(hit_rate, 2),
        "avg_return_pct": round(avg, 3),
        "win_avg_pct": round(win_avg, 3),
        "loss_avg_pct": round(loss_avg, 3),
        "expectancy_pct": round(expectancy, 3),
        "sharpe_like": round(sharpe_like, 3),
        "max_drawdown_pct": round(mdd, 2),
        "final_equity_x": round(eq[-1], 3),
        "stop_count": int(sum(1 for t in trades if t["exit_reason"] == "STOP")),
        "target_count": int(sum(1 for t in trades if t["exit_reason"] == "TARGET")),
        "timeout_count": int(sum(1 for t in trades if t["exit_reason"] == "TIMEOUT")),
        "trade_log": trades,
    }


def main():
    tickers = get_universe()
    load_all_history(tickers, days=1500)
    p = Params()
    print(f"Running baseline backtest with default params...\n")
    res = backtest(p, rebal_days=10, verbose=False)
    summary = {k: v for k, v in res.items() if k != "trade_log"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
