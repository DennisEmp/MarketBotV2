# src/mtf_analysis.py — Multi-Timeframe Analysis
#
# Il filtro più impattante in assoluto per ridurre falsi segnali.
# Regola fondamentale: entry SOLO quando almeno 2 timeframe superiori concordano.
#
# Gerarchia timeframe:
#   Weekly (trend primario) → Daily (timing) → 4h (entry trigger)
#
# Chiamato su top 50 dopo il pre-market scoring iniziale (non su tutti 500).

import logging
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import pandas_ta as ta
import yfinance as yf

logger = logging.getLogger(__name__)

# Cache in-memoria: {ticker: (timestamp, result)}
_mtf_cache: dict = {}
_CACHE_TTL_HOURS = 4


def _cached(ticker: str) -> Optional[dict]:
    if ticker in _mtf_cache:
        ts, result = _mtf_cache[ticker]
        if (datetime.now() - ts).total_seconds() < _CACHE_TTL_HOURS * 3600:
            return result
    return None


def _store_cache(ticker: str, result: dict):
    _mtf_cache[ticker] = (datetime.now(), result)


def _get_bias(raw, name: str) -> dict:
    """Calcola il bias direzionale per un singolo timeframe."""
    if raw is None or raw.empty or len(raw) < 20:
        return {"bias": 0, "trend": "unknown", "adx": 0.0,
                "price_vs_ema20": 0.0, "price_vs_ema50": 0.0}

    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.loc[:, ~df.columns.duplicated()]

    close = df["Close"].astype(float)
    high  = df["High"].astype(float)
    low   = df["Low"].astype(float)
    if isinstance(close, pd.DataFrame): close = close.iloc[:, 0]
    if isinstance(high,  pd.DataFrame): high  = high.iloc[:, 0]
    if isinstance(low,   pd.DataFrame): low   = low.iloc[:, 0]

    price = float(close.iloc[-1])

    # EMA 20 e 50 per bias direzionale
    ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1]) if len(close) >= 50 else ema20

    # ADX per forza del trend
    adx_val = 0.0
    try:
        adx_df = ta.adx(high, low, close, length=14)
        if adx_df is not None:
            adx_cols = [c for c in adx_df.columns if c.startswith("ADX_")]
            if adx_cols:
                adx_val = float(adx_df[adx_cols[0]].dropna().iloc[-1])
    except Exception:
        pass

    # MACD per momentum
    macd_positive = False
    try:
        macd_df = ta.macd(close, fast=12, slow=26, signal=9)
        if macd_df is not None:
            hist_cols = [c for c in macd_df.columns if "MACDh" in c]
            if hist_cols:
                macd_positive = float(macd_df[hist_cols[0]].dropna().iloc[-1]) > 0
    except Exception:
        pass

    # Calcolo bias: conta segnali bullish/bearish
    bull_signals = sum([
        price > ema20,
        price > ema50,
        ema20 > ema50,
        adx_val > 20,
        macd_positive,
    ])
    bear_signals = sum([
        price < ema20,
        price < ema50,
        ema20 < ema50,
    ])

    bias = 1 if bull_signals >= 4 else (-1 if bear_signals >= 2 else 0)
    trend = "bullish" if bias == 1 else ("bearish" if bias == -1 else "neutral")

    return {
        "bias":          bias,
        "trend":         trend,
        "adx":           round(adx_val, 1),
        "price_vs_ema20": round((price / ema20 - 1) * 100, 2) if ema20 > 0 else 0.0,
        "price_vs_ema50": round((price / ema50 - 1) * 100, 2) if ema50 > 0 else 0.0,
        "bull_signals":   bull_signals,
    }


def compute_mtf_bias(ticker: str) -> dict:
    """
    Scarica dati su 3 timeframe e calcola la bias direzionale di ciascuno.

    Ritorna:
        mtf_score    : 0-100 (100 = tutti e 3 bullish allineati)
        aligned_bull : tutti e 3 bullish → setup ideale
        aligned_bear : tutti e 3 bearish → non entrare MAI
        signals      : lista segnali testuali
    """
    cached = _cached(ticker)
    if cached is not None:
        return cached

    frames_config = [
        ("weekly",  "3mo",  "1wk"),
        ("daily",   ("6mo", "4mo"),  "1d"),   # fallback period
        ("4h",      "60d",  "4h"),
    ]

    results = {}
    for name, period, interval in frames_config:
        try:
            p = period[0] if isinstance(period, tuple) else period
            raw = yf.download(ticker, period=p, interval=interval,
                              progress=False, auto_adjust=True)
            if raw is None or len(raw) < 15:
                if isinstance(period, tuple):
                    raw = yf.download(ticker, period=period[1], interval=interval,
                                      progress=False, auto_adjust=True)
            results[name] = _get_bias(raw, name)
        except Exception as e:
            logger.debug(f"[mtf] {ticker} {name} error: {e}")
            results[name] = {"bias": 0, "trend": "unknown", "adx": 0.0}

    biases     = [r["bias"] for r in results.values()]
    bull_count = biases.count(1)
    bear_count = biases.count(-1)

    mtf_score_map = {
        (3, 0): 100, (2, 0): 78, (2, 1): 38,
        (1, 0): 58,  (0, 0): 50, (1, 1): 40,
        (0, 1): 28,  (1, 2): 18, (0, 2): 12, (0, 3): 0,
    }
    mtf_score = mtf_score_map.get((bull_count, bear_count), 50)

    aligned_bull = bull_count >= 2 and bear_count == 0
    aligned_bear = bear_count >= 2 and bull_count == 0

    signals = []
    if aligned_bull:
        w_adx  = results.get("weekly", {}).get("adx", 0)
        signals.append(
            f"MTF allineamento bullish — Weekly+Daily concordi"
            + (f" (ADX weekly {w_adx:.0f})" if w_adx > 0 else "")
        )
    elif bull_count == 2:
        signals.append("MTF parzialmente allineato bullish (2/3 timeframe)")
    elif aligned_bear:
        signals.append("⚠️ MTF allineamento bearish — evitare posizioni long")

    result = {
        "mtf_score":    mtf_score,
        "aligned_bull": aligned_bull,
        "aligned_bear": aligned_bear,
        "bull_count":   bull_count,
        "bear_count":   bear_count,
        "weekly":       results.get("weekly", {}),
        "daily":        results.get("daily", {}),
        "4h":           results.get("4h", {}),
        "signals":      signals,
    }
    _store_cache(ticker, result)
    return result


def default_mtf() -> dict:
    return {
        "mtf_score": 50, "aligned_bull": False, "aligned_bear": False,
        "bull_count": 0, "bear_count": 0,
        "weekly": {}, "daily": {}, "4h": {}, "signals": [],
    }
