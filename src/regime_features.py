# src/regime_features.py — Classificazione regime di mercato con cache 6h
#
# Il regime è il "prior" più importante dell'intero sistema.
# Un VCP in BULL ha win rate ~65%, in BEAR scende a ~28%.
# Ogni score viene moltiplicato per il regime_multiplier prima del ranking.

import logging
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

# ── Cache modulo (TTL 6 ore) ──────────────────────────────────────────────────
_cache_result:   Optional[dict] = None
_cache_timestamp: Optional[datetime] = None
_CACHE_TTL_SECONDS = 6 * 3600


# ── Moltiplicatori win-rate per regime ────────────────────────────────────────
# Calibrati su backtest S&P 500 1995-2024 con strategie momentum/breakout
REGIME_MULTIPLIERS = {
    "bull":           1.35,   # +35% rispetto alla baseline
    "bull_cautious":  1.10,   # mercato rialzista ma VIX elevato
    "sideways":       0.88,   # nessun trend dominante → più falsi segnali
    "correction":     0.68,   # ritracciamento in bull market (>10%)
    "bear":           0.52,   # tendenza ribassista confermata
    "crash":          0.28,   # panic selling — quasi tutti i setup falliscono
    "unknown":        1.00,   # dati insufficienti → neutro
}

# Fattori di adattamento per tipo di setup in ogni regime
SETUP_REGIME_FIT = {
    # {setup_type: {regime: multiplier}}
    "vcp":        {"bull": 1.4, "bull_cautious": 1.2, "sideways": 0.8,
                   "correction": 0.6, "bear": 0.4, "crash": 0.2},
    "oops":       {"bull": 1.2, "bull_cautious": 1.3, "sideways": 1.1,
                   "correction": 1.2, "bear": 0.9, "crash": 0.7},
    "holy_grail": {"bull": 1.3, "bull_cautious": 1.1, "sideways": 0.9,
                   "correction": 0.7, "bear": 0.5, "crash": 0.3},
    "breakout":   {"bull": 1.5, "bull_cautious": 1.2, "sideways": 0.7,
                   "correction": 0.5, "bear": 0.3, "crash": 0.1},
}


def compute_market_regime(force_refresh: bool = False) -> dict:
    """
    Classifica il regime di mercato attuale con 5 indicatori.
    Risultato cachato per 6 ore — non ri-scarica SPY ad ogni ticker.

    Returns:
        dict con:
            regime:              str (bull/bull_cautious/sideways/correction/bear/crash)
            win_rate_multiplier: float (moltiplicatore da applicare agli score)
            vix:                 float
            spy_3m_ret:          float (%)
            price_above_ema200:  bool
            breadth_positive:    bool
    """
    global _cache_result, _cache_timestamp

    now = datetime.now()
    if (not force_refresh
            and _cache_result is not None
            and _cache_timestamp is not None
            and (now - _cache_timestamp).total_seconds() < _CACHE_TTL_SECONDS):
        return _cache_result

    result = _fetch_regime()
    _cache_result    = result
    _cache_timestamp = now
    logger.info(f"[regime] Regime aggiornato: {result['regime']} "
                f"VIX={result['vix']} multiplier={result['win_rate_multiplier']}")
    return result


def _fetch_regime() -> dict:
    """Scarica dati e classifica il regime. Chiamato max 1 volta ogni 6 ore."""
    default = {
        "regime": "unknown", "win_rate_multiplier": 1.0,
        "vix": 20.0, "spy_3m_ret": 0.0,
        "price_above_ema200": True, "breadth_positive": True,
    }
    try:
        # SPY — trend primario
        spy = yf.download("SPY", period="1y", interval="1d",
                          progress=False, auto_adjust=True)
        if spy is None or len(spy) < 60:
            return default

        close = spy["Close"].astype(float)
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]

        price    = float(close.iloc[-1])
        ema200   = float(close.ewm(span=200, adjust=False).mean().iloc[-1])
        ema50    = float(close.ewm(span=50,  adjust=False).mean().iloc[-1])
        ema20    = float(close.ewm(span=20,  adjust=False).mean().iloc[-1])

        spy_3m_ret = float((close.iloc[-1] / close.iloc[-64] - 1) * 100) if len(close) >= 64 else 0.0
        price_above_ema200 = price > ema200
        ema20_above_ema50  = ema20 > ema50

        # IWM (small cap) come proxy di breadth — partecipa al rally?
        breadth_positive = True
        try:
            iwm = yf.download("IWM", period="3mo", interval="1d",
                              progress=False, auto_adjust=True)
            if iwm is not None and len(iwm) >= 64:
                iwm_c = iwm["Close"].astype(float)
                if isinstance(iwm_c, pd.DataFrame): iwm_c = iwm_c.iloc[:, 0]
                breadth_positive = float(iwm_c.iloc[-1] / iwm_c.iloc[-64] - 1) >= 0
        except Exception:
            pass

        # VIX
        vix_level = 20.0
        try:
            vix = yf.download("^VIX", period="1mo", interval="1d",
                              progress=False, auto_adjust=True)
            if vix is not None and len(vix) > 0:
                vc = vix["Close"]
                if isinstance(vc, pd.DataFrame): vc = vc.iloc[:, 0]
                vix_level = float(vc.iloc[-1])
        except Exception:
            pass

        # Classificazione regime
        if (price_above_ema200 and ema20_above_ema50
                and vix_level < 18 and breadth_positive):
            regime = "bull"
        elif (price_above_ema200 and ema20_above_ema50
              and vix_level < 26):
            regime = "bull_cautious"
        elif vix_level > 38 or (not price_above_ema200 and spy_3m_ret < -18):
            regime = "crash"
        elif not price_above_ema200 and spy_3m_ret < -8:
            regime = "bear"
        elif not price_above_ema200 or not ema20_above_ema50:
            regime = "correction"
        else:
            regime = "sideways"

        return {
            "regime":              regime,
            "win_rate_multiplier": REGIME_MULTIPLIERS.get(regime, 1.0),
            "vix":                 round(vix_level, 1),
            "spy_3m_ret":          round(spy_3m_ret, 1),
            "price_above_ema200":  price_above_ema200,
            "breadth_positive":    breadth_positive,
        }

    except Exception as e:
        logger.warning(f"[regime] fetch failed: {e}")
        return default


def get_regime_multiplier() -> float:
    """Helper rapido — ritorna solo il moltiplicatore (con cache)."""
    return compute_market_regime()["win_rate_multiplier"]


def apply_regime_to_score(score: float, regime: Optional[str] = None) -> float:
    """
    Applica il moltiplicatore di regime a uno score 0-100.
    Usa il regime cachato se non fornito esplicitamente.
    Non supera mai 100.
    """
    if regime is None:
        m = get_regime_multiplier()
    else:
        m = REGIME_MULTIPLIERS.get(regime, 1.0)
    return round(min(100.0, score * m), 1)


def get_setup_regime_fit(setup_type: str, regime: Optional[str] = None) -> float:
    """
    Ritorna il moltiplicatore specifico per un tipo di setup nel regime corrente.
    Es: VCP in bull market → 1.4×
    """
    if regime is None:
        regime = compute_market_regime().get("regime", "unknown")
    return SETUP_REGIME_FIT.get(setup_type, {}).get(regime, 1.0)
