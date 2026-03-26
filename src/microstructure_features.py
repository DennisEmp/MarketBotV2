# src/microstructure_features.py — Indicatori di microstruttura dei prezzi
#
# Feature non ottenibili dai soli OHLCV grezzi ma estratte dalla loro
# sequenza temporale. Queste catturano il comportamento del "smart money"
# prima che sia visibile nei prezzi.
#
# Riferimenti:
#   - Amihud (2002) — Illiquidity ratio
#   - Chaikin Money Flow — flusso denaro ponderato per CLV
#   - Kaufman Efficiency Ratio — qualità del trend
#   - True Strength Index — momentum doppiamente smussato

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_microstructure(df: pd.DataFrame) -> dict:
    """
    Calcola 10 feature di microstruttura da un DataFrame OHLCV giornaliero.

    Input:
        df: DataFrame con colonne Open, High, Low, Close, Volume
            (minimo 20 righe, ideale 60+)

    Output:
        dict con tutte le feature + flag buying_exhaustion (BEARISH)
    """
    try:
        if df is None or len(df) < 20:
            return _default_micro()

        close  = df["Close"].astype(float)
        high   = df["High"].astype(float)
        low    = df["Low"].astype(float)
        volume = df["Volume"].astype(float)
        open_  = df["Open"].astype(float)

        # Gestisci MultiIndex o Series con shape anomala
        for s in (close, high, low, volume, open_):
            if isinstance(s, pd.DataFrame):
                s = s.iloc[:, 0]

        # ── 1. CHAIKIN MONEY FLOW (CMF 20) ────────────────────────────────
        # CLV: dove chiude il prezzo nel range → +1 al max, -1 al min
        # CMF > +0.15 = forte accumulazione  |  < -0.15 = distribuzione
        full_range = (high - low).replace(0, np.nan)
        clv   = ((close - low) - (high - close)) / full_range
        mfv   = clv * volume
        cmf20 = (mfv.rolling(20).sum() / volume.rolling(20).sum())
        cmf   = float(cmf20.dropna().iloc[-1]) if len(cmf20.dropna()) > 0 else 0.0

        # CLV medio 20gg (usato anche nella feature vector)
        clv20 = float(clv.tail(20).mean())

        # ── 2. TRUE STRENGTH INDEX (TSI) ──────────────────────────────────
        # Double-smoothed momentum: più stabile dell'RSI, meno whipsaw
        # TSI > 0 = momentum positivo | crossover zero = segnale d'entrata
        pc   = close.diff()
        apc  = pc.abs()
        tsi_raw = (
            100 * pc.ewm(span=25, adjust=False).mean().ewm(span=13, adjust=False).mean()
            / apc.ewm(span=25, adjust=False).mean().ewm(span=13, adjust=False).mean().replace(0, np.nan)
        )
        tsi_series = tsi_raw.dropna()
        tsi  = float(tsi_series.iloc[-1]) if len(tsi_series) >= 2 else 0.0
        tsi_prev = float(tsi_series.iloc[-2]) if len(tsi_series) >= 2 else tsi
        tsi_cross_zero = bool(tsi_prev < 0 and tsi >= 0)   # bullish cross

        # ── 3. EFFICIENCY RATIO — Kaufman ─────────────────────────────────
        # ER=1 → movimento lineare (trend puro), ER=0 → rumore
        # ER > 0.6 = trend abbastanza pulito da seguire
        n = min(10, len(close) - 1)
        direction = (close - close.shift(n)).abs()
        path      = close.diff().abs().rolling(n).sum()
        er_series = (direction / path.replace(0, np.nan)).dropna()
        er = float(er_series.iloc[-1]) if len(er_series) > 0 else 0.5

        # ── 4. FORCE INDEX (Elder, EMA 13) ────────────────────────────────
        # Forza = variazione_prezzo × volume. EMA smoothing.
        # Force > 0 e crescente = buying pressure istituzionale reale
        force_raw = close.diff() * volume
        force_ema = force_raw.ewm(span=13, adjust=False).mean()
        price_now = float(close.iloc[-1])
        # Normalizza rispetto al price × avg_volume per confronto cross-ticker
        avg_vol   = float(volume.tail(20).mean())
        force_norm = float(force_ema.dropna().iloc[-1]) / (price_now * avg_vol + 1e-8) if price_now > 0 else 0.0
        force_positive = force_norm > 0

        # ── 5. CANDLE BODY RATIO (media 3 candele) ────────────────────────
        # body > 70% del range = candele forti senza ambiguità direzionale
        body      = (close - open_).abs()
        body_ratio3 = float((body / full_range.replace(0, np.nan)).tail(3).mean())
        body_ratio3 = body_ratio3 if not np.isnan(body_ratio3) else 0.5

        # ── 6. BUYING EXHAUSTION ─────────────────────────────────────────
        # Spike di volume + range piccolo + close vicino all'open = distribuzione.
        # Smart money vende nel panic buying retail → BEARISH FLAG.
        vol_avg   = float(volume.tail(20).mean())
        vol_now   = float(volume.iloc[-1])
        vol_spike = vol_now / vol_avg if vol_avg > 0 else 1.0
        small_body = body_ratio3 < 0.3
        buying_exhaustion = bool(vol_spike > 2.0 and small_body)

        # ── 7. AMIHUD ILLIQUIDITY ─────────────────────────────────────────
        # Bassa illiquidità = istituzionali entrano senza impatto
        # (usato come filtro qualitativo, non come score diretto)
        daily_ret  = close.pct_change().abs()
        dollar_vol = (close * volume).replace(0, np.nan)
        amihud_series = (daily_ret / dollar_vol).rolling(20).mean().dropna()
        amihud = float(amihud_series.iloc[-1]) if len(amihud_series) > 0 else np.nan

        # ── 8. VOLUME TREND (ratio vol 5gg vs vol 20gg) ───────────────────
        vol5  = float(volume.tail(5).mean())
        vol20 = float(volume.tail(20).mean())
        vol_trend = round(vol5 / vol20, 3) if vol20 > 0 else 1.0

        # ── 9. CLOSE POSITION vs HIGH/LOW RANGE (21gg) ────────────────────
        # Dove si trova il prezzo nel range delle ultime 3 settimane
        # 1.0 = ai massimi, 0.0 = ai minimi
        h21 = float(high.tail(21).max())
        l21 = float(low.tail(21).min())
        range21 = h21 - l21
        close_pos_21 = float((price_now - l21) / range21) if range21 > 0 else 0.5

        # ── 10. PRICE MOMENTUM DIVERGENCE (prezzo vs volume) ─────────────
        # Se il prezzo sale ma il volume scende → divergenza bearish
        price_5d_ret = float((close.iloc[-1] / close.iloc[-6] - 1)) if len(close) >= 6 else 0.0
        vol_5d_ret   = float((volume.iloc[-1] / volume.iloc[-6] - 1)) if len(volume) >= 6 else 0.0
        price_vol_divergence = bool(price_5d_ret > 0.02 and vol_5d_ret < -0.10)

        # ── Score microstructure aggregato ───────────────────────────────
        micro_score = 50.0
        if cmf > 0.15:          micro_score += 15
        elif cmf > 0.05:        micro_score += 7
        elif cmf < -0.15:       micro_score -= 15
        if tsi > 10:            micro_score += 10
        elif tsi_cross_zero:    micro_score += 12
        elif tsi < -10:         micro_score -= 10
        if er > 0.6:            micro_score += 8
        if force_positive:      micro_score += 8
        if body_ratio3 > 0.6:   micro_score += 5
        if buying_exhaustion:   micro_score -= 20    # hard penalità
        if price_vol_divergence:micro_score -= 8
        if close_pos_21 > 0.75: micro_score += 5
        micro_score = round(max(0, min(100, micro_score)), 1)

        return {
            "cmf":                round(cmf, 3),
            "clv20":              round(clv20, 3),
            "tsi":                round(tsi, 2),
            "tsi_cross_zero":     tsi_cross_zero,
            "er":                 round(er, 3),
            "force_positive":     force_positive,
            "body_ratio":         round(body_ratio3, 3),
            "buying_exhaustion":  buying_exhaustion,
            "vol_spike":          round(vol_spike, 2),
            "vol_trend":          vol_trend,
            "close_pos_21":       round(close_pos_21, 3),
            "price_vol_divergence": price_vol_divergence,
            "amihud":             round(float(amihud), 10) if not np.isnan(amihud) else None,
            "micro_score":        micro_score,
        }

    except Exception as e:
        logger.debug(f"[microstructure] error: {e}")
        return _default_micro()


def _default_micro() -> dict:
    return {
        "cmf": 0.0, "clv20": 0.0, "tsi": 0.0, "tsi_cross_zero": False,
        "er": 0.5, "force_positive": True, "body_ratio": 0.5,
        "buying_exhaustion": False, "vol_spike": 1.0, "vol_trend": 1.0,
        "close_pos_21": 0.5, "price_vol_divergence": False,
        "amihud": None, "micro_score": 50.0,
    }
