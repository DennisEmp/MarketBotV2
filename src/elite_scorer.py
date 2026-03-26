# ─────────────────────────────────────────────────────────────────────────────
# src/elite_scorer.py — Indicatori Elite per intraday 1-day trading
# ─────────────────────────────────────────────────────────────────────────────
#
# Libreria di scoring basata sui migliori trader/analisti della storia:
#   Wyckoff  · Livermore  · Minervini (SEPA/VCP)  · Williams (%R / OOPS)
#   O'Neil   · Raschke    · Weinstein              · Elder (Triple Screen)
#
# Tutte le funzioni operano su pd.DataFrame con colonne OHLCV.
# Ogni funzione ritorna un dict con:
#   "score"   : int 0-100 (0 = nessun segnale, 100 = segnale perfetto)
#   "signals" : list[str] (descrizioni testuali per il messaggio Telegram)
# ─────────────────────────────────────────────────────────────────────────────

import logging
import pandas as pd
import pandas_ta as ta
import numpy as np

logger = logging.getLogger(__name__)

# Import moduli avanzati (graceful fallback se non disponibili)
try:
    from src.microstructure_features import compute_microstructure, _default_micro
    _HAS_MICRO = True
except ImportError:
    _HAS_MICRO = False
    def compute_microstructure(df): return {}
    def _default_micro(): return {}

try:
    from src.regime_features import compute_market_regime, REGIME_MULTIPLIERS
    _HAS_REGIME = True
except ImportError:
    _HAS_REGIME = False
    def compute_market_regime(**kwargs): return {"win_rate_multiplier": 1.0, "regime": "unknown"}
    REGIME_MULTIPLIERS = {}


# ═════════════════════════════════════════════════════════════════════════════
# 1. STAGE ANALYSIS — Stan Weinstein
#    "Secrets for Profiting in Bull and Bear Markets"
# ═════════════════════════════════════════════════════════════════════════════

def compute_stage_weinstein(close: pd.Series) -> int:
    """
    Classifica il titolo in Stage 1/2/3/4.
    Stage 2 = unico stage in cui comprare (trend rialzista confermato).
    MA150 daily ≈ MA30 settimanale (Weinstein).
    """
    if len(close) < 155:
        return 1  # dati insufficienti → conservativo
    ma150      = close.rolling(150).mean()
    price      = float(close.iloc[-1])
    ma_now     = float(ma150.iloc[-1])
    ma_10ago   = float(ma150.iloc[-11])
    ma_rising  = ma_now > ma_10ago

    if price > ma_now and ma_rising:     return 2   # COMPRA
    if price > ma_now and not ma_rising: return 3   # ATTENZIONE
    if price < ma_now and not ma_rising: return 4   # EVITA
    return 1                                         # BASE


def stage_to_score(stage: int) -> int:
    return {1: 40, 2: 100, 3: 15, 4: 0}[stage]


# ═════════════════════════════════════════════════════════════════════════════
# 2. RELATIVE STRENGTH SCORE — William O'Neil (IBD)
#    "How to Make Money in Stocks"
# ═════════════════════════════════════════════════════════════════════════════

def compute_rs_score(close: pd.Series, spy_close: pd.Series) -> dict:
    """
    RS Score IBD-style: confronta la performance del titolo vs SPY
    su 3m (peso 40%), 6m (30%), 12m (30%).
    Ritorna rs_raw (float, positivo = batte mercato) e score 0-100.
    """
    try:
        n = min(len(close), len(spy_close))
        if n < 65:
            return {"rs_raw": 0.0, "score": 50, "signals": []}

        c = close.iloc[-n:].reset_index(drop=True)
        s = spy_close.iloc[-n:].reset_index(drop=True)

        def ret(series, days):
            idx = max(0, len(series) - days - 1)
            base = float(series.iloc[idx])
            return (float(series.iloc[-1]) / base - 1) * 100 if base > 0 else 0.0

        t3  = ret(c, 63);  s3  = ret(s, 63)
        t6  = ret(c, 126); s6  = ret(s, 126)
        t12 = ret(c, min(252, n-1)); s12 = ret(s, min(252, n-1))

        rs_raw = (t3 - s3) * 0.40 + (t6 - s6) * 0.30 + (t12 - s12) * 0.30
        # Mappa rs_raw a 0-100 (rs=+30 → 100, rs=0 → 50, rs=-20 → 0)
        score = min(100, max(0, int(50 + rs_raw * 1.5)))

        signals = []
        if rs_raw >= 20:
            signals.append(f"RS Score +{rs_raw:.1f} vs SPY — top 10% mercato (O'Neil)")
        elif rs_raw >= 5:
            signals.append(f"RS Score +{rs_raw:.1f} vs SPY — sovraperformance")

        return {"rs_raw": round(rs_raw, 1), "score": score, "signals": signals}
    except Exception as e:
        logger.debug(f"[elite] RS score error: {e}")
        return {"rs_raw": 0.0, "score": 50, "signals": []}


# ═════════════════════════════════════════════════════════════════════════════
# 3. VCP — Volatility Contraction Pattern (Minervini)
#    "Trade Like a Stock Market Wizard"
# ═════════════════════════════════════════════════════════════════════════════

def detect_vcp_minervini(df: pd.DataFrame) -> dict:
    """
    VCP: volatilità si comprime progressivamente (ATR5 < ATR10 < ATR20).
    Più la compressione è estrema e vicina ai massimi, più forte è il setup.
    """
    try:
        high  = df["High"].astype(float)
        low   = df["Low"].astype(float)
        close = df["Close"].astype(float)

        atr5  = float(ta.atr(high, low, close, length=5).dropna().iloc[-1])
        atr10 = float(ta.atr(high, low, close, length=10).dropna().iloc[-1])
        atr20 = float(ta.atr(high, low, close, length=20).dropna().iloc[-1])

        contracting = atr5 < atr10 * 0.92 and atr10 < atr20 * 0.92
        ratio       = round(atr5 / atr20, 3) if atr20 > 0 else 1.0

        price    = float(close.iloc[-1])
        high_20  = float(high.tail(20).max())
        near_highs = price >= high_20 * 0.94  # entro 6% dai massimi 20gg

        score   = 0
        signals = []
        if contracting:
            score += 50
        if ratio < 0.55:
            score += 25
            signals.append(f"VCP estremo ratio {ratio} — compressione massima (Minervini)")
        elif ratio < 0.70 and contracting:
            score += 12
            signals.append(f"VCP confermato ratio {ratio} — esplosione imminente")
        if near_highs and contracting:
            score += 25
            signals.append("VCP vicino ai massimi 20gg — consolidamento su base bullish")

        return {"vcp": contracting, "ratio": ratio, "near_highs": near_highs,
                "score": min(100, score), "signals": signals}
    except Exception as e:
        logger.debug(f"[elite] VCP error: {e}")
        return {"vcp": False, "ratio": 1.0, "near_highs": False, "score": 0, "signals": []}


# ═════════════════════════════════════════════════════════════════════════════
# 4. WYCKOFF ANALYSIS — Richard Wyckoff
#    "The Richard D. Wyckoff Method"
# ═════════════════════════════════════════════════════════════════════════════

def wyckoff_analysis(df: pd.DataFrame) -> dict:
    """
    Rileva tre pattern Wyckoff:
    - Sign of Strength (SOS): volume alto + range ampio + close alta
    - Spring: falso breakout ribassista + recupero (inversione)
    - Accumulo silenzioso: OBV sale mentre prezzo è fermo
    - Effort vs Result: volume enorme + range piccolo = assorbimento
    """
    try:
        close  = df["Close"].astype(float)
        high   = df["High"].astype(float)
        low    = df["Low"].astype(float)
        volume = df["Volume"].astype(float)
        n      = min(20, len(df) - 1)

        vol_avg  = float(volume.tail(n).mean())
        vol_last = float(volume.iloc[-1])
        vol_ratio = vol_last / vol_avg if vol_avg > 0 else 1.0

        range_today = float(high.iloc[-1]) - float(low.iloc[-1])
        range_avg   = float((high.tail(n) - low.tail(n)).mean())
        range_ratio = range_today / range_avg if range_avg > 0 else 1.0

        price = float(close.iloc[-1])
        close_pos = (price - float(low.iloc[-1])) / range_today if range_today > 0 else 0.5

        # Sign of Strength
        sos = vol_ratio >= 1.5 and range_ratio >= 1.2 and close_pos >= 0.65

        # Spring (falso breakout ribassista)
        support_20 = float(low.tail(20).min())
        spring = float(low.iloc[-1]) <= support_20 * 1.003 and price > support_20 * 1.005

        # Accumulo silenzioso (OBV sale, prezzo fermo)
        obv = ta.obv(close, volume)
        silent_accum = False
        if obv is not None and len(obv.dropna()) >= 5:
            obv_now   = float(obv.dropna().iloc[-1])
            obv_5ago  = float(obv.dropna().iloc[-5])
            price_5ago = float(close.iloc[-5])
            silent_accum = obv_now > obv_5ago * 1.05 and price <= price_5ago * 1.005

        # Effort vs Result (volume enorme, movimento piccolo = assorbimento bullish)
        effort_accum = vol_ratio >= 1.8 and range_ratio < 0.6 and close_pos > 0.5

        score   = 0
        signals = []
        if sos:
            score += 50
            signals.append(f"Wyckoff Sign of Strength — vol {vol_ratio:.1f}x + range ampio: istituzionali in acquisto")
        if spring:
            score += 35
            signals.append("Wyckoff Spring — falso breakout ribassista + recupero: inversione ad alta probabilità")
        if silent_accum:
            score += 25
            signals.append("Wyckoff Accumulo Silenzioso — OBV sale mentre prezzo è fermo: accumulazione nascosta")
        if effort_accum and not sos:
            score += 15
            signals.append("Wyckoff Effort/Result — volume assorbito senza sell-off: domanda istituzionale")

        return {"score": min(100, score), "signals": signals[:2],
                "vol_ratio": round(vol_ratio, 2), "sos": sos, "spring": spring}
    except Exception as e:
        logger.debug(f"[elite] Wyckoff error: {e}")
        return {"score": 0, "signals": [], "vol_ratio": 1.0, "sos": False, "spring": False}


# ═════════════════════════════════════════════════════════════════════════════
# 5. OOPS SETUP — Larry Williams
#    "Long-Term Secrets to Short-Term Trading"
#    Win rate storico documentato: ~70%
# ═════════════════════════════════════════════════════════════════════════════

def detect_oops_williams(df: pd.DataFrame) -> dict:
    """
    OOPS Bullish: apertura sotto il minimo di ieri → recupero → chiusura sopra open.
    Uno dei pattern con il win rate più alto documentato da Williams (>20 anni test).
    """
    try:
        if len(df) < 3:
            return {"oops_bullish": False, "score": 40, "signals": []}

        open_today   = float(df["Open"].iloc[-1])
        close_today  = float(df["Close"].iloc[-1])
        low_yest     = float(df["Low"].iloc[-2])
        high_yest    = float(df["High"].iloc[-2])

        oops_bullish = open_today < low_yest and close_today > open_today * 1.003
        oops_bearish = open_today > high_yest and close_today < open_today * 0.997

        score   = 40  # neutro
        signals = []
        if oops_bullish:
            score = 90
            signals.append("OOPS Setup (Williams) — apertura sotto min ieri + recupero: win rate storico ~70%")
        elif not oops_bearish:
            score = 40  # neutro

        return {"oops_bullish": oops_bullish, "score": score, "signals": signals}
    except Exception as e:
        logger.debug(f"[elite] OOPS error: {e}")
        return {"oops_bullish": False, "score": 40, "signals": []}


# ═════════════════════════════════════════════════════════════════════════════
# 6. POCKET PIVOT — Mark Minervini
#    "Think & Trade Like a Champion"
# ═════════════════════════════════════════════════════════════════════════════

def detect_pocket_pivot_minervini(df: pd.DataFrame) -> dict:
    """
    Pocket Pivot: giorno rialzista con volume > max volume di qualsiasi
    giorno ribassista degli ultimi 10 giorni. Entry anticipata rispetto
    al classico breakout. Segnale di forza istituzionale nella base.
    """
    try:
        if len(df) < 12:
            return {"pocket_pivot": False, "score": 40, "signals": []}

        close  = df["Close"].astype(float)
        open_  = df["Open"].astype(float)
        volume = df["Volume"].astype(float)

        is_up_day  = float(close.iloc[-1]) > float(open_.iloc[-1])
        today_vol  = float(volume.iloc[-1])

        max_down_vol = max(
            (float(volume.iloc[-i]) for i in range(2, 12)
             if float(close.iloc[-i]) < float(open_.iloc[-i])),
            default=0
        )

        pocket_pivot = is_up_day and max_down_vol > 0 and today_vol > max_down_vol

        # Controlla anche che il prezzo sia in una base (non già breakout lontano)
        high_10 = float(df["High"].tail(10).max())
        in_base = float(close.iloc[-1]) <= high_10 * 0.98

        score   = 40
        signals = []
        if pocket_pivot and in_base:
            score = 85
            signals.append("Pocket Pivot (Minervini) — volume oggi > max giorno rosso recente: accumulazione nella base")
        elif pocket_pivot:
            score = 65
            signals.append("Pocket Pivot (Minervini) — volume istituzionale, ma prezzo già al breakout")

        return {"pocket_pivot": pocket_pivot, "in_base": in_base,
                "score": score, "signals": signals}
    except Exception as e:
        logger.debug(f"[elite] Pocket Pivot error: {e}")
        return {"pocket_pivot": False, "score": 40, "signals": []}


# ═════════════════════════════════════════════════════════════════════════════
# 7. HOLY GRAIL SETUP — Linda Bradford Raschke
#    "Street Smarts" (con Larry Connors)
#    Win rate storico: ~68%
# ═════════════════════════════════════════════════════════════════════════════

def detect_holy_grail_raschke(df: pd.DataFrame) -> dict:
    """
    Holy Grail:
    1. ADX > 25 (trend forte in atto)
    2. Prezzo pullback a EMA14
    3. Rimbalzo da EMA14 (close > EMA14, low della sessione era sotto o su EMA14)
    """
    try:
        if len(df) < 30:
            return {"holy_grail": False, "score": 40, "signals": []}

        close = df["Close"].astype(float)
        high  = df["High"].astype(float)
        low   = df["Low"].astype(float)

        adx_df = ta.adx(high, low, close, length=14)
        ema14  = ta.ema(close, length=14)

        if adx_df is None or ema14 is None:
            return {"holy_grail": False, "score": 40, "signals": []}

        adx_cols = [c for c in adx_df.columns if c.startswith("ADX_")]
        if not adx_cols:
            return {"holy_grail": False, "score": 40, "signals": []}

        adx_val = float(adx_df[adx_cols[0]].dropna().iloc[-1])
        e14     = float(ema14.dropna().iloc[-1])
        e14_prev = float(ema14.dropna().iloc[-2])
        price   = float(close.iloc[-1])

        # Condizioni: ADX forte + price tocca EMA14 e rimbalza
        strong_trend   = adx_val >= 25
        touched_ema    = float(low.iloc[-1]) <= e14 * 1.015 or float(low.iloc[-2]) <= e14_prev * 1.015
        bounced_above  = price > e14

        holy_grail = strong_trend and touched_ema and bounced_above

        score   = 40
        signals = []
        if holy_grail:
            score = 90
            signals.append(f"Holy Grail (Raschke) — ADX {adx_val:.0f} > 25 + rimbalzo su EMA14: win rate storico ~68%")
        elif strong_trend and bounced_above:
            score = 60
            signals.append(f"Trend forte ADX {adx_val:.0f} + prezzo sopra EMA14")

        return {"holy_grail": holy_grail, "adx": round(adx_val, 1),
                "ema14": round(e14, 2), "score": score, "signals": signals}
    except Exception as e:
        logger.debug(f"[elite] Holy Grail error: {e}")
        return {"holy_grail": False, "score": 40, "signals": []}


# ═════════════════════════════════════════════════════════════════════════════
# 8. TRIPLE SCREEN — Alexander Elder
#    "Trading for a Living"
# ═════════════════════════════════════════════════════════════════════════════

def elder_triple_screen(df: pd.DataFrame) -> dict:
    """
    Triple Screen:
    Screen 1 (weekly trend): MACD daily > 0 (proxy weekly trend)
    Screen 2 (daily timing): Stochastic < 30 (oversold su pullback in uptrend)
    Screen 3: entry su rimbalzo
    """
    try:
        if len(df) < 30:
            return {"triple_bullish": False, "score": 40, "signals": []}

        close = df["Close"].astype(float)
        high  = df["High"].astype(float)
        low   = df["Low"].astype(float)

        # Screen 1: MACD weekly proxy (MACD daily > 0)
        macd_df = ta.macd(close, fast=12, slow=26, signal=9)
        weekly_trend = 0
        if macd_df is not None:
            macd_cols = [c for c in macd_df.columns
                         if "MACD_" in c and "h" not in c.lower() and "s" not in c.lower()]
            if macd_cols:
                val = float(macd_df[macd_cols[0]].dropna().iloc[-1])
                weekly_trend = 1 if val > 0 else -1

        # Screen 2: Stochastic daily
        stoch_df = ta.stoch(high, low, close, k=14, d=3)
        stoch_signal = 0
        if stoch_df is not None and len(stoch_df.dropna()) > 0:
            k_cols = [c for c in stoch_df.columns if "STOCHk" in c]
            if k_cols:
                k_val = float(stoch_df[k_cols[0]].dropna().iloc[-1])
                stoch_signal = 1 if k_val < 30 else (-1 if k_val > 80 else 0)

        triple_bullish = weekly_trend == 1 and stoch_signal == 1

        score   = 40
        signals = []
        if triple_bullish:
            score = 85
            signals.append("Triple Screen (Elder) — MACD weekly + rialzista + stoch oversold: entry ideale")
        elif weekly_trend == 1:
            score = 55
        elif weekly_trend == -1:
            score = 20

        return {"triple_bullish": triple_bullish, "weekly_trend": weekly_trend,
                "stoch_oversold": stoch_signal == 1, "score": score, "signals": signals}
    except Exception as e:
        logger.debug(f"[elite] Triple Screen error: {e}")
        return {"triple_bullish": False, "score": 40, "signals": []}


# ═════════════════════════════════════════════════════════════════════════════
# 9. LIVERMORE PIVOT POINTS — Jesse Livermore
#    "How to Trade in Stocks"
# ═════════════════════════════════════════════════════════════════════════════

def livermore_pivots(df: pd.DataFrame) -> dict:
    """
    Linea di minima resistenza di Livermore:
    Breakout sopra i massimi degli ultimi 3 e 5 giorni = momentum confermato.
    Più periodi vengono rotti, più forte il segnale.
    """
    try:
        if len(df) < 7:
            return {"breakout_3d": False, "breakout_5d": False, "score": 40, "signals": []}

        high  = df["High"].astype(float)
        close = df["Close"].astype(float)
        price = float(close.iloc[-1])

        high_3d = float(high.iloc[-4:-1].max())   # massimo dei 3 giorni precedenti
        high_5d = float(high.iloc[-6:-1].max())   # massimo dei 5 giorni precedenti
        high_10d = float(high.iloc[-11:-1].max())  # massimo dei 10 giorni precedenti

        breakout_3d  = price > high_3d  * 1.002
        breakout_5d  = price > high_5d  * 1.002
        breakout_10d = price > high_10d * 1.002

        score   = 40
        signals = []

        if breakout_10d:
            score = 95
            signals.append("Breakout Livermore 10 giorni — linea di minima resistenza massima rotta")
        elif breakout_5d:
            score = 80
            signals.append("Breakout Livermore 5 giorni — momentum confermato, trend nella direzione giusta")
        elif breakout_3d:
            score = 60
            signals.append("Breakout Livermore 3 giorni — primo segnale di accelerazione")

        return {
            "breakout_3d": breakout_3d, "breakout_5d": breakout_5d,
            "breakout_10d": breakout_10d,
            "high_3d": round(high_3d, 2), "high_5d": round(high_5d, 2),
            "score": score, "signals": signals,
        }
    except Exception as e:
        logger.debug(f"[elite] Livermore error: {e}")
        return {"breakout_3d": False, "breakout_5d": False, "score": 40, "signals": []}


# ═════════════════════════════════════════════════════════════════════════════
# 10. OPENING RANGE BREAKOUT (ORB) — post-open (15min data)
#     Uno dei setup intraday più testati: win rate ~65-72%
# ═════════════════════════════════════════════════════════════════════════════

def detect_orb(df_15min: pd.DataFrame) -> dict:
    """
    ORB su dati 15min già scaricati:
    Range delle prime 2 candele (= prime 30 min di trading).
    Breakout confermato sopra l'ORB high con volume.
    """
    try:
        if df_15min is None or len(df_15min) < 3:
            return {"orb_broken_up": False, "score": 40, "signals": []}

        high  = df_15min["High"].astype(float)
        low   = df_15min["Low"].astype(float)
        close = df_15min["Close"].astype(float)
        volume = df_15min["Volume"].astype(float)

        if isinstance(high, pd.DataFrame):   high   = high.iloc[:, 0]
        if isinstance(low, pd.DataFrame):    low    = low.iloc[:, 0]
        if isinstance(close, pd.DataFrame):  close  = close.iloc[:, 0]
        if isinstance(volume, pd.DataFrame): volume = volume.iloc[:, 0]

        orb_high = float(high.iloc[:2].max())
        orb_low  = float(low.iloc[:2].min())
        price    = float(close.iloc[-1])

        broken_up   = price > orb_high * 1.002
        broken_down = price < orb_low  * 0.998

        # Volume nella candela di breakout vs media sessione
        avg_vol = float(volume.mean())
        last_vol = float(volume.iloc[-1])
        vol_confirm = last_vol >= avg_vol * 1.3

        score   = 40
        signals = []
        if broken_up and vol_confirm:
            score = 95
            signals.append(f"ORB Breakout confermato da volume — sopra {orb_high:.2f}: win rate ~65-72%")
        elif broken_up:
            score = 75
            signals.append(f"ORB Breakout sopra {orb_high:.2f} — volume nella norma, conferma parziale")
        elif broken_down:
            score = 10
            signals.append("ORB breakdown — sotto il range di apertura, evitare long")

        return {
            "orb_high": round(orb_high, 2), "orb_low": round(orb_low, 2),
            "orb_broken_up": broken_up, "orb_broken_down": broken_down,
            "vol_confirm": vol_confirm, "score": score, "signals": signals,
        }
    except Exception as e:
        logger.debug(f"[elite] ORB error: {e}")
        return {"orb_broken_up": False, "score": 40, "signals": []}


# ═════════════════════════════════════════════════════════════════════════════
# 11. VWAP ANCORATO (intraday 5min)
# ═════════════════════════════════════════════════════════════════════════════

def compute_intraday_vwap(df_5min: pd.DataFrame) -> dict:
    """
    VWAP ancorato all'apertura della sessione corrente.
    Livello istituzionale più importante della giornata.
    """
    try:
        if df_5min is None or len(df_5min) < 5:
            return {"above_vwap": None, "score": 50, "signals": []}

        high  = df_5min["High"].astype(float)
        low   = df_5min["Low"].astype(float)
        close = df_5min["Close"].astype(float)
        vol   = df_5min["Volume"].astype(float)

        if isinstance(high,  pd.DataFrame): high  = high.iloc[:, 0]
        if isinstance(low,   pd.DataFrame): low   = low.iloc[:, 0]
        if isinstance(close, pd.DataFrame): close = close.iloc[:, 0]
        if isinstance(vol,   pd.DataFrame): vol   = vol.iloc[:, 0]

        typical = (high + low + close) / 3
        vwap    = (typical * vol).cumsum() / vol.cumsum()

        price   = float(close.iloc[-1])
        vwap_now = float(vwap.iloc[-1])
        vwap_pct = round((price - vwap_now) / vwap_now * 100, 2)

        above_vwap = price > vwap_now

        score   = 55 if above_vwap else 30
        signals = []
        if above_vwap and vwap_pct > 0.5:
            score = 75
            signals.append(f"Sopra VWAP intraday +{vwap_pct}% — buyer istituzionali in controllo")
        elif not above_vwap and vwap_pct < -0.5:
            score = 20
            signals.append(f"Sotto VWAP intraday {vwap_pct}% — seller dominano, cautela")

        return {
            "vwap": round(vwap_now, 2), "vwap_pct": vwap_pct,
            "above_vwap": above_vwap, "score": score, "signals": signals,
        }
    except Exception as e:
        logger.debug(f"[elite] VWAP error: {e}")
        return {"above_vwap": None, "score": 50, "signals": []}


# ═════════════════════════════════════════════════════════════════════════════
# 12. FLOAT FACTOR — moltiplicatore per capitalizzazione del flottante
# ═════════════════════════════════════════════════════════════════════════════

def get_float_factor(float_shares: int) -> float:
    """
    Titoli con float basso si muovono più violentemente su volume anomalo.
    Usato come moltiplicatore finale sullo score post-open.
    """
    if not float_shares or float_shares <= 0:
        return 1.0
    if float_shares < 5_000_000:    return 2.0
    if float_shares < 20_000_000:   return 1.5
    if float_shares < 50_000_000:   return 1.2
    if float_shares < 200_000_000:  return 1.0
    return 0.95   # large cap — si muove meno in % su 1 giorno


# ═════════════════════════════════════════════════════════════════════════════
# SCORE COMPOSITO PRE-MARKET
# ═════════════════════════════════════════════════════════════════════════════

def compute_elite_premarket_score(
    df: pd.DataFrame,
    ticker: str,
    spy_close: pd.Series,
) -> dict | None:
    """
    Esegue tutti gli indicatori pre-market e produce un elite_score 0-100.
    Ritorna None se il ticker è in Stage 3/4 (da escludere).

    Pesi:
      Stage (Weinstein) : 20%   ← filtro principale
      RS Score (O'Neil) : 15%
      VCP (Minervini)   : 15%
      Wyckoff           : 15%
      Livermore Pivots  : 10%
      OOPS (Williams)   : 8%
      Holy Grail (Raschke): 8%
      Triple Screen (Elder): 5%
      Pocket Pivot      : 4%
    """
    try:
        if len(df) < 60:
            return None

        # Fix MultiIndex yfinance
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.loc[:, ~df.columns.duplicated()]
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["Close", "High", "Low", "Volume"])
        if len(df) < 60:
            return None

        close  = df["Close"].astype(float)
        volume = df["Volume"].astype(float)
        price  = float(close.iloc[-1])
        if price <= 0:
            return None

        # ── Stage (filtro hard) ───────────────────────────────────────
        stage = compute_stage_weinstein(close)
        if stage in (3, 4):
            return None   # non comprare mai in Stage 3/4
        stage_score = stage_to_score(stage)

        # ── RS Score ──────────────────────────────────────────────────
        rs = compute_rs_score(close, spy_close)

        # ── VCP ───────────────────────────────────────────────────────
        vcp = detect_vcp_minervini(df)

        # ── Wyckoff ───────────────────────────────────────────────────
        wyk = wyckoff_analysis(df)

        # ── Livermore ─────────────────────────────────────────────────
        liv = livermore_pivots(df)

        # ── OOPS ─────────────────────────────────────────────────────
        oops = detect_oops_williams(df)

        # ── Holy Grail ────────────────────────────────────────────────
        hg = detect_holy_grail_raschke(df)

        # ── Triple Screen ─────────────────────────────────────────────
        ts = elder_triple_screen(df)

        # ── Pocket Pivot ──────────────────────────────────────────────
        pp = detect_pocket_pivot_minervini(df)

        # ── Gap pre-market ───────────────────────────────────────────
        gap_pct = 0.0
        if "Open" in df.columns and len(df) >= 2:
            try:
                gap_pct = round(
                    (float(df["Open"].iloc[-1]) - float(close.iloc[-2]))
                    / float(close.iloc[-2]) * 100, 2
                )
            except Exception:
                pass

        # ── Microstructure features ───────────────────────────────────
        micro = compute_microstructure(df) if _HAS_MICRO else _default_micro()

        # HARD FILTER: buying exhaustion = distribuzione istituzionale
        # Il retail compra, gli istituzionali vendono → skip il ticker
        if micro.get("buying_exhaustion", False):
            logger.debug(f"[elite] {ticker} filtrato: buying_exhaustion detected")
            return None

        # Divergenza prezzo/volume in uptrend = debolezza nascosta
        price_vol_penalty = 5 if micro.get("price_vol_divergence", False) else 0

        # ── Score composito ───────────────────────────────────────────
        # Usa pesi ottimizzati se disponibili, altrimenti default
        try:
            from learning.weight_optimizer import get_current_weights
            w = get_current_weights()
        except Exception:
            w = {
                "stage": 0.20, "rs": 0.15, "vcp": 0.15, "wyckoff": 0.15,
                "livermore": 0.10, "oops": 0.08, "holy_grail": 0.08,
                "triple_screen": 0.05, "pocket_pivot": 0.04,
            }

        composite = (
            stage_score       * w.get("stage",        0.20) +
            rs["score"]       * w.get("rs",           0.15) +
            vcp["score"]      * w.get("vcp",          0.15) +
            wyk["score"]      * w.get("wyckoff",      0.15) +
            liv["score"]      * w.get("livermore",    0.10) +
            oops["score"]     * w.get("oops",         0.08) +
            hg["score"]       * w.get("holy_grail",   0.08) +
            ts["score"]       * w.get("triple_screen",0.05) +
            pp["score"]       * w.get("pocket_pivot", 0.04)
        )

        # Normalizza se i pesi non sommano a 1 (durante ottimizzazione)
        w_sum = sum(w.get(k, 0) for k in
                    ["stage","rs","vcp","wyckoff","livermore","oops","holy_grail","triple_screen","pocket_pivot"])
        if abs(w_sum - 1.0) > 0.05 and w_sum > 0:
            composite = composite / w_sum

        # Gap bonus
        if gap_pct >= 2.0:   composite = min(100, composite + 5)
        elif gap_pct >= 0.5: composite = min(100, composite + 2)

        # Microstructure adjustment
        micro_score = micro.get("micro_score", 50.0)
        # Blend: 85% rule-based + 15% microstructure
        composite = composite * 0.85 + micro_score * 0.15

        # Penalità price/volume divergence
        composite = max(0, composite - price_vol_penalty)

        # CMF boost: flusso denaro positivo confermato
        cmf = micro.get("cmf", 0.0)
        if cmf > 0.15:   composite = min(100, composite + 4)
        elif cmf < -0.15: composite = max(0, composite - 4)

        # TSI cross zero: segnale di inversione momentum
        if micro.get("tsi_cross_zero", False):
            composite = min(100, composite + 3)

        # ── Raccolta segnali ─────────────────────────────────────────
        all_signals = []
        for src in (rs, vcp, wyk, liv, oops, hg, ts, pp):
            all_signals.extend(src.get("signals", []))
        all_signals.extend(micro.get("signals", []) if isinstance(micro.get("signals"), list) else [])

        # ── Volume e pct today ─────────────────────────────────────
        vol_avg   = float(volume.iloc[-21:-1].mean()) if len(volume) >= 22 else 1.0
        vol_last  = float(volume.iloc[-1])
        vol_ratio = round(vol_last / vol_avg, 2) if vol_avg > 0 else 1.0
        pct_today = round((price - float(close.iloc[-2])) / float(close.iloc[-2]) * 100, 2)

        # ── ATR per setup operativo ───────────────────────────────
        atr_val = price * 0.02
        atr_series = ta.atr(df["High"], df["Low"], df["Close"], length=14)
        if atr_series is not None and len(atr_series.dropna()) > 0:
            atr_val = float(atr_series.dropna().iloc[-1])

        return {
            "ticker":        ticker,
            "elite_score":   round(composite, 1),
            "stage":         stage,
            "rs_raw":        rs["rs_raw"],
            "vcp_detected":  vcp["vcp"],
            "vcp_ratio":     vcp.get("ratio"),
            "oops":          oops.get("oops_bullish"),
            "pocket_pivot":  pp.get("pocket_pivot"),
            "holy_grail":    hg.get("holy_grail"),
            "triple_bullish":ts.get("triple_bullish"),
            "sos":           wyk.get("sos"),
            "spring":        wyk.get("spring"),
            "breakout_5d":   liv.get("breakout_5d"),
            "gap_pct":       gap_pct,
            "price":         round(price, 2),
            "pct_today":     pct_today,
            "vol_ratio":     vol_ratio,
            "atr":           round(atr_val, 2),
            "signals":       all_signals[:5],
            "scores": {
                "stage":        stage_score,
                "rs":           rs["score"],
                "vcp":          vcp["score"],
                "wyckoff":      wyk["score"],
                "livermore":    liv["score"],
                "oops":         oops["score"],
                "holy_grail":   hg["score"],
                "triple_screen":ts["score"],
                "pocket_pivot": pp["score"],
            },
            # Microstructure fields
            "cmf":              micro.get("cmf", 0.0),
            "tsi":              micro.get("tsi", 0.0),
            "er":               micro.get("er", 0.5),
            "micro_score":      micro.get("micro_score", 50.0),
            "tsi_cross_zero":   micro.get("tsi_cross_zero", False),
            "buying_exhaustion": False,  # passed filter — always False here
            "close_pos_21":     micro.get("close_pos_21", 0.5),
        }

    except Exception as e:
        logger.debug(f"[elite] compute_elite_premarket_score {ticker} error: {e}")
        return None
