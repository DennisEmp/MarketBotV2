# ─────────────────────────────────────────────────────────────────────────────
# predictive_agent.py — AGENTE 2: Top100 Bullish Prediction + Auto-Learning
# ─────────────────────────────────────────────────────────────────────────────
#
# Pipeline completa:
#   1. Carica contesto macro da agent1_output.json (bias, risk_level, settori)
#   2. Costruisce universo ticker via screener (fetch_universe + prefilter_by_volume)
#   3. Per ogni ticker:
#        ├─ compute_deep_analysis()  → TA profonda 10 indicatori (score 0-100)
#        └─ detect_all_patterns()   → pattern bullish/bearish con score
#   4. Score composito pesato: TA · Pattern · Momentum · Volume + bonus macro
#   5. Filtra i candidati bullish e produce top100 + top10
#   6. Salva predizioni per backtest futuro
#
# Auto-Learning:
#   - Ad ogni run, esegue backtest sulle predizioni passate (>1gg)
#   - Confronta il prezzo di entrata vs chiusura reale a 1g e 3g
#   - Per ogni componente (ta, pattern, momentum, volume):
#       → calcola average_score nei win vs losses
#       → se il componente era predittivo (alto nei win), aumenta peso
#       → se era rumore (simile in win/loss), riduce peso
#   - I pesi vengono normalizzati (somma = 1.0) e salvati in learning.json
#
# Output files:
#   data/predictive_top100.json  → top100 candidati bullish con dettagli
#   data/top10_bullish.json      → top10 con analisi completa
#   data/predictive_learning.json → pesi adattativi + storico backtest
# ─────────────────────────────────────────────────────────────────────────────

import json
import os
import logging
import time
import asyncio
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

from src.technical_analysis import compute_deep_analysis
from src.pattern_detector import detect_all_patterns
from src.universe_manager import get_tradeable_universe

# ── Learning integration (lazy-loaded, fail-safe) ────────────────────────────
_orchestrator = None

def _get_orchestrator():
    global _orchestrator
    if _orchestrator is None:
        try:
            from learning_orchestrator import LearningOrchestrator
            _orchestrator = LearningOrchestrator()
            logger.info("[agent2] LearningOrchestrator loaded.")
        except Exception as e:
            logger.warning(f"[agent2] LearningOrchestrator unavailable: {e}")
    return _orchestrator

# ── Path file ─────────────────────────────────────────────────────────────────
AG1_PATH       = "data/agent1_output.json"
TOP100_PATH    = "data/predictive_top100.json"
TOP10_PATH     = "data/top10_bullish.json"
LEARNING_PATH  = "data/predictive_learning.json"

# ── Soglie di default ─────────────────────────────────────────────────────────
MIN_PRED_SCORE    = 52    # Score minimo per entrare nella top100
MIN_TA_SCORE      = 35    # TA score minimo (filtro qualità base)
MAX_RISK_LEVEL    = 7     # Risk level massimo accettabile da agent1
MAX_TICKERS       = 500   # Universo massimo da analizzare per run (usa cache)
EARNINGS_FILTER_DAYS = 2  # Escludi ticker con earnings entro N giorni

# ── Pesi multi-day (somma = 1.0) — usati come base/fallback ─────────────────
DEFAULT_WEIGHTS = {
    "ta":       0.40,
    "pattern":  0.28,
    "momentum": 0.20,
    "volume":   0.12,
}

# ── Pesi 1-day ottimizzati — momentum e volume dominano ──────────────────────
WEIGHTS_1D = {
    "ta":       0.22,   # TA deep: segnali più lenti, meno peso per 1g
    "pattern":  0.18,   # Hammer/engulfing contano, ribbon EMA meno
    "momentum": 0.42,   # Momentum di OGGI è il segnale principale per 1g
    "volume":   0.18,   # Volume spike = conferma istituzionale oggi
}

logger = logging.getLogger(__name__)


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 1 — Learning State
# ═════════════════════════════════════════════════════════════════════════════

class LearningState:
    """
    Gestisce il caricamento, aggiornamento e salvataggio dello stato di apprendimento.
    Struttura del JSON:
      weights        : pesi adattativi dei componenti
      runs           : numero totale di run eseguiti
      past_predicts  : lista predizioni recenti (max 300) per backtest
      backtest_log   : storico sintetico dei backtest eseguiti
      component_stats: statistiche aggregate per componente
    """

    def __init__(self):
        self.state = self._load()

    def _load(self) -> dict:
        default = {
            "weights": DEFAULT_WEIGHTS.copy(),
            "runs": 0,
            "past_predicts": [],
            "backtest_log": [],
            "component_stats": {
                k: {"win_scores": [], "loss_scores": [], "win_rate": 0.5}
                for k in DEFAULT_WEIGHTS
            }
        }
        if os.path.exists(LEARNING_PATH):
            try:
                with open(LEARNING_PATH, "r") as f:
                    saved = json.load(f)
                    # Merge: il default fa da fallback per chiavi mancanti
                    default.update(saved)
                    # Assicura che tutti i componenti siano presenti in weights
                    for k in DEFAULT_WEIGHTS:
                        if k not in default["weights"]:
                            default["weights"][k] = DEFAULT_WEIGHTS[k]
            except Exception as e:
                logger.warning(f"[learning] Errore caricamento state: {e} — uso default")
        return default

    def save(self):
        os.makedirs("data", exist_ok=True)
        try:
            with open(LEARNING_PATH, "w", encoding="utf-8") as f:
                json.dump(self.state, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"[learning] Errore salvataggio: {e}")

    @property
    def weights(self) -> dict:
        return self.state["weights"]

    def add_predictions(self, predictions: list):
        """Aggiunge nuove predizioni allo storico (max 300 entries)."""
        self.state["past_predicts"].extend(predictions)
        self.state["past_predicts"] = self.state["past_predicts"][-300:]

    def increment_runs(self):
        self.state["runs"] += 1

    def update_weights(self, new_weights: dict, backtest_summary: dict):
        """Salva i nuovi pesi e aggiunge un log al backtest."""
        self.state["weights"] = new_weights
        self.state["backtest_log"].append(backtest_summary)
        self.state["backtest_log"] = self.state["backtest_log"][-50:]


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 2 — Scoring
# ═════════════════════════════════════════════════════════════════════════════

def compute_pattern_score(df: pd.DataFrame) -> tuple[float, dict]:
    """
    Esegue detect_all_patterns e restituisce un punteggio bullish 0-100.

    Logica:
      - Somma weighted score dei pattern bullish (con .score dalla dataclass)
      - Sottrae weighted score dei pattern bearish
      - Normalizza il risultato su scala 0-100 (50 = neutro)

    Ritorna: (pattern_score float, dettagli dict)
    """
    try:
        patterns = detect_all_patterns(df, max_patterns=15)
    except Exception as e:
        logger.debug(f"[pattern] detect_all_patterns errore: {e}")
        return 50.0, {"bullish": 0, "bearish": 0, "neutral": 0, "names": []}

    bull_score = 0.0
    bear_score = 0.0
    bull_count = bear_count = neutral_count = 0
    names = []

    for p in patterns:
        names.append(p.name)
        w = p.score / 100.0  # peso relativo del pattern (0-1)
        if p.type == "bullish":
            bull_score += w
            bull_count += 1
        elif p.type == "bearish":
            bear_score += w
            bear_count += 1
        else:
            neutral_count += 1

    # Balance bullish vs bearish, scala -1 a +1, poi porta su 0-100
    total_w = bull_score + bear_score
    if total_w > 0:
        balance = (bull_score - bear_score) / total_w  # da -1 a +1
    else:
        balance = 0.0

    # Bonus flat se ci sono pattern bullish assoluti (anche senza bearish)
    if bull_count > 0 and bear_count == 0:
        balance = min(1.0, balance + 0.2)

    score = 50.0 + balance * 50.0  # 0-100

    return round(score, 1), {
        "bullish": bull_count,
        "bearish": bear_count,
        "neutral": neutral_count,
        "names":   names[:8],
    }


def compute_momentum_score(df: pd.DataFrame) -> float:
    """
    Calcola un punteggio di momentum a breve termine (1-5 giorni) su scala 0-100.

    Indicatori:
      - Variazione 1gg e 3gg (direction + magnitude)
      - Accelerazione: mom_1d > mom_3d/3 (il ritmo sta aumentando)
      - Chiusura nella metà alta del range giornaliero (buyer strength)
    """
    try:
        close = df["Close"].dropna().astype(float)
        high  = df["High"].dropna().astype(float)
        low   = df["Low"].dropna().astype(float)

        if len(close) < 6:
            return 50.0

        mom_1d = (close.iloc[-1] - close.iloc[-2]) / close.iloc[-2] * 100
        mom_3d = (close.iloc[-1] - close.iloc[-4]) / close.iloc[-4] * 100 if len(close) >= 5 else mom_1d
        mom_5d = (close.iloc[-1] - close.iloc[-6]) / close.iloc[-6] * 100 if len(close) >= 7 else mom_3d

        score = 50.0

        # Contributo momentum 1d (peso maggiore, day-trading)
        score += min(20, max(-20, mom_1d * 4))

        # Contributo momentum 3d
        score += min(15, max(-15, mom_3d * 2))

        # Accelerazione: il ritmo quotidiano sta aumentando rispetto alla media 3-5g
        avg_daily_3d = mom_3d / 3 if mom_3d != 0 else 0
        if mom_1d > avg_daily_3d > 0:
            score += 10  # accelerazione bullish
        elif mom_1d > 0 and mom_5d < 0:
            score += 5   # rimbalzo da base negativa

        # Chiusura nella metà alta del range di oggi (buyer control)
        day_range = float(high.iloc[-1]) - float(low.iloc[-1])
        if day_range > 0:
            close_position = (float(close.iloc[-1]) - float(low.iloc[-1])) / day_range
            if close_position > 0.7:
                score += 8
            elif close_position < 0.3:
                score -= 8

        return round(min(100, max(0, score)), 1)

    except Exception as e:
        logger.debug(f"[momentum] errore: {e}")
        return 50.0


def compute_volume_score(df: pd.DataFrame) -> tuple[float, float]:
    """
    Calcola punteggio di volume surge su scala 0-100.
    Ritorna: (volume_score, vol_ratio)

    Logica:
      - vol_ratio = volume oggi / media 20gg
      - ratio > 2x → segnale forte (istituzionali)
      - ratio 1.5-2x → interesse in crescita
      - ratio < 0.8x → liquidità bassa, penalizza
    """
    try:
        volume = df["Volume"].dropna().astype(float)
        close  = df["Close"].dropna().astype(float)

        if len(volume) < 22:
            return 50.0, 1.0

        avg_vol   = float(volume.iloc[-21:-1].mean())
        today_vol = float(volume.iloc[-1])
        vol_ratio = round(today_vol / avg_vol, 2) if avg_vol > 0 else 1.0
        vol_ratio = min(vol_ratio, 20.0)  # cap per evitare outlier

        # Score basato su ratio
        if vol_ratio >= 3.0:
            score = 95
        elif vol_ratio >= 2.0:
            score = 82
        elif vol_ratio >= 1.5:
            score = 68
        elif vol_ratio >= 1.2:
            score = 58
        elif vol_ratio >= 0.9:
            score = 48
        elif vol_ratio >= 0.6:
            score = 35
        else:
            score = 20

        # Bonus: volume surge su giorno rialzista (conferma del movimento)
        pct_today = (float(close.iloc[-1]) - float(close.iloc[-2])) / float(close.iloc[-2]) * 100
        if vol_ratio >= 1.5 and pct_today > 0.5:
            score = min(100, score + 8)

        return round(float(score), 1), vol_ratio

    except Exception as e:
        logger.debug(f"[volume] errore: {e}")
        return 50.0, 1.0


def compute_macro_adjustment(ticker: str, macro: dict) -> float:
    """
    Calcola un bonus/malus basato sul contesto macro da agent1.
    Range: -20 a +15

    Fattori:
      - macro_bias "risk-on"/"risk-off"/"neutral"
      - risk_level (1-10): >7 penalizza
      - sector_boosts: se il settore del ticker è favorito, bonus
    """
    adjustment = 0.0

    bias = macro.get("macro_bias", "neutral")
    risk = macro.get("risk_level", 5)

    # Bias macro
    if bias == "risk-on":
        adjustment += 10
    elif bias == "risk-off":
        adjustment -= 15
    elif bias == "neutral":
        adjustment += 2

    # Risk level penalizza progressivamente
    if risk >= 8:
        adjustment -= 10
    elif risk >= 6:
        adjustment -= 5

    # Sector boost: se il settore del ticker è nei favoriti da agent1
    sector_boosts = macro.get("sector_boosts", [])
    if sector_boosts:
        ticker_sector = _infer_sector(ticker)
        if ticker_sector in sector_boosts:
            adjustment += 8

    return adjustment


def _infer_sector(ticker: str) -> str:
    """
    Mappatura empirica ticker → macro-settore.
    Espandibile nel tempo. Ritorna "general" se non mappato.
    """
    mapping = {
        # Tech / AI
        "NVDA":"tech","MSFT":"tech","AAPL":"tech","GOOGL":"tech","META":"tech",
        "AMD":"tech","INTC":"tech","AVGO":"tech","QCOM":"tech","TSM":"tech",
        "PLTR":"tech","AI":"tech","CRM":"tech","NOW":"tech","CRWD":"tech",
        # Energy
        "XOM":"energy","CVX":"energy","COP":"energy","OXY":"energy","SLB":"energy",
        "BP":"energy","ENI.MI":"energy","SHEL.L":"energy","TTE.PA":"energy",
        # Difesa
        "LMT":"defense","RTX":"defense","NOC":"defense","GD":"defense",
        "RHM.DE":"defense","AIR.PA":"defense","LDO.MI":"defense",
        # Finanza
        "JPM":"finance","GS":"finance","MS":"finance","BAC":"finance",
        "V":"finance","MA":"finance","COIN":"finance",
        # Healthcare
        "LLY":"healthcare","JNJ":"healthcare","ABBV":"healthcare","MRK":"healthcare",
        "NVO.CO":"healthcare","AZN.L":"healthcare","ROG.SW":"healthcare",
        # Crypto-related
        "MSTR":"crypto","MARA":"crypto","RIOT":"crypto","COIN":"crypto",
    }
    return mapping.get(ticker, "general")


def compute_final_score(
    ta_score: float,
    pattern_score: float,
    momentum_score: float,
    volume_score: float,
    macro_adj: float,
    weights: dict
) -> float:
    """
    Combina tutti i componenti in un unico pred_score bullish (0-100).

    Formula:
      base = w_ta*ta + w_pat*pattern + w_mom*momentum + w_vol*volume
      final = clip(base + macro_adj, 0, 100)

    Il bias bullish è già incorporato nelle soglie dei componenti:
    ogni componente parte da 50 (neutro) e i valori >50 indicano setup bullish.
    """
    base = (
        weights["ta"]       * ta_score       +
        weights["pattern"]  * pattern_score  +
        weights["momentum"] * momentum_score +
        weights["volume"]   * volume_score
    )
    final = base + macro_adj
    return round(min(100.0, max(0.0, final)), 1)


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 3 — Backtest & Weight Update
# ═════════════════════════════════════════════════════════════════════════════

def run_backtest(learning: LearningState) -> Optional[dict]:
    """
    Confronta le predizioni passate (1-7 giorni fa) con i prezzi reali.

    Per ogni predizione verificabile:
      - Scarica close reale 1gg e 3gg dopo il timestamp della predizione
      - Se close_1d > entry_price → win_1d
      - Se close_3d > entry_price → win_3d
      - Registra i component_scores nei bucket win/loss

    Aggiorna i pesi con la logica:
      Per ogni componente c:
        avg_win  = media di c_score tra le predizioni che hanno vinto
        avg_loss = media di c_score tra le predizioni che hanno perso
        delta    = (avg_win - avg_loss) / 100          → range da -1 a +1
        new_w    = clip(old_w + 0.03 * delta, 0.05, 0.65)
      Poi normalizza in modo che somma(weights) = 1.0

    Ritorna un summary dict o None se non ci sono abbastanza dati.
    """
    preds = learning.state.get("past_predicts", [])
    now   = datetime.now()

    # Solo predizioni tra 1 e 7 giorni fa (abbastanza vecchie per avere dati, non troppo vecchie)
    eligible = []
    for p in preds:
        try:
            ts = datetime.fromisoformat(p["timestamp"])
            age_days = (now - ts).total_seconds() / 86400
            if 1.0 <= age_days <= 7.0 and "entry_price" in p and "components" in p:
                eligible.append(p)
        except Exception:
            continue

    if len(eligible) < 5:
        logger.info(f"[backtest] Solo {len(eligible)} predizioni eligible, skip aggiornamento pesi.")
        return None

    logger.info(f"[backtest] Verifico {len(eligible)} predizioni...")

    # Accumula scores per ogni componente, separati per win/loss
    comp_keys = list(DEFAULT_WEIGHTS.keys())
    bucket_win  = {k: [] for k in comp_keys}
    bucket_loss = {k: [] for k in comp_keys}

    wins_1d = wins_3d = verified = 0

    for p in eligible:
        ticker = p["ticker"]
        try:
            ts     = datetime.fromisoformat(p["timestamp"])
            entry  = float(p["entry_price"])
            start  = ts - timedelta(hours=1)
            end    = ts + timedelta(days=5)

            df_bt = yf.download(
                ticker, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"),
                interval="1d", progress=False, auto_adjust=True
            )
            if isinstance(df_bt.columns, pd.MultiIndex):
                df_bt.columns = df_bt.columns.get_level_values(0)

            closes = df_bt["Close"].dropna()
            if len(closes) < 2:
                continue

            verified  += 1
            win_1d     = float(closes.iloc[1]) > entry if len(closes) > 1 else False
            win_3d     = float(closes.iloc[3]) > entry if len(closes) > 3 else win_1d

            if win_1d:
                wins_1d += 1
            if win_3d:
                wins_3d += 1

            # Distribuisci gli score nei bucket corretti
            comps = p.get("components", {})
            target_bucket = bucket_win if (win_1d or win_3d) else bucket_loss
            for k in comp_keys:
                if k in comps:
                    target_bucket[k].append(float(comps[k]))

        except Exception as e:
            logger.debug(f"[backtest] {ticker} skip: {e}")
            continue

        time.sleep(0.3)  # rate limit yfinance

    if verified < 3:
        logger.info(f"[backtest] Solo {verified} predizioni verificate, skip weight update.")
        return None

    win_rate_1d = wins_1d / verified
    win_rate_3d = wins_3d / verified
    logger.info(f"[backtest] ✅ Verificate: {verified} | Win 1d: {win_rate_1d:.0%} | Win 3d: {win_rate_3d:.0%}")

    # ── Aggiornamento pesi ────────────────────────────────────────────
    old_weights = learning.weights.copy()
    new_weights = old_weights.copy()

    weight_deltas = {}
    for k in comp_keys:
        avg_win  = float(np.mean(bucket_win[k]))  if bucket_win[k]  else 50.0
        avg_loss = float(np.mean(bucket_loss[k])) if bucket_loss[k] else 50.0

        # Delta: positivo se il componente era più alto nelle win
        delta = (avg_win - avg_loss) / 100.0  # range -1 a +1

        # Aggiornamento graduale (learning rate 0.03 per stabilità)
        new_w = old_weights[k] + 0.03 * delta
        new_w = max(0.05, min(0.65, new_w))  # bounds: mai troppo dominante né trascurabile
        new_weights[k] = new_w
        weight_deltas[k] = round(delta, 3)

    # Normalizza: somma = 1.0
    total = sum(new_weights.values())
    new_weights = {k: round(v / total, 4) for k, v in new_weights.items()}

    summary = {
        "timestamp":    now.isoformat(),
        "verified":     verified,
        "win_rate_1d":  round(win_rate_1d, 3),
        "win_rate_3d":  round(win_rate_3d, 3),
        "old_weights":  old_weights,
        "new_weights":  new_weights,
        "weight_deltas": weight_deltas,
    }

    learning.update_weights(new_weights, summary)
    logger.info(
        f"[backtest] Pesi aggiornati: "
        + " ".join([f"{k}={v:.3f}(Δ{weight_deltas[k]:+.3f})" for k, v in new_weights.items()])
    )
    return summary


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 4 — Analisi singolo ticker
# ═════════════════════════════════════════════════════════════════════════════

def _has_earnings_soon(ticker: str, days: int = EARNINGS_FILTER_DAYS) -> bool:
    """
    Controlla se il ticker ha earnings nei prossimi `days` giorni.
    True = segnale binario imminente → escludi dal ranking.
    Chiamato solo sui top-N candidati per limitare le API call.
    """
    try:
        t   = yf.Ticker(ticker)
        cal = t.calendar
        if cal is None:
            return False
        now     = datetime.now()
        cutoff  = now + timedelta(days=days)
        # yfinance può restituire dict o DataFrame a seconda della versione
        if isinstance(cal, pd.DataFrame):
            dates = cal.loc["Earnings Date"] if "Earnings Date" in cal.index else []
        elif isinstance(cal, dict):
            dates = cal.get("Earnings Date", [])
        else:
            return False
        if not hasattr(dates, "__iter__") or isinstance(dates, str):
            return False
        for d in dates:
            try:
                dt = pd.Timestamp(d).to_pydatetime()
                if now.date() <= dt.date() <= cutoff.date():
                    return True
            except Exception:
                pass
        return False
    except Exception:
        return False


def _batch_download(tickers: list) -> dict:
    """
    Scarica dati per un batch di ticker in una sola chiamata yfinance.
    Ritorna {ticker: DataFrame}. Più veloce rispetto a N download singoli.
    """
    price_data = {}
    try:
        raw = yf.download(
            tickers, period="65d", interval="1d",
            progress=False, auto_adjust=True,
            group_by="ticker", threads=True
        )
        if raw is None or raw.empty:
            return price_data
        if isinstance(raw.columns, pd.MultiIndex):
            for t in tickers:
                try:
                    # yfinance moderno: group_by="ticker" → raw[t] = DataFrame OHLCV
                    if t in raw.columns.get_level_values(0):
                        df = raw[t].copy()
                    elif t in raw.columns.get_level_values(1):
                        df = raw.xs(t, axis=1, level=1).copy()
                    else:
                        continue
                    df = df.loc[:, ~df.columns.duplicated()]
                    for col in ["Open", "High", "Low", "Close", "Volume"]:
                        if col in df.columns:
                            df[col] = pd.to_numeric(df[col], errors="coerce")
                    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
                    if len(df) >= 60:
                        price_data[t] = df
                except Exception:
                    continue
        else:
            # Single ticker batch — flat columns
            if len(tickers) == 1:
                df = raw.copy()
                df = df.loc[:, ~df.columns.duplicated()]
                for col in ["Open", "High", "Low", "Close", "Volume"]:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
                if len(df) >= 60:
                    price_data[tickers[0]] = df
    except Exception as e:
        logger.debug(f"[predictive] batch download error: {e}")
    return price_data


def analyze_ticker(ticker: str, macro: dict, weights: dict,
                   preloaded_df: Optional[pd.DataFrame] = None) -> Optional[dict]:
    """
    Esegue l'analisi completa su un singolo ticker.
    Se preloaded_df è fornito, salta il download (più veloce in batch mode).
    Ritorna un dict con tutti i dati della predizione, o None se non analizzabile.
    """
    try:
        if preloaded_df is not None:
            df = preloaded_df
        else:
            # Download 60 giorni daily (richiesto da compute_deep_analysis, min 60 barre)
            raw = yf.download(
                ticker, period="65d", interval="1d",
                progress=False, auto_adjust=True
            )
            if raw is None or len(raw) < 60:
                return None
            # Fix MultiIndex yfinance
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            raw = raw.loc[:, ~raw.columns.duplicated()]
            for col in ["Open", "High", "Low", "Close", "Volume"]:
                if col in raw.columns:
                    raw[col] = pd.to_numeric(raw[col], errors="coerce")
            raw = raw.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
            if len(raw) < 60:
                return None
            df = raw

        if df is None or len(df) < 60:
            return None

        # ── Componente 1: TA profonda ─────────────────────────────────
        ta_result = compute_deep_analysis(df, ticker)
        if ta_result is None:
            return None

        ta_score   = float(ta_result.get("score", 50))
        entry_price = float(ta_result.get("price", 0))

        # Filtro qualità: TA score minimo
        if ta_score < MIN_TA_SCORE:
            return None

        # ── Componente 2: Pattern ─────────────────────────────────────
        pattern_score, pattern_info = compute_pattern_score(df)

        # ── Componente 3: Momentum ────────────────────────────────────
        momentum_score = compute_momentum_score(df)

        # ── Componente 4: Volume ──────────────────────────────────────
        volume_score, vol_ratio = compute_volume_score(df)

        # ── Aggiustamento macro ───────────────────────────────────────
        macro_adj = compute_macro_adjustment(ticker, macro)

        # ── News score boost from learning module ─────────────────────
        try:
            orch = _get_orchestrator()
            if orch:
                recent_news = macro.get("top_news", [])
                sector = _infer_sector(ticker)
                news_boost = orch.get_news_score_adjustment(sector, macro.get("macro_bias", "neutral"), recent_news)
                macro_adj = round(macro_adj + news_boost, 2)
        except Exception:
            pass

        # ── Gap apertura (open oggi vs close ieri) ───────────────────
        gap_open_pct = 0.0
        if "Open" in df.columns and len(df) >= 2:
            try:
                gap_open_pct = round(
                    (float(df["Open"].iloc[-1]) - float(df["Close"].iloc[-2]))
                    / float(df["Close"].iloc[-2]) * 100, 2
                )
            except Exception:
                gap_open_pct = 0.0

        # ── Score finale multi-day ────────────────────────────────────
        pred_score = compute_final_score(
            ta_score, pattern_score, momentum_score, volume_score,
            macro_adj, weights
        )

        # ── Score 1-day ottimizzato ───────────────────────────────────
        # Pesa molto di più il momentum di oggi e il volume spike.
        # Gap-up con volume aggiunge un bonus diretto.
        score_1d = compute_final_score(
            ta_score, pattern_score, momentum_score, volume_score,
            macro_adj, WEIGHTS_1D
        )
        # Bonus gap-up con volume (segnale intraday più forte)
        if gap_open_pct > 1.0 and volume_score >= 68:
            score_1d = min(100.0, score_1d + 5.0)
        score_1d = round(score_1d, 1)

        # Setup operativo (SL/TP da TA profonda)
        setup = ta_result.get("setup", {})

        return {
            "ticker":        ticker,
            "pred_score":    pred_score,
            "score_1d":      score_1d,
            "entry_price":   round(entry_price, 2),
            "pct_today":     ta_result.get("pct", 0.0),
            "gap_open_pct":  gap_open_pct,
            # Target attesi (score_1d per 1g, pred_score per 3g)
            "target_1d_pct": round((score_1d    - 50) / 20, 2),
            "target_3d_pct": round((pred_score  - 50) / 18, 2),
            # Componenti per learning
            "components": {
                "ta":       round(ta_score, 1),
                "pattern":  round(pattern_score, 1),
                "momentum": round(momentum_score, 1),
                "volume":   round(volume_score, 1),
            },
            # Macro
            "macro_adj":     round(macro_adj, 1),
            # Dettagli TA
            "rsi":           ta_result.get("rsi", 50),
            "adx":           ta_result.get("adx", 0),
            "vol_ratio":     round(vol_ratio, 2),
            "vwap_pct":      ta_result.get("vwap_pct", 0),
            "ema8":          ta_result.get("ema8"),
            "ema21":         ta_result.get("ema21"),
            "ema55":         ta_result.get("ema55"),
            "williams_r":    ta_result.get("williams_r"),
            "macd_hist":     ta_result.get("macd_hist"),
            "signals":       ta_result.get("signals", [])[:3],
            "warnings":      ta_result.get("warnings", [])[:2],
            # Dettagli pattern
            "patterns":      pattern_info,
            # Setup operativo
            "setup":         setup,
            # Bear / short fields
            "bear_score":    ta_result.get("bear_score", 0),
            "bear_signals":  ta_result.get("bear_signals", []),
            "short_setup":   ta_result.get("short_setup", {}),
            "gap_type":      ta_result.get("gap_type", "none"),
            "ttm_squeeze_on": ta_result.get("ttm_squeeze_on", False),
            "ttm_momentum":   ta_result.get("ttm_momentum", 0),
            "rs_raw":         ta_result.get("rs_raw", 0),
            "atr_expansion":  ta_result.get("atr_expansion", 1.0),
            # Metadata
            "timestamp":     datetime.now().isoformat(),
        }

    except Exception as e:
        logger.debug(f"[analyze] {ticker} errore: {e}")
        return None


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 5 — Agente principale
# ═════════════════════════════════════════════════════════════════════════════

class PredictiveAgent:

    def __init__(self):
        self.learning = LearningState()

    def load_macro(self) -> dict:
        """Carica il contesto macro da agent1. Usa default neutro se non disponibile."""
        default = {"macro_bias": "neutral", "risk_level": 5, "sector_boosts": []}
        if not os.path.exists(AG1_PATH):
            logger.warning("[agent2] agent1_output.json non trovato — uso macro neutro")
            return default
        try:
            with open(AG1_PATH, "r") as f:
                data = json.load(f)
                default.update(data)
            return default
        except Exception as e:
            logger.warning(f"[agent2] Errore lettura AG1: {e}")
            return default

    async def run(self) -> tuple[list, list]:
        """
        Esegue il ciclo completo dell'agente:
          1. Backtest predizioni passate + aggiornamento pesi
          2. Costruisce universo e analizza ticker
          3. Filtra, ordina, salva output
          4. Salva nuove predizioni per il prossimo backtest

        Ritorna: (top100_list, top10_list)
        """
        logger.info("🔮 AGENTE 2 — Predizione Bullish Day-Trading avviata")
        self.learning.increment_runs()
        run_number = self.learning.state["runs"]
        weights    = self.learning.weights

        # ── Step 1: Backtest e aggiornamento pesi ─────────────────────
        logger.info("🧠 [1/4] Backtest predizioni passate...")
        backtest_summary = run_backtest(self.learning)
        if backtest_summary:
            weights = self.learning.weights  # aggiornati dal backtest
            logger.info(
                f"    Win 1d: {backtest_summary['win_rate_1d']:.0%} | "
                f"Win 3d: {backtest_summary['win_rate_3d']:.0%}"
            )
        else:
            logger.info("    Nessun aggiornamento pesi (dati insufficienti)")

        # ── Bayesian weights da learning module (override se disponibili) ──
        try:
            orch = _get_orchestrator()
            if orch:
                regime = orch.get_current_regime()
                bayesian_weights = orch.get_enriched_weights(regime)
                if bayesian_weights:
                    weights = bayesian_weights
                    logger.info(f"    Bayesian weights applicati (regime={regime}): {bayesian_weights}")
        except Exception as e:
            logger.debug(f"[agent2] Bayesian weights error: {e}")

        # ── Step 2: Macro ─────────────────────────────────────────────
        macro = self.load_macro()
        logger.info(
            f"📡 [2/4] Macro: bias={macro['macro_bias']} | "
            f"risk={macro['risk_level']} | "
            f"boosted_sectors={macro.get('sector_boosts', [])}"
        )

        # Se il mercato è in risk-off estremo, abbassa il threshold
        # (trovare le poche opportunità in un mercato difficile)
        effective_min_score = MIN_PRED_SCORE
        if macro["risk_level"] >= 8:
            effective_min_score = MIN_PRED_SCORE + 5
            logger.info(f"    ⚠️ Risk-off elevato — soglia alzata a {effective_min_score}")

        # ── Step 3: Universo ticker (da cache settimanale se disponibile) ─
        logger.info("📋 [3/4] Costruzione universo ticker...")
        universe = get_tradeable_universe()[:MAX_TICKERS]
        logger.info(f"    Analisi su {len(universe)} ticker (max {MAX_TICKERS})")

        # ── Step 4: Pre-download dati (batch) + analisi parallela ────────
        logger.info("🔬 [4/4] Download batch + analisi tecnica + pattern in corso...")
        results = []
        loop = asyncio.get_event_loop()
        BATCH = 50

        # Pre-scarica tutti i dati in batch da 50 (1 chiamata HTTP per batch anziché N)
        price_cache: dict = {}
        for i in range(0, len(universe), BATCH):
            batch_tickers = universe[i: i + BATCH]
            fetched = await loop.run_in_executor(None, _batch_download, batch_tickers)
            price_cache.update(fetched)
            done = min(i + BATCH, len(universe))
            logger.info(f"    Download: {done}/{len(universe)} — caricati: {len(price_cache)}")
            await asyncio.sleep(0.3)

        # Analisi parallela usando i dati pre-scaricati
        def _analyze_wrapper(ticker: str) -> Optional[dict]:
            df = price_cache.get(ticker)
            result = analyze_ticker(ticker, macro, weights, preloaded_df=df)
            if result and result["pred_score"] >= effective_min_score:
                return result
            return None

        tasks = [loop.run_in_executor(None, _analyze_wrapper, t) for t in universe]
        for batch_start in range(0, len(tasks), BATCH):
            batch = tasks[batch_start: batch_start + BATCH]
            batch_results = await asyncio.gather(*batch, return_exceptions=True)
            for r in batch_results:
                if isinstance(r, dict) and r is not None:
                    results.append(r)
            done = min(batch_start + BATCH, len(tasks))
            logger.info(f"    Analisi: {done}/{len(universe)} — candidati: {len(results)}")

        # ── Ordinamento per score_1d (ottimizzato per performance di giornata) ─
        results.sort(key=lambda x: x.get("score_1d", x["pred_score"]), reverse=True)

        # ── Filtro earnings: rimuove titoli con report imminente (rischio binario) ─
        filtered = []
        checked  = 0
        for r in results:
            if checked >= 120:          # controlla solo i top 120 candidati
                filtered.append(r)
                continue
            if _has_earnings_soon(r["ticker"]):
                logger.info(f"    ⚠️ {r['ticker']} escluso: earnings nei prossimi {EARNINGS_FILTER_DAYS}gg")
                checked += 1
                time.sleep(0.2)
                continue
            filtered.append(r)
            checked += 1
            time.sleep(0.1)
        results = filtered

        top100 = results[:20]   # "top100" mantenuto per compatibilità consumer
        top10  = top100         # stessi 20 picks

        # ── Short picks: analisi bear sui candidati ───────────────────
        # Riusa i dati già scaricati (price_cache) — nessun download aggiuntivo
        short_results = []
        for ticker in universe:
            df = price_cache.get(ticker)
            if df is None or len(df) < 60:
                continue
            try:
                r = analyze_ticker(ticker, macro, weights, preloaded_df=df)
                if r and r.get("bear_score", 0) >= 52:
                    short_entry = {
                        "ticker":      ticker,
                        "bear_score":  r["bear_score"],
                        "entry_price": r["entry_price"],
                        "short_setup": r.get("short_setup", {}),
                        "bear_signals": r.get("bear_signals", [])[:4],
                        "rsi":         r.get("rsi", 50),
                        "vol_ratio":   r.get("vol_ratio", 1.0),
                        "pct_today":   r.get("pct_today", 0),
                        "gap_type":    r.get("gap_type", "none"),
                        "timestamp":   datetime.now().isoformat(),
                    }
                    short_results.append(short_entry)
            except Exception:
                continue

        short_results.sort(key=lambda x: x["bear_score"], reverse=True)
        top20_short = short_results[:20]

        # Salva short output
        short_output = {
            "timestamp":  datetime.now().isoformat(),
            "run":        run_number,
            "macro_bias": macro["macro_bias"],
            "analyzed":   len(universe),
            "candidates": len(short_results),
            "top20_short": top20_short,
        }
        SHORT_PATH = "data/predictive_short20.json"
        with open(SHORT_PATH, "w", encoding="utf-8") as f:
            json.dump(short_output, f, indent=2, ensure_ascii=False)
        logger.info(f"[agent2] 📉 Short top20 salvato: {len(top20_short)} candidati — {SHORT_PATH}")

        # ── Enrichment e ingestion nel learning module ────────────────
        try:
            orch = _get_orchestrator()
            if orch:
                regime = orch.get_current_regime() if hasattr(orch, '_regime_cache') and orch._regime_cache else "sideways"
                enriched_top10 = [orch.enrich_prediction(p) for p in top10]
                top10 = enriched_top10
                run_id = datetime.now().isoformat()
                orch.ingest_predictions(top10, run_id, regime)
                logger.info(f"[agent2] Top20 ingested in learning DB (regime={regime})")
        except Exception as e:
            logger.warning(f"[agent2] Learning ingestion error: {e}")

        if not top100:
            logger.warning("[agent2] ⚠️ Nessun candidato bullish trovato in questo run.")
            self.learning.save()
            return [], []

        avg_score = np.mean([r["pred_score"] for r in top100])
        logger.info(
            f"✅ Candidati bullish: {len(results)} | "
            f"Top20 avg score: {avg_score:.1f} | "
            f"#1: {top100[0]['ticker']} ({top100[0]['pred_score']})"
        )

        # ── Salvataggio output ────────────────────────────────────────
        os.makedirs("data", exist_ok=True)

        output100 = {
            "timestamp":    datetime.now().isoformat(),
            "run":          run_number,
            "macro":        macro,
            "weights":      weights,
            "analyzed":     len(universe),
            "candidates":   len(results),
            "avg_score":    round(avg_score, 1),
            "top100":       top100,
        }
        with open(TOP100_PATH, "w", encoding="utf-8") as f:
            json.dump(output100, f, indent=2, ensure_ascii=False)

        output10 = {
            "timestamp":    datetime.now().isoformat(),
            "run":          run_number,
            "macro_bias":   macro["macro_bias"],
            "risk_level":   macro["risk_level"],
            "win_rate_1d":  backtest_summary["win_rate_1d"] if backtest_summary else None,
            "win_rate_3d":  backtest_summary["win_rate_3d"] if backtest_summary else None,
            "weights":      weights,
            "top10":        top10,
        }
        with open(TOP10_PATH, "w", encoding="utf-8") as f:
            json.dump(output10, f, indent=2, ensure_ascii=False)

        # ── Salva predizioni per il prossimo backtest ─────────────────
        # Salviamo solo i top10 (massima qualità, evita rumore nel learning)
        self.learning.add_predictions(top10)
        self.learning.save()

        logger.info(
            f"💾 Salvati: {TOP100_PATH} | {TOP10_PATH} | {LEARNING_PATH}"
        )
        return top100, top10


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 6 — Entry point
# ═════════════════════════════════════════════════════════════════════════════

async def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s"
    )
    agent = PredictiveAgent()
    top100, top10 = await agent.run()

    if top10:
        print("\n🏆 TOP 10 BULLISH PICKS:")
        print("─" * 55)
        for i, p in enumerate(top10, 1):
            comps = p["components"]
            print(
                f"  {i:2}. {p['ticker']:<8} Score: {p['pred_score']:>5.1f}  "
                f"[TA:{comps['ta']:.0f} PAT:{comps['pattern']:.0f} "
                f"MOM:{comps['momentum']:.0f} VOL:{comps['volume']:.0f}]  "
                f"Target1d: +{p['target_1d_pct']:.1f}%"
            )
        print("─" * 55)
        print(f"\n📁 Top100 salvato in: {TOP100_PATH}")
        print(f"📁 Top10  salvato in: {TOP10_PATH}")
        print(f"🧠 Learning state:    {LEARNING_PATH}")


if __name__ == "__main__":
    asyncio.run(main())