# learning/weight_optimizer.py — Ottimizzazione pesi Elite Scorer via CMA-ES
#
# CMA-ES (Covariance Matrix Adaptation Evolution Strategy):
# - Non richiede gradienti (funzione obiettivo non differenziabile)
# - Esplora adattativamente (impara la struttura del problema)
# - Converge in 100-300 generazioni con 9 parametri
# - Molto più efficiente di grid search o genetic algorithm
#
# Funzione obiettivo: Sharpe Ratio dei pick selezionati con quei pesi.
#
# Requires: pip install cma

import json
import logging
import os
from datetime import datetime
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

WEIGHTS_PATH  = "data/optimized_weights.json"
MIN_OUTCOMES  = 100     # minimo per ottimizzare (evita overfitting su pochi dati)

try:
    import cma
    HAS_CMA = True
except ImportError:
    HAS_CMA = False
    logger.info("[weight_opt] cma non disponibile — installa con: pip install cma")

# Chiavi dei pesi Elite Scorer (stesso ordine di elite_scorer.py)
WEIGHT_KEYS = [
    "stage", "rs", "vcp", "wyckoff", "livermore",
    "oops", "holy_grail", "triple_screen", "pocket_pivot",
]

# Pesi di default (usati quando l'ottimizzatore non ha abbastanza dati)
DEFAULT_WEIGHTS = {
    "stage":         0.20,
    "rs":            0.15,
    "vcp":           0.15,
    "wyckoff":       0.15,
    "livermore":     0.10,
    "oops":          0.08,
    "holy_grail":    0.08,
    "triple_screen": 0.05,
    "pocket_pivot":  0.04,
}


# ── Caricamento outcome dal DB ────────────────────────────────────────────────

def _load_outcomes(conn, min_samples: int = MIN_OUTCOMES) -> list:
    """
    Carica coppie (sub_scores, pnl_1d) dal DB.
    Ritorna lista di dict {scores: {key: float}, pnl: float}.
    """
    try:
        rows = conn.execute(
            """SELECT p.components_json, o.actual_pct
               FROM predictions p
               JOIN outcomes o ON o.prediction_id = p.id
               WHERE o.horizon = 1
                 AND o.actual_pct IS NOT NULL
               ORDER BY p.timestamp ASC"""
        ).fetchall()
    except Exception as e:
        logger.warning(f"[weight_opt] DB query failed: {e}")
        return []

    outcomes = []
    for row in rows:
        try:
            comps = json.loads(row["components_json"] or "{}")
            scores_dict = {
                "stage":         float(comps.get("stage_score", comps.get("stage", 40))),
                "rs":            float(comps.get("rs_score",    comps.get("rs",    50))),
                "vcp":           float(comps.get("vcp",         40)),
                "wyckoff":       float(comps.get("wyckoff",     40)),
                "livermore":     float(comps.get("livermore",   40)),
                "oops":          float(comps.get("oops",        40)),
                "holy_grail":    float(comps.get("holy_grail",  40)),
                "triple_screen": float(comps.get("triple_screen", 40)),
                "pocket_pivot":  float(comps.get("pocket_pivot",  40)),
            }
            outcomes.append({"scores": scores_dict, "pnl": float(row["actual_pct"])})
        except Exception:
            pass

    return outcomes


# ── Funzione obiettivo ────────────────────────────────────────────────────────

def _fitness(weights_vec: np.ndarray, outcomes: list) -> float:
    """
    Calcola il NEGATIVO del Sharpe Ratio dei pick selezionati con questi pesi.
    (CMA-ES minimizza → negativo del Sharpe)

    Logica:
      1. Ricalcola score composito con pesi candidati per ogni outcome
      2. Seleziona top 20% come "pick simulati"
      3. Calcola Sharpe Ratio dei loro PnL reali
    """
    # Normalizza a somma = 1, assicura valori positivi
    w = np.abs(weights_vec)
    total = w.sum()
    if total < 0.01:
        return 0.0
    w = w / total
    w_dict = dict(zip(WEIGHT_KEYS, w))

    scored = []
    for o in outcomes:
        sub   = o["scores"]
        score = sum(w_dict.get(k, 0) * sub.get(k, 50) for k in WEIGHT_KEYS)
        scored.append((score, o["pnl"]))

    if len(scored) < 20:
        return 0.0

    scored.sort(key=lambda x: x[0], reverse=True)

    # Top 20% dei pick
    top_n   = max(5, len(scored) // 5)
    top_pnl = np.array([pnl for _, pnl in scored[:top_n]])

    std = top_pnl.std()
    if std < 1e-6:
        return -float(top_pnl.mean())

    # Sharpe Ratio annualizzato (radice di 252 giorni trading)
    sharpe = top_pnl.mean() / std * np.sqrt(252)
    return -sharpe   # negativo perché CMA-ES minimizza


# ── Ottimizzazione principale ─────────────────────────────────────────────────

def optimize_weights(conn, n_restarts: int = 3) -> dict:
    """
    Lancia CMA-ES per ottimizzare i pesi degli indicatori Elite Scorer.
    Chiamato settimanalmente dal learning orchestrator.

    Returns:
        dict con "weights" e metadata.
    """
    if not HAS_CMA:
        logger.warning("[weight_opt] cma non disponibile — ritorno pesi default")
        return {"weights": DEFAULT_WEIGHTS, "source": "default"}

    outcomes = _load_outcomes(conn)
    if len(outcomes) < MIN_OUTCOMES:
        logger.info(f"[weight_opt] Solo {len(outcomes)} outcome — minimo {MIN_OUTCOMES}")
        return {"weights": get_current_weights(), "source": "cached",
                "n_samples": len(outcomes)}

    logger.info(f"[weight_opt] Ottimizzazione CMA-ES su {len(outcomes)} outcome...")

    x0    = np.array([DEFAULT_WEIGHTS[k] for k in WEIGHT_KEYS])
    sigma = 0.04

    best_fitness  = np.inf
    best_weights  = x0.copy()

    for restart in range(n_restarts):
        noise  = np.random.normal(0, sigma * (restart + 1), len(x0))
        x_init = np.clip(x0 + noise, 0.01, 0.45)

        opts = cma.CMAOptions()
        opts.set({
            "maxiter":  350,
            "tolx":     1e-5,
            "tolfun":   1e-6,
            "verbose": -9,
            "bounds":  [[0.01] * len(x0), [0.50] * len(x0)],
        })

        es = cma.CMAEvolutionStrategy(x_init, sigma, opts)
        es.optimize(lambda w: _fitness(w, outcomes))
        res = es.result

        if res.fbest < best_fitness:
            best_fitness = res.fbest
            best_weights = res.xbest

        logger.info(f"[weight_opt]   Restart {restart+1}/{n_restarts}: "
                    f"Sharpe={-res.fbest:.3f}")

    # Normalizza i pesi ottimizzati a somma = 1
    bw = np.abs(best_weights) / np.abs(best_weights).sum()
    optimized = {k: round(float(v), 4) for k, v in zip(WEIGHT_KEYS, bw)}

    output = {
        "weights":      optimized,
        "sharpe":       round(-best_fitness, 3),
        "n_samples":    len(outcomes),
        "n_restarts":   n_restarts,
        "source":       "cma_es",
        "optimized_at": datetime.now().isoformat(),
    }

    os.makedirs("data", exist_ok=True)
    with open(WEIGHTS_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    logger.info(f"[weight_opt] ✅ Pesi ottimizzati — Sharpe={-best_fitness:.3f}")
    logger.info(f"[weight_opt]    {optimized}")
    return output


# ── API pubblica ──────────────────────────────────────────────────────────────

def get_current_weights() -> dict:
    """Ritorna i pesi correnti (ottimizzati o default)."""
    if os.path.exists(WEIGHTS_PATH):
        try:
            with open(WEIGHTS_PATH) as f:
                data = json.load(f)
            w = data.get("weights", {})
            if w and len(w) == len(WEIGHT_KEYS):
                return w
        except Exception:
            pass
    return DEFAULT_WEIGHTS


def get_weights_meta() -> dict:
    """Ritorna metadata sull'ultimo run di ottimizzazione."""
    if os.path.exists(WEIGHTS_PATH):
        try:
            with open(WEIGHTS_PATH) as f:
                d = json.load(f)
            return {k: v for k, v in d.items() if k != "weights"}
        except Exception:
            pass
    return {"source": "default", "n_samples": 0}
