# learning/feature_extractor.py — Feature vector a 42 dimensioni per LightGBM
#
# Costruisce il feature vector esteso che alimenta SetupClassifier.
# Compatibile con il sistema esistente (meta_learner usa 12 feature per
# la logistic regression — questo usa 42 feature per LightGBM).
#
# REGOLA: zero data leakage — ogni feature deve essere disponibile
# al momento del segnale, NON dopo l'entry.

import json
import logging
from datetime import datetime
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ── Nomi delle 42 feature ────────────────────────────────────────────────────
FEATURE_NAMES = [
    # Score agenti (4)
    "elite_score", "pred_score", "murphy_score", "screener_score",
    # Elite sub-scores (8)
    "stage_score", "rs_score", "vcp_score", "wyckoff_score",
    "livermore_score", "oops_score", "hg_score", "triple_score",
    # Feature tecniche (9)
    "rsi_14", "adx_14", "atr_pct",
    "vol_ratio_20", "cmf_20", "tsi", "er_10",
    "body_ratio", "clv20",
    # Regime e contesto (5)
    "vix_level", "spy_3m_ret", "regime_encoded",
    "beta_60d", "sector_encoded",
    # Pattern flags 0/1 (9)
    "has_vcp", "has_oops", "has_holy_grail", "has_sos",
    "has_spring", "has_pocket_pivot", "has_breakout_5d",
    "tsi_cross_zero", "buying_exhaustion",
    # MTF alignment (3)
    "mtf_score", "weekly_bullish", "daily_bullish",
    # Confluenza e gap (2)
    "n_agents_confluent", "has_gap_up",
    # Stagionalità (2)
    "day_of_week", "month",
]

assert len(FEATURE_NAMES) == 42, f"Expected 42 features, got {len(FEATURE_NAMES)}"

# ── Encoding dizionari ────────────────────────────────────────────────────────
REGIME_ENC = {
    "crash": 0, "bear": 1, "correction": 2,
    "sideways": 3, "bull_cautious": 4, "bull": 5, "unknown": 3,
}
SECTOR_ENC = {
    "technology": 9, "healthcare": 8, "financials": 7,
    "energy": 6, "consumer_discretionary": 5, "industrials": 4,
    "materials": 3, "utilities": 2, "real_estate": 1, "general": 5,
    "tech": 9, "finance": 7, "defense": 4, "crypto": 6,
}


def build_feature_vector(
    digest_entry: dict,
    regime_data:  Optional[dict] = None,
    micro_data:   Optional[dict] = None,
    mtf_data:     Optional[dict] = None,
    now:          Optional[datetime] = None,
) -> np.ndarray:
    """
    Costruisce il feature vector a 42 dimensioni per un ticker.

    Args:
        digest_entry : dict dal daily_digest (combined ranking entry)
        regime_data  : output di regime_features.compute_market_regime()
        micro_data   : output di microstructure_features.compute_microstructure()
        mtf_data     : output di mtf_analysis.compute_mtf_bias()
        now          : datetime per stagionalità (default: datetime.now())

    Returns:
        np.ndarray float32 di shape (42,) — NaN sostituiti con default neutri
    """
    if now is None:
        now = datetime.now()

    r = regime_data  or {}
    m = micro_data   or {}
    t = mtf_data     or {}

    scores = digest_entry.get("scores", {})

    def _f(val, default=50.0) -> float:
        """Safe float conversion."""
        try:
            v = float(val) if val not in (None, "—", "") else default
            return default if (np.isnan(v) or np.isinf(v)) else v
        except Exception:
            return default

    def _b(val) -> float:
        """Bool to 0/1 float."""
        try:
            return 1.0 if bool(val) else 0.0
        except Exception:
            return 0.0

    v = [
        # ── Score agenti ─────────────────────────────────────────────────
        _f(digest_entry.get("elite_score"),    50),
        _f(digest_entry.get("pred_score"),     50),
        _f(digest_entry.get("murphy_score"),   50),
        _f(digest_entry.get("screener_score"), 50),
        # ── Elite sub-scores ─────────────────────────────────────────────
        _f(scores.get("stage",        40)),
        _f(scores.get("rs",           50)),
        _f(scores.get("vcp",          40)),
        _f(scores.get("wyckoff",      40)),
        _f(scores.get("livermore",    40)),
        _f(scores.get("oops",         40)),
        _f(scores.get("holy_grail",   40)),
        _f(scores.get("triple_screen",40)),
        # ── Feature tecniche ─────────────────────────────────────────────
        _f(digest_entry.get("rsi"),     50),
        _f(scores.get("adx", digest_entry.get("adx", 20))),
        _f(digest_entry.get("atr_pct",
           digest_entry.get("atr", 0) / max(_f(digest_entry.get("price"), 1), 1) * 100), 2.0),
        _f(str(digest_entry.get("vol_ratio", 1)).replace("—", "1"), 1.0),
        _f(m.get("cmf",   0.0) * 50 + 50, 50),   # normalizza -1..1 → 0..100
        _f(m.get("tsi",   0.0)),
        _f(m.get("er",    0.5) * 100, 50),
        _f(m.get("body_ratio", 0.5) * 100, 50),
        _f(m.get("clv20", 0.0) * 50 + 50, 50),
        # ── Regime e contesto ────────────────────────────────────────────
        _f(r.get("vix", 20.0), 20.0),
        _f(r.get("spy_3m_ret", 0.0), 0.0),
        float(REGIME_ENC.get(str(r.get("regime", "unknown")), 3)),
        _f(digest_entry.get("beta", 1.0), 1.0),
        float(SECTOR_ENC.get(str(digest_entry.get("sector", "general")).lower(), 5)),
        # ── Pattern flags ────────────────────────────────────────────────
        _b(digest_entry.get("vcp")),
        _b(digest_entry.get("oops")),
        _b(digest_entry.get("holy_grail")),
        _b(digest_entry.get("sos")),
        _b(digest_entry.get("spring")),
        _b(digest_entry.get("pocket_pivot")),
        _b(digest_entry.get("breakout_5d")),
        _b(m.get("tsi_cross_zero")),
        _b(m.get("buying_exhaustion")),    # BEARISH → abbassa predizione
        # ── MTF ──────────────────────────────────────────────────────────
        _f(t.get("mtf_score", 50), 50),
        _b(t.get("weekly", {}).get("bias", 0) == 1),
        _b(t.get("daily",  {}).get("bias", 0) == 1),
        # ── Confluenza e gap ─────────────────────────────────────────────
        _f(len(digest_entry.get("sources", [])), 1.0),
        _b((digest_entry.get("gap_pct") or 0) > 0.5),
        # ── Stagionalità ─────────────────────────────────────────────────
        float(now.weekday()),     # 0=lun, 4=ven
        float(now.month),         # 1-12
    ]

    return np.array(v, dtype=np.float32)


def build_from_prediction_dict(pred: dict, conn=None) -> np.ndarray:
    """
    Costruisce il feature vector a partire da un dict di predizione
    (formato usato dal predictive_agent / learning_orchestrator).
    Compatibilità con il formato esistente.
    """
    comps = {}
    try:
        raw = pred.get("components_json") or pred.get("components") or {}
        comps = json.loads(raw) if isinstance(raw, str) else (raw or {})
    except Exception:
        pass

    # Simula un digest_entry dal formato prediction
    digest_like = {
        "elite_score":    pred.get("elite_score"),
        "pred_score":     pred.get("pred_score", 50),
        "murphy_score":   pred.get("murphy_score"),
        "screener_score": None,
        "scores": {
            "stage":        comps.get("stage_score", 40),
            "rs":           comps.get("rs_score", 50),
            "vcp":          comps.get("vcp", 40),
            "wyckoff":      comps.get("wyckoff", 40),
            "livermore":    comps.get("livermore", 40),
            "oops":         comps.get("oops", 40),
            "holy_grail":   comps.get("holy_grail", 40),
            "triple_screen":comps.get("triple_screen", 40),
            "adx":          comps.get("adx", 20),
        },
        "rsi":          pred.get("rsi", comps.get("rsi", 50)),
        "vol_ratio":    pred.get("vol_ratio", comps.get("vol_ratio", 1.0)),
        "price":        pred.get("entry_price", 0),
        "atr":          comps.get("atr", 0),
        "gap_pct":      pred.get("gap_open_pct", 0),
        "vcp":          bool(comps.get("vcp_detected")),
        "oops":         bool(comps.get("oops")),
        "holy_grail":   bool(comps.get("holy_grail")),
        "sos":          bool(comps.get("sos")),
        "spring":       bool(comps.get("spring")),
        "pocket_pivot": bool(comps.get("pocket_pivot")),
        "breakout_5d":  bool(comps.get("breakout_5d")),
        "sector":       pred.get("sector", "general"),
        "beta":         comps.get("beta", 1.0),
        "sources":      pred.get("sources", ["predictive"]),
    }

    regime_data = {
        "regime":  pred.get("regime", "sideways"),
        "vix":     comps.get("vix", 20.0),
        "spy_3m_ret": 0.0,
    }

    return build_feature_vector(digest_like, regime_data=regime_data)


def store_ml_feature_vector(conn, prediction_id: int, fv: np.ndarray,
                             horizon: int = 1):
    """Salva il feature vector a 42 dim nella tabella ml_features."""
    try:
        conn.execute(
            """INSERT OR REPLACE INTO ml_features
               (prediction_id, features_json, n_features, horizon, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (prediction_id, json.dumps(fv.tolist()),
             len(fv), horizon, datetime.now().isoformat())
        )
        conn.commit()
    except Exception as e:
        logger.debug(f"[feature_extractor] store error: {e}")


def label_ml_features(conn) -> int:
    """
    Labela le righe di ml_features con i risultati verificati.
    label_1d = 1 se actual_pct >= 1.5% a 1 giorno, 0 altrimenti.
    label_3d = 1 se actual_pct >= 1.5% a 3 giorni, 0 altrimenti.
    Ritorna il numero di righe aggiornate.
    """
    labeled = 0
    try:
        # Label 1d
        rows_1d = conn.execute(
            """SELECT mf.id, o.actual_pct
               FROM ml_features mf
               JOIN outcomes o ON o.prediction_id = mf.prediction_id
               WHERE o.horizon = 1
                 AND o.actual_pct IS NOT NULL
                 AND mf.label_1d IS NULL"""
        ).fetchall()
        for row in rows_1d:
            label = 1 if (row["actual_pct"] or 0) >= 1.5 else 0
            conn.execute("UPDATE ml_features SET label_1d=?, labeled_at=? WHERE id=?",
                         (label, datetime.now().isoformat(), row["id"]))
            labeled += 1

        # Label 3d
        rows_3d = conn.execute(
            """SELECT mf.id, o.actual_pct
               FROM ml_features mf
               JOIN outcomes o ON o.prediction_id = mf.prediction_id
               WHERE o.horizon = 3
                 AND o.actual_pct IS NOT NULL
                 AND mf.label_3d IS NULL"""
        ).fetchall()
        for row in rows_3d:
            label = 1 if (row["actual_pct"] or 0) >= 1.5 else 0
            conn.execute("UPDATE ml_features SET label_3d=? WHERE id=?",
                         (label, row["id"]))
            labeled += 1

        conn.commit()
    except Exception as e:
        logger.debug(f"[feature_extractor] label_ml_features error: {e}")
    return labeled
