# learning/meta_learner.py — Feature combination learning (pure numpy)
import json
import logging
import os
import numpy as np
from datetime import datetime

logger = logging.getLogger(__name__)

MODEL_PATH = "data/meta_model.json"
MIN_SAMPLES = 50  # minimum before training

FEATURE_NAMES = [
    "ta_score", "pattern_score", "momentum_score", "volume_score",
    "macro_adj", "rsi_norm", "vol_ratio_norm", "regime_encoded",
    "sector_encoded", "pattern_win_rate", "pred_score_norm",
    "confidence_encoded",
]

SECTOR_ENCODING = {
    "tech": 0, "energy": 1, "finance": 2, "defense": 3,
    "healthcare": 4, "crypto": 5, "general": 6,
}

REGIME_ENCODING = {
    "crash": 0, "bear": 1, "sideways": 2, "bull": 3, "bull_hot": 4,
}


def build_feature_vector(prediction: dict, conn=None) -> list:
    """
    Build a normalized feature vector from a prediction dict.
    Returns list of floats (one per FEATURE_NAMES entry).
    """
    comps = {}
    try:
        comps = json.loads(prediction.get("components_json", "{}"))
    except Exception:
        pass

    ta_score  = float(comps.get("ta", prediction.get("pred_score", 50))) / 100.0
    pat_score = float(comps.get("pattern", 50)) / 100.0
    mom_score = float(comps.get("momentum", 50)) / 100.0
    vol_score = float(comps.get("volume", 50)) / 100.0
    macro_adj = float(prediction.get("macro_adj", 0)) / 20.0  # normalize to ~[-1, 1]
    rsi_norm  = float(prediction.get("rsi", 50)) / 100.0
    vol_ratio = min(float(prediction.get("vol_ratio", 1.0)), 5.0) / 5.0

    regime = prediction.get("regime", "sideways")
    sector = prediction.get("sector", "general")
    regime_enc = REGIME_ENCODING.get(regime, 2) / 4.0
    sector_enc = SECTOR_ENCODING.get(sector, 6) / 6.0

    # Pattern win rate from tracker (if conn available)
    pattern_win_rate = 0.5
    if conn is not None:
        try:
            patterns_str = prediction.get("patterns_json", prediction.get("patterns", "{}"))
            if isinstance(patterns_str, str):
                patterns = json.loads(patterns_str)
            else:
                patterns = patterns_str if isinstance(patterns_str, dict) else {}
            pat_names = patterns.get("names", [])
            if pat_names:
                from learning.pattern_tracker import get_pattern_multiplier
                mult = get_pattern_multiplier(conn, pat_names[0], sector, regime)
                pattern_win_rate = min(mult - 0.5, 1.0)  # remapped from [0.5, 1.5]
        except Exception:
            pass

    pred_score_norm = float(prediction.get("pred_score", 50)) / 100.0
    confidence_enc = {"high": 1.0, "medium": 0.5, "low": 0.0}.get(
        prediction.get("confidence", "medium"), 0.5
    )

    return [
        ta_score, pat_score, mom_score, vol_score,
        macro_adj, rsi_norm, vol_ratio, regime_enc,
        sector_enc, pattern_win_rate, pred_score_norm,
        confidence_enc,
    ]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def train_meta_model(conn) -> dict:
    """
    Train logistic regression on labeled meta_features records.
    Saves model to data/meta_model.json.
    Returns training summary.
    """
    rows = conn.execute(
        "SELECT features_json, label FROM meta_features WHERE label IS NOT NULL"
    ).fetchall()

    if len(rows) < MIN_SAMPLES:
        logger.info(f"[meta_learner] Only {len(rows)} samples — need {MIN_SAMPLES} to train.")
        return {"trained": False, "n_samples": len(rows)}

    X_raw, y = [], []
    for row in rows:
        try:
            feat = json.loads(row["features_json"])
            if len(feat) == len(FEATURE_NAMES):
                X_raw.append(feat)
                y.append(float(row["label"]))
        except Exception:
            continue

    if len(X_raw) < MIN_SAMPLES:
        return {"trained": False, "n_samples": len(X_raw)}

    X = np.array(X_raw)
    y = np.array(y)

    # Normalize
    mean = X.mean(axis=0)
    std  = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std

    # Add bias column
    X_bias = np.hstack([np.ones((len(X_norm), 1)), X_norm])

    # Logistic regression via gradient descent
    w = np.zeros(X_bias.shape[1])
    lr = 0.05
    epochs = 300

    for _ in range(epochs):
        probs  = _sigmoid(X_bias @ w)
        errors = probs - y
        grad   = X_bias.T @ errors / len(y)
        w -= lr * grad

    # Accuracy
    preds    = (_sigmoid(X_bias @ w) >= 0.5).astype(int)
    accuracy = float((preds == y.astype(int)).mean())

    model = {
        "w":        w.tolist(),
        "mean":     mean.tolist(),
        "std":      std.tolist(),
        "n_samples": len(y),
        "accuracy":  round(accuracy, 4),
        "trained_at": datetime.now().isoformat(),
        "features":   FEATURE_NAMES,
    }

    os.makedirs("data", exist_ok=True)
    with open(MODEL_PATH, "w", encoding="utf-8") as f:
        json.dump(model, f, indent=2)

    logger.info(f"[meta_learner] Model trained: n={len(y)}, accuracy={accuracy:.2%}")
    return {"trained": True, "n_samples": len(y), "accuracy": accuracy}


def predict_win_probability(feature_vec: list) -> float:
    """
    Apply trained logistic regression to get win probability.
    Returns float 0-1, or 0.5 if no model available.
    """
    if not os.path.exists(MODEL_PATH):
        return 0.5
    try:
        with open(MODEL_PATH) as f:
            model = json.load(f)

        mean = np.array(model["mean"])
        std  = np.array(model["std"])
        w    = np.array(model["w"])

        x = np.array(feature_vec[:len(FEATURE_NAMES)])
        x_norm = (x - mean) / np.where(std == 0, 1, std)
        x_bias = np.concatenate([[1.0], x_norm])

        prob = float(_sigmoid(np.dot(w, x_bias)))
        return round(prob, 4)
    except Exception as e:
        logger.debug(f"[meta_learner] predict error: {e}")
        return 0.5


def store_feature_vector(conn, prediction_id: int, feature_vec: list, horizon: int = 3):
    """Store a feature vector for later labeling."""
    try:
        conn.execute(
            "INSERT INTO meta_features (prediction_id, features_json, horizon) VALUES (?, ?, ?)",
            (prediction_id, json.dumps(feature_vec), horizon)
        )
        conn.commit()
    except Exception as e:
        logger.debug(f"[meta_learner] store_feature_vector error: {e}")


def label_feature_vectors(conn):
    """
    Find meta_features rows without labels that now have verified outcomes.
    Fill in label=1 if direction_correct, label=0 if not.
    """
    rows = conn.execute(
        """SELECT mf.id, mf.prediction_id, mf.horizon
           FROM meta_features mf
           WHERE mf.label IS NULL
           AND EXISTS (SELECT 1 FROM outcomes o
                       WHERE o.prediction_id=mf.prediction_id AND o.horizon=mf.horizon)"""
    ).fetchall()

    labeled = 0
    for row in rows:
        outcome = conn.execute(
            "SELECT direction_correct, alpha FROM outcomes WHERE prediction_id=? AND horizon=?",
            (row["prediction_id"], row["horizon"])
        ).fetchone()
        if outcome:
            label = 1 if (outcome["direction_correct"] == 1 and outcome["alpha"] > 0) else 0
            conn.execute("UPDATE meta_features SET label=? WHERE id=?", (label, row["id"]))
            labeled += 1

    if labeled:
        conn.commit()
        logger.info(f"[meta_learner] Labeled {labeled} feature vectors.")
    return labeled
