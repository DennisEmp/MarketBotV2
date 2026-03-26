# learning/episode_memory.py — Cosine-similarity k-NN episodic memory
import json
import logging
import numpy as np
from datetime import datetime

logger = logging.getLogger(__name__)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def store_episode(conn, ticker: str, regime: str, sector: str,
                  features: list, prediction_id: int = -1):
    """Store an episode (feature vector). Outcomes filled later by label_episodes()."""
    try:
        conn.execute(
            """INSERT INTO episode_memory
               (ticker, timestamp, regime, sector, features_json, labeled)
               VALUES (?, ?, ?, ?, ?, 0)""",
            (ticker, datetime.now().isoformat(), regime, sector, json.dumps(features))
        )
        conn.commit()
    except Exception as e:
        logger.debug(f"[episode_memory] store error: {e}")


def label_episodes(conn):
    """Fill in outcome fields for episodes that now have verified predictions."""
    rows = conn.execute(
        """SELECT em.id, em.ticker, em.timestamp
           FROM episode_memory em WHERE em.labeled = 0
           ORDER BY em.id DESC LIMIT 500"""
    ).fetchall()

    labeled = 0
    for row in rows:
        try:
            # Find matching prediction by ticker and timestamp proximity
            pred = conn.execute(
                """SELECT p.id FROM predictions p
                   WHERE p.ticker=? AND ABS(julianday(p.timestamp) - julianday(?)) < 0.1
                   ORDER BY ABS(julianday(p.timestamp) - julianday(?)) ASC LIMIT 1""",
                (row["ticker"], row["timestamp"], row["timestamp"])
            ).fetchone()

            if not pred:
                continue

            pred_id = pred["id"]
            outs = conn.execute(
                "SELECT horizon, actual_pct, alpha FROM outcomes WHERE prediction_id=?",
                (pred_id,)
            ).fetchall()

            if not outs:
                continue

            outs_by_h = {o["horizon"]: o for o in outs}
            o1 = outs_by_h.get(1, {})
            o3 = outs_by_h.get(3, {})
            o5 = outs_by_h.get(5, {})

            conn.execute(
                """UPDATE episode_memory SET
                   outcome_1d=?, outcome_3d=?, outcome_5d=?,
                   alpha_1d=?, alpha_3d=?, alpha_5d=?, labeled=1
                   WHERE id=?""",
                (
                    o1.get("actual_pct"), o3.get("actual_pct"), o5.get("actual_pct"),
                    o1.get("alpha"),      o3.get("alpha"),      o5.get("alpha"),
                    row["id"]
                )
            )
            labeled += 1
        except Exception as e:
            logger.debug(f"[episode_memory] label error: {e}")

    if labeled:
        conn.commit()
        logger.info(f"[episode_memory] Labeled {labeled} episodes.")
    return labeled


def find_similar_episodes(conn, query_vec: list, k: int = 5) -> list:
    """
    Find k most similar labeled episodes using cosine similarity.
    Returns list of dicts with similarity, outcomes, ticker.
    """
    try:
        rows = conn.execute(
            "SELECT * FROM episode_memory WHERE labeled=1 ORDER BY id DESC LIMIT 1000"
        ).fetchall()

        if not rows:
            return []

        query = np.array(query_vec, dtype=float)
        results = []

        for row in rows:
            try:
                feat = np.array(json.loads(row["features_json"]), dtype=float)
                if len(feat) != len(query):
                    continue
                sim = _cosine_similarity(query, feat)
                results.append({
                    "similarity": round(sim, 4),
                    "ticker":     row["ticker"],
                    "regime":     row["regime"],
                    "sector":     row["sector"],
                    "alpha_1d":   row["alpha_1d"],
                    "alpha_3d":   row["alpha_3d"],
                    "alpha_5d":   row["alpha_5d"],
                    "outcome_3d": row["outcome_3d"],
                })
            except Exception:
                continue

        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:k]

    except Exception as e:
        logger.warning(f"[episode_memory] find_similar error: {e}")
        return []


def estimate_outcome_from_memory(conn, query_vec: list, k: int = 5) -> dict:
    """
    Estimate outcome using weighted average of k nearest neighbors.
    Returns dict with estimated_win_rate, estimated_alpha, confidence, k_found.
    """
    similar = find_similar_episodes(conn, query_vec, k)

    if not similar:
        return {"estimated_win_rate": 0.5, "estimated_alpha": 0.0, "confidence": 0.0, "k_found": 0}

    weights = np.array([s["similarity"] for s in similar])
    total_w = weights.sum()

    if total_w == 0:
        return {"estimated_win_rate": 0.5, "estimated_alpha": 0.0, "confidence": 0.0, "k_found": 0}

    alphas  = np.array([s.get("alpha_3d") or 0.0 for s in similar])
    wins    = np.array([1.0 if (s.get("alpha_3d") or 0) > 0 else 0.0 for s in similar])

    est_alpha   = float(np.average(alphas, weights=weights))
    est_win_rate = float(np.average(wins, weights=weights))
    confidence  = float(weights.mean())  # average similarity = confidence

    return {
        "estimated_win_rate": round(est_win_rate, 3),
        "estimated_alpha":    round(est_alpha, 3),
        "confidence":         round(confidence, 3),
        "k_found":            len(similar),
    }
