# learning/drift_detector.py — Concept drift detection via KS test (pure numpy)
import logging
import numpy as np
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


def _ks_statistic(sample1: np.ndarray, sample2: np.ndarray) -> tuple:
    """
    Two-sample Kolmogorov-Smirnov test statistic.
    Returns (ks_stat, approx_p_value).
    p approximated as 2 * exp(-2 * n_eff * D^2) where n_eff = n1*n2/(n1+n2).
    """
    combined = np.concatenate([sample1, sample2])
    combined_sorted = np.sort(combined)

    cdf1 = np.searchsorted(np.sort(sample1), combined_sorted, side='right') / len(sample1)
    cdf2 = np.searchsorted(np.sort(sample2), combined_sorted, side='right') / len(sample2)

    ks_stat = float(np.max(np.abs(cdf1 - cdf2)))

    n_eff = len(sample1) * len(sample2) / (len(sample1) + len(sample2))
    p_value = float(2.0 * np.exp(-2.0 * n_eff * ks_stat ** 2))
    p_value = min(1.0, max(0.0, p_value))

    return ks_stat, p_value


def check_alpha_drift(conn, window_days: int = 30, reference_days: int = 90,
                      p_threshold: float = 0.05) -> dict:
    """
    Compare recent alpha distribution vs historical reference.
    Returns drift analysis dict.
    """
    now = datetime.now()
    window_start    = (now - timedelta(days=window_days)).isoformat()
    reference_start = (now - timedelta(days=reference_days)).isoformat()
    reference_end   = (now - timedelta(days=window_days)).isoformat()

    try:
        recent = conn.execute(
            "SELECT alpha FROM outcomes WHERE verified_at >= ? AND alpha IS NOT NULL",
            (window_start,)
        ).fetchall()

        reference = conn.execute(
            "SELECT alpha FROM outcomes WHERE verified_at >= ? AND verified_at < ? AND alpha IS NOT NULL",
            (reference_start, reference_end)
        ).fetchall()

        if len(recent) < 10 or len(reference) < 10:
            logger.info(f"[drift] Insufficient data: recent={len(recent)}, ref={len(reference)}")
            return {"drift_detected": False, "ks_stat": 0.0, "p_value": 1.0,
                    "action": "none", "reason": "insufficient_data"}

        recent_arr    = np.array([r["alpha"] for r in recent])
        reference_arr = np.array([r["alpha"] for r in reference])

        ks_stat, p_value = _ks_statistic(recent_arr, reference_arr)

        # Mean shift detection
        mean_recent = float(recent_arr.mean())
        mean_ref    = float(reference_arr.mean())
        mean_shift  = mean_recent - mean_ref

        drift_detected = p_value < p_threshold

        if drift_detected and mean_shift < -1.0:
            action = "reset_weights"  # Performance significantly degraded
        elif drift_detected:
            action = "alert_only"
        else:
            action = "none"

        result = {
            "drift_detected": drift_detected,
            "ks_stat":        round(ks_stat, 4),
            "p_value":        round(p_value, 4),
            "action":         action,
            "mean_recent":    round(mean_recent, 3),
            "mean_reference": round(mean_ref, 3),
            "mean_shift":     round(mean_shift, 3),
            "n_recent":       len(recent),
            "n_reference":    len(reference),
        }

        # Log to DB
        conn.execute(
            """INSERT INTO drift_log
               (checked_at, ks_stat, p_value, drift_detected, action_taken, window_days, reference_days)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (now.isoformat(), ks_stat, p_value, int(drift_detected),
             action, window_days, reference_days)
        )
        conn.commit()

        if drift_detected:
            logger.warning(
                f"[drift] DRIFT DETECTED! KS={ks_stat:.3f} p={p_value:.4f} "
                f"mean_shift={mean_shift:.2f} action={action}"
            )
        else:
            logger.info(f"[drift] No drift: KS={ks_stat:.3f} p={p_value:.4f}")

        return result

    except Exception as e:
        logger.error(f"[drift] check_alpha_drift error: {e}")
        return {"drift_detected": False, "ks_stat": 0.0, "p_value": 1.0,
                "action": "none", "reason": str(e)}


def handle_drift(conn, drift_result: dict):
    """Act on detected drift."""
    if not drift_result.get("drift_detected"):
        return

    action = drift_result.get("action", "none")

    if action == "reset_weights":
        # Reset all Bayesian priors to uniform
        conn.execute("UPDATE signal_weights SET alpha_param=1.0, beta_param=1.0")
        conn.commit()
        logger.warning("[drift] WEIGHTS RESET to uniform prior due to concept drift.")
    elif action == "alert_only":
        logger.warning("[drift] Drift alert — weights preserved but monitoring.")
