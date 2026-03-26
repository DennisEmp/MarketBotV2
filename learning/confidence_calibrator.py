# learning/confidence_calibrator.py — Calibrate confidence bands
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


def assign_confidence(score: float, regime: str = "bull", sector: str = "general",
                      conn=None) -> str:
    """
    Assign confidence band based on score and optional historical calibration.
    Returns 'high' | 'medium' | 'low'.
    """
    # Base thresholds
    if score >= 78:
        bucket = "high"
    elif score >= 65:
        bucket = "medium"
    else:
        bucket = "low"

    # Regime adjustments
    if regime in ("crash", "bear"):
        # Downgrade in bad regimes
        if bucket == "high":
            bucket = "medium"
    elif regime == "bull_hot":
        # Can upgrade slightly in hot bull
        if bucket == "medium" and score >= 72:
            bucket = "high"

    # Apply calibration factor from DB if available
    if conn is not None:
        try:
            row = conn.execute(
                "SELECT calib_factor FROM confidence_calibration WHERE bucket=?",
                (bucket,)
            ).fetchone()
            if row and row["calib_factor"] < 0.8:
                # This bucket has been historically overconfident
                if bucket == "high":
                    bucket = "medium"
                elif bucket == "medium":
                    bucket = "low"
        except Exception:
            pass

    return bucket


def log_confidence_outcome(conn, confidence: str, won: bool):
    """Track actual win rate per confidence band."""
    try:
        row = conn.execute(
            "SELECT predicted, actual_wins FROM confidence_calibration WHERE bucket=?",
            (confidence,)
        ).fetchone()

        if row:
            conn.execute(
                """UPDATE confidence_calibration SET predicted=?, actual_wins=?, last_updated=?
                   WHERE bucket=?""",
                (row["predicted"] + 1, row["actual_wins"] + (1 if won else 0),
                 datetime.now().isoformat(), confidence)
            )
        else:
            conn.execute(
                """INSERT INTO confidence_calibration (bucket, predicted, actual_wins, last_updated)
                   VALUES (?, 1, ?, ?)""",
                (confidence, 1 if won else 0, datetime.now().isoformat())
            )
        conn.commit()
    except Exception as e:
        logger.warning(f"[confidence] log_outcome error: {e}")


def calibrate(conn):
    """
    Recompute calibration factors.
    Factor = 1.0 if perfectly calibrated, < 1.0 if overconfident.
    """
    try:
        rows = conn.execute(
            "SELECT bucket, predicted, actual_wins FROM confidence_calibration"
        ).fetchall()

        for row in rows:
            if row["predicted"] < 20:
                continue  # not enough data
            actual_rate = row["actual_wins"] / row["predicted"]
            # Expected rate per bucket
            expected = {"high": 0.70, "medium": 0.55, "low": 0.40}.get(row["bucket"], 0.50)
            factor = actual_rate / expected if expected > 0 else 1.0
            factor = max(0.5, min(1.5, round(factor, 3)))
            conn.execute(
                "UPDATE confidence_calibration SET calib_factor=?, last_updated=? WHERE bucket=?",
                (factor, datetime.now().isoformat(), row["bucket"])
            )
        conn.commit()
        logger.info("[confidence] Calibration updated.")
    except Exception as e:
        logger.warning(f"[confidence] calibrate error: {e}")


def get_calibration_report(conn) -> list:
    """Return current calibration state for all buckets."""
    try:
        rows = conn.execute("SELECT * FROM confidence_calibration").fetchall()
        report = []
        for row in rows:
            r = dict(row)
            if r["predicted"] > 0:
                r["actual_rate"] = round(r["actual_wins"] / r["predicted"], 3)
            else:
                r["actual_rate"] = None
            report.append(r)
        return report
    except Exception as e:
        logger.warning(f"[confidence] get_report error: {e}")
        return []
