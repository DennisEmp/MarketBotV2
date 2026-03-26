# learning/sector_calibrator.py — Per-sector threshold calibration
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

DEFAULT_THRESHOLDS = {
    "rsi_overbought":   70.0,
    "rsi_oversold":     30.0,
    "volume_threshold": 1.5,
    "ma_period":        50,
    "min_adx":          20.0,
}

SECTOR_DEFAULTS = {
    "tech":     {"rsi_overbought": 72, "rsi_oversold": 35, "volume_threshold": 1.8, "min_adx": 22},
    "biotech":  {"rsi_overbought": 65, "rsi_oversold": 30, "volume_threshold": 2.0, "min_adx": 18},
    "energy":   {"rsi_overbought": 68, "rsi_oversold": 28, "volume_threshold": 1.5, "min_adx": 20},
    "finance":  {"rsi_overbought": 70, "rsi_oversold": 32, "volume_threshold": 1.4, "min_adx": 20},
    "defense":  {"rsi_overbought": 72, "rsi_oversold": 35, "volume_threshold": 1.3, "min_adx": 18},
    "crypto":   {"rsi_overbought": 75, "rsi_oversold": 25, "volume_threshold": 2.5, "min_adx": 25},
    "healthcare":{"rsi_overbought": 68,"rsi_oversold": 30, "volume_threshold": 1.6, "min_adx": 18},
    "general":  DEFAULT_THRESHOLDS.copy(),
}


def _ensure_sector(conn, sector: str):
    """Ensure sector exists in DB with default values."""
    existing = conn.execute(
        "SELECT sector FROM sector_calibration WHERE sector=?", (sector,)
    ).fetchone()
    if not existing:
        defaults = SECTOR_DEFAULTS.get(sector, DEFAULT_THRESHOLDS)
        conn.execute(
            """INSERT OR IGNORE INTO sector_calibration
               (sector, rsi_overbought, rsi_oversold, volume_threshold, ma_period, min_adx, last_updated)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (sector, defaults.get("rsi_overbought", 70),
             defaults.get("rsi_oversold", 30),
             defaults.get("volume_threshold", 1.5),
             defaults.get("ma_period", 50),
             defaults.get("min_adx", 20),
             datetime.now().isoformat())
        )
        conn.commit()


def get_sector_thresholds(conn, sector: str) -> dict:
    """Get calibrated thresholds for a sector. Falls back to defaults."""
    try:
        _ensure_sector(conn, sector)
        row = conn.execute(
            "SELECT * FROM sector_calibration WHERE sector=?", (sector,)
        ).fetchone()
        if row:
            return dict(row)
    except Exception as e:
        logger.warning(f"[sector_calibrator] get error for {sector}: {e}")
    return {**DEFAULT_THRESHOLDS, "sector": sector}


def update_sector_stats(conn, sector: str, won: bool, return_pct: float):
    """Update sector win rate after a verified outcome."""
    try:
        _ensure_sector(conn, sector)
        row = conn.execute(
            "SELECT win_rate_base, sample_count FROM sector_calibration WHERE sector=?",
            (sector,)
        ).fetchone()
        if row:
            n = row["sample_count"] + 1
            new_rate = (row["win_rate_base"] * (n - 1) + (1.0 if won else 0.0)) / n
            conn.execute(
                "UPDATE sector_calibration SET win_rate_base=?, sample_count=?, last_updated=? WHERE sector=?",
                (round(new_rate, 4), n, datetime.now().isoformat(), sector)
            )
            conn.commit()
    except Exception as e:
        logger.warning(f"[sector_calibrator] update error for {sector}: {e}")


def run_all_sector_calibration(conn, outcomes: list):
    """
    Process a batch of outcomes and update sector stats.
    outcomes: list of dicts with 'sector', 'direction_correct', 'alpha'.
    """
    for o in outcomes:
        sector = o.get("sector", "general")
        won    = o.get("direction_correct", 0) == 1 and o.get("alpha", 0) > 0
        ret    = o.get("actual_pct", 0.0)
        update_sector_stats(conn, sector, won, ret)
    logger.info(f"[sector_calibrator] Updated {len(outcomes)} sector outcomes.")
