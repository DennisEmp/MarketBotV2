# learning/pattern_tracker.py — Pattern success rate tracking
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


def log_pattern_outcome(conn, pattern_name: str, sector: str, regime: str,
                        won: bool, return_pct: float):
    """Log a verified outcome for a pattern."""
    try:
        row = conn.execute(
            """SELECT id, total, wins, losses, win_rate, avg_return
               FROM pattern_stats WHERE pattern_name=? AND sector=? AND regime=?""",
            (pattern_name, sector, regime)
        ).fetchone()

        if row:
            total = row["total"] + 1
            wins  = row["wins"] + (1 if won else 0)
            losses = row["losses"] + (0 if won else 1)
            win_rate = wins / total
            avg_return = (row["avg_return"] * (total - 1) + return_pct) / total
            conn.execute(
                """UPDATE pattern_stats SET total=?, wins=?, losses=?, win_rate=?, avg_return=?, last_updated=?
                   WHERE pattern_name=? AND sector=? AND regime=?""",
                (total, wins, losses, round(win_rate, 4), round(avg_return, 4),
                 datetime.now().isoformat(), pattern_name, sector, regime)
            )
        else:
            conn.execute(
                """INSERT INTO pattern_stats
                   (pattern_name, sector, regime, total, wins, losses, win_rate, avg_return, last_updated)
                   VALUES (?, ?, ?, 1, ?, ?, ?, ?, ?)""",
                (pattern_name, sector, regime,
                 1 if won else 0, 0 if won else 1,
                 1.0 if won else 0.0, return_pct, datetime.now().isoformat())
            )
        conn.commit()
    except Exception as e:
        logger.warning(f"[pattern_tracker] log error for {pattern_name}: {e}")


def get_pattern_multiplier(conn, pattern_name: str, sector: str = "all",
                           regime: str = "all", min_samples: int = 10) -> float:
    """
    Return a multiplier for a pattern based on historical win rate.
    1.0 = neutral, >1.0 = historically reliable, <1.0 = unreliable.
    Only applied when we have >= min_samples.
    """
    for s, r in [(sector, regime), ("all", regime), (sector, "all"), ("all", "all")]:
        try:
            row = conn.execute(
                """SELECT win_rate, total FROM pattern_stats
                   WHERE pattern_name=? AND sector=? AND regime=?""",
                (pattern_name, s, r)
            ).fetchone()
            if row and row["total"] >= min_samples:
                # Multiplier: 0.5 = 50% win rate = neutral, scale around 1.0
                win_rate = row["win_rate"]
                return round(0.5 + win_rate, 3)  # range 0.5 to 1.5
        except Exception:
            pass
    return 1.0  # no data: neutral multiplier


def get_top_patterns(conn, min_samples: int = 10, limit: int = 20) -> list:
    """Return top performing patterns by win rate."""
    try:
        rows = conn.execute(
            """SELECT pattern_name, sector, regime, win_rate, avg_return, total
               FROM pattern_stats WHERE total >= ?
               ORDER BY win_rate DESC LIMIT ?""",
            (min_samples, limit)
        ).fetchall()
        return [dict(r) for r in rows]
    except Exception as e:
        logger.warning(f"[pattern_tracker] get_top_patterns error: {e}")
        return []


def get_weak_patterns(conn, min_samples: int = 10, win_rate_threshold: float = 0.40) -> list:
    """Return patterns with historically low win rates (potential override candidates)."""
    try:
        rows = conn.execute(
            """SELECT pattern_name, sector, regime, win_rate, avg_return, total
               FROM pattern_stats WHERE total >= ? AND win_rate < ?
               ORDER BY win_rate ASC""",
            (min_samples, win_rate_threshold)
        ).fetchall()
        return [dict(r) for r in rows]
    except Exception as e:
        logger.warning(f"[pattern_tracker] get_weak_patterns error: {e}")
        return []
