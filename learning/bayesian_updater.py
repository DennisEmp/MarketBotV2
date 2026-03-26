# learning/bayesian_updater.py — Bayesian Beta distribution signal weights
# Each signal has a Beta(alpha, beta) distribution.
# mean = alpha/(alpha+beta) is the posterior win rate.
import logging
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)

# Component names from predictive_agent
COMPONENT_NAMES = ["ta", "pattern", "momentum", "volume"]
DEFAULT_PRIOR = (1.0, 1.0)  # uniform prior — no bias


def update_signal(conn, signal_name: str, won: bool, alpha_vs_spy: float = 0.0, regime: str = "all"):
    """
    Update Bayesian parameters for a signal after an outcome.
    Won = price moved in predicted direction AND beat SPY.
    """
    try:
        row = conn.execute(
            "SELECT alpha_param, beta_param, total, total_alpha FROM signal_weights "
            "WHERE signal_name=? AND regime=?",
            (signal_name, regime)
        ).fetchone()

        if row:
            a  = row["alpha_param"] + (1.0 if won else 0.0)
            b  = row["beta_param"]  + (0.0 if won else 1.0)
            total = row["total"] + 1
            total_alpha = row["total_alpha"] + alpha_vs_spy
            conn.execute(
                """UPDATE signal_weights SET alpha_param=?, beta_param=?, total=?,
                   total_alpha=?, last_updated=? WHERE signal_name=? AND regime=?""",
                (a, b, total, total_alpha, datetime.now().isoformat(), signal_name, regime)
            )
        else:
            a = 1.0 + (1.0 if won else 0.0)
            b = 1.0 + (0.0 if won else 1.0)
            conn.execute(
                """INSERT INTO signal_weights
                   (signal_name, regime, alpha_param, beta_param, total, total_alpha, last_updated)
                   VALUES (?, ?, ?, ?, 1, ?, ?)""",
                (signal_name, regime, a, b, alpha_vs_spy, datetime.now().isoformat())
            )
        conn.commit()
    except Exception as e:
        logger.warning(f"[bayesian] update_signal error for {signal_name}: {e}")


def get_signal_weight(conn, signal_name: str, regime: str = "all") -> float:
    """
    Return posterior mean win rate for a signal.
    Falls back to 'all' regime if regime-specific not found.
    Returns value in [0, 1].
    """
    for r in [regime, "all"]:
        try:
            row = conn.execute(
                "SELECT alpha_param, beta_param FROM signal_weights WHERE signal_name=? AND regime=?",
                (signal_name, r)
            ).fetchone()
            if row:
                return row["alpha_param"] / (row["alpha_param"] + row["beta_param"])
        except Exception:
            pass
    return 0.5  # uninformative prior


def get_component_weights(conn, regime: str = "all") -> dict:
    """
    Get Bayesian posterior weights for the 4 main scoring components.
    Normalizes so they sum to 1.0.
    Falls back to equal weights if insufficient data.
    """
    raw = {}
    for comp in COMPONENT_NAMES:
        raw[comp] = get_signal_weight(conn, f"component_{comp}", regime)

    total = sum(raw.values())
    if total <= 0:
        n = len(COMPONENT_NAMES)
        return {k: 1.0 / n for k in COMPONENT_NAMES}

    return {k: round(v / total, 4) for k, v in raw.items()}


def update_component_outcome(conn, components: dict, won: bool, alpha: float, regime: str = "all"):
    """
    Update all component weights after a verified outcome.
    Components is a dict like {ta: 72.0, pattern: 65.0, momentum: 55.0, volume: 80.0}.
    A component contributed meaningfully if its score > 60.
    """
    for comp_name, score in components.items():
        if comp_name not in COMPONENT_NAMES:
            continue
        # A component "participated" if it had a significant score
        contributed = float(score) > 60.0
        if contributed:
            update_signal(conn, f"component_{comp_name}", won, alpha, regime)


def get_all_signal_stats(conn, regime: str = "all") -> list:
    """Return all signal stats as list of dicts, sorted by win rate desc."""
    try:
        rows = conn.execute(
            """SELECT signal_name, regime, alpha_param, beta_param, total,
                      alpha_param/(alpha_param+beta_param) as win_rate,
                      total_alpha / MAX(total, 1) as avg_alpha
               FROM signal_weights WHERE regime=?
               ORDER BY win_rate DESC""",
            (regime,)
        ).fetchall()
        return [dict(r) for r in rows]
    except Exception as e:
        logger.warning(f"[bayesian] get_all_signal_stats error: {e}")
        return []
