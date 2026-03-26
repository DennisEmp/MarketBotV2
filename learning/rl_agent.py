# learning/rl_agent.py — Simple Q-learning agent
# State: regime x score_bucket, Action: 0=skip, 1=watch, 2=alert
import logging
import random
from datetime import datetime

logger = logging.getLogger(__name__)

ACTIONS = [0, 1, 2]  # 0=skip, 1=watch, 2=alert
ACTION_LABELS = {0: "skip", 1: "watch", 2: "alert"}
SCORE_BOUNDARIES = [55, 65, 75]  # produces 4 buckets
ALPHA_RL = 0.1   # Q-learning rate
GAMMA_RL = 0.9   # discount factor
EPSILON  = 0.1   # exploration rate


def _score_to_bucket(score: float) -> int:
    """Map score to bucket index 0-3."""
    for i, boundary in enumerate(SCORE_BOUNDARIES):
        if score < boundary:
            return i
    return len(SCORE_BOUNDARIES)


def encode_state(regime: str, pred_score: float) -> str:
    """Encode state as '<regime>_<bucket>' string."""
    bucket = _score_to_bucket(pred_score)
    return f"{regime}_{bucket}"


def _get_q(conn, state: str, action: int) -> float:
    """Get Q-value for state-action pair."""
    try:
        row = conn.execute(
            "SELECT q_value FROM q_table WHERE state=? AND action=?",
            (state, action)
        ).fetchone()
        return row["q_value"] if row else 0.0
    except Exception:
        return 0.0


def choose_action(conn, state: str, epsilon: float = EPSILON) -> int:
    """
    Epsilon-greedy action selection.
    Returns 0, 1, or 2.
    """
    if random.random() < epsilon:
        return random.choice(ACTIONS)

    q_values = [_get_q(conn, state, a) for a in ACTIONS]
    return q_values.index(max(q_values))


def update_q(conn, state: str, action: int, reward: float,
             next_state: str, alpha: float = ALPHA_RL, gamma: float = GAMMA_RL):
    """Standard Q-learning update."""
    try:
        current_q = _get_q(conn, state, action)
        max_next_q = max(_get_q(conn, next_state, a) for a in ACTIONS)
        new_q = current_q + alpha * (reward + gamma * max_next_q - current_q)
        new_q = round(new_q, 6)

        row = conn.execute(
            "SELECT update_count FROM q_table WHERE state=? AND action=?",
            (state, action)
        ).fetchone()

        if row:
            conn.execute(
                "UPDATE q_table SET q_value=?, update_count=? WHERE state=? AND action=?",
                (new_q, row["update_count"] + 1, state, action)
            )
        else:
            conn.execute(
                "INSERT INTO q_table (state, action, q_value, update_count) VALUES (?, ?, ?, 1)",
                (state, action, new_q)
            )
        conn.commit()
    except Exception as e:
        logger.debug(f"[rl_agent] update_q error: {e}")


def compute_reward(alpha_vs_spy: float, direction_correct: bool) -> float:
    """
    Compute RL reward.
    Positive if beat SPY, negative if missed direction entirely.
    """
    if not direction_correct:
        return -1.0
    return round(max(-1.0, min(3.0, alpha_vs_spy / 3.0)), 4)


def get_action_label(action: int) -> str:
    return ACTION_LABELS.get(action, "watch")


def update_from_outcomes(conn, outcomes: list, regime: str):
    """
    Batch update Q-table from a list of verified outcomes.
    outcomes: list of dicts with pred_score, direction_correct, alpha, outcome.
    """
    updated = 0
    for o in outcomes:
        try:
            score  = float(o.get("pred_score", 60))
            state  = encode_state(regime, score)
            action = 1  # assumed all logged predictions were "watch"
            reward = compute_reward(
                float(o.get("alpha", 0)),
                bool(o.get("direction_correct", 0))
            )
            update_q(conn, state, action, reward, state)
            updated += 1
        except Exception as e:
            logger.debug(f"[rl_agent] update_from_outcomes item error: {e}")

    if updated:
        logger.info(f"[rl_agent] Q-table updated from {updated} outcomes.")


def get_q_table_summary(conn) -> list:
    """Return Q-table as list of dicts, sorted by q_value desc."""
    try:
        rows = conn.execute(
            "SELECT state, action, q_value, update_count FROM q_table ORDER BY q_value DESC"
        ).fetchall()
        return [
            {**dict(r), "action_label": ACTION_LABELS.get(r["action"], "?")}
            for r in rows
        ]
    except Exception as e:
        logger.warning(f"[rl_agent] get_q_table_summary error: {e}")
        return []
