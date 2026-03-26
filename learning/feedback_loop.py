# learning/feedback_loop.py — Prediction logging and outcome verification
import json
import logging
import time
from datetime import datetime, timedelta
from typing import Optional

import yfinance as yf
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

_SPY_CACHE: dict = {"date": None, "data": None}


def _get_spy_return(start_date: str, end_date: str) -> float:
    """Download SPY return over a date range. Cached for the session."""
    global _SPY_CACHE
    try:
        spy = yf.download("SPY", start=start_date, end=end_date,
                          interval="1d", progress=False, auto_adjust=True)
        if isinstance(spy.columns, pd.MultiIndex):
            spy.columns = spy.columns.get_level_values(0)
        closes = spy["Close"].dropna()
        if len(closes) >= 2:
            return float((closes.iloc[-1] - closes.iloc[0]) / closes.iloc[0] * 100)
    except Exception as e:
        logger.debug(f"[feedback] SPY fetch error: {e}")
    return 0.0


def classify_outcome(actual_pct: float, target_pct: float, benchmark_pct: float) -> str:
    """
    Classify the outcome of a prediction.

    Cases:
    - overperform : direction correct AND exceeded target by >50%
    - hit         : direction correct AND within ±50% of target
    - underperform: direction correct BUT missed target by >50%
    - miss_direction: wrong direction but small (<3% absolute)
    - miss_total  : wrong direction AND significant move (>3% absolute)
    """
    direction_correct = (actual_pct > 0 and target_pct > 0) or (actual_pct < 0 and target_pct < 0)

    if not direction_correct:
        if abs(actual_pct) > 3:
            return "miss_total"
        return "miss_direction"

    if abs(target_pct) > 0:
        ratio = actual_pct / target_pct
        if ratio >= 1.5:
            return "overperform"
        if ratio >= 0.5:
            return "hit"
    return "underperform"


def log_prediction(
    conn,
    ticker: str,
    source: str,
    entry_price: float,
    pred_score: float,
    components: dict,
    signals: list,
    regime: str,
    sector: str,
    target_1d_pct: float,
    target_3d_pct: float,
    target_5d_pct: float,
    macro_bias: str = "neutral",
    risk_level: int = 5,
) -> int:
    """
    Log a new prediction to DB. Returns the prediction ID.
    """
    try:
        cur = conn.execute(
            """INSERT INTO predictions
               (ticker, source, timestamp, entry_price, pred_score,
                components_json, signals_json, regime, sector,
                target_1d_pct, target_3d_pct, target_5d_pct,
                macro_bias, risk_level, verified)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)""",
            (ticker, source, datetime.now().isoformat(), entry_price, pred_score,
             json.dumps(components), json.dumps(signals), regime, sector,
             target_1d_pct, target_3d_pct, target_5d_pct,
             macro_bias, risk_level)
        )
        conn.commit()
        pred_id = cur.lastrowid
        logger.debug(f"[feedback] Logged prediction #{pred_id} for {ticker}")
        return pred_id
    except Exception as e:
        logger.error(f"[feedback] log_prediction error: {e}")
        return -1


def verify_outcomes(conn) -> dict:
    """
    Find all unverified predictions old enough to check (>= 1 day),
    download actual prices, compute outcomes for 1/3/5 day horizons,
    write to outcomes table and update technical postmortem.

    Returns summary dict.
    """
    now = datetime.now()

    # Get unverified predictions
    pending = conn.execute(
        """SELECT * FROM predictions WHERE verified = 0
           ORDER BY timestamp ASC LIMIT 200"""
    ).fetchall()

    if not pending:
        logger.info("[feedback] No pending predictions to verify.")
        return {"verified": 0, "skipped": 0}

    verified_count = 0
    skipped_count = 0
    outcomes_written = []

    for pred in pending:
        pred_id = pred["id"]
        ticker = pred["ticker"]
        try:
            ts = datetime.fromisoformat(pred["timestamp"])
            age_days = (now - ts).total_seconds() / 86400

            # Need at least 1 trading day
            if age_days < 1.0:
                skipped_count += 1
                continue

            # Download price data from prediction date
            start = (ts - timedelta(hours=1)).strftime("%Y-%m-%d")
            end   = (ts + timedelta(days=8)).strftime("%Y-%m-%d")

            df = yf.download(ticker, start=start, end=end,
                             interval="1d", progress=False, auto_adjust=True)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            closes = df["Close"].dropna()
            if len(closes) < 2:
                skipped_count += 1
                continue

            entry_price = float(pred["entry_price"])
            horizons_done = 0

            for horizon in [1, 3, 5]:
                if age_days < horizon:
                    continue  # not enough time has passed

                # Check if this horizon already verified
                existing = conn.execute(
                    "SELECT id FROM outcomes WHERE prediction_id=? AND horizon=?",
                    (pred_id, horizon)
                ).fetchone()
                if existing:
                    horizons_done += 1
                    continue

                if len(closes) <= horizon:
                    continue

                actual_price = float(closes.iloc[horizon])
                actual_pct   = (actual_price - entry_price) / entry_price * 100

                # Benchmark: SPY over same period
                spy_start = closes.index[0].strftime("%Y-%m-%d")
                spy_end   = closes.index[min(horizon, len(closes)-1)].strftime("%Y-%m-%d")
                benchmark_pct = _get_spy_return(spy_start, spy_end)
                alpha = actual_pct - benchmark_pct

                target_pct = {1: pred["target_1d_pct"], 3: pred["target_3d_pct"], 5: pred["target_5d_pct"]}.get(horizon, 0)
                if target_pct is None:
                    target_pct = pred["target_1d_pct"] or 0

                outcome = classify_outcome(actual_pct, float(target_pct), benchmark_pct)
                direction_correct = 1 if outcome not in ("miss_direction", "miss_total") else 0
                error_magnitude = abs(actual_pct - float(target_pct))

                conn.execute(
                    """INSERT INTO outcomes
                       (prediction_id, horizon, verified_at, actual_price, actual_pct,
                        benchmark_pct, alpha, outcome, error_magnitude, direction_correct)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (pred_id, horizon, now.isoformat(), actual_price, round(actual_pct, 3),
                     round(benchmark_pct, 3), round(alpha, 3), outcome,
                     round(error_magnitude, 3), direction_correct)
                )

                outcomes_written.append({
                    "ticker": ticker, "pred_id": pred_id, "horizon": horizon,
                    "outcome": outcome, "alpha": round(alpha, 3),
                    "actual_pct": round(actual_pct, 3),
                    "direction_correct": direction_correct,
                })
                horizons_done += 1

            # Mark as verified if all possible horizons done or age > 7 days
            if horizons_done > 0 or age_days > 7:
                conn.execute("UPDATE predictions SET verified=1 WHERE id=?", (pred_id,))

            conn.commit()
            verified_count += 1
            time.sleep(0.2)  # rate limit

        except Exception as e:
            logger.warning(f"[feedback] verify {ticker} #{pred_id} error: {e}")
            skipped_count += 1
            continue

    logger.info(
        f"[feedback] Verification complete: {verified_count} processed, "
        f"{len(outcomes_written)} outcomes written, {skipped_count} skipped"
    )
    return {
        "verified": verified_count,
        "outcomes_written": len(outcomes_written),
        "skipped": skipped_count,
        "outcomes": outcomes_written,
    }


def run_technical_postmortem(conn) -> list:
    """
    For newly verified outcomes (last 48h), analyze what signals
    were missed or false. Returns list of postmortem dicts.
    """
    since = (datetime.now() - timedelta(hours=48)).isoformat()

    new_outcomes = conn.execute(
        """SELECT o.*, p.ticker, p.components_json, p.signals_json,
                  p.regime, p.sector, p.entry_price
           FROM outcomes o
           JOIN predictions p ON p.id = o.prediction_id
           WHERE o.verified_at >= ?
           AND NOT EXISTS (
               SELECT 1 FROM technical_postmortem pm
               WHERE pm.prediction_id = o.prediction_id AND pm.horizon = o.horizon
           )""",
        (since,)
    ).fetchall()

    postmortems = []

    for row in new_outcomes:
        outcome = row["outcome"]
        direction_correct = row["direction_correct"]
        alpha = row["alpha"]

        # Determine error category
        if not direction_correct:
            error_category = "direction"
        elif abs(row["error_magnitude"]) > 2:
            error_category = "magnitude"
        else:
            error_category = "timing"

        # Infer missed / false signals based on outcome
        missed_signals = []
        false_signals = []

        try:
            signals = json.loads(row["signals_json"] or "[]")
        except Exception:
            signals = []

        if outcome in ("miss_total", "miss_direction"):
            # Signals fired bullishly but price dropped — they were false
            false_signals = signals[:3] if signals else []
            missed_signals = ["bearish_divergence_check", "resistance_proximity_check"]
        elif outcome == "underperform":
            missed_signals = ["volume_confirmation_stronger", "pattern_maturity_check"]
        elif outcome == "overperform":
            missed_signals = ["momentum_acceleration_signal", "news_catalyst_check"]

        pm = {
            "prediction_id": row["prediction_id"],
            "horizon":       row["horizon"],
            "missed_signals": missed_signals,
            "false_signals":  false_signals,
            "error_category": error_category,
            "regime_mismatch": 0,
            "sector_issue":   0,
            "notes": f"alpha={alpha:.2f}% | outcome={outcome}",
        }

        try:
            conn.execute(
                """INSERT INTO technical_postmortem
                   (prediction_id, horizon, missed_signals_json, false_signals_json,
                    error_category, regime_mismatch, sector_issue, notes)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (pm["prediction_id"], pm["horizon"],
                 json.dumps(pm["missed_signals"]), json.dumps(pm["false_signals"]),
                 pm["error_category"], pm["regime_mismatch"],
                 pm["sector_issue"], pm["notes"])
            )
            conn.commit()
        except Exception as e:
            logger.debug(f"[feedback] postmortem insert error: {e}")

        postmortems.append(pm)

    logger.info(f"[feedback] Technical postmortem: {len(postmortems)} records written.")
    return postmortems


def get_recent_outcomes(conn, days: int = 30) -> list:
    """Get verified outcomes from the last N days."""
    since = (datetime.now() - timedelta(days=days)).isoformat()
    rows = conn.execute(
        """SELECT o.*, p.ticker, p.sector, p.regime, p.source
           FROM outcomes o
           JOIN predictions p ON p.id = o.prediction_id
           WHERE o.verified_at >= ?
           ORDER BY o.verified_at DESC""",
        (since,)
    ).fetchall()
    return [dict(r) for r in rows]
