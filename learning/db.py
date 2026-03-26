# learning/db.py — SQLite foundation for all learning modules
import sqlite3
import os
import logging

logger = logging.getLogger(__name__)

DB_PATH = "data/learning.db"

# Singleton connection cache — avoids repeated init_db() spam from thread pool workers
_conn_cache: dict = {}


def get_connection(db_path: str = DB_PATH) -> sqlite3.Connection:
    """Returns a SQLite connection with foreign keys enabled and row_factory set."""
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_db(db_path: str = DB_PATH) -> sqlite3.Connection:
    """Initialize DB, create all tables, return connection. Uses singleton per path."""
    if db_path in _conn_cache:
        return _conn_cache[db_path]
    conn = get_connection(db_path)
    _create_tables(conn)
    _conn_cache[db_path] = conn
    logger.debug("[db] Tables initialized.")
    return conn


def _create_tables(conn: sqlite3.Connection):
    """Create all learning tables if they don't exist."""
    conn.executescript("""
    -- Core prediction log
    CREATE TABLE IF NOT EXISTS predictions (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        ticker          TEXT NOT NULL,
        source          TEXT NOT NULL,           -- 'predictive' | 'murphy'
        timestamp       TEXT NOT NULL,
        entry_price     REAL NOT NULL,
        pred_score      REAL,
        components_json TEXT,                    -- JSON {ta, pattern, momentum, volume}
        signals_json    TEXT,                    -- JSON list of signal names
        regime          TEXT DEFAULT 'unknown',
        sector          TEXT DEFAULT 'general',
        target_1d_pct   REAL,
        target_3d_pct   REAL,
        target_5d_pct   REAL,
        macro_bias      TEXT,
        risk_level      INTEGER,
        verified        INTEGER DEFAULT 0        -- 0=pending, 1=done
    );

    -- Verified outcomes for each horizon
    CREATE TABLE IF NOT EXISTS outcomes (
        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
        prediction_id       INTEGER REFERENCES predictions(id),
        horizon             INTEGER NOT NULL,   -- 1, 3, or 5
        verified_at         TEXT,
        actual_price        REAL,
        actual_pct          REAL,
        benchmark_pct       REAL,               -- SPY return same period
        alpha               REAL,               -- actual_pct - benchmark_pct
        outcome             TEXT,               -- 'overperform'|'hit'|'underperform'|'miss_direction'|'miss_total'
        error_magnitude     REAL,
        direction_correct   INTEGER             -- 1 or 0
    );

    -- Technical postmortem per prediction+horizon
    CREATE TABLE IF NOT EXISTS technical_postmortem (
        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
        prediction_id       INTEGER REFERENCES predictions(id),
        horizon             INTEGER,
        missed_signals_json TEXT,               -- signals present but ignored
        false_signals_json  TEXT,               -- signals that fired wrongly
        error_category      TEXT,               -- 'direction'|'magnitude'|'timing'
        regime_mismatch     INTEGER DEFAULT 0,
        sector_issue        INTEGER DEFAULT 0,
        notes               TEXT
    );

    -- News at prediction time + impact
    CREATE TABLE IF NOT EXISTS news_impact (
        id                      INTEGER PRIMARY KEY AUTOINCREMENT,
        prediction_id           INTEGER REFERENCES predictions(id),
        ticker                  TEXT,
        news_title              TEXT,
        news_source             TEXT,
        news_category           TEXT,           -- earnings/macro/upgrade/guidance/social
        news_date               TEXT,
        sentiment               INTEGER,        -- 1=pos, -1=neg, 0=neutral
        actual_impact           REAL,           -- filled after verification
        was_predictive          INTEGER,        -- 1 if news preceded significant move
        amplified_technical     INTEGER DEFAULT 0
    );

    -- Bayesian signal weights (Beta distribution)
    CREATE TABLE IF NOT EXISTS signal_weights (
        signal_name     TEXT NOT NULL,
        regime          TEXT DEFAULT 'all',
        alpha_param     REAL DEFAULT 1.0,       -- successes (Beta alpha)
        beta_param      REAL DEFAULT 1.0,       -- failures  (Beta beta)
        total           INTEGER DEFAULT 0,
        total_alpha     REAL DEFAULT 0.0,       -- sum of alpha vs SPY
        last_updated    TEXT,
        PRIMARY KEY (signal_name, regime)
    );

    -- Pattern success stats
    CREATE TABLE IF NOT EXISTS pattern_stats (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        pattern_name    TEXT NOT NULL,
        sector          TEXT DEFAULT 'all',
        regime          TEXT DEFAULT 'all',
        total           INTEGER DEFAULT 0,
        wins            INTEGER DEFAULT 0,
        losses          INTEGER DEFAULT 0,
        win_rate        REAL DEFAULT 0.5,
        avg_return      REAL DEFAULT 0.0,
        last_updated    TEXT
    );

    -- Market regime history
    CREATE TABLE IF NOT EXISTS regime_history (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        date            TEXT NOT NULL,
        regime          TEXT NOT NULL,          -- 'crash'|'bear'|'sideways'|'bull'|'bull_hot'
        vix             REAL,
        spread_2y10y    REAL,
        spx_20d_return  REAL,
        adx_avg         REAL,
        label           TEXT
    );

    -- Per-sector calibrated thresholds
    CREATE TABLE IF NOT EXISTS sector_calibration (
        sector              TEXT PRIMARY KEY,
        rsi_overbought      REAL DEFAULT 70.0,
        rsi_oversold        REAL DEFAULT 30.0,
        volume_threshold    REAL DEFAULT 1.5,
        ma_period           INTEGER DEFAULT 50,
        min_adx             REAL DEFAULT 20.0,
        win_rate_base       REAL DEFAULT 0.5,
        sample_count        INTEGER DEFAULT 0,
        last_updated        TEXT
    );

    -- Confidence calibration bands
    CREATE TABLE IF NOT EXISTS confidence_calibration (
        bucket          TEXT PRIMARY KEY,       -- 'high'|'medium'|'low'
        predicted       INTEGER DEFAULT 0,
        actual_wins     INTEGER DEFAULT 0,
        calib_factor    REAL DEFAULT 1.0,
        last_updated    TEXT
    );

    -- Q-table for RL agent
    CREATE TABLE IF NOT EXISTS q_table (
        state           TEXT NOT NULL,          -- '<regime>_<bucket>'
        action          INTEGER NOT NULL,       -- 0=skip, 1=watch, 2=alert
        q_value         REAL DEFAULT 0.0,
        update_count    INTEGER DEFAULT 0,
        PRIMARY KEY (state, action)
    );

    -- Episodic memory for k-NN
    CREATE TABLE IF NOT EXISTS episode_memory (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        ticker          TEXT,
        timestamp       TEXT,
        regime          TEXT,
        sector          TEXT,
        features_json   TEXT,                   -- JSON list of ~15 floats
        outcome_1d      REAL,
        outcome_3d      REAL,
        outcome_5d      REAL,
        alpha_1d        REAL,
        alpha_3d        REAL,
        alpha_5d        REAL,
        labeled         INTEGER DEFAULT 0       -- 1 when outcomes are filled
    );

    -- Drift detection log
    CREATE TABLE IF NOT EXISTS drift_log (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        checked_at      TEXT,
        ks_stat         REAL,
        p_value         REAL,
        drift_detected  INTEGER,
        action_taken    TEXT,
        window_days     INTEGER,
        reference_days  INTEGER
    );

    -- Error pattern library
    CREATE TABLE IF NOT EXISTS error_patterns (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        pattern_key     TEXT UNIQUE,
        description     TEXT,
        occurrences     INTEGER DEFAULT 0,
        first_seen      TEXT,
        last_seen       TEXT,
        override_action TEXT,                   -- 'skip'|'reduce_50pct'|'reduce_25pct'
        conditions_json TEXT
    );

    -- Meta-feature statistics (feature combos)
    CREATE TABLE IF NOT EXISTS meta_features (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        prediction_id   INTEGER REFERENCES predictions(id),
        features_json   TEXT,                   -- normalized feature vector JSON
        label           INTEGER,                -- 1=win, 0=loss (filled after verification)
        horizon         INTEGER DEFAULT 3
    );

    -- Extended ML feature vectors (42-dim per LightGBM)
    CREATE TABLE IF NOT EXISTS ml_features (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        prediction_id   INTEGER REFERENCES predictions(id),
        features_json   TEXT NOT NULL,          -- JSON list of 42 floats
        n_features      INTEGER DEFAULT 42,
        label_1d        INTEGER,                -- 1=win_1d, 0=loss_1d (filled after verification)
        label_3d        INTEGER,
        horizon         INTEGER DEFAULT 1,
        created_at      TEXT NOT NULL,
        labeled_at      TEXT
    );

    -- Walk-forward validation results
    CREATE TABLE IF NOT EXISTS wf_results (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        computed_at     TEXT NOT NULL,
        n_windows       INTEGER,
        mean_auc_oos    REAL,
        std_auc_oos     REAL,
        global_auc      REAL,
        stability       REAL,
        has_edge        INTEGER,
        full_json       TEXT
    );

    -- CMA-ES weight optimization history
    CREATE TABLE IF NOT EXISTS weight_opt_history (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        optimized_at    TEXT NOT NULL,
        sharpe          REAL,
        n_samples       INTEGER,
        weights_json    TEXT,
        source          TEXT DEFAULT 'cma_es'
    );

    -- Supervisor: agent health log
    CREATE TABLE IF NOT EXISTS agent_health (
        id                   INTEGER PRIMARY KEY AUTOINCREMENT,
        agent_name           TEXT NOT NULL,
        checked_at           TEXT NOT NULL,
        json_path            TEXT NOT NULL,
        file_exists          INTEGER DEFAULT 0,
        file_age_min         REAL,
        is_stale             INTEGER DEFAULT 0,
        consecutive_failures INTEGER DEFAULT 0,
        recovery_attempted   INTEGER DEFAULT 0,
        recovery_success     INTEGER DEFAULT 0,
        detail               TEXT
    );

    -- Supervisor: official track record of every pick shown to the user
    CREATE TABLE IF NOT EXISTS daily_picks_log (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        trade_date      TEXT NOT NULL,
        ticker          TEXT NOT NULL,
        source          TEXT NOT NULL,
        rank            INTEGER,
        combined_score  REAL,
        entry_price     REAL,
        regime          TEXT DEFAULT 'unknown',
        sector          TEXT DEFAULT 'general',
        signals_json    TEXT,
        ml_win_prob     REAL,
        outcome_1d_pct  REAL,
        outcome_3d_pct  REAL,
        alpha_1d        REAL,
        alpha_3d        REAL,
        outcome_label   TEXT,
        verified_at     TEXT,
        UNIQUE(trade_date, ticker, source)
    );

    -- Supervisor: weekly performance snapshots
    CREATE TABLE IF NOT EXISTS supervisor_weekly_stats (
        id                     INTEGER PRIMARY KEY AUTOINCREMENT,
        week_start             TEXT NOT NULL UNIQUE,
        computed_at            TEXT NOT NULL,
        n_picks                INTEGER DEFAULT 0,
        n_verified             INTEGER DEFAULT 0,
        win_rate_1d            REAL,
        win_rate_3d            REAL,
        avg_alpha_1d           REAL,
        avg_alpha_3d           REAL,
        sharpe_1d              REAL,
        sharpe_3d              REAL,
        best_source            TEXT,
        best_regime            TEXT,
        regime_breakdown_json  TEXT,
        source_breakdown_json  TEXT,
        report_sent            INTEGER DEFAULT 0
    );
    """)
    conn.commit()

    # Migration: aggiungi colonne ml_features se mancanti (upgrade da versioni precedenti)
    try:
        conn.execute("ALTER TABLE ml_features ADD COLUMN label_3d INTEGER")
        conn.commit()
    except Exception:
        pass  # colonna già presente
