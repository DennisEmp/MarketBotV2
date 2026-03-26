# learning_orchestrator.py — Top-level coordinator for all learning modules
# Single integration point for predictive_agent.py and scheduler.py
import json
import logging
import os
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)

# Lazy imports — only fail gracefully
_conn = None


def _get_conn():
    global _conn
    if _conn is None:
        from learning.db import init_db
        _conn = init_db()
    return _conn


class LearningOrchestrator:

    def __init__(self, db_path: str = "data/learning.db"):
        from learning.db import init_db
        self.conn = init_db(db_path)
        self._regime_cache: Optional[str] = None
        self._regime_cache_time: Optional[datetime] = None

    # ─────────────────────────────────────────────────────────────────
    # REGIME
    # ─────────────────────────────────────────────────────────────────

    def get_current_regime(self) -> str:
        """Return cached regime (refreshed every 6h)."""
        now = datetime.now()
        if (self._regime_cache is None or
                self._regime_cache_time is None or
                (now - self._regime_cache_time).total_seconds() > 21600):
            try:
                from learning.regime_detector import get_latest_regime
                self._regime_cache = get_latest_regime(self.conn)
                self._regime_cache_time = now
            except Exception as e:
                logger.warning(f"[orchestrator] regime detection failed: {e}")
                self._regime_cache = "sideways"
        return self._regime_cache

    # ─────────────────────────────────────────────────────────────────
    # PREDICTION INGESTION
    # ─────────────────────────────────────────────────────────────────

    def log_prediction(
        self,
        ticker: str,
        source: str,
        entry_price: float,
        pred_score: float,
        components: dict,
        signals: list,
        sector: str,
        target_1d_pct: float,
        target_3d_pct: float,
        target_5d_pct: float,
        macro_bias: str = "neutral",
        risk_level: int = 5,
        news_list: list = None,
    ) -> int:
        """Log a prediction and return its DB id."""
        try:
            from learning.feedback_loop import log_prediction
            from learning.news_tracker import log_news_for_prediction
            from learning.meta_learner import build_feature_vector, store_feature_vector
            from learning.episode_memory import store_episode

            regime = self.get_current_regime()

            pred_id = log_prediction(
                self.conn, ticker, source, entry_price, pred_score,
                components, signals, regime, sector,
                target_1d_pct, target_3d_pct, target_5d_pct,
                macro_bias, risk_level
            )

            if pred_id > 0:
                # Store news context
                if news_list:
                    log_news_for_prediction(self.conn, pred_id, ticker, news_list)

                # Build and store feature vector for meta-learner
                pred_dict = {
                    "components_json": json.dumps(components),
                    "pred_score": pred_score,
                    "macro_adj": 0,
                    "rsi": components.get("rsi", 50),
                    "vol_ratio": components.get("vol_ratio", 1.0),
                    "regime": regime,
                    "sector": sector,
                    "confidence": "medium",
                }
                feat_vec = build_feature_vector(pred_dict, self.conn)
                store_feature_vector(self.conn, pred_id, feat_vec)
                store_episode(self.conn, ticker, regime, sector, feat_vec, pred_id)

            return pred_id
        except Exception as e:
            logger.warning(f"[orchestrator] log_prediction error for {ticker}: {e}")
            return -1

    def ingest_predictions(self, predictions: list, run_id: str = "", regime: str = None):
        """Batch ingest predictions (top10 or top20 from agents)."""
        if regime is None:
            regime = self.get_current_regime()
        ingested = 0
        for p in predictions:
            try:
                ticker = p.get("ticker", "")
                comps  = p.get("components", {})
                pred_id = self.log_prediction(
                    ticker      = ticker,
                    source      = p.get("source", "predictive"),
                    entry_price = float(p.get("entry_price", 0)),
                    pred_score  = float(p.get("pred_score", p.get("murphy_score", 50))),
                    components  = comps,
                    signals     = p.get("signals", []),
                    sector      = p.get("sector", "general"),
                    target_1d_pct = float(p.get("target_1d_pct", 0)),
                    target_3d_pct = float(p.get("target_3d_pct", 0)),
                    target_5d_pct = float(p.get("target_5d_pct", 0)),
                    macro_bias    = p.get("macro_bias", "neutral"),
                    risk_level    = int(p.get("risk_level", 5)),
                    news_list     = p.get("_news_context", []),
                )
                if pred_id > 0:
                    ingested += 1
            except Exception as e:
                logger.debug(f"[orchestrator] ingest error for {p.get('ticker', '?')}: {e}")
        logger.info(f"[orchestrator] Ingested {ingested}/{len(predictions)} predictions.")

    # ─────────────────────────────────────────────────────────────────
    # WEIGHT RETRIEVAL
    # ─────────────────────────────────────────────────────────────────

    def get_enriched_weights(self, regime: str = None) -> dict:
        """
        Get Bayesian posterior weights for current regime.
        Falls back to equal weights if no data.
        """
        if regime is None:
            regime = self.get_current_regime()
        try:
            from learning.bayesian_updater import get_component_weights
            weights = get_component_weights(self.conn, regime)
            # Validate
            if abs(sum(weights.values()) - 1.0) > 0.01:
                return None
            return weights
        except Exception as e:
            logger.debug(f"[orchestrator] get_enriched_weights error: {e}")
            return None

    def get_sector_thresholds(self, sector: str, regime: str = None) -> dict:
        """Proxy to sector calibrator."""
        try:
            from learning.sector_calibrator import get_sector_thresholds
            return get_sector_thresholds(self.conn, sector)
        except Exception as e:
            logger.debug(f"[orchestrator] get_sector_thresholds error: {e}")
            return {}

    # ─────────────────────────────────────────────────────────────────
    # ENRICHMENT
    # ─────────────────────────────────────────────────────────────────

    def enrich_prediction(self, pred: dict) -> dict:
        """
        Add learning metadata to a prediction dict:
        regime, confidence, meta_win_prob, rl_action, memory_estimate.
        """
        try:
            regime = self.get_current_regime()
            pred["regime"] = regime

            # Confidence calibration
            from learning.confidence_calibrator import assign_confidence
            score  = float(pred.get("pred_score", pred.get("murphy_score", 50)))
            sector = pred.get("sector", "general")
            pred["confidence"] = assign_confidence(score, regime, sector, self.conn)

            # Meta-learner win probability
            from learning.meta_learner import build_feature_vector, predict_win_probability
            feat_vec = build_feature_vector(pred, self.conn)
            pred["meta_win_prob"]  = predict_win_probability(feat_vec)
            pred["_feature_vector"] = feat_vec

            # Episode memory estimate
            from learning.episode_memory import estimate_outcome_from_memory
            mem = estimate_outcome_from_memory(self.conn, feat_vec, k=5)
            pred["memory_estimate"] = mem

            # RL action
            from learning.rl_agent import encode_state, choose_action, get_action_label
            state = encode_state(regime, score)
            action = choose_action(self.conn, state)
            pred["rl_action"] = get_action_label(action)

        except Exception as e:
            logger.debug(f"[orchestrator] enrich_prediction error: {e}")

        return pred

    def get_news_score_adjustment(self, sector: str, macro_bias: str, recent_news: list) -> float:
        """Get news-based score adjustment."""
        try:
            from learning.news_tracker import get_news_score_adjustment
            return get_news_score_adjustment(self.conn, sector, macro_bias, recent_news)
        except Exception as e:
            logger.debug(f"[orchestrator] news_score_adjustment error: {e}")
            return 0.0

    # ─────────────────────────────────────────────────────────────────
    # NIGHTLY LEARNING CYCLE
    # ─────────────────────────────────────────────────────────────────

    def run_nightly_learning(self) -> dict:
        """
        Full nightly learning pipeline. Called at 02:30 by scheduler.
        Returns summary dict.
        """
        logger.info("[LEARNING] Nightly cycle started.")
        summary = {
            "timestamp":      datetime.now().isoformat(),
            "verified":       0,
            "outcomes":       0,
            "drift_detected": False,
            "weights_reset":  False,
            "meta_trained":   False,
            "episodes_labeled": 0,
        }

        try:
            # 1. Detect and log current regime
            from learning.regime_detector import detect_current_regime
            regime = detect_current_regime(self.conn)
            self._regime_cache = regime
            self._regime_cache_time = datetime.now()
            logger.info(f"[learning] Regime: {regime}")

            # 2. Verify prediction outcomes
            from learning.feedback_loop import verify_outcomes, run_technical_postmortem
            result = verify_outcomes(self.conn)
            summary["verified"] = result.get("verified", 0)
            summary["outcomes"] = result.get("outcomes_written", 0)
            outcomes_list = result.get("outcomes", [])
            logger.info(f"[learning] Verified: {result['verified']}, outcomes: {result['outcomes_written']}")

            # 3. Technical postmortem
            postmortems = run_technical_postmortem(self.conn)
            logger.info(f"[learning] Postmortems: {len(postmortems)}")

            if outcomes_list:
                # 4. Bayesian weight updates
                from learning.bayesian_updater import update_component_outcome
                from learning.feedback_loop import get_recent_outcomes
                recent = get_recent_outcomes(self.conn, days=7)
                for o in recent:
                    try:
                        comps_str = o.get("components_json") or "{}"
                        comps = json.loads(comps_str) if isinstance(comps_str, str) else comps_str
                        won = o.get("direction_correct", 0) == 1 and o.get("alpha", 0) > 0
                        update_component_outcome(self.conn, comps, won, o.get("alpha", 0), regime)
                    except Exception as e:
                        logger.debug(f"[learning] bayesian update error: {e}")

                # 5. Pattern stats update
                from learning.pattern_tracker import log_pattern_outcome
                for o in recent:
                    try:
                        won = o.get("direction_correct", 0) == 1
                        conn_exec = self.conn.execute(
                            "SELECT components_json FROM predictions WHERE id=?",
                            (o.get("prediction_id"),)
                        ).fetchone()
                        if conn_exec:
                            comps = json.loads(conn_exec["components_json"] or "{}")
                            patterns = comps.get("pattern_names", [])
                            for pat in patterns[:3]:
                                log_pattern_outcome(
                                    self.conn, pat,
                                    o.get("sector", "general"), regime,
                                    won, o.get("actual_pct", 0)
                                )
                    except Exception as e:
                        logger.debug(f"[learning] pattern_tracker error: {e}")

                # 6. Sector calibration
                from learning.sector_calibrator import run_all_sector_calibration
                run_all_sector_calibration(self.conn, outcomes_list)

                # 7. Confidence calibration
                from learning.confidence_calibrator import log_confidence_outcome, calibrate
                for o in recent:
                    try:
                        conf = o.get("confidence", "medium")
                        won  = o.get("direction_correct", 0) == 1
                        if conf:
                            log_confidence_outcome(self.conn, conf, won)
                    except Exception:
                        pass
                calibrate(self.conn)

                # 8. News impact update
                from learning.news_tracker import update_news_impact
                for o in outcomes_list:
                    try:
                        update_news_impact(
                            self.conn,
                            o.get("pred_id", -1),
                            o.get("alpha", 0),
                            o.get("outcome", "")
                        )
                    except Exception:
                        pass

                # 9. RL Q-table update
                from learning.rl_agent import update_from_outcomes
                update_from_outcomes(self.conn, outcomes_list, regime)

            # 10. Label meta-features and episode memory
            from learning.meta_learner import label_feature_vectors
            from learning.episode_memory import label_episodes
            labeled_meta = label_feature_vectors(self.conn)
            labeled_ep   = label_episodes(self.conn)
            summary["episodes_labeled"] = labeled_ep

            # 11. Train meta model (if enough data)
            from learning.meta_learner import train_meta_model
            meta_result = train_meta_model(self.conn)
            summary["meta_trained"] = meta_result.get("trained", False)

            # 12. Drift detection
            from learning.drift_detector import check_alpha_drift, handle_drift
            drift = check_alpha_drift(self.conn)
            summary["drift_detected"] = drift.get("drift_detected", False)
            if drift.get("drift_detected"):
                handle_drift(self.conn, drift)
                summary["weights_reset"] = drift.get("action") == "reset_weights"

            # 13. Label ml_features vectors (1d and 3d horizons)
            try:
                from learning.feature_extractor import label_ml_features
                labeled_ml = label_ml_features(self.conn)
                summary["ml_features_labeled"] = labeled_ml
                logger.info(f"[learning] ml_features labeled: {labeled_ml}")
            except Exception as e:
                logger.debug(f"[learning] label_ml_features error: {e}")
                summary["ml_features_labeled"] = 0

            # 14. LightGBM training (if >= 150 labeled samples)
            try:
                from learning.ml_classifier import get_classifier
                clf = get_classifier()
                lgb_result = clf.train(self.conn)
                summary["lgb_trained"]  = lgb_result.get("trained", False)
                summary["lgb_test_auc"] = lgb_result.get("test_auc")
                logger.info(f"[learning] LightGBM training: {lgb_result}")
            except Exception as e:
                logger.debug(f"[learning] lgb training error: {e}")
                summary["lgb_trained"] = False

            # 15. Walk-forward validation (daily — quick check)
            try:
                from learning.walk_forward import run_walk_forward
                wf = run_walk_forward(self.conn)
                summary["wf_has_edge"]    = wf.get("has_edge")
                summary["wf_mean_auc"]    = wf.get("mean_auc_oos")
                if not wf.get("error"):
                    self.conn.execute(
                        """INSERT INTO wf_results
                           (computed_at, n_windows, mean_auc_oos, std_auc_oos,
                            global_auc, stability, has_edge, full_json)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                        (wf["computed_at"], wf["n_windows"], wf["mean_auc_oos"],
                         wf["std_auc_oos"], wf["global_auc"], wf["stability"],
                         int(wf["has_edge"]), json.dumps(wf))
                    )
                    self.conn.commit()
                logger.info(f"[learning] Walk-forward: has_edge={wf.get('has_edge')} "
                            f"mean_auc={wf.get('mean_auc_oos')}")
            except Exception as e:
                logger.debug(f"[learning] walk_forward error: {e}")

            logger.info(
                f"[LEARNING] Nightly cycle complete — "
                f"verified={summary['verified']} outcomes={summary['outcomes']} "
                f"drift={summary['drift_detected']} meta_trained={summary['meta_trained']} "
                f"lgb_trained={summary.get('lgb_trained', False)}"
            )

            # ── Pattern optimizer: aggiorna outcome e ricalcola pesi ───────
            try:
                from src.pattern_tracker import update_outcomes
                from src.pattern_optimizer import learn_from_history
                upd = update_outcomes((1, 30))
                opt = learn_from_history()
                summary["pattern_outcomes_updated"] = upd.get("updated_files", 0)
                summary["pattern_weights_learned"]  = opt.get("n_patterns_learned", 0)
                logger.info(
                    f"[LEARNING] Pattern optimizer: "
                    f"{upd.get('updated_files', 0)} file aggiornati, "
                    f"{opt.get('n_patterns_learned', 0)} pesi appresi."
                )
            except Exception as e:
                logger.warning(f"[orchestrator] pattern optimizer error (non-critico): {e}")

        except Exception as e:
            logger.error(f"[orchestrator] run_nightly_learning critical error: {e}", exc_info=True)

        return summary

    def run_weekly_optimization(self) -> dict:
        """
        Weekly CMA-ES weight optimization + walk-forward Telegram report.
        Called on Sunday/Monday morning by scheduler.
        """
        logger.info("[LEARNING] Weekly optimization started.")
        result = {"timestamp": datetime.now().isoformat()}

        # CMA-ES weight optimization
        try:
            from learning.weight_optimizer import optimize_weights
            opt = optimize_weights(self.conn)
            result["weight_opt"] = opt
            result["sharpe"]     = opt.get("sharpe")
            result["n_samples"]  = opt.get("n_samples")
            logger.info(f"[learning] CMA-ES done — Sharpe={opt.get('sharpe')} "
                        f"N={opt.get('n_samples')} source={opt.get('source')}")
            if not opt.get("error"):
                self.conn.execute(
                    """INSERT INTO weight_opt_history
                       (optimized_at, sharpe, n_samples, weights_json, source)
                       VALUES (?, ?, ?, ?, ?)""",
                    (result["timestamp"], opt.get("sharpe"), opt.get("n_samples"),
                     json.dumps(opt.get("weights", {})), opt.get("source", "cma_es"))
                )
                self.conn.commit()
        except Exception as e:
            logger.warning(f"[learning] CMA-ES error: {e}")
            result["weight_opt_error"] = str(e)

        # Walk-forward report for Telegram
        try:
            from learning.walk_forward import run_walk_forward, build_wf_telegram_report
            from src.sender import send_text_message
            import asyncio
            wf = run_walk_forward(self.conn)
            result["wf"] = wf
            report = build_wf_telegram_report(wf)
            asyncio.get_event_loop().run_until_complete(send_text_message(report))
            logger.info(f"[learning] Walk-forward report sent — has_edge={wf.get('has_edge')}")
        except Exception as e:
            logger.warning(f"[learning] WF report error: {e}")

        return result
