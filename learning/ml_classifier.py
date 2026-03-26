# learning/ml_classifier.py — SetupClassifier con LightGBM + calibrazione isotonica
#
# Classifica ogni setup come P(guadagno >= 1.5% in 1 giorno).
# Se LightGBM non è installato, ricade sul meta_learner logistic regression.
#
# Training: Walk-Forward con TimeSeriesSplit (mai dati futuri per validazione).
# Calibrazione: isotonica su test set tenuto fuori dal training.

import json
import logging
import os
from datetime import datetime
from typing import Optional, Tuple

import numpy as np

from learning.feature_extractor import FEATURE_NAMES, build_feature_vector

logger = logging.getLogger(__name__)

MODEL_PATH = "data/lgb_model.pkl"
CALIB_PATH = "data/lgb_calibrator.pkl"
META_PATH  = "data/ml_meta.json"
MIN_SAMPLES = 150    # minimo per training LightGBM
MIN_SAMPLES_FOLD = 20

# Check dipendenze opzionali
try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    logger.info("[ml_classifier] LightGBM non disponibile — installa con: pip install lightgbm")

try:
    from sklearn.isotonic import IsotonicRegression
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import roc_auc_score, brier_score_loss
    HAS_SKL = True
except ImportError:
    HAS_SKL = False
    logger.info("[ml_classifier] scikit-learn non disponibile — installa con: pip install scikit-learn")


class SetupClassifier:
    """
    Classifica la probabilità di successo (P(gain_1d >= 1.5%)) di ogni setup.

    In ordine di preferenza:
      1. LightGBM + calibrazione isotonica  (se lightgbm + sklearn installati)
      2. Logistic regression da meta_learner (fallback, nessuna dipendenza extra)
      3. 0.5 (fallback finale se nessun modello disponibile)
    """

    def __init__(self):
        self.model:      Optional[object] = None
        self.calibrator: Optional[object] = None
        self.meta:       dict = {}
        self._load()

    # ── Persistenza ──────────────────────────────────────────────────────────

    def _load(self):
        import pickle
        for attr, path in [("model", MODEL_PATH), ("calibrator", CALIB_PATH)]:
            if os.path.exists(path):
                try:
                    with open(path, "rb") as f:
                        setattr(self, attr, pickle.load(f))
                except Exception as e:
                    logger.warning(f"[ml_classifier] load {path}: {e}")
        if os.path.exists(META_PATH):
            try:
                with open(META_PATH) as f:
                    self.meta = json.load(f)
            except Exception:
                pass

    def _save(self):
        import pickle
        os.makedirs("data", exist_ok=True)
        for attr, path in [("model", MODEL_PATH), ("calibrator", CALIB_PATH)]:
            obj = getattr(self, attr)
            if obj is not None:
                try:
                    with open(path, "wb") as f:
                        pickle.dump(obj, f)
                except Exception as e:
                    logger.warning(f"[ml_classifier] save {path}: {e}")
        with open(META_PATH, "w", encoding="utf-8") as f:
            json.dump(self.meta, f, indent=2)

    # ── Predizione ───────────────────────────────────────────────────────────

    def predict_proba(self, fv: np.ndarray) -> float:
        """
        Ritorna P(success_1d) calibrata [0.05, 0.95].
        Fallback automatico a meta_learner se LightGBM non disponibile.
        """
        # 1. Prova LightGBM + calibrazione
        if self.model is not None and self.calibrator is not None and HAS_LGB:
            try:
                x = fv.reshape(1, -1)
                raw = float(self.model.predict_proba(x)[0, 1])
                cal = float(self.calibrator.predict([raw])[0])
                return round(float(np.clip(cal, 0.05, 0.95)), 3)
            except Exception as e:
                logger.debug(f"[ml_classifier] lgb predict error: {e}")

        # 2. Fallback: meta_learner logistic regression (sempre disponibile)
        try:
            from learning.meta_learner import predict_win_probability, build_feature_vector as bfv_old
            # Usa i primi 12 elementi del vettore esteso che corrispondono alle
            # feature del meta_learner (compatibilità con il vettore legacy)
            return predict_win_probability(fv[:12].tolist())
        except Exception:
            pass

        return 0.5

    # ── Training ─────────────────────────────────────────────────────────────

    def train(self, conn) -> dict:
        """
        Addestra il classificatore su tutti i dati disponibili in ml_features.
        Usa walk-forward TimeSeriesSplit per validazione OOS.
        Salva il modello se AUC_OOS > 0.54.
        """
        if not HAS_LGB or not HAS_SKL:
            return self._train_logistic_fallback(conn)

        # Carica dati
        rows = conn.execute(
            """SELECT mf.features_json, mf.label_1d, mf.created_at
               FROM ml_features mf
               WHERE mf.label_1d IS NOT NULL
               ORDER BY mf.created_at ASC"""
        ).fetchall()

        if len(rows) < MIN_SAMPLES:
            logger.info(f"[ml_classifier] {len(rows)} campioni — minimo {MIN_SAMPLES}")
            return {"trained": False, "n_samples": len(rows),
                    "reason": f"need {MIN_SAMPLES} samples"}

        X_list, y_list, dates_list = [], [], []
        for row in rows:
            try:
                feat = json.loads(row["features_json"])
                if len(feat) == len(FEATURE_NAMES):
                    X_list.append(feat)
                    y_list.append(float(row["label_1d"]))
                    dates_list.append(row["created_at"])
            except Exception:
                continue

        if len(X_list) < MIN_SAMPLES:
            return {"trained": False, "n_samples": len(X_list)}

        X = np.array(X_list, dtype=np.float32)
        y = np.array(y_list, dtype=np.float32)

        # 80/20 split temporale
        split     = int(len(X) * 0.80)
        X_cv, X_test = X[:split], X[split:]
        y_cv, y_test = y[:split], y[split:]

        # LightGBM params anti-overfitting per dataset finanziari
        params = dict(
            objective        = "binary",
            metric           = "auc",
            n_estimators     = 600,
            learning_rate    = 0.025,
            num_leaves       = 15,          # basso → meno overfitting
            min_child_samples= 25,
            subsample        = 0.75,
            colsample_bytree = 0.65,
            reg_alpha        = 0.15,
            reg_lambda       = 0.60,
            class_weight     = "balanced",
            random_state     = 42,
            n_jobs           = -1,
            verbose          = -1,
        )
        model = lgb.LGBMClassifier(**params)

        # Walk-forward CV per stimare le performance OOS
        tscv    = TimeSeriesSplit(n_splits=5)
        cv_aucs = []
        for tr_idx, val_idx in tscv.split(X_cv):
            X_tr, X_val = X_cv[tr_idx], X_cv[val_idx]
            y_tr, y_val = y_cv[tr_idx], y_cv[val_idx]
            if len(X_tr) < MIN_SAMPLES_FOLD or len(np.unique(y_val)) < 2:
                continue
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(40, verbose=False),
                           lgb.log_evaluation(-1)],
            )
            p = model.predict_proba(X_val)[:, 1]
            cv_aucs.append(roc_auc_score(y_val, p))

        mean_cv_auc = float(np.mean(cv_aucs)) if cv_aucs else 0.5

        # Training finale su tutto il CV set
        model.fit(X_cv, y_cv)

        # Calibrazione isotonica su test set (mai visto dal modello)
        if len(np.unique(y_test)) > 1:
            prob_test = model.predict_proba(X_test)[:, 1]
            calib = IsotonicRegression(out_of_bounds="clip")
            calib.fit(prob_test, y_test)
            prob_cal  = calib.predict(prob_test)
            auc_test  = roc_auc_score(y_test, prob_cal)
            brier     = brier_score_loss(y_test, prob_cal)
        else:
            calib    = None
            auc_test = 0.5
            brier    = 0.25

        # Salva solo se c'è edge reale
        if auc_test >= 0.54 or mean_cv_auc >= 0.54:
            self.model      = model
            self.calibrator = calib

            # Feature importance (top 10)
            fi = dict(zip(FEATURE_NAMES,
                          model.feature_importances_.tolist()))
            top10 = dict(sorted(fi.items(), key=lambda x: x[1], reverse=True)[:10])

            self.meta = {
                "trained_at":   datetime.now().isoformat(),
                "n_train":      len(X_cv),
                "n_test":       len(X_test),
                "cv_auc_mean":  round(mean_cv_auc, 3),
                "cv_auc_std":   round(float(np.std(cv_aucs)) if cv_aucs else 0, 3),
                "test_auc":     round(auc_test, 3),
                "test_brier":   round(brier, 3),
                "top_features": top10,
                "has_edge":     auc_test >= 0.56,
            }
            self._save()
            logger.info(
                f"[ml_classifier] ✅ Modello salvato — "
                f"CV_AUC={mean_cv_auc:.3f} TEST_AUC={auc_test:.3f} "
                f"BRIER={brier:.3f} N={len(X)}"
            )
            return {"trained": True, **self.meta}
        else:
            logger.warning(
                f"[ml_classifier] AUC troppo bassa (CV={mean_cv_auc:.3f} "
                f"TEST={auc_test:.3f}) — modello non salvato"
            )
            return {"trained": False, "cv_auc": mean_cv_auc,
                    "test_auc": auc_test, "n_samples": len(X)}

    def _train_logistic_fallback(self, conn) -> dict:
        """Fallback: richiama il meta_learner esistente."""
        try:
            from learning.meta_learner import train_meta_model
            result = train_meta_model(conn)
            logger.info(f"[ml_classifier] Logistic fallback training: {result}")
            return result
        except Exception as e:
            logger.warning(f"[ml_classifier] logistic fallback failed: {e}")
            return {"trained": False, "reason": str(e)}


# ── Singleton globale ─────────────────────────────────────────────────────────
_classifier: Optional[SetupClassifier] = None


def get_classifier() -> SetupClassifier:
    global _classifier
    if _classifier is None:
        _classifier = SetupClassifier()
    return _classifier


def predict_setup_probability(fv: np.ndarray) -> float:
    """API pubblica — ritorna P(success_1d) per un feature vector."""
    return get_classifier().predict_proba(fv)
