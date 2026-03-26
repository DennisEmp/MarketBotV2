# learning/walk_forward.py — Walk-Forward Validation
#
# L'unico modo corretto per validare una strategia su serie temporali.
# Mai usare random shuffle: il tempo conta.
#
# Principio:
#   Training: finestra scorrevole di 252gg
#   Test:     finestra di 21gg mai vista durante training
#   Avanza:   21gg alla volta
#
# Output: metriche aggregate OOS + report per Telegram

import json
import logging
from datetime import datetime, timedelta
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    from sklearn.metrics import roc_auc_score, brier_score_loss
    HAS_SKL = True
except ImportError:
    HAS_SKL = False


def run_walk_forward(conn, train_days: int = 252, test_days: int = 21,
                     min_train: int = 80) -> dict:
    """
    Esegue walk-forward validation sul dataset storico.
    Usa il modello meta_learner (logistic regression) su ogni finestra.

    Returns:
        dict con metriche aggregate e per-finestra, più flag has_edge.
    """
    if not HAS_SKL:
        return {"error": "scikit-learn non disponibile"}

    # Carica tutti i feature vectors con label e data
    rows = conn.execute(
        """SELECT mf.features_json, mf.label_1d, mf.created_at
           FROM ml_features mf
           WHERE mf.label_1d IS NOT NULL
           ORDER BY mf.created_at ASC"""
    ).fetchall()

    # Fallback a meta_features se ml_features è vuota
    if len(rows) < min_train:
        rows = conn.execute(
            """SELECT mf.features_json, mf.label, mf.horizon,
                      p.timestamp as created_at
               FROM meta_features mf
               JOIN predictions p ON p.id = mf.prediction_id
               WHERE mf.label IS NOT NULL
               ORDER BY p.timestamp ASC"""
        ).fetchall()
        label_key = "label"
    else:
        label_key = "label_1d"

    if len(rows) < min_train:
        return {"error": f"dati insufficienti ({len(rows)} campioni, minimo {min_train})"}

    X_all, y_all, dates_all = [], [], []
    for row in rows:
        try:
            feat = json.loads(row["features_json"])
            if feat:
                X_all.append(feat)
                y_all.append(float(row[label_key]))
                dates_all.append(datetime.fromisoformat(row["created_at"][:19]))
        except Exception:
            pass

    if len(X_all) < min_train:
        return {"error": f"parsing failed, solo {len(X_all)} campioni validi"}

    X      = np.array(X_all, dtype=np.float32)
    y      = np.array(y_all, dtype=np.float32)
    dates  = np.array(dates_all)
    unique_dates = sorted(set(d.date() for d in dates))

    windows     = []
    all_probs   = []
    all_labels  = []

    i = 0
    while True:
        if i >= len(unique_dates):
            break

        train_start = datetime.combine(unique_dates[i], datetime.min.time())
        train_end   = train_start + timedelta(days=train_days)
        test_end    = train_end   + timedelta(days=test_days)

        if test_end.date() > unique_dates[-1]:
            break

        train_mask = np.array([(train_start <= d < train_end) for d in dates])
        test_mask  = np.array([(train_end   <= d < test_end)  for d in dates])

        X_tr, y_tr = X[train_mask], y[train_mask]
        X_te, y_te = X[test_mask],  y[test_mask]

        if len(X_tr) < min_train or len(X_te) < 5:
            i += max(1, test_days // 5)
            continue

        # Normalizza con statistiche del SOLO training set
        mu  = X_tr.mean(axis=0)
        sig = X_tr.std(axis=0) + 1e-8
        X_tr_n = (X_tr - mu) / sig
        X_te_n = (X_te - mu) / sig    # stesso scaler!

        # Addestra modello semplice (logistic) per ogni finestra
        probs_te = _train_predict_logistic(X_tr_n, y_tr, X_te_n)

        if probs_te is None or len(np.unique(y_te)) < 2:
            i += max(1, test_days // 5)
            continue

        auc_oos   = roc_auc_score(y_te, probs_te)
        brier_oos = brier_score_loss(y_te, probs_te)

        windows.append({
            "train_start": str(train_start.date()),
            "test_start":  str(train_end.date()),
            "test_end":    str(test_end.date()),
            "n_train":     int(len(X_tr)),
            "n_test":      int(len(X_te)),
            "auc_oos":     round(float(auc_oos), 3),
            "brier_oos":   round(float(brier_oos), 3),
            "hit_rate":    round(float(y_te.mean()), 3),
        })

        all_probs.extend(probs_te.tolist())
        all_labels.extend(y_te.tolist())

        i += max(1, test_days // 5)

    if not windows:
        return {"error": "nessuna finestra valida prodotta"}

    all_p = np.array(all_probs)
    all_l = np.array(all_labels)
    aucs  = [w["auc_oos"] for w in windows]

    global_auc = float(roc_auc_score(all_l, all_p)) if len(np.unique(all_l)) > 1 else 0.5

    # Stabilità: quante finestre hanno AUC > 0.54
    stability = sum(1 for a in aucs if a > 0.54) / len(aucs)

    result = {
        "n_windows":       len(windows),
        "n_total_samples": len(all_p),
        "mean_auc_oos":    round(float(np.mean(aucs)), 3),
        "std_auc_oos":     round(float(np.std(aucs)), 3),
        "min_auc_oos":     round(float(np.min(aucs)), 3),
        "max_auc_oos":     round(float(np.max(aucs)), 3),
        "global_auc":      round(global_auc, 3),
        "stability":       round(stability, 2),
        "mean_brier_oos":  round(float(np.mean([w["brier_oos"] for w in windows])), 3),
        "mean_hit_rate":   round(float(np.mean([w["hit_rate"] for w in windows])), 3),
        "has_edge":        np.mean(aucs) > 0.56 and stability > 0.6,
        "windows":         windows[-10:],    # ultime 10 finestre nel report
        "computed_at":     datetime.now().isoformat(),
    }
    return result


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def _train_predict_logistic(X_tr: np.ndarray, y_tr: np.ndarray,
                             X_te: np.ndarray) -> Optional[np.ndarray]:
    """Logistic regression veloce via gradient descent per ogni finestra WF."""
    try:
        n_feat = X_tr.shape[1]
        X_b    = np.hstack([np.ones((len(X_tr), 1)), X_tr])
        X_b_te = np.hstack([np.ones((len(X_te), 1)), X_te])
        w = np.zeros(n_feat + 1)
        lr = 0.05
        for _ in range(200):
            p = _sigmoid(X_b @ w)
            w -= lr * (X_b.T @ (p - y_tr)) / len(y_tr)
        return _sigmoid(X_b_te @ w)
    except Exception:
        return None


def build_wf_telegram_report(result: dict) -> str:
    """Costruisce il report testuale per Telegram."""
    if "error" in result:
        return f"⚠️ Walk-Forward: {result['error']}"

    edge_icon = "✅" if result["has_edge"] else "⚠️"
    stab_pct  = int(result["stability"] * 100)

    lines = [
        "🔬 <b>Walk-Forward Validation Report</b>",
        f"📅 {datetime.now().strftime('%d/%m/%Y')}",
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        f"📊 Finestre OOS testate:  <code>{result['n_windows']}</code>",
        f"📈 Campioni totali:       <code>{result['n_total_samples']}</code>",
        "",
        f"🎯 <b>AUC OOS</b>",
        f"   Media:   <code>{result['mean_auc_oos']}</code>  (±{result['std_auc_oos']})",
        f"   Range:   <code>{result['min_auc_oos']} – {result['max_auc_oos']}</code>",
        f"   Globale: <code>{result['global_auc']}</code>",
        "",
        f"🎲 Stabilità modello:  <code>{stab_pct}%</code> finestre con AUC > 0.54",
        f"📉 Brier Score:        <code>{result['mean_brier_oos']}</code>  (0.25=random)",
        f"✅ Hit Rate medio:     <code>{result['mean_hit_rate']:.1%}</code>",
        "",
        f"{edge_icon} <b>Edge reale: {'SÌ' if result['has_edge'] else 'NON SUFFICIENTE'}</b>",
    ]

    if not result["has_edge"]:
        lines += [
            "",
            "💡 <i>AUC OOS &lt; 0.56 indica che il modello non ha ancora edge",
            "statisticamente robusto. Continuare ad accumulare dati.</i>",
        ]

    # Ultime 3 finestre
    recent = result.get("windows", [])[-3:]
    if recent:
        lines += ["", "📋 <b>Ultime finestre:</b>"]
        for w in recent:
            lines.append(
                f"   {w['test_start']} → {w['test_end']}: "
                f"AUC=<code>{w['auc_oos']}</code> N={w['n_test']}"
            )

    return "\n".join(lines)
