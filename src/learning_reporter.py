# src/learning_reporter.py — Weekly learning system stats report
import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


def build_learning_report() -> str:
    """
    Build a Telegram message with learning system stats.
    Called on Monday morning alongside the macro calendar.
    """
    try:
        from learning.db import init_db
        conn = init_db()
        return _build_report_from_db(conn)
    except Exception as e:
        logger.warning(f"[learning_reporter] Error: {e}")
        return (
            "🧠 <b>Learning System Report</b>\n"
            "⚠️ <i>Dati insufficienti — sistema in fase di raccolta dati iniziale.</i>\n"
            "I report diventeranno significativi dopo 1-2 settimane di operatività."
        )


def _build_report_from_db(conn) -> str:
    now   = datetime.now()
    since = (now - timedelta(days=7)).isoformat()
    since_30 = (now - timedelta(days=30)).isoformat()

    msg = f"🧠 <b>LEARNING SYSTEM — Report Settimanale</b>\n"
    msg += f"📅 <i>{now.strftime('%d/%m/%Y')}</i>\n"
    msg += "━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"

    # ── Regime corrente ────────────────────────────────────────────────
    try:
        row = conn.execute(
            "SELECT regime, vix, spx_20d_return FROM regime_history ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row:
            regime_labels = {
                "crash": "💀 CRASH", "bear": "🐻 Bear",
                "sideways": "↔️ Sideways", "bull": "🐂 Bull", "bull_hot": "🔥 Bull HOT"
            }
            msg += f"📊 <b>Regime attuale:</b> {regime_labels.get(row['regime'], row['regime'])}"
            if row['vix']:
                msg += f"  (VIX {row['vix']:.1f})"
            if row['spx_20d_return']:
                sign = "+" if row['spx_20d_return'] >= 0 else ""
                msg += f"  SPX20d: {sign}{row['spx_20d_return']:.1f}%"
            msg += "\n\n"
    except Exception:
        pass

    # ── Win rate ultime 7 / 30 giorni ─────────────────────────────────
    try:
        for label, since_d in [("7 giorni", since), ("30 giorni", since_30)]:
            rows = conn.execute(
                """SELECT horizon, COUNT(*) as total,
                          SUM(direction_correct) as wins,
                          AVG(alpha) as avg_alpha
                   FROM outcomes WHERE verified_at >= ?
                   GROUP BY horizon ORDER BY horizon""",
                (since_d,)
            ).fetchall()
            if rows:
                msg += f"📈 <b>Performance ultime {label}:</b>\n"
                for r in rows:
                    wr = r['wins'] / r['total'] if r['total'] else 0
                    alpha = r['avg_alpha'] or 0
                    alpha_s = "+" if alpha >= 0 else ""
                    msg += (
                        f"   {r['horizon']}g: <code>{r['wins']}/{r['total']}</code> "
                        f"win rate <code>{wr:.0%}</code>  "
                        f"alpha vs SPY: <code>{alpha_s}{alpha:.1f}%</code>\n"
                    )
                msg += "\n"
    except Exception:
        pass

    # ── Top 3 pattern più affidabili ──────────────────────────────────
    try:
        rows = conn.execute(
            """SELECT pattern_name, win_rate, total, avg_return
               FROM pattern_stats WHERE total >= 5
               ORDER BY win_rate DESC LIMIT 3"""
        ).fetchall()
        if rows:
            msg += "🔶 <b>Pattern più affidabili (≥5 osservazioni):</b>\n"
            for r in rows:
                name = r['pattern_name'].replace('_', ' ').title()
                ret_s = "+" if r['avg_return'] >= 0 else ""
                msg += (
                    f"   • {name}: <code>{r['win_rate']:.0%}</code> win rate "
                    f"({r['total']} obs) avg: <code>{ret_s}{r['avg_return']:.1f}%</code>\n"
                )
            msg += "\n"
    except Exception:
        pass

    # ── Pesi correnti (Bayesian) ───────────────────────────────────────
    try:
        rows = conn.execute(
            """SELECT signal_name,
                      alpha_param / (alpha_param + beta_param) as win_rate,
                      total
               FROM signal_weights WHERE signal_name LIKE 'component_%' AND regime='all'
               ORDER BY win_rate DESC"""
        ).fetchall()
        if rows:
            msg += "⚖️ <b>Pesi componenti (Bayesian posterior):</b>\n"
            for r in rows:
                name = r['signal_name'].replace('component_', '').upper()
                msg += f"   {name}: <code>{r['win_rate']:.1%}</code> ({r['total']} obs)\n"
            msg += "\n"
    except Exception:
        pass

    # ── Confidenza calibrata ──────────────────────────────────────────
    try:
        rows = conn.execute("SELECT * FROM confidence_calibration").fetchall()
        if rows:
            msg += "🎯 <b>Calibrazione confidenza:</b>\n"
            for r in rows:
                if r['predicted'] > 0:
                    actual = r['actual_wins'] / r['predicted']
                    icon = "✅" if abs(actual - {"high": 0.70, "medium": 0.55, "low": 0.40}.get(r['bucket'], 0.50)) < 0.1 else "⚠️"
                    msg += (
                        f"   {icon} {r['bucket'].upper()}: "
                        f"atteso ~{'70' if r['bucket']=='high' else '55' if r['bucket']=='medium' else '40'}%  "
                        f"reale <code>{actual:.0%}</code>  ({r['predicted']} pred)\n"
                    )
            msg += "\n"
    except Exception:
        pass

    # ── Drift status ──────────────────────────────────────────────────
    try:
        row = conn.execute(
            "SELECT * FROM drift_log ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row:
            drift_icon = "🔴" if row['drift_detected'] else "🟢"
            msg += f"🌊 <b>Drift Detection:</b> {drift_icon} "
            msg += f"KS={row['ks_stat']:.3f}  p={row['p_value']:.4f}\n"
            if row['drift_detected']:
                msg += f"   ⚠️ Action: <code>{row['action_taken']}</code>\n"
            msg += "\n"
    except Exception:
        pass

    # ── Meta-model ────────────────────────────────────────────────────
    try:
        import os, json
        if os.path.exists("data/meta_model.json"):
            with open("data/meta_model.json") as f:
                model = json.load(f)
            msg += f"🤖 <b>Meta-model:</b> accuracy <code>{model.get('accuracy', 0):.1%}</code>  "
            msg += f"n={model.get('n_samples', 0)} samples\n"
            trained_at = model.get('trained_at', '')[:10]
            if trained_at:
                msg += f"   Ultimo training: <i>{trained_at}</i>\n"
            msg += "\n"
        else:
            rows_count = conn.execute("SELECT COUNT(*) FROM meta_features WHERE label IS NOT NULL").fetchone()[0]
            needed = 50 - rows_count
            if needed > 0:
                msg += f"🤖 <b>Meta-model:</b> in raccolta dati ({rows_count}/50 campioni)\n\n"
    except Exception:
        pass

    # ── Totale predizioni loggate ─────────────────────────────────────
    try:
        row = conn.execute("SELECT COUNT(*) as total, SUM(verified) as verified FROM predictions").fetchone()
        if row:
            msg += f"📋 <b>Database:</b> {row['total']} predizioni totali  |  {row['verified']} verificate\n"
    except Exception:
        pass

    msg += "\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    msg += "<i>Il sistema migliora automaticamente ogni settimana con nuovi dati reali.</i>"
    return msg
