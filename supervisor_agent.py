# supervisor_agent.py — SupervisorAgent
#
# Responsabilità:
#   A. Health monitoring:   controlla che ogni agente abbia prodotto output fresco
#   B. Auto-recovery:       rilancia i job degli agenti se l'output è scaduto
#   C. Track record:        logga i pick del Daily Digest e verifica gli outcome reali
#   D. Report settimanale:  invia su Telegram le performance della settimana
#
# Schedulato da src/scheduler.py:
#   10:05 CET lun-ven → health check + recovery (prima del Daily Digest alle 10:15)
#   02:15 CET ogni notte → verifica outcome pick passati
#   08:00 CET lunedì   → report settimanale

import asyncio
import json
import logging
import os
from datetime import datetime, timedelta, date
from typing import Optional

from src.sender import send_text_message

logger = logging.getLogger(__name__)

# ── Registro agenti da monitorare ─────────────────────────────────────────────
AGENT_REGISTRY = {
    "elite": {
        "path":        "data/elite_premarket.json",
        "max_age_min": 90,
        "label":       "Elite Agent",
    },
    "predictive": {
        "path":        "data/predictive_top100.json",
        "max_age_min": 90,
        "label":       "Predictive Agent",
    },
    "murphy": {
        "path":        "data/murphy_top20.json",
        "max_age_min": 90,
        "label":       "Murphy Agent",
    },
    "screener": {
        "path":        "data/screener_top10.json",
        "max_age_min": 90,
        "label":       "Screener",
    },
}

DIGEST_PATH            = "data/daily_digest.json"
STALE_ALERT_THRESHOLD  = 2   # avvisa Telegram dopo N fallimenti consecutivi


# ═════════════════════════════════════════════════════════════════════════════
class SupervisorAgent:

    def __init__(self, db_path: str = "data/learning.db"):
        from learning.db import init_db
        self.conn = init_db(db_path)
        self._recovery_lock = asyncio.Lock()

    # ─────────────────────────────────────────────────────────────────────────
    # A. HEALTH CHECK
    # ─────────────────────────────────────────────────────────────────────────

    async def check_agent_health(self) -> dict:
        """
        Controlla la freschezza di ogni JSON di output.
        Scrive una riga in agent_health per ogni agente.
        Ritorna {agent_name: {exists, age_min, is_stale, consecutive_failures}}.
        """
        now    = datetime.now()
        result = {}

        for name, cfg in AGENT_REGISTRY.items():
            path         = cfg["path"]
            max_age      = cfg["max_age_min"]
            exists       = os.path.exists(path)
            age_min      = None
            is_stale     = True
            detail       = ""

            if exists:
                try:
                    mtime   = os.path.getmtime(path)
                    age_min = (now.timestamp() - mtime) / 60
                    is_stale = age_min > max_age
                    detail   = f"age={age_min:.0f}min"
                except Exception as e:
                    detail = f"mtime error: {e}"
            else:
                detail = "file not found"

            # Leggi consecutive_failures dal DB
            prev = self.conn.execute(
                """SELECT consecutive_failures FROM agent_health
                   WHERE agent_name=? ORDER BY checked_at DESC LIMIT 1""",
                (name,)
            ).fetchone()
            consec = (prev["consecutive_failures"] if prev else 0)
            if is_stale:
                consec += 1
            else:
                consec = 0

            self._write_health_row(name, path, exists, age_min, is_stale, consec, detail)

            result[name] = {
                "exists":               exists,
                "age_min":              age_min,
                "is_stale":             is_stale,
                "consecutive_failures": consec,
                "detail":               detail,
            }

        return result

    def _write_health_row(self, agent_name, path, exists, age_min,
                          is_stale, consec, detail):
        try:
            self.conn.execute(
                """INSERT INTO agent_health
                   (agent_name, checked_at, json_path, file_exists,
                    file_age_min, is_stale, consecutive_failures, detail)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (agent_name, datetime.now().isoformat(), path,
                 int(exists), age_min, int(is_stale), consec, detail)
            )
            self.conn.commit()
        except Exception as e:
            logger.debug(f"[supervisor] write health row: {e}")

    # ─────────────────────────────────────────────────────────────────────────
    # B. AUTO-RECOVERY
    # ─────────────────────────────────────────────────────────────────────────

    async def recover_stale_agents(self, health: dict, job_map: dict) -> dict:
        """
        Per ogni agente risultato stale, tenta il riavvio chiamando la job function.
        job_map: {agent_name: async_job_function}
        Ritorna {agent_name: True/False} — esito recovery.
        """
        results = {}
        for name, info in health.items():
            if not info["is_stale"]:
                results[name] = True
                continue

            job_fn = job_map.get(name)
            if job_fn is None:
                logger.warning(f"[supervisor] Nessuna job function per '{name}', skip recovery.")
                continue

            async with self._recovery_lock:
                logger.info(f"[supervisor] Recovery '{name}' (consec={info['consecutive_failures']})...")
                success = False
                try:
                    await job_fn()
                    # Verifica che il file sia stato aggiornato
                    path = AGENT_REGISTRY[name]["path"]
                    if os.path.exists(path):
                        age = (datetime.now().timestamp() - os.path.getmtime(path)) / 60
                        success = age < AGENT_REGISTRY[name]["max_age_min"]
                except Exception as e:
                    logger.error(f"[supervisor] Recovery '{name}' fallita: {e}")

                # Aggiorna riga health con esito recovery
                try:
                    self.conn.execute(
                        """UPDATE agent_health SET recovery_attempted=1, recovery_success=?
                           WHERE agent_name=? AND recovery_attempted=0
                           ORDER BY checked_at DESC LIMIT 1""",
                        (int(success), name)
                    )
                    self.conn.commit()
                except Exception:
                    pass

                results[name] = success

                if success:
                    logger.info(f"[supervisor] ✅ Recovery '{name}' riuscita.")
                else:
                    logger.warning(f"[supervisor] ❌ Recovery '{name}' fallita.")
                    if info["consecutive_failures"] >= STALE_ALERT_THRESHOLD:
                        await self._send_alert(name, info["consecutive_failures"])

        return results

    async def _send_alert(self, agent_name: str, consec: int):
        label = AGENT_REGISTRY.get(agent_name, {}).get("label", agent_name)
        msg = (
            f"⚠️ <b>SUPERVISOR — Agente in Errore</b>\n"
            f"🔴 <b>{label}</b> non ha prodotto output valido.\n"
            f"Tentativi falliti consecutivi: <code>{consec}</code>\n"
            f"Verifica i log per ulteriori dettagli.\n"
            f"📅 {datetime.now().strftime('%d/%m/%Y %H:%M')}"
        )
        try:
            await send_text_message(msg)
        except Exception as e:
            logger.error(f"[supervisor] send_alert error: {e}")

    # ─────────────────────────────────────────────────────────────────────────
    # C. TRACK RECORD
    # ─────────────────────────────────────────────────────────────────────────

    def log_today_picks(self, combined: list, regime: str = "unknown") -> int:
        """Logga i pick del Daily Digest nel track record ufficiale."""
        try:
            from src.track_record import log_daily_picks
            return log_daily_picks(combined, regime=regime)
        except Exception as e:
            logger.warning(f"[supervisor] log_today_picks: {e}")
            return 0

    async def run_outcome_verification(self) -> dict:
        """Verifica asincrona degli outcome (blocca yfinance in executor)."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._verify_sync)

    def _verify_sync(self) -> dict:
        try:
            from src.track_record import verify_pick_outcomes
            return verify_pick_outcomes(self.conn)
        except Exception as e:
            logger.warning(f"[supervisor] verify_sync: {e}")
            return {"checked": 0, "newly_verified": 0, "errors": 1}

    # ─────────────────────────────────────────────────────────────────────────
    # D. REPORT SETTIMANALE
    # ─────────────────────────────────────────────────────────────────────────

    async def run_weekly_report(self) -> str:
        """
        1. Calcola stats settimana scorsa
        2. Costruisce il messaggio
        3. Invia su Telegram
        4. Segna report_sent = 1 nel DB
        """
        from src.track_record import compute_weekly_stats, build_weekly_report_message

        loop = asyncio.get_event_loop()
        stats = await loop.run_in_executor(None, compute_weekly_stats, self.conn)

        msg = build_weekly_report_message(stats)

        try:
            await send_text_message(msg)
            # Segna come inviato
            self.conn.execute(
                "UPDATE supervisor_weekly_stats SET report_sent=1 WHERE week_start=?",
                (stats.get("week_start"),)
            )
            self.conn.commit()
        except Exception as e:
            logger.error(f"[supervisor] send weekly report: {e}")

        return msg

    # ─────────────────────────────────────────────────────────────────────────
    # E. HEALTH REPORT RAPIDO (su richiesta o nightly)
    # ─────────────────────────────────────────────────────────────────────────

    def build_health_summary(self, health: dict, recovery: dict = None) -> str:
        """Messaggio Telegram sintetico sullo stato degli agenti."""
        lines = [
            "🔍 <b>SUPERVISOR — Health Check</b>",
            f"📅 {datetime.now().strftime('%d/%m/%Y %H:%M')}",
            "─────────────────────────────",
        ]
        all_ok = True
        for name, info in health.items():
            label = AGENT_REGISTRY.get(name, {}).get("label", name)
            if info["is_stale"]:
                all_ok = False
                rec = recovery.get(name) if recovery else None
                if rec is True:
                    status = "🔄 Riavviato ✅"
                elif rec is False:
                    status = "❌ Recovery fallita"
                else:
                    status = f"⚠️ Scaduto ({info['age_min']:.0f}min)" if info["age_min"] else "⚠️ File mancante"
            else:
                status = f"✅ OK ({info['age_min']:.0f}min fa)"
            lines.append(f"  {label}: {status}")

        if all_ok:
            lines.append("")
            lines.append("✅ <b>Tutti gli agenti operativi.</b>")

        return "\n".join(lines)


# ═════════════════════════════════════════════════════════════════════════════
# Singleton globale
# ═════════════════════════════════════════════════════════════════════════════

_supervisor: Optional[SupervisorAgent] = None


def get_supervisor() -> SupervisorAgent:
    global _supervisor
    if _supervisor is None:
        _supervisor = SupervisorAgent()
    return _supervisor


# ═════════════════════════════════════════════════════════════════════════════
# Job functions per lo scheduler
# ═════════════════════════════════════════════════════════════════════════════

async def job_supervisor_health_check(job_map: dict = None):
    """
    10:05 CET lun-ven.
    Controlla che tutti gli agenti abbiano prodotto output questa mattina.
    Se qualcuno è scaduto e job_map è fornito, tenta il recovery automatico.
    Invia un messaggio Telegram solo se ci sono problemi o recovery effettuati.
    """
    try:
        sup    = get_supervisor()
        health = await sup.check_agent_health()
        stale  = [k for k, v in health.items() if v["is_stale"]]

        recovery = {}
        if stale:
            logger.info(f"[supervisor] Agenti scaduti: {stale}")
            if job_map:
                recovery = await sup.recover_stale_agents(health, job_map)
            # Invia report sintetico solo se c'è qualcosa da segnalare
            summary = sup.build_health_summary(health, recovery)
            await send_text_message(summary)
        else:
            logger.info("[supervisor] ✅ Health check OK — tutti gli agenti operativi.")

    except Exception as e:
        logger.error(f"[supervisor] job_supervisor_health_check: {e}", exc_info=True)


async def job_supervisor_verify_outcomes():
    """02:15 CET ogni notte — verifica outcome dei pick passati."""
    try:
        sup    = get_supervisor()
        result = await sup.run_outcome_verification()
        logger.info(
            f"[supervisor] Outcome verification: "
            f"checked={result['checked']} verified={result['newly_verified']} "
            f"errors={result['errors']}"
        )
    except Exception as e:
        logger.error(f"[supervisor] job_supervisor_verify_outcomes: {e}", exc_info=True)


async def job_supervisor_weekly_report():
    """08:00 CET lunedì — report settimanale su Telegram."""
    try:
        sup = get_supervisor()
        msg = await sup.run_weekly_report()
        logger.info(f"[supervisor] Weekly report inviato ({len(msg)} chars).")
    except Exception as e:
        logger.error(f"[supervisor] job_supervisor_weekly_report: {e}", exc_info=True)
