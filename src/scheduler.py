import asyncio
import logging
import yfinance as yf
import pytz
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from src.config import TIMEZONE
from src.fetcher import (fetch_market_data, fetch_macro, fetch_cnn_fear_greed,
                         fetch_put_call_ratio, fetch_earnings_today,
                         fetch_economic_calendar, fetch_copper_gold_ratio,
                         check_alerts)
from src.heatmap import build_heatmap
from src.messages import (premarket_msg, wallstreet_msg, recap_msg,
                           weekly_macro_msg, single_pick_msg)
from src.sender import send_photo_message, send_text_message
from src.screener import run_screener, _tradingview_url
from src.technical_analysis import compute_deep_analysis
from src.realtime_alerts import check_realtime_alerts
from src.chart_generator import generate_chart
from src.blacklist import check_and_clean_blacklist
from src.ai_commentary import generate_ai_commentary
from src.universe_manager import refresh_liquidity_cache, get_cache_stats
from predictive_agent import PredictiveAgent
from alert_agent import AlertAgent
from murphy_agent import MurphyAgent
from src.murphy_telegram import send_murphy_top20
from src.learning_reporter import build_learning_report
from src.unified_top25 import send_unified_top25, send_unified_short20
from src.daily_digest import send_daily_digest
from elite_agent import EliteAgent
from supervisor_agent import (
    job_supervisor_health_check,
    job_supervisor_verify_outcomes,
    job_supervisor_weekly_report,
)


# ─────────────────────────────────────────────────────────────────────────────
# SEQUENZA MATTUTINA (lun-ven):
#   08:30 → weekly macro (solo lunedì)
#   09:00 → pre-market heatmap + dati macro (INVIATO SU TELEGRAM)
#   09:15 → screener classico  ─┐
#   09:30 → predictive agent   ─┤  solo calcolo + salvataggio JSON
#   09:45 → murphy agent       ─┤  nessun messaggio Telegram individuale
#   09:45 → elite agent        ─┘
#   10:15 → DAILY DIGEST — unico messaggio con tutti i pick + bottoni interattivi
#   14:30-22:30 ogni 5min → real-time alerts
#   15:30 → Wall Street open
#   15:45 → elite post-open (ORB + VWAP + Float Factor)
#   22:00 → daily recap
#   02:00 → blacklist check + learning cycle
# ─────────────────────────────────────────────────────────────────────────────


async def job_premarket():
    try:
        df     = fetch_market_data()
        macro  = fetch_macro()
        fg     = fetch_cnn_fear_greed()
        pcr    = fetch_put_call_ratio()
        cg     = fetch_copper_gold_ratio()
        alerts = check_alerts(df, macro)
        img    = build_heatmap(df, "🌅 Global Market Heatmap — Pre-Market")
        msg    = premarket_msg(df, macro, fg, pcr, cg, alerts)
        await send_photo_message(img, msg)
        # ── AI Commentary (opzionale, decommentare se si vuole) ───────
        # picks = run_screener(top_n=3)
        # commentary = generate_ai_commentary(df, macro, fg, pcr, cg, picks)
        # if commentary:
        #     await send_text_message(commentary)
        #     logging.info("✅ AI Commentary inviato.")
        logging.info("✅ Pre-market inviato.")
    except Exception as e:
        logging.error(f"❌ job_premarket fallito: {e}", exc_info=True)


async def job_wallstreet():
    try:
        df       = fetch_market_data()
        macro    = fetch_macro()
        fg       = fetch_cnn_fear_greed()
        pcr      = fetch_put_call_ratio()
        cg       = fetch_copper_gold_ratio()
        earnings = fetch_earnings_today()
        alerts   = check_alerts(df, macro)
        img      = build_heatmap(df, "🔔 Global Market Heatmap — Wall Street Open")
        msg      = wallstreet_msg(df, macro, fg, pcr, cg, earnings, alerts)
        await send_photo_message(img, msg)
        logging.info("✅ Wall Street open inviato.")
    except Exception as e:
        logging.error(f"❌ job_wallstreet fallito: {e}", exc_info=True)


async def job_recap():
    try:
        df     = fetch_market_data()
        macro  = fetch_macro()
        fg     = fetch_cnn_fear_greed()
        pcr    = fetch_put_call_ratio()
        cg     = fetch_copper_gold_ratio()
        alerts = check_alerts(df, macro)
        img    = build_heatmap(df, "🌙 Global Market Heatmap — Daily Recap")
        msg    = recap_msg(df, macro, fg, pcr, cg, alerts)
        await send_photo_message(img, msg)
        logging.info("✅ Recap inviato.")
    except Exception as e:
        logging.error(f"❌ job_recap fallito: {e}", exc_info=True)


async def job_weekly_macro():
    try:
        events = fetch_economic_calendar()
        msg    = weekly_macro_msg(events)
        await send_text_message(msg)
        logging.info("✅ Macro calendar settimanale inviato.")
        # Learning report settimanale (solo lunedì)
        try:
            report = build_learning_report()
            await send_text_message(report)
            logging.info("✅ Learning report settimanale inviato.")
        except Exception as e:
            logging.warning(f"[learning_report] Errore: {e}")
    except Exception as e:
        logging.error(f"❌ job_weekly_macro fallito: {e}", exc_info=True)


async def job_top_picks():
    """
    Screener classico — calcola top 20 e salva in data/screener_top10.json.
    NON invia messaggi Telegram: il Daily Digest a 10:15 include questi dati.
    """
    import json, os as _os
    try:
        picks = run_screener(top_n=20)
        logging.info(f"✅ Screener completato: {len(picks)} titoli.")

        enriched = []
        for p in picks:
            try:
                raw = yf.download(p["ticker"], period="5d", interval="1d",
                                  progress=False, auto_adjust=True)
                price = 0.0
                if raw is not None and len(raw) > 0:
                    c = raw["Close"]
                    price = float(c.iloc[-1]) if hasattr(c, "iloc") else 0.0
                enriched.append({**p, "price": price})
            except Exception:
                enriched.append({**p, "price": 0.0})

        _os.makedirs("data", exist_ok=True)
        with open("data/screener_top10.json", "w", encoding="utf-8") as f:
            json.dump({"picks": enriched,
                       "ts": __import__('datetime').datetime.now().isoformat()},
                      f, indent=2, default=str)
        logging.info("✅ Screener salvato in data/screener_top10.json (top 20).")

        # Short screener
        try:
            from src.screener import run_screener_short
            short_picks = run_screener_short(top_n=20)
            with open("data/screener_short20.json", "w", encoding="utf-8") as f:
                json.dump({"picks": short_picks,
                           "ts": __import__('datetime').datetime.now().isoformat()},
                          f, indent=2, default=str)
            logging.info(f"✅ Short screener salvato: {len(short_picks)} candidati.")
        except Exception as e:
            logging.warning(f"⚠️ Short screener fallito: {e}")

    except Exception as e:
        logging.error(f"❌ job_top_picks fallito: {e}", exc_info=True)


async def job_predictive_agent():
    """
    Agent2 — Analisi predittiva bullish 1-3gg su 350 ticker.
    Esegue anche backtest sulle predizioni passate e aggiorna i pesi.
    Output: data/predictive_top100.json + data/top10_bullish.json
    """
    try:
        agent = PredictiveAgent()
        top100, top10 = await agent.run()
        if top10:
            logging.info(
                f"✅ Predictive Agent completato: {len(top100)} candidati bullish — "
                f"top pick: {top10[0]['ticker']} (score: {top10[0]['pred_score']})"
            )
        else:
            logging.warning("⚠️ Predictive Agent: nessun candidato bullish trovato.")
    except Exception as e:
        logging.error(f"❌ job_predictive_agent fallito: {e}", exc_info=True)


async def job_alert_agent():
    """
    Agent3 — Legge predictive_top100.json e invia su Telegram
    i top20 titoli con maggior potenziale di crescita futura.
    NON guarda la performance attuale, solo il pred_score predittivo.
    """
    try:
        agent = AlertAgent()
        await agent.run()
        logging.info("✅ Alert Agent completato — Top20 predizioni inviate su Telegram.")
    except Exception as e:
        logging.error(f"❌ job_alert_agent fallito: {e}", exc_info=True)


async def job_murphy_agent():
    """
    Murphy Agent — Calcola top20, salva data/murphy_top20.json.
    NON invia su Telegram: il Daily Digest a 10:15 include questi dati.
    """
    try:
        agent = MurphyAgent()
        top20 = agent.run()
        if top20:
            logging.info(f"✅ Murphy Agent completato — {len(top20)} picks calcolati.")
        else:
            logging.warning("⚠️ Murphy Agent: nessun ticker trovato.")
    except Exception as e:
        logging.error(f"❌ job_murphy_agent fallito: {e}", exc_info=True)


async def job_elite_premarket():
    """
    Elite Agent — calcola elite_score su 500 ticker, salva data/elite_premarket.json.
    NON invia su Telegram: il Daily Digest a 10:15 include questi dati.
    """
    try:
        agent = EliteAgent()
        top20 = await agent.run_premarket(send_telegram=False)
        if top20:
            logging.info(
                f"✅ Elite Agent pre-market completato — "
                f"top pick: {top20[0]['ticker']} (score: {top20[0]['elite_score']})"
            )
        else:
            logging.warning("⚠️ Elite Agent pre-market: nessun pick trovato.")
    except Exception as e:
        logging.error(f"❌ job_elite_premarket fallito: {e}", exc_info=True)


async def job_daily_digest(bot_app=None):
    """
    Daily Digest — 10:15 CET.
    Aggrega Elite + Predictive + Murphy + Screener in un unico messaggio
    con bottoni interattivi per ogni ticker.
    L'utente clicca il ticker → analisi dettagliata → sceglie timeframe → chart.
    """
    try:
        combined = await send_daily_digest(bot_app=bot_app)
        if combined:
            logging.info(
                f"✅ Daily Digest inviato — {len(combined)} ticker combinati, "
                f"top pick: {combined[0]['ticker']} (score: {combined[0]['combined_score']})"
            )
            # ── Supervisor: logga i pick nel track record ufficiale ────
            try:
                from supervisor_agent import get_supervisor
                regime = "unknown"
                try:
                    from learning_orchestrator import LearningOrchestrator
                    regime = LearningOrchestrator().get_current_regime()
                except Exception:
                    pass
                n = get_supervisor().log_today_picks(combined, regime=regime)
                logging.info(f"[supervisor] Track record: {n} pick loggati.")
            except Exception as _e:
                logging.warning(f"[supervisor] log_today_picks fallito: {_e}")
        else:
            logging.warning("⚠️ Daily Digest: nessun dato disponibile.")

        # ── Short TOP 20 — invia subito dopo il daily digest ──────────
        try:
            await send_unified_short20(bot_app=bot_app)
            logging.info("✅ Unified Short TOP20 inviato.")
        except Exception as _se:
            logging.warning(f"⚠️ Short TOP20 fallito: {_se}")

    except Exception as e:
        logging.error(f"❌ job_daily_digest fallito: {e}", exc_info=True)


async def job_elite_postopen():
    """
    Elite Agent — Post-open (15:45 CET ≈ 09:45 EST).
    Carica pre-market top 50, aggiunge ORB + VWAP intraday + Float Factor.
    Output: data/elite_postopen.json + messaggio Telegram aggiornato.
    """
    try:
        agent = EliteAgent()
        top20 = await agent.run_postopen()
        if top20:
            logging.info(
                f"✅ Elite Agent post-open completato — "
                f"top pick: {top20[0]['ticker']} (postopen_score: {top20[0].get('postopen_score')})"
            )
        else:
            logging.warning("⚠️ Elite Agent post-open: nessun pick trovato.")
    except Exception as e:
        logging.error(f"❌ job_elite_postopen fallito: {e}", exc_info=True)


async def job_realtime_alerts():
    try:
        await check_realtime_alerts()
    except Exception as e:
        logging.error(f"❌ job_realtime_alerts fallito: {e}", exc_info=True)


async def job_blacklist_check():
    try:
        result     = check_and_clean_blacklist()
        recovered  = result["recovered"]
        still_dead = result["still_dead"]
        logging.info(
            f"[blacklist] Recuperati: {len(recovered)} | "
            f"Ancora morti: {len(still_dead)}"
        )
        if recovered:
            msg = (
                f"♻️ <b>Blacklist Check — Notturno</b>\n"
                f"✅ <b>Recuperati ({len(recovered)}):</b> "
                f"{', '.join(recovered[:20])}\n"
                f"❌ <b>Ancora in blacklist:</b> {len(still_dead)}"
            )
            await send_text_message(msg)
    except Exception as e:
        logging.error(f"❌ job_blacklist_check fallito: {e}", exc_info=True)


async def job_universe_refresh():
    """
    Job settimanale (domenica 01:00): scarica l'universo globale ~50k ticker,
    verifica volume e ATR per ciascuno, salva i liquidi in data/liquid_cache.json.
    Dura ~5-10 minuti. Viene usata da Agent2 ogni giorno al posto di prefilter_by_volume.
    """
    try:
        stats_before = get_cache_stats()
        logging.info(f"[universe_refresh] Cache attuale: {stats_before}")
        count = await asyncio.get_event_loop().run_in_executor(
            None, refresh_liquidity_cache, None
        )
        msg = (
            f"🌍 <b>Universe Refresh Completato</b>\n"
            f"✅ Ticker liquidi in cache: <code>{count}</code>\n"
            f"📅 Prossimo refresh: domenica prossima"
        )
        await send_text_message(msg)
        logging.info(f"[universe_refresh] ✅ Cache aggiornata: {count} ticker liquidi.")
    except Exception as e:
        logging.error(f"❌ job_universe_refresh fallito: {e}", exc_info=True)


async def job_learning_cycle():
    """
    Ciclo notturno di apprendimento — verifica outcome predizioni
    e aggiorna tutti i modelli (Bayesian, pattern, RL, drift, LightGBM).
    """
    try:
        from learning_orchestrator import LearningOrchestrator
        orch    = LearningOrchestrator()
        summary = orch.run_nightly_learning()
        lgb_line = ""
        if summary.get("lgb_trained"):
            lgb_line = f"\n🤖 LightGBM trained — AUC: <code>{summary.get('lgb_test_auc', '—')}</code>"
        wf_line = ""
        if summary.get("wf_mean_auc") is not None:
            edge_s = "✅ Edge rilevato" if summary.get("wf_has_edge") else "⚠️ Edge insufficiente"
            wf_line = f"\n🔬 Walk-Forward: AUC=<code>{summary['wf_mean_auc']}</code>  {edge_s}"
        msg = (
            f"🧠 <b>Learning Cycle Notturno</b>\n"
            f"📊 Predizioni verificate: <code>{summary.get('verified', 0)}</code>\n"
            f"✅ Outcome scritti: <code>{summary.get('outcomes', 0)}</code>\n"
            f"🔬 Meta-model trained: <code>{summary.get('meta_trained', False)}</code>"
            f"{lgb_line}{wf_line}\n"
            f"⚠️ Drift rilevato: <code>{summary.get('drift_detected', False)}</code>\n"
            f"🔄 Pesi resettati: <code>{summary.get('weights_reset', False)}</code>"
        )
        await send_text_message(msg)
        logging.info(
            f"✅ Learning cycle completato — "
            f"verified={summary.get('verified', 0)} "
            f"drift={summary.get('drift_detected', False)} "
            f"lgb={summary.get('lgb_trained', False)}"
        )
    except Exception as e:
        logging.error(f"❌ job_learning_cycle fallito: {e}", exc_info=True)


async def job_weekly_optimization():
    """
    Ottimizzazione settimanale — domenica 03:00.
    CMA-ES per i pesi Elite Scorer + Walk-Forward report su Telegram.
    """
    try:
        from learning_orchestrator import LearningOrchestrator
        orch   = LearningOrchestrator()
        result = orch.run_weekly_optimization()
        opt    = result.get("weight_opt", {})
        sharpe = opt.get("sharpe")
        n      = opt.get("n_samples", 0)
        source = opt.get("source", "—")
        if source == "cma_es" and sharpe is not None:
            msg = (
                f"⚙️ <b>Ottimizzazione Settimanale</b>\n"
                f"🎯 CMA-ES pesi Elite Scorer\n"
                f"📈 Sharpe ottimizzato: <code>{sharpe:.3f}</code>\n"
                f"📊 Campioni usati: <code>{n}</code>\n"
                f"✅ Pesi salvati in data/optimized_weights.json"
            )
        else:
            msg = (
                f"⚙️ <b>Ottimizzazione Settimanale</b>\n"
                f"ℹ️ Sorgente pesi: <code>{source}</code> "
                f"(campioni: <code>{n}</code>)"
            )
        await send_text_message(msg)
        logging.info(f"✅ Weekly optimization completata — sharpe={sharpe} N={n} source={source}")
    except Exception as e:
        logging.error(f"❌ job_weekly_optimization fallito: {e}", exc_info=True)


def start_scheduler():
    tz        = pytz.timezone(TIMEZONE)
    scheduler = AsyncIOScheduler(timezone=tz)

    # ── Job mattutini ─────────────────────────────────────────────────
    scheduler.add_job(job_weekly_macro,      CronTrigger(day_of_week="mon",     hour=8,  minute=30, timezone=tz))
    scheduler.add_job(job_premarket,         CronTrigger(day_of_week="mon-fri", hour=9,  minute=0,  timezone=tz))
    # Agenti mattutini — solo calcolo/salvataggio JSON, nessun Telegram diretto
    scheduler.add_job(job_elite_premarket,   CronTrigger(day_of_week="mon-fri", hour=9,  minute=5,  timezone=tz))
    scheduler.add_job(job_top_picks,         CronTrigger(day_of_week="mon-fri", hour=9,  minute=15, timezone=tz))
    scheduler.add_job(job_predictive_agent,  CronTrigger(day_of_week="mon-fri", hour=9,  minute=30, timezone=tz))
    scheduler.add_job(job_murphy_agent,      CronTrigger(day_of_week="mon-fri", hour=9,  minute=45, timezone=tz))
    # Daily Digest — unico messaggio con tutti i pick + bottoni interattivi
    scheduler.add_job(job_daily_digest,      CronTrigger(day_of_week="mon-fri", hour=10, minute=15, timezone=tz))

    # ── Job pomeriggio/sera ───────────────────────────────────────────
    scheduler.add_job(job_wallstreet,        CronTrigger(day_of_week="mon-fri", hour=15, minute=30, timezone=tz))
    scheduler.add_job(job_elite_postopen,    CronTrigger(day_of_week="mon-fri", hour=15, minute=45, timezone=tz))
    scheduler.add_job(job_recap,             CronTrigger(day_of_week="mon-fri", hour=22, minute=0,  timezone=tz))

    # ── Real-time alerts ogni 5 min (14:30-22:30 CET) ─────────────────
    scheduler.add_job(
        job_realtime_alerts,
        CronTrigger(
            day_of_week = "mon-fri",
            hour        = "14-22",
            minute      = "*/5",
            timezone    = tz
        )
    )

    # ── Manutenzione notturna ─────────────────────────────────────────
    scheduler.add_job(job_blacklist_check,   CronTrigger(hour=2, minute=0,  timezone=tz))
    scheduler.add_job(job_learning_cycle,    CronTrigger(hour=2, minute=30, timezone=tz))

    # ── Refresh universo globale (domenica 01:00 — dura ~5-10 min) ───
    scheduler.add_job(
        job_universe_refresh,
        CronTrigger(day_of_week="sun", hour=1, minute=0, timezone=tz)
    )

    # ── Ottimizzazione settimanale CMA-ES (domenica 03:00) ────────────
    scheduler.add_job(
        job_weekly_optimization,
        CronTrigger(day_of_week="sun", hour=3, minute=0, timezone=tz)
    )

    # ── SupervisorAgent ───────────────────────────────────────────────
    # job_map: mappa agente → job function per auto-recovery
    _supervisor_job_map = {
        "elite":      job_elite_premarket,
        "predictive": job_predictive_agent,
        "murphy":     job_murphy_agent,
        "screener":   job_top_picks,
    }
    # Health check 10:05 lun-ven (10 min prima del Daily Digest)
    scheduler.add_job(
        job_supervisor_health_check,
        CronTrigger(day_of_week="mon-fri", hour=10, minute=5, timezone=tz),
        kwargs={"job_map": _supervisor_job_map},
    )
    # Verifica outcome ogni notte alle 02:15 (prima del learning cycle alle 02:30)
    scheduler.add_job(
        job_supervisor_verify_outcomes,
        CronTrigger(hour=2, minute=15, timezone=tz),
    )
    # Report settimanale ogni lunedì alle 08:00 (prima del macro alle 08:30)
    scheduler.add_job(
        job_supervisor_weekly_report,
        CronTrigger(day_of_week="mon", hour=8, minute=0, timezone=tz),
    )

    scheduler.start()
    logging.info("🕐 Scheduler avviato con tutti i job.")
    return scheduler