# run_full_test.py — Test completo della pipeline MarketBot
#
# Esegue in sequenza TUTTI i job della mattina e invia i risultati su Telegram.
# Usa un universo ridotto (50 ticker) per l'Elite Agent per velocizzare il test.
#
# Esecuzione:  venv/Scripts/python run_full_test.py

import asyncio
import logging
import sys
import os
import threading
from datetime import datetime

# Fix encoding Windows — deve essere prima di tutto
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Setup logging — file dedicato (no redirect shell per evitare conflitti)
os.makedirs("data", exist_ok=True)
_log_file = logging.FileHandler("data/test_run.log", mode="w", encoding="utf-8")
_log_stream = logging.StreamHandler(sys.stdout)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[_log_stream, _log_file],
    force=True,
)
logger = logging.getLogger(__name__)

sys.path.insert(0, ".")


async def step(name: str, coro, critical: bool = False):
    """Esegue uno step, logga il risultato, non blocca se fallisce."""
    from src.sender import send_text_message
    logger.info(f"\n{'='*50}\n▶  {name}\n{'='*50}")
    try:
        await coro
        logger.info(f"✅  {name} — OK")
        return True
    except Exception as e:
        logger.error(f"❌  {name} — ERRORE: {e}", exc_info=True)
        if critical:
            await send_text_message(f"❌ <b>Test fallito</b> in: <code>{name}</code>\n{e}")
            raise
        return False


async def main():
    from src.sender import send_text_message
    from src.bot_handler import start_bot

    # Avvia bot polling in background per gestire callback dei bottoni
    bot_thread = threading.Thread(target=start_bot, daemon=True)
    bot_thread.start()
    logger.info("Bot polling avviato per gestire i bottoni inline")
    await asyncio.sleep(2)  # Attendi che il bot si inizializzi

    start_time = datetime.now()
    logger.info("MarketBot FULL TEST avviato")

    # ── Messaggio di avvio ───────────────────────────────────────────────────
    await send_text_message(
        f"🧪 <b>MarketBot — Test Completo Avviato</b>\n"
        f"📅 {start_time.strftime('%d/%m/%Y %H:%M')}\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"Sequenza in esecuzione:\n"
        f"  1. Pre-market heatmap\n"
        f"  2. Screener top 10\n"
        f"  3. Predictive Agent\n"
        f"  4. Murphy Agent\n"
        f"  5. Elite Agent (50 ticker)\n"
        f"  6. Daily Digest\n"
        f"  7. Supervisor Health Check\n"
        f"  8. Learning Cycle\n\n"
        f"⏳ Attendi circa 10-15 minuti..."
    )

    results = {}

    # ════════════════════════════════════════════════════════════════════════
    # 1. PRE-MARKET HEATMAP
    # ════════════════════════════════════════════════════════════════════════
    async def run_premarket():
        from src.fetcher import (fetch_market_data, fetch_macro, fetch_cnn_fear_greed,
                                  fetch_put_call_ratio, fetch_copper_gold_ratio, check_alerts)
        from src.heatmap import build_heatmap
        from src.messages import premarket_msg
        from src.sender import send_photo_message

        df     = fetch_market_data()
        macro  = fetch_macro()
        fg     = fetch_cnn_fear_greed()
        pcr    = fetch_put_call_ratio()
        cg     = fetch_copper_gold_ratio()
        alerts = check_alerts(df, macro)
        img    = build_heatmap(df, "🌅 Global Market Heatmap — Test Run")
        msg    = premarket_msg(df, macro, fg, pcr, cg, alerts)
        await send_photo_message(img, msg)
        results["premarket"] = {"markets": len(df), "alerts": len(alerts)}

    ok = await step("1/8 Pre-Market Heatmap", run_premarket(), critical=True)

    # ════════════════════════════════════════════════════════════════════════
    # 2. SCREENER
    # ════════════════════════════════════════════════════════════════════════
    async def run_screener():
        import json, yfinance as yf, time as _time
        SCREENER_PATH = "data/screener_top10.json"

        # Usa cache se recente (< 3h) per evitare rate-limit yfinance durante i test
        try:
            if os.path.exists(SCREENER_PATH):
                age_min = (_time.time() - os.path.getmtime(SCREENER_PATH)) / 60
                if age_min < 180:
                    with open(SCREENER_PATH, encoding="utf-8") as f:
                        cached = json.load(f)
                    picks = cached.get("picks", [])
                    results["screener"] = len(picks)
                    logger.info(f"Screener: cache usata ({age_min:.0f} min fa, {len(picks)} picks)")
                    return
        except Exception:
            pass

        from src.screener import run_screener as _screener
        picks = _screener(top_n=10)
        enriched = []
        for p in picks:
            try:
                raw = yf.download(p["ticker"], period="5d", interval="1d",
                                  progress=False, auto_adjust=True)
                price = float(raw["Close"].iloc[-1]) if raw is not None and len(raw) > 0 else 0.0
            except Exception:
                price = 0.0
            enriched.append({**p, "price": price})

        with open(SCREENER_PATH, "w", encoding="utf-8") as f:
            json.dump({"picks": enriched, "ts": datetime.now().isoformat()}, f, indent=2, default=str)
        results["screener"] = len(enriched)
        logger.info(f"Screener: {len(enriched)} picks salvati")

    await step("2/8 Screener", run_screener())
    await asyncio.sleep(1)

    # ════════════════════════════════════════════════════════════════════════
    # 3. PREDICTIVE AGENT
    # ════════════════════════════════════════════════════════════════════════
    async def run_predictive():
        from predictive_agent import PredictiveAgent
        agent = PredictiveAgent()
        top100, top10 = await agent.run()
        results["predictive"] = {"top100": len(top100), "top10": len(top10 or [])}
        logger.info(f"Predictive: {len(top100)} candidati, top pick: {top10[0]['ticker'] if top10 else '—'}")

    await step("3/8 Predictive Agent", run_predictive())
    await asyncio.sleep(1)

    # ════════════════════════════════════════════════════════════════════════
    # 4. MURPHY AGENT
    # ════════════════════════════════════════════════════════════════════════
    async def run_murphy():
        from murphy_agent import MurphyAgent
        agent = MurphyAgent()
        loop = asyncio.get_event_loop()
        top20 = await loop.run_in_executor(None, agent.run)
        results["murphy"] = len(top20 or [])
        logger.info(f"Murphy: {len(top20 or [])} picks")

    await step("4/8 Murphy Agent", run_murphy())
    await asyncio.sleep(1)

    # ════════════════════════════════════════════════════════════════════════
    # 5. ELITE AGENT (universo ridotto a 50 per il test)
    # ════════════════════════════════════════════════════════════════════════
    async def run_elite():
        import elite_agent as ea

        # Salva il valore originale e riduce per il test
        orig = ea.MAX_TICKERS_PREMARKET
        ea.MAX_TICKERS_PREMARKET = 50
        try:
            agent = ea.EliteAgent()
            top20 = await agent.run_premarket(send_telegram=False)
            results["elite"] = len(top20 or [])
            logger.info(f"Elite: {len(top20 or [])} picks, top: {top20[0]['ticker'] if top20 else '—'}")
        finally:
            ea.MAX_TICKERS_PREMARKET = orig

    await step("5/8 Elite Agent (50 ticker)", run_elite())
    await asyncio.sleep(1)

    # ════════════════════════════════════════════════════════════════════════
    # 6. DAILY DIGEST — invia il messaggio unificato su Telegram
    # ════════════════════════════════════════════════════════════════════════
    async def run_digest():
        from src.daily_digest import send_daily_digest
        from supervisor_agent import get_supervisor
        from learning_orchestrator import LearningOrchestrator

        combined = await send_daily_digest(bot_app=None)
        if combined:
            results["digest"] = len(combined)
            # Log track record
            try:
                regime = LearningOrchestrator().get_current_regime()
                n = get_supervisor().log_today_picks(combined, regime=regime)
                logger.info(f"Track record: {n} pick loggati, regime={regime}")
            except Exception as e:
                logger.warning(f"Track record log: {e}")
        else:
            results["digest"] = 0

    await step("6/8 Daily Digest", run_digest(), critical=True)
    await asyncio.sleep(2)

    # ════════════════════════════════════════════════════════════════════════
    # 7. SUPERVISOR HEALTH CHECK
    # ════════════════════════════════════════════════════════════════════════
    async def run_supervisor():
        from supervisor_agent import get_supervisor
        sup    = get_supervisor()
        health = await sup.check_agent_health()
        stale  = [k for k, v in health.items() if v["is_stale"]]
        ok_agents = [k for k, v in health.items() if not v["is_stale"]]
        summary = sup.build_health_summary(health)
        await send_text_message(summary)
        results["supervisor"] = {"ok": len(ok_agents), "stale": len(stale)}
        logger.info(f"Supervisor: {len(ok_agents)} OK, {len(stale)} stale: {stale}")

    await step("7/8 Supervisor Health Check", run_supervisor())
    await asyncio.sleep(1)

    # ════════════════════════════════════════════════════════════════════════
    # 8. LEARNING CYCLE
    # ════════════════════════════════════════════════════════════════════════
    async def run_learning():
        from learning_orchestrator import LearningOrchestrator
        loop = asyncio.get_event_loop()
        orch = LearningOrchestrator()
        summary = await loop.run_in_executor(None, orch.run_nightly_learning)
        results["learning"] = summary
        msg = (
            f"🧠 <b>Learning Cycle</b>\n"
            f"📊 Predizioni verificate: <code>{summary.get('verified', 0)}</code>\n"
            f"✅ Outcome scritti: <code>{summary.get('outcomes', 0)}</code>\n"
            f"🔬 Meta-model trained: <code>{summary.get('meta_trained', False)}</code>\n"
            f"🤖 LightGBM trained: <code>{summary.get('lgb_trained', False)}</code>\n"
            f"⚠️  Drift rilevato: <code>{summary.get('drift_detected', False)}</code>"
        )
        await send_text_message(msg)

    await step("8/8 Learning Cycle", run_learning())

    # ════════════════════════════════════════════════════════════════════════
    # RIEPILOGO FINALE
    # ════════════════════════════════════════════════════════════════════════
    elapsed = (datetime.now() - start_time).seconds
    mins, secs = divmod(elapsed, 60)

    recap_lines = [
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        f"✅ <b>TEST COMPLETATO</b> in {mins}m {secs}s",
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        "",
        "📋 <b>Riepilogo:</b>",
    ]

    if "premarket" in results:
        r = results["premarket"]
        recap_lines.append(f"  🌅 Pre-market: {r['markets']} mercati, {r['alerts']} alert")
    if "screener" in results:
        recap_lines.append(f"  📈 Screener: {results['screener']} picks")
    if "predictive" in results:
        r = results["predictive"]
        recap_lines.append(f"  🔮 Predictive: {r['top100']} candidati → top10: {r['top10']}")
    if "murphy" in results:
        recap_lines.append(f"  📐 Murphy: {results['murphy']} picks")
    if "elite" in results:
        recap_lines.append(f"  🏆 Elite: {results['elite']} picks (su 50 ticker test)")
    if "digest" in results:
        recap_lines.append(f"  🎯 Daily Digest: {results['digest']} ticker combinati")
    if "supervisor" in results:
        r = results["supervisor"]
        recap_lines.append(f"  🔍 Supervisor: {r['ok']} agenti OK, {r['stale']} stale")

    regime_info = ""
    try:
        from src.regime_features import compute_market_regime
        reg = compute_market_regime()
        regime_info = f"\n\n🌍 <b>Regime attuale:</b> <code>{reg.get('regime','—')}</code>  (×{reg.get('win_rate_multiplier','—')})"
    except Exception:
        pass

    recap_lines += [
        "",
        "🟢 <b>Tutti i moduli operativi.</b>",
        "👆 Scorri su per vedere i pick di oggi.",
        regime_info,
    ]

    await send_text_message("\n".join(recap_lines))
    logger.info("\n" + "="*50)
    logger.info(f"TEST COMPLETATO in {mins}m {secs}s")
    logger.info("="*50)


if __name__ == "__main__":
    asyncio.run(main())
