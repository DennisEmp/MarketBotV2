import json
import logging
import asyncio
import os
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application, CommandHandler, MessageHandler,
    CallbackQueryHandler, ContextTypes, filters
)
from src.config import TELEGRAM_TOKEN, TELEGRAM_CHAT_ID
from src.chart_pattern import generate_pattern_chart
from src.unified_top25 import load_ticker_detail, build_ticker_detail_message
from src.daily_digest import load_digest_ticker, build_digest_ticker_detail


# ── Scarica dati live yfinance per ticker non in report ───────────────────────
def _fetch_live_data(ticker: str) -> dict:
    """
    Scarica dati OHLCV recenti da yfinance e calcola indicatori base.
    Usato come fallback quando il ticker non è nei file degli agenti.
    """
    try:
        import yfinance as yf
        import numpy as np
        import pandas as pd

        df = yf.download(ticker, period="60d", interval="1d", progress=False, auto_adjust=True)
        if df is None or len(df) < 10:
            return {}

        # Normalizza colonne: yfinance recente usa MultiIndex ('Close','AAPL')
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)

        close_s = df["Close"].dropna()
        vol_s   = df["Volume"].dropna()
        if len(close_s) < 10:
            return {}

        close = close_s.values.astype(float)
        vol   = vol_s.values.astype(float)
        price = float(close[-1])

        # RSI 14
        delta = np.diff(close)
        gain  = np.where(delta > 0, delta, 0.0)
        loss  = np.where(delta < 0, -delta, 0.0)
        avg_g = float(np.mean(gain[-14:])) if len(gain) >= 14 else float(np.mean(gain))
        avg_l = float(np.mean(loss[-14:])) if len(loss) >= 14 else float(np.mean(loss))
        rsi   = round(100 - 100 / (1 + avg_g / avg_l), 1) if avg_l > 0 else 100.0

        # Volume ratio
        vol_avg   = float(np.mean(vol[-20:])) if len(vol) >= 20 else float(np.mean(vol))
        vol_ratio = round(float(vol[-1]) / vol_avg, 2) if vol_avg > 0 else 1.0

        # Trend: EMA20 vs EMA50 (su Series normalizzata)
        ema20 = float(close_s.ewm(span=20, adjust=False).mean().iloc[-1])
        ema50 = float(close_s.ewm(span=50, adjust=False).mean().iloc[-1])
        trend = "uptrend" if ema20 > ema50 else "downtrend"

        # Variazione % 5 giorni
        chg5d = round((close[-1] / close[-6] - 1) * 100, 2) if len(close) >= 6 else 0.0

        logging.info(f"[bot_handler] _fetch_live_data {ticker}: price={price:.2f} RSI={rsi} trend={trend}")
        return {
            "ticker":         ticker,
            "price":          price,
            "rsi":            rsi,
            "vol_ratio":      vol_ratio,
            "trend":          trend,
            "chg5d":          chg5d,
            "sources":        [],
            "combined_score": 0,
            "_live_fallback": True,
        }
    except Exception as e:
        logging.warning(f"[bot_handler] _fetch_live_data {ticker} FAILED: {e}")
        return {}


# ── Carica dati da tutti gli agenti per un ticker ─────────────────────────────
def _enrich_from_agents(ticker: str, detail: dict) -> dict:
    """
    Arricchisce 'detail' con dati da tutti i file JSON degli agenti.
    Se un agente ha dati per questo ticker ma non sono in 'detail', li aggiunge.
    """
    SOURCES = {
        "elite":      ("data/elite_premarket.json",   "top20",   "elite"),
        "predictive": ("data/predictive_top100.json",  "top100",  "predictive"),
        "murphy":     ("data/murphy_top20.json",        "top20",   "murphy"),
        "screener":   ("data/screener_top10.json",      "picks",   "screener"),
    }
    detail = dict(detail)  # shallow copy per non mutare l'originale
    if "sources" not in detail:
        detail["sources"] = []

    for source, (path, key, src_name) in SOURCES.items():
        # Salta se già presente
        has_data = (
            (source == "elite"      and detail.get("elite_score") is not None) or
            (source == "predictive" and detail.get("pred_score")  is not None) or
            (source == "murphy"     and detail.get("murphy_score") is not None) or
            (source == "screener"   and detail.get("screener_score") is not None)
        )
        if has_data:
            continue
        if not os.path.exists(path):
            continue
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            picks = d.get(key, [])
            for p in picks:
                if p.get("ticker") == ticker:
                    if src_name not in detail["sources"]:
                        detail["sources"].append(src_name)
                    if source == "elite":
                        detail["elite_score"]   = float(p.get("elite_score", 0))
                        detail["stage"]         = p.get("stage")
                        detail["rs_raw"]        = p.get("rs_raw", 0)
                        detail["vcp"]           = p.get("vcp_detected", False)
                        detail["oops"]          = p.get("oops", False)
                        detail["holy_grail"]    = p.get("holy_grail", False)
                        detail["sos"]           = p.get("sos", False)
                        detail["spring"]        = p.get("spring", False)
                        detail["breakout_5d"]   = p.get("breakout_5d", False)
                        detail["triple_bullish"]= p.get("triple_bullish", False)
                        detail["pocket_pivot"]  = p.get("pocket_pivot", False)
                        detail["gap_pct"]       = p.get("gap_pct", 0)
                        detail["atr"]           = p.get("atr", 0)
                        detail["scores"]        = p.get("scores", {})
                        if not detail.get("price"):
                            detail["price"]     = p.get("price", 0)
                        if not detail.get("signals"):
                            detail["signals"]   = p.get("signals", [])
                    elif source == "predictive":
                        detail["pred_score"]    = float(p.get("pred_score", 0))
                        detail["score_1d"]      = float(p.get("score_1d", p.get("pred_score", 0)))
                        detail["confidence"]    = p.get("confidence", "medium")
                        detail["meta_win_prob"] = p.get("meta_win_prob")
                        detail["rl_action"]     = p.get("rl_action", "watch")
                        if detail.get("trend") in (None, "—", ""):
                            detail["trend"]     = p.get("regime", "—")
                        if detail.get("rsi") in (None, "—", ""):
                            detail["rsi"]       = p.get("rsi", "—")
                        if detail.get("vol_ratio") in (None, "—", ""):
                            detail["vol_ratio"] = p.get("vol_ratio", "—")
                        if not detail.get("target_1d"):
                            detail["target_1d"] = p.get("target_1d_pct", 0)
                        if not detail.get("price"):
                            detail["price"]     = p.get("entry_price", 0)
                    elif source == "murphy":
                        detail["murphy_score"]  = float(p.get("murphy_score", 0))
                        if detail.get("trend") in (None, "—", ""):
                            detail["trend"]     = p.get("trend", "—")
                        if detail.get("pattern") in (None, "—", ""):
                            detail["pattern"]   = p.get("pattern", "—")
                        detail["confidence"]    = p.get("confidence", detail.get("confidence", "medium"))
                        if detail.get("rsi") in (None, "—", ""):
                            detail["rsi"]       = p.get("rsi", "—")
                        if detail.get("vol_ratio") in (None, "—", ""):
                            detail["vol_ratio"] = p.get("vol_ratio", "—")
                    elif source == "screener":
                        detail["screener_score"] = float(p.get("score", 0))
                        if detail.get("rsi") in (None, "—", ""):
                            detail["rsi"]       = p.get("rsi", "—")
                        if detail.get("vol_ratio") in (None, "—", ""):
                            detail["vol_ratio"] = p.get("vol_ratio", "—")
                    break
        except Exception as e:
            logging.debug(f"[bot_handler] enrich {source} for {ticker}: {e}")

    # Ricalcola combined_score se era 0 e ora abbiamo più fonti
    if detail.get("combined_score", 0) == 0 and detail.get("sources"):
        weights = {"elite": 0.38, "predictive": 0.28, "murphy": 0.24, "screener": 0.10}
        score_map = {
            "elite":      detail.get("elite_score", 0),
            "predictive": detail.get("pred_score", 0),
            "murphy":     detail.get("murphy_score", 0),
            "screener":   detail.get("screener_score", 0),
        }
        cs = sum(score_map.get(s, 0) * weights.get(s, 0) for s in detail["sources"])
        detail["combined_score"] = round(cs, 1)

    return detail


# ── Timeframe disponibili ─────────────────────────────────────────────────────
TIMEFRAMES = ["1m", "5m", "15m", "1h", "4h", "1D", "1W"]


# ── Stato sessione utente (ticker in attesa di timeframe) ─────────────────────
pending_ticker: dict = {}


# ── Tastiera timeframes + INFO ────────────────────────────────────────────────
def build_timeframe_keyboard(ticker: str) -> InlineKeyboardMarkup:
    """Tastiera timeframe — porta alla scelta agente, non direttamente al chart."""
    keyboard = [
        [
            InlineKeyboardButton("1m",  callback_data=f"tf|{ticker}|1m"),
            InlineKeyboardButton("5m",  callback_data=f"tf|{ticker}|5m"),
            InlineKeyboardButton("15m", callback_data=f"tf|{ticker}|15m"),
        ],
        [
            InlineKeyboardButton("1h",  callback_data=f"tf|{ticker}|1h"),
            InlineKeyboardButton("4h",  callback_data=f"tf|{ticker}|4h"),
            InlineKeyboardButton("1D",  callback_data=f"tf|{ticker}|1d"),
        ],
        [
            InlineKeyboardButton("1W",  callback_data=f"tf|{ticker}|1w"),
        ],
        [
            InlineKeyboardButton("🧠 Analisi AI",        callback_data=f"aisynth|{ticker}"),
            InlineKeyboardButton("😈 Rischi",            callback_data=f"aidevil|{ticker}"),
        ],
        [
            InlineKeyboardButton("📘 INFO INDICATORI", callback_data="info_indicatori"),
        ],
    ]
    return InlineKeyboardMarkup(keyboard)


def build_agent_keyboard(ticker: str, timeframe: str) -> InlineKeyboardMarkup:
    """Tastiera scelta agente di analisi per il chart."""
    keyboard = [
        [
            InlineKeyboardButton("🔍 Generale", callback_data=f"chart|{ticker}|{timeframe}|generale"),
            InlineKeyboardButton("📐 Murphy",   callback_data=f"chart|{ticker}|{timeframe}|murphy"),
        ],
        [
            InlineKeyboardButton("🏆 Elite",    callback_data=f"chart|{ticker}|{timeframe}|elite"),
            InlineKeyboardButton("🔮 AI",       callback_data=f"chart|{ticker}|{timeframe}|ai"),
        ],
    ]
    return InlineKeyboardMarkup(keyboard)


# ── Handler /start ────────────────────────────────────────────────────────────
async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "👋 <b>MarketBot Chart</b>\n\n"
        "Scrivi il <b>ticker</b> di un titolo per ricevere il chart con pattern.\n\n"
        "Esempi:\n"
        "  • <code>AAPL</code>\n"
        "  • <code>NVDA</code>\n"
        "  • <code>BTC-USD</code>\n"
        "  • <code>LDO.MI</code>\n\n"
        "Dopo aver scritto il ticker, scegli il timeframe.",
        parse_mode="HTML"
    )


# ── Handler testo libero (ticker) ─────────────────────────────────────────────
async def handle_ticker(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = str(update.effective_chat.id)
    text    = update.message.text.strip().upper()

    # Ignora messaggi non-ticker (troppo lunghi o con spazi)
    if len(text) > 15 or " " in text:
        return

    # Salva il ticker in attesa del timeframe
    pending_ticker[chat_id] = text

    reply_markup = build_timeframe_keyboard(text)

    # Cerca dati agenti per questo ticker
    detail = load_digest_ticker(text) or {"ticker": text, "combined_score": 0, "sources": [], "signals": []}
    detail = _enrich_from_agents(text, detail)

    if detail.get("sources"):
        intro = build_digest_ticker_detail(detail)
    else:
        intro = f"📊 <b>{text}</b> — Scegli il timeframe:"

    await update.message.reply_text(
        intro,
        parse_mode="HTML",
        reply_markup=reply_markup,
        disable_web_page_preview=True,
    )


# ── Handler bottoni inline (timeframe + INFO) ─────────────────────────────────
async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()

    data = query.data

    # ── TIMEFRAME selezionato → mostra scelta agente ──────────────────────────
    if data.startswith("tf|"):
        parts = data.split("|")
        ticker    = parts[1]
        timeframe = parts[2]
        tf_names  = {"1m":"1 minuto","5m":"5 minuti","15m":"15 minuti",
                     "1h":"1 ora","4h":"4 ore","1d":"1 giorno","1w":"1 settimana"}
        tf_label  = tf_names.get(timeframe, timeframe.upper())
        await query.message.reply_text(
            f"📊 <b>{ticker}</b>  ·  <b>{tf_label}</b>\n\n"
            f"Scegli il tipo di analisi del chart:\n\n"
            f"  🔍 <b>Generale</b> — tutti i pattern tecnici\n"
            f"  📐 <b>Murphy</b> — analisi classica (S/R, H&amp;S, triangoli)\n"
            f"  🏆 <b>Elite</b> — Minervini/Weinstein (EMA, VCP, breakout)\n"
            f"  🔮 <b>AI</b> — momentum, inversioni, fake breakout",
            parse_mode="HTML",
            reply_markup=build_agent_keyboard(ticker, timeframe),
        )
        return

    # ── DAILY DIGEST ticker selection ────────────────────────────────────────
    if data.startswith("digest|"):
        ticker = data.split("|")[1]
        detail = load_digest_ticker(ticker) or {"ticker": ticker, "combined_score": 0, "sources": [], "signals": []}
        detail = _enrich_from_agents(ticker, detail)
        if detail.get("sources"):
            msg          = build_digest_ticker_detail(detail)
            reply_markup = build_timeframe_keyboard(ticker)
            await query.message.reply_text(
                msg,
                parse_mode   = "HTML",
                reply_markup = reply_markup,
                disable_web_page_preview = True,
            )
        else:
            await query.message.reply_text(
                f"📊 <b>{ticker}</b> — Scegli il timeframe:",
                parse_mode   = "HTML",
                reply_markup = build_timeframe_keyboard(ticker),
            )
        return

    # ── TOP25 legacy ticker selection ─────────────────────────────────────────
    if data.startswith("top25|"):
        ticker = data.split("|")[1]
        # Prima prova dal digest (dati più aggiornati), poi dal legacy top25
        detail = load_digest_ticker(ticker) or load_ticker_detail(ticker) or {"ticker": ticker, "combined_score": 0, "sources": [], "signals": []}
        detail = _enrich_from_agents(ticker, detail)
        if detail.get("sources") or detail.get("combined_score", 0) > 0:
            msg = build_digest_ticker_detail(detail)
        elif detail:
            msg = build_ticker_detail_message(detail)
        else:
            msg = f"📊 <b>{ticker}</b> — Scegli il timeframe:"
        reply_markup = build_timeframe_keyboard(ticker)
        await query.message.reply_text(
            msg,
            parse_mode   = "HTML",
            reply_markup = reply_markup,
            disable_web_page_preview = True,
        )
        return

    # ── AI ANALYST — Sintetizzatore ──────────────────────────────────────────
    if data.startswith("aisynth|"):
        ticker = data.split("|")[1]
        wait_msg = await query.message.reply_text(
            f"🧠 <b>Analisi AI in corso per {ticker}...</b>",
            parse_mode="HTML"
        )
        detail = load_digest_ticker(ticker) or {"ticker": ticker, "combined_score": 0, "sources": [], "signals": []}
        detail = _enrich_from_agents(ticker, detail)

        # Fallback: se nessun agente ha dati, scarica live da yfinance
        if not detail.get("price") and not detail.get("sources"):
            loop = asyncio.get_event_loop()
            live = await loop.run_in_executor(None, _fetch_live_data, ticker)
            if live:
                detail.update(live)

        # Recupera regime corrente dai JSON agenti
        regime = "—"
        for path in ["data/murphy_top20.json", "data/predictive_top100.json"]:
            if os.path.exists(path):
                try:
                    with open(path, encoding="utf-8") as f:
                        d = json.load(f)
                    regime = d.get("regime", "—")
                    if regime != "—":
                        break
                except Exception:
                    pass

        from src.ai_analyst import synthesize_ticker
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, synthesize_ticker, detail, regime)

        if result:
            await wait_msg.edit_text(
                f"📊 <b>{ticker}</b>{result}",
                parse_mode="HTML"
            )
        else:
            await wait_msg.edit_text(
                f"⚠️ Analisi AI non disponibile al momento. Verifica OPENROUTER_API_KEY nel .env",
                parse_mode="HTML"
            )
        return

    # ── AI ANALYST — Avvocato del Diavolo ────────────────────────────────────
    if data.startswith("aidevil|"):
        ticker = data.split("|")[1]
        wait_msg = await query.message.reply_text(
            f"😈 <b>Avvocato del Diavolo su {ticker}...</b>",
            parse_mode="HTML"
        )
        detail = load_digest_ticker(ticker) or {"ticker": ticker, "combined_score": 0, "sources": [], "signals": []}
        detail = _enrich_from_agents(ticker, detail)

        # Fallback: se nessun agente ha dati, scarica live da yfinance
        if not detail.get("price") and not detail.get("sources"):
            loop = asyncio.get_event_loop()
            live = await loop.run_in_executor(None, _fetch_live_data, ticker)
            if live:
                detail.update(live)

        regime = "—"
        for path in ["data/murphy_top20.json", "data/predictive_top100.json"]:
            if os.path.exists(path):
                try:
                    with open(path, encoding="utf-8") as f:
                        d = json.load(f)
                    regime = d.get("regime", "—")
                    if regime != "—":
                        break
                except Exception:
                    pass

        from src.ai_analyst import devil_advocate
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, devil_advocate, detail, regime)

        if result:
            await wait_msg.edit_text(
                f"📊 <b>{ticker}</b>{result}",
                parse_mode="HTML"
            )
        else:
            await wait_msg.edit_text(
                f"⚠️ Analisi AI non disponibile al momento. Verifica OPENROUTER_API_KEY nel .env",
                parse_mode="HTML"
            )
        return

    # INFO INDICATORI
    if data == "info_indicatori":
        text = (
            "📘 INFO INDICATORI E PATTERN\n\n"
            "PATTERN CANDELE\n"
            "Il bot evidenzia hammer, shooting star, engulfing rialzisti/ribassisti.\n"
            "Servono a individuare possibili inversioni o accelerazioni di trend su punti chiave "
            "come supporti, resistenze o dopo movimenti molto forti.\n\n"
            "EMA 8 / 21 / 55\n"
            "Medie mobili esponenziali di breve, medio e più ampio periodo.\n"
            "• EMA 8: molto reattiva, segue il prezzo e indica il momentum immediato.\n"
            "• EMA 21: trend intermedio, spesso usata come supporto/resistenza dinamica.\n"
            "• EMA 55: trend di fondo; quando il prezzo sta sopra tutte e tre, il trend è forte.\n\n"
            "RSI 9\n"
            "Oscillatore di momentum tra 0 e 100 basato sulle chiusure recenti.\n"
            "• Sopra 70: zona di ipercomprato, il prezzo ha corso molto e può entrare in fase di respiro.\n"
            "• Sotto 30: zona di ipervenduto, il prezzo è stato venduto in modo aggressivo e può rimbalzare.\n"
            "• Intorno a 50: fase neutrale/di consolidamento.\n\n"
            "MACD\n"
            "Misura la forza e la direzione del trend confrontando due medie mobili.\n"
            "• Istogramma > 0: prevalenza rialzista; barre che crescono indicano momentum in aumento.\n"
            "• Istogramma < 0: prevalenza ribassista; barre che si avvicinano a 0 indicano possibile inversione.\n"
            "• Incroci tra linea MACD e Signal spesso anticipano cambi di ritmo del trend.\n\n"
            "VOLUMI\n"
            "Mostrano quante azioni vengono scambiate rispetto alla media recente.\n"
            "Un movimento di prezzo con volumi molto sopra la media è più credibile e sostenibile, "
            "mentre movimenti su volumi bassi sono più fragili e facilmente reversibili.\n\n"
            "I pattern sul grafico sono evidenziati con box colorati e frecce sulle candele più rilevanti."
        )
        await query.message.reply_text(text)
        return

    # CHART — genera con agente scelto
    if not data.startswith("chart|"):
        return

    parts     = data.split("|")
    _         = parts[0]
    ticker    = parts[1]
    timeframe = parts[2]
    agent     = parts[3] if len(parts) > 3 else "generale"

    # Messaggio di attesa
    _AGENT_LABELS = {"generale": "🔍 Generale", "murphy": "📐 Murphy",
                     "elite": "🏆 Elite", "ai": "🔮 AI"}
    agent_label = _AGENT_LABELS.get(agent, "🔍 Generale")
    wait_msg = await query.message.reply_text(
        f"⏳ Generando chart <b>{ticker}</b> — <b>{timeframe.upper()}</b> — {agent_label}...",
        parse_mode="HTML"
    )

    try:
        image_bytes, caption = await asyncio.get_event_loop().run_in_executor(
            None, generate_pattern_chart, ticker, timeframe, agent
        )

        if image_bytes is None:
            await wait_msg.edit_text(
                f"❌ Impossibile generare il chart per <b>{ticker}</b>. "
                f"Verifica che il ticker sia corretto.",
                parse_mode="HTML"
            )
            return

        reply_markup = build_timeframe_keyboard(ticker)

        await query.message.reply_photo(
            photo=image_bytes,
            caption=caption,
            parse_mode="HTML",
            reply_markup=reply_markup
        )
        await wait_msg.delete()
        logging.info(f"[bot_handler] ✅ Chart inviato: {ticker} {timeframe} [{agent}]")

    except Exception as e:
        logging.error(f"[bot_handler] ❌ Errore chart {ticker}: {e}", exc_info=True)
        await wait_msg.edit_text(
            "❌ Errore durante la generazione del chart. Riprova.",
            parse_mode="HTML"
        )


# ── Handler /help ─────────────────────────────────────────────────────────────
async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "📖 <b>Comandi disponibili:</b>\n\n"
        "• Scrivi un <b>ticker</b> qualsiasi → chart con pattern\n"
        "• <code>/start</code> — messaggio di benvenuto\n"
        "• <code>/help</code> — questo messaggio\n"
        "• <code>/accuracy</code> — storico win rate per agente\n\n"
        "🌍 <b>Esempi ticker:</b>\n"
        "  USA: <code>AAPL NVDA TSLA MSFT SPY QQQ</code>\n"
        "  IT:  <code>ENI.MI UCG.MI RACE.MI</code>\n"
        "  EU:  <code>ASML.AS SAP.DE MC.PA</code>\n"
        "  Crypto: <code>BTC-USD ETH-USD</code>\n\n"
        "📐 <b>4 agenti di analisi pattern:</b>\n"
        "  🔍 Generale — tutti i pattern bilanciati\n"
        "  📐 Murphy — canali, H&S, classici\n"
        "  🏆 Elite — VCP, 52w breakout, Minervini\n"
        "  🔮 AI — divergenze RSI, volume spike, momentum",
        parse_mode="HTML"
    )


async def cmd_accuracy(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Mostra il report di accuratezza storica per agente."""
    from src.pattern_tracker import get_accuracy_report, update_outcomes
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, update_outcomes, (1, 30))
    report = get_accuracy_report()
    await update.message.reply_text(report, parse_mode="HTML")


async def cmd_optimizer(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Mostra i pattern più e meno affidabili secondo l'ottimizzatore."""
    from src.pattern_optimizer import get_top_patterns_report
    report = get_top_patterns_report()
    await update.message.reply_text(report, parse_mode="HTML")


# ── Error handler (silenzia Conflict e NetworkError attesi) ──────────────────
async def _error_handler(update, context: ContextTypes.DEFAULT_TYPE):
    from telegram.error import Conflict, NetworkError, TimedOut
    err = context.error
    if isinstance(err, (Conflict, NetworkError, TimedOut)):
        logging.debug(f"[bot_handler] Telegram transient error (ignored): {err}")
    else:
        logging.warning(f"[bot_handler] Unhandled error: {err}")


# ── Avvio bot in polling ───────────────────────────────────────────────────────
def start_bot():
    """
    Avvia il bot in polling — da chiamare in un thread separato.
    """
    app = Application.builder().token(TELEGRAM_TOKEN).build()

    app.add_handler(CommandHandler("start",     cmd_start))
    app.add_handler(CommandHandler("help",      cmd_help))
    app.add_handler(CommandHandler("accuracy",  cmd_accuracy))
    app.add_handler(CommandHandler("optimizer", cmd_optimizer))
    app.add_handler(CallbackQueryHandler(handle_callback))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_ticker))
    app.add_error_handler(_error_handler)

    logging.info("[bot_handler] 🤖 Bot polling avviato")
    app.run_polling(drop_pending_updates=True)
