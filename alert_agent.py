# ─────────────────────────────────────────────────────────────────────────────
# alert_agent.py — AGENTE 3: Invio Alert Telegram Top20 Bullish Predictions
# ─────────────────────────────────────────────────────────────────────────────
#
# Legge l'output di predictive_agent (data/predictive_top100.json) e invia
# su Telegram i top20 titoli con il più alto potenziale di crescita futura.
#
# NON guarda la performance attuale del titolo.
# NON usa lo screener classico.
# Guarda SOLO il pred_score calcolato da Agent2 (potenziale 1-3 giorni).
#
# Messaggi inviati:
#   1. Header riepilogativo con top20 in classifica compatta
#   2. Un messaggio dettagliato per ogni titolo (con setup operativo)
#
# Scheduler consigliato: 09:45 lun-ven (dopo Agent2 alle 09:30)
# ─────────────────────────────────────────────────────────────────────────────

import json
import os
import logging
import asyncio
from datetime import datetime

from src.sender import send_text_message
from src.config import TIMEZONE
import pytz

TOP100_PATH = "data/predictive_top100.json"
TOP20_COUNT = 20

logger = logging.getLogger(__name__)


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 1 — Lettura dati
# ═════════════════════════════════════════════════════════════════════════════

def load_predictions() -> tuple[list, dict]:
    """
    Carica i dati da predictive_top100.json.
    Ritorna (top20_list, metadata_dict).
    """
    if not os.path.exists(TOP100_PATH):
        raise FileNotFoundError(
            f"[alert_agent] {TOP100_PATH} non trovato. "
            "Assicurati che Agent2 sia già girato prima di Agent3."
        )

    with open(TOP100_PATH, "r") as f:
        data = json.load(f)

    all_picks = data.get("top100", [])
    if not all_picks:
        raise ValueError("[alert_agent] top100 è vuoto — nessun candidato bullish.")

    # Ordina per pred_score (già ordinato, ma ri-ordiniamo per sicurezza)
    all_picks.sort(key=lambda x: x["pred_score"], reverse=True)
    top20 = all_picks[:TOP20_COUNT]

    meta = {
        "timestamp":  data.get("timestamp", ""),
        "run":        data.get("run", 0),
        "macro":      data.get("macro", {}),
        "weights":    data.get("weights", {}),
        "analyzed":   data.get("analyzed", 0),
        "candidates": data.get("candidates", 0),
        "avg_score":  data.get("avg_score", 0),
    }

    return top20, meta


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 2 — Formattazione messaggi
# ═════════════════════════════════════════════════════════════════════════════

def _score_bar(score: float) -> str:
    """Barra grafica 10 blocchi per il pred_score."""
    filled = int(round(score / 10))
    return "🟦" * filled + "⬜" * (10 - filled)


def _strength_label(score: float) -> str:
    if score >= 80: return "🔥 FORTISSIMO"
    if score >= 72: return "💪 FORTE"
    if score >= 65: return "✅ BUONO"
    if score >= 58: return "⚡ DISCRETO"
    return "👀 DA MONITORARE"


def _target_emoji(pct: float) -> str:
    if pct >= 3:   return "🚀"
    if pct >= 1.5: return "📈"
    if pct >= 0.5: return "↗️"
    return "➡️"


def _macro_line(macro: dict) -> str:
    bias  = macro.get("macro_bias", "neutral")
    risk  = macro.get("risk_level", 5)
    icons = {"risk-on": "🟢 Risk-ON", "risk-off": "🔴 Risk-OFF", "neutral": "🟡 Neutrale"}
    bias_str = icons.get(bias, bias)
    return f"{bias_str}  |  Risk Level: {risk}/10"


def build_header_message(top20: list, meta: dict) -> str:
    """
    Messaggio 1: classifica compatta top20.
    Mostra ticker, score, target atteso a 1g e 3g.
    """
    now   = datetime.now(pytz.timezone(TIMEZONE)).strftime("%d/%m/%Y %H:%M")
    macro = meta.get("macro", {})

    msg  = "🔮 <b>PREVISIONI BULLISH — TOP 20 POTENZIALE FUTURO</b>\n"
    msg += f"📅 <i>{now} CET</i>\n"
    msg += "━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    msg += f"🌍 Macro: {_macro_line(macro)}\n"
    msg += f"🔬 Analizzati: <b>{meta['analyzed']}</b> ticker  →  <b>{meta['candidates']}</b> candidati bullish\n"
    msg += "━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"

    msg += (
        "⚠️ <i>Questi titoli NON stanno necessariamente performando adesso.\n"
        "Sono quelli con il più alto potenziale di crescita nei prossimi 1-3 giorni\n"
        "secondo l'analisi predittiva di Agent2.</i>\n\n"
    )

    medals = ["🥇", "🥈", "🥉"] + [f"{i}." for i in range(4, 21)]

    for i, p in enumerate(top20):
        medal   = medals[i]
        score   = p["pred_score"]
        t1      = p.get("target_1d_pct", 0)
        t3      = p.get("target_3d_pct", 0)
        rsi     = p.get("rsi", "—")
        vol     = p.get("vol_ratio", "—")
        price   = p.get("entry_price", "—")
        t1_sign = "+" if t1 >= 0 else ""
        t3_sign = "+" if t3 >= 0 else ""

        msg += (
            f"{medal} <b>{p['ticker']}</b>  "
            f"Score: <code>{score}</code>  "
            f"Target: <code>{t1_sign}{t1}%</code> (1g) / <code>{t3_sign}{t3}%</code> (3g)\n"
            f"    💲<code>{price}</code>  RSI:<code>{rsi}</code>  Vol:<code>{vol}x</code>\n"
        )

    msg += "\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    msg += "📋 <i>Seguono schede dettagliate per ogni titolo ↓</i>"
    return msg


def build_pick_message(rank: int, p: dict) -> str:
    """
    Messaggio dettagliato per un singolo titolo del top20.
    Mostra: score predittivo, componenti, segnali TA, pattern, setup.
    """
    medals  = ["🥇", "🥈", "🥉"] + [f"#{i}" for i in range(4, 21)]
    medal   = medals[rank - 1]

    score   = p["pred_score"]
    ticker  = p["ticker"]
    price   = p.get("entry_price", "—")
    pct_now = p.get("pct_today", 0)
    t1      = p.get("target_1d_pct", 0)
    t3      = p.get("target_3d_pct", 0)

    comps   = p.get("components", {})
    ta_s    = comps.get("ta", "—")
    pat_s   = comps.get("pattern", "—")
    mom_s   = comps.get("momentum", "—")
    vol_s   = comps.get("volume", "—")

    signals  = p.get("signals", [])
    warnings = p.get("warnings", [])
    patterns = p.get("patterns", {})
    setup    = p.get("setup", {})

    pct_sign = "+" if isinstance(pct_now, (int, float)) and pct_now >= 0 else ""
    t1_sign  = "+" if t1 >= 0 else ""
    t3_sign  = "+" if t3 >= 0 else ""

    tv_url = f"https://www.tradingview.com/chart/?symbol={ticker}"

    msg  = f"┌────────────────────────────\n"
    msg += f"│ {medal} <b>{ticker}</b>  💲<code>{price}</code>  ({pct_sign}{pct_now}% oggi)\n"
    msg += f"│ 🔗 <a href='{tv_url}'>Apri su TradingView</a>\n"
    msg += f"│\n"

    # Score predittivo
    msg += f"│ 🔮 <b>Pred Score: {score}/100</b>  {_strength_label(score)}\n"
    msg += f"│ {_score_bar(score)}\n"
    msg += f"│\n"

    # Target futuri
    msg += f"│ 🎯 <b>Target attesi (predizione):</b>\n"
    msg += f"│   {_target_emoji(t1)} <b>1 giorno:</b>  <code>{t1_sign}{t1}%</code>\n"
    msg += f"│   {_target_emoji(t3)} <b>3 giorni:</b>  <code>{t3_sign}{t3}%</code>\n"
    msg += f"│\n"

    # Breakdown componenti
    msg += f"│ 📊 <b>Breakdown score:</b>\n"
    msg += f"│   TA:       <code>{ta_s}/100</code>\n"
    msg += f"│   Pattern:  <code>{pat_s}/100</code>\n"
    msg += f"│   Momentum: <code>{mom_s}/100</code>\n"
    msg += f"│   Volume:   <code>{vol_s}/100</code>\n"
    msg += f"│\n"

    # Indicatori chiave
    rsi  = p.get("rsi", "—")
    adx  = p.get("adx", "—")
    wr   = p.get("williams_r", "—")
    vwap = p.get("vwap_pct", "—")
    vol  = p.get("vol_ratio", "—")

    msg += f"│ 📈 RSI: <code>{rsi}</code>  ADX: <code>{adx}</code>  W%R: <code>{wr}</code>\n"
    msg += f"│ 📦 Vol: <code>{vol}x</code>  VWAP20: <code>{vwap:+}%</code>\n"

    # Pattern rilevati
    if patterns:
        bull  = patterns.get("bullish", 0)
        bear  = patterns.get("bearish", 0)
        names = patterns.get("names", [])
        msg += f"│\n"
        msg += f"│ 🕯️ <b>Pattern:</b> {bull} bullish / {bear} bearish\n"
        if names:
            msg += f"│   <i>{', '.join(names[:5])}</i>\n"

    # Segnali TA
    if signals:
        msg += f"│\n"
        msg += f"│ ✅ <b>Segnali bullish:</b>\n"
        for s in signals[:3]:
            msg += f"│   • {s}\n"

    # Warning
    if warnings:
        msg += f"│\n"
        msg += f"│ ⚠️ <b>Attenzione:</b>\n"
        for w in warnings[:2]:
            msg += f"│   • {w}\n"

    # Setup operativo
    if setup:
        sl  = setup.get("sl", "—")
        tp1 = setup.get("tp1", "—")
        tp2 = setup.get("tp2", "—")
        tp3 = setup.get("tp3", "—")
        rr  = setup.get("rr", "—")
        hz  = setup.get("horizon", "1-3 giorni")
        msg += f"│\n"
        msg += f"│ 🎯 <b>Setup operativo ({hz}):</b>\n"
        msg += f"│   Entry:  💲<code>{price}</code>\n"
        msg += f"│   🔴 SL:  💲<code>{sl}</code>\n"
        msg += f"│   🟢 TP1: 💲<code>{tp1}</code>\n"
        msg += f"│   🟢 TP2: 💲<code>{tp2}</code>\n"
        msg += f"│   🟢 TP3: 💲<code>{tp3}</code>\n"
        msg += f"│   ⚖️ R/R: <code>1:{rr}</code>\n"

    msg += f"└────────────────────────────"
    return msg


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 3 — Agente principale
# ═════════════════════════════════════════════════════════════════════════════

class AlertAgent:

    async def run(self):
        """
        Legge le predizioni di Agent2 e invia su Telegram:
          1. Header con classifica top20
          2. Scheda dettagliata per ognuno dei 20 titoli
          3. Footer di chiusura
        """
        logger.info("📣 AGENTE 3 — Invio alert Top20 Bullish avviato")

        # ── Caricamento dati ──────────────────────────────────────────
        try:
            top20, meta = load_predictions()
        except (FileNotFoundError, ValueError) as e:
            logger.error(f"[alert_agent] ❌ {e}")
            await send_text_message(
                "⚠️ <b>Alert Agent</b>: impossibile caricare le predizioni.\n"
                "Assicurati che Agent2 sia già stato eseguito."
            )
            return

        logger.info(f"    Caricati {len(top20)} picks da {TOP100_PATH}")

        # ── Messaggio 1: Header classifica ───────────────────────────
        header = build_header_message(top20, meta)
        await send_text_message(header)
        logger.info("    ✅ Header top20 inviato")
        await asyncio.sleep(1.5)

        # ── Messaggi 2-21: Schede individuali ────────────────────────
        for i, pick in enumerate(top20, 1):
            try:
                msg = build_pick_message(i, pick)
                await send_text_message(msg)
                logger.info(
                    f"    ✅ [{i:2}/20] {pick['ticker']:<8} "
                    f"score={pick['pred_score']} inviato"
                )
                await asyncio.sleep(1.2)
            except Exception as e:
                logger.warning(f"    ⚠️ [{i}/20] {pick['ticker']} errore invio: {e}")

        # ── Footer ────────────────────────────────────────────────────
        footer = (
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            "🔮 <b>Fine previsioni Top20 Bullish</b>\n"
            "<i>Score predittivo basato su TA profonda · Pattern · Momentum · Volume.\n"
            "Non è consulenza finanziaria. Gestisci sempre il rischio.</i>"
        )
        await send_text_message(footer)
        logger.info("✅ AGENTE 3 completato — 20 picks inviati su Telegram")


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 4 — Entry point standalone
# ═════════════════════════════════════════════════════════════════════════════

async def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s"
    )
    agent = AlertAgent()
    await agent.run()


if __name__ == "__main__":
    asyncio.run(main())
