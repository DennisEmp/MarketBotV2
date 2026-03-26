# src/unified_top25.py — Unified TOP20: Predictive + Murphy + Elite combined ranking
import json
import logging
import os
import asyncio
from datetime import datetime

import pytz
from telegram import InlineKeyboardButton, InlineKeyboardMarkup

from src.sender import send_text_message, send_photo_message
from src.config import TIMEZONE

logger = logging.getLogger(__name__)

TOP100_PATH  = "data/predictive_top100.json"
MURPHY_PATH  = "data/murphy_top20.json"
ELITE_PATH   = "data/elite_premarket.json"
UNIFIED_PATH = "data/unified_top25.json"
TOP_N        = 20
SHORT_PATH   = "data/predictive_short20.json"
SHORT_MURPHY = "data/murphy_short20.json"   # future use, graceful if missing


# ─────────────────────────────────────────────────────────────────────────────
# Scoring
# ─────────────────────────────────────────────────────────────────────────────

def _combined_score(pred_s, murphy_s, elite_s) -> float:
    """
    Formula combined score con confluence bonus a 3 livelli:
      - 1 fonte:  score * 0.88 (penalità per singola fonte)
      - 2 fonti:  media pesata + 5 (conferma da due agenti indipendenti)
      - 3 fonti:  media delle 3 + 12 (consenso forte = alpha reale)
    """
    scores   = [s for s in [pred_s, murphy_s, elite_s] if s is not None]
    n        = len(scores)
    avg      = sum(scores) / n

    if n == 3:
        return min(100.0, round(avg + 12.0, 1))
    if n == 2:
        # Pesi diversi a seconda di quale coppia
        if pred_s is not None and murphy_s is not None:
            return min(100.0, round(0.55 * pred_s + 0.45 * murphy_s + 5.0, 1))
        if pred_s is not None and elite_s is not None:
            return min(100.0, round(0.55 * pred_s + 0.45 * elite_s + 5.0, 1))
        if murphy_s is not None and elite_s is not None:
            return min(100.0, round(0.50 * murphy_s + 0.50 * elite_s + 5.0, 1))
    # 1 fonte
    return min(100.0, round(avg * 0.88, 1))


def _build_unified_ranking() -> list:
    """
    Merge Predictive + Murphy + Elite in un ranking unificato.

    Confluence bonus:
      - 3 agenti concordano: +12  (consenso forte — massima qualità)
      - 2 agenti concordano: +5   (conferma da fonte indipendente)
      - 1 agente solo:       -12% (penalità unicità)

    Returns list of unified dicts sorted by combined_score desc.
    """
    pred_map   = {}
    murphy_map = {}
    elite_map  = {}

    # ── Carica Predictive ────────────────────────────────────────────────────
    if os.path.exists(TOP100_PATH):
        try:
            with open(TOP100_PATH) as f:
                data = json.load(f)
            for p in data.get("top100", []):
                ticker = p.get("ticker", "")
                if ticker:
                    pred_map[ticker] = p
        except Exception as e:
            logger.warning(f"[unified] Failed to load predictive data: {e}")

    # ── Carica Murphy ─────────────────────────────────────────────────────────
    if os.path.exists(MURPHY_PATH):
        try:
            with open(MURPHY_PATH) as f:
                data = json.load(f)
            for p in data.get("top20", []):
                ticker = p.get("ticker", "")
                if ticker:
                    murphy_map[ticker] = p
        except Exception as e:
            logger.warning(f"[unified] Failed to load Murphy data: {e}")

    # ── Carica Elite ──────────────────────────────────────────────────────────
    if os.path.exists(ELITE_PATH):
        try:
            with open(ELITE_PATH) as f:
                data = json.load(f)
            for p in data.get("top20", []):
                ticker = p.get("ticker", "")
                if ticker:
                    elite_map[ticker] = p
        except Exception as e:
            logger.warning(f"[unified] Failed to load Elite data: {e}")

    unified = {}

    # ── Popola partendo da Predictive ─────────────────────────────────────────
    for ticker, p in pred_map.items():
        pred_score = float(p.get("pred_score", 50))
        entry = {
            "ticker":         ticker,
            "pred_score":     pred_score,
            "murphy_score":   None,
            "elite_score":    None,
            "combined_score": round(pred_score * 0.88, 1),  # aggiornato dopo merge
            "sources":        ["predictive"],
            "trend":          "—",
            "pattern":        p.get("patterns", {}).get("names", ["—"])[0] if p.get("patterns") else "—",
            "regime":         p.get("regime", "—"),
            "confidence":     p.get("confidence", "medium"),
            "rl_action":      p.get("rl_action", "watch"),
            "entry_price":    p.get("entry_price", 0),
            "target_1d_pct":  p.get("target_1d_pct", 0),
            "target_3d_pct":  p.get("target_3d_pct", 0),
            "target_5d_pct":  p.get("target_5d_pct", 0),
            "stop_loss":      p.get("setup", {}).get("sl", None),
            "target":         p.get("setup", {}).get("tp2", None),
            "entry_zone":     [p.get("entry_price", 0), p.get("entry_price", 0)],
            "rsi":            p.get("rsi", "—"),
            "vol_ratio":      p.get("vol_ratio", "—"),
            "sector":         p.get("sector", "general"),
            "rationale":      p.get("signals", [])[:4],
            "meta_win_prob":  p.get("meta_win_prob", None),
            "memory_estimate": p.get("memory_estimate", {}),
            "components":     p.get("components", {}),
            # Elite flags (None se non presente in Elite)
            "elite_stage":    None,
            "elite_rs":       None,
            "elite_flags":    [],
            "_pred_raw":      p,
            "_murphy_raw":    None,
            "_elite_raw":     None,
        }
        unified[ticker] = entry

    # ── Merge Murphy ──────────────────────────────────────────────────────────
    conf_order = {"high": 2, "medium": 1, "low": 0}
    for ticker, m in murphy_map.items():
        murphy_score = float(m.get("murphy_score", m.get("pred_score", 50)))
        if ticker in unified:
            unified[ticker]["murphy_score"]  = murphy_score
            unified[ticker]["sources"].append("murphy")
            unified[ticker]["trend"]         = m.get("trend", unified[ticker]["trend"])
            unified[ticker]["pattern"]       = m.get("pattern", unified[ticker]["pattern"])
            unified[ticker]["entry_zone"]    = m.get("entry_zone", unified[ticker]["entry_zone"])
            unified[ticker]["stop_loss"]     = m.get("stop_loss", unified[ticker]["stop_loss"])
            unified[ticker]["target"]        = m.get("target", unified[ticker]["target"])
            unified[ticker]["_murphy_raw"]   = m
            murphy_rat = m.get("rationale", [])
            pred_rat   = unified[ticker]["rationale"]
            unified[ticker]["rationale"]     = murphy_rat[:3] + pred_rat[:2]
            if conf_order.get(m.get("confidence", "medium"), 1) > conf_order.get(unified[ticker]["confidence"], 1):
                unified[ticker]["confidence"] = m.get("confidence", "medium")
        else:
            entry = {
                "ticker":         ticker,
                "pred_score":     None,
                "murphy_score":   murphy_score,
                "elite_score":    None,
                "combined_score": round(murphy_score * 0.88, 1),
                "sources":        ["murphy"],
                "trend":          m.get("trend", "—"),
                "pattern":        m.get("pattern", "none"),
                "regime":         m.get("regime", "—"),
                "confidence":     m.get("confidence", "medium"),
                "rl_action":      m.get("rl_action", "watch"),
                "entry_price":    m.get("entry_price", m.get("_meta", {}).get("price", 0)),
                "target_1d_pct":  m.get("target_1d_pct", 0),
                "target_3d_pct":  m.get("target_3d_pct", 0),
                "target_5d_pct":  m.get("target_5d_pct", 0),
                "stop_loss":      m.get("stop_loss"),
                "target":         m.get("target"),
                "entry_zone":     m.get("entry_zone", [0, 0]),
                "rsi":            m.get("rsi", m.get("_meta", {}).get("rsi", "—")),
                "vol_ratio":      m.get("vol_ratio", m.get("_meta", {}).get("vol_ratio", "—")),
                "sector":         m.get("sector", "general"),
                "rationale":      m.get("rationale", [])[:5],
                "meta_win_prob":  m.get("meta_win_prob", None),
                "memory_estimate": m.get("memory_estimate", {}),
                "components":     m.get("components", {}),
                "elite_stage":    None,
                "elite_rs":       None,
                "elite_flags":    [],
                "_pred_raw":      None,
                "_murphy_raw":    m,
                "_elite_raw":     None,
            }
            unified[ticker] = entry

    # ── Merge Elite ───────────────────────────────────────────────────────────
    for ticker, e in elite_map.items():
        elite_score = float(e.get("elite_score", 50))
        # Costruisci la lista di flag Elite attivi
        flags = []
        if e.get("vcp_detected"):   flags.append("VCP")
        if e.get("oops"):           flags.append("OOPS")
        if e.get("holy_grail"):     flags.append("HG")
        if e.get("pocket_pivot"):   flags.append("PP")
        if e.get("sos"):            flags.append("SoS")
        if e.get("spring"):         flags.append("Spring")
        if e.get("triple_bullish"): flags.append("3Screen")
        if e.get("breakout_5d"):    flags.append("BO5d")

        if ticker in unified:
            unified[ticker]["elite_score"]  = elite_score
            unified[ticker]["sources"].append("elite")
            unified[ticker]["elite_stage"]  = e.get("stage")
            unified[ticker]["elite_rs"]     = e.get("rs_raw")
            unified[ticker]["elite_flags"]  = flags
            unified[ticker]["_elite_raw"]   = e
            # Vol ratio da Elite se non già presente
            if unified[ticker]["vol_ratio"] in ("—", None, 0):
                unified[ticker]["vol_ratio"] = e.get("vol_ratio", "—")
        else:
            entry = {
                "ticker":         ticker,
                "pred_score":     None,
                "murphy_score":   None,
                "elite_score":    elite_score,
                "combined_score": round(elite_score * 0.88, 1),
                "sources":        ["elite"],
                "trend":          "—",
                "pattern":        "none",
                "regime":         "—",
                "confidence":     "medium",
                "rl_action":      "watch",
                "entry_price":    e.get("last_close", 0),
                "target_1d_pct":  0,
                "target_3d_pct":  0,
                "target_5d_pct":  0,
                "stop_loss":      None,
                "target":         None,
                "entry_zone":     [e.get("last_close", 0), e.get("last_close", 0)],
                "rsi":            "—",
                "vol_ratio":      e.get("vol_ratio", "—"),
                "sector":         "general",
                "rationale":      [],
                "meta_win_prob":  None,
                "memory_estimate": {},
                "components":     {},
                "elite_stage":    e.get("stage"),
                "elite_rs":       e.get("rs_raw"),
                "elite_flags":    flags,
                "_pred_raw":      None,
                "_murphy_raw":    None,
                "_elite_raw":     e,
            }
            unified[ticker] = entry

    # ── Ricalcola combined_score per tutti con la formula a 3 livelli ─────────
    for ticker, u in unified.items():
        u["combined_score"] = _combined_score(
            u["pred_score"], u["murphy_score"], u["elite_score"]
        )

    ranked = sorted(unified.values(), key=lambda x: x["combined_score"], reverse=True)
    return ranked[:TOP_N]


def _build_unified_short_ranking() -> list:
    """
    Merge short picks from Predictive + Screener into unified short top 20.
    Uses bear_score as primary ranking metric.
    Confluence bonus: same logic as long — +5 if in 2 sources, +12 if 3.
    """
    short_map = {}

    # Load Predictive short picks
    if os.path.exists(SHORT_PATH):
        try:
            with open(SHORT_PATH) as f:
                data = json.load(f)
            for p in data.get("top20_short", []):
                ticker = p.get("ticker", "")
                if ticker:
                    short_map[ticker] = {
                        "ticker":        ticker,
                        "bear_score":    float(p.get("bear_score", 50)),
                        "combined_short_score": round(float(p.get("bear_score", 50)) * 0.88, 1),
                        "sources":       ["predictive"],
                        "entry_price":   p.get("entry_price", 0),
                        "short_setup":   p.get("short_setup", {}),
                        "bear_signals":  p.get("bear_signals", [])[:4],
                        "rsi":           p.get("rsi", 50),
                        "vol_ratio":     p.get("vol_ratio", 1.0),
                        "gap_type":      p.get("gap_type", "none"),
                    }
        except Exception as e:
            logger.warning(f"[unified_short] Failed to load short predictive: {e}")

    # Load Screener short picks if available
    screener_short_path = "data/screener_short20.json"
    if os.path.exists(screener_short_path):
        try:
            with open(screener_short_path) as f:
                data = json.load(f)
            for p in data.get("picks", []):
                ticker = p.get("ticker", "")
                if not ticker:
                    continue
                scr_score = float(p.get("score", 50))
                if ticker in short_map:
                    # Confluence: in both sources
                    existing = short_map[ticker]["bear_score"]
                    combined = min(100.0, round((existing + scr_score) / 2 + 5, 1))
                    short_map[ticker]["combined_short_score"] = combined
                    short_map[ticker]["sources"].append("screener")
                else:
                    short_map[ticker] = {
                        "ticker":        ticker,
                        "bear_score":    scr_score,
                        "combined_short_score": round(scr_score * 0.88, 1),
                        "sources":       ["screener"],
                        "entry_price":   p.get("price", 0),
                        "short_setup":   {},
                        "bear_signals":  p.get("reasons", [])[:4],
                        "rsi":           p.get("rsi", 50),
                        "vol_ratio":     p.get("vol_ratio", 1.0),
                        "gap_type":      "none",
                    }
        except Exception as e:
            logger.warning(f"[unified_short] Failed to load screener short: {e}")

    ranked = sorted(short_map.values(), key=lambda x: x["combined_short_score"], reverse=True)
    return ranked[:20]


def build_short20_message(top20: list) -> str:
    """Build the SHORT TOP20 message for Telegram."""
    now = datetime.now(pytz.timezone(TIMEZONE)).strftime("%d/%m/%Y %H:%M")
    msg  = "🔻 <b>UNIFIED SHORT TOP 20 — CANDIDATI DA VENDERE ALLO SCOPERTO</b>\n"
    msg += f"📅 <i>{now} CET</i>\n"
    msg += "━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    msg += f"📉 Analisi ribassista da {len(top20)} candidati\n"
    msg += "━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
    medals = ["🥇","🥈","🥉"] + [f"{i}." for i in range(4, 21)]
    for i, p in enumerate(top20):
        ticker    = p["ticker"]
        score     = p["combined_short_score"]
        rsi       = p.get("rsi", "—")
        vol_r     = p.get("vol_ratio", "—")
        gap_t     = p.get("gap_type", "none")
        src_str   = "+".join(p.get("sources", []))
        gap_icon  = "⚡" if gap_t == "exhaustion" else ""
        setup     = p.get("short_setup", {})
        sl        = setup.get("sl", "—")
        tp1       = setup.get("tp1", "—")
        msg += (
            f"{medals[i]} <b>{ticker}</b>  Bear: <code>{score}</code>  [{src_str}]{gap_icon}\n"
            f"    RSI:<code>{rsi}</code>  Vol:<code>{vol_r}x</code>  "
            f"SL:<code>{sl}</code>  TP:<code>{tp1}</code>\n"
        )
        signals = p.get("bear_signals", [])
        if signals:
            s = signals[0][:90].replace("<b>","").replace("</b>","").replace("<code>","").replace("</code>","")
            msg += f"    <i>{s}</i>\n"
    msg += "\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    msg += "⚠️ <i>Short selling comporta rischio illimitato. Usa sempre stop loss.</i>\n"
    msg += "📐 = Murphy  🔮 = Predictive  📈 = Screener"
    return msg


async def send_unified_short20(bot_app=None) -> list:
    """Build, save, and optionally send the unified SHORT TOP20 message."""
    from src.config import TELEGRAM_CHAT_ID
    top20 = _build_unified_short_ranking()
    if not top20:
        logger.warning("[unified_short] No short candidates available.")
        return []
    msg = build_short20_message(top20)
    # Save
    os.makedirs("data", exist_ok=True)
    with open("data/unified_short20.json", "w", encoding="utf-8") as f:
        json.dump({"timestamp": datetime.now().isoformat(), "top20_short": top20}, f, indent=2, default=str)
    if bot_app is not None:
        try:
            await bot_app.bot.send_message(
                chat_id=TELEGRAM_CHAT_ID or "",
                text=msg, parse_mode="HTML",
                disable_web_page_preview=True,
            )
        except Exception as e:
            logger.error(f"[unified_short] send failed: {e}")
            await send_text_message(msg)
    else:
        await send_text_message(msg)
    return top20


# ─────────────────────────────────────────────────────────────────────────────
# Message builders
# ─────────────────────────────────────────────────────────────────────────────

def _trend_emoji(trend: str) -> str:
    return {"strong_uptrend": "🚀", "uptrend": "📈", "sideways": "➡️",
            "downtrend": "📉", "strong_downtrend": "⬇️"}.get(trend, "➡️")

def _conf_emoji(conf: str) -> str:
    return {"high": "🟢", "medium": "🟡", "low": "🔴"}.get(conf, "🟡")

def _src_badge(sources: list) -> str:
    has_p = "predictive" in sources
    has_m = "murphy"     in sources
    has_e = "elite"      in sources
    if has_p and has_m and has_e:
        return "🔮📐🏆"   # tutti e 3
    if has_p and has_m:
        return "🔮📐"
    if has_p and has_e:
        return "🔮🏆"
    if has_m and has_e:
        return "📐🏆"
    if has_p:
        return "🔮"
    if has_m:
        return "📐"
    return "🏆"


def build_top25_message(top25: list, meta: dict) -> str:
    """Build the main TOP25 compact message."""
    now    = datetime.now(pytz.timezone(TIMEZONE)).strftime("%d/%m/%Y %H:%M")
    regime = meta.get("regime", "—")
    macro  = meta.get("macro_bias", "neutral")

    regime_icons = {"crash": "💀 CRASH", "bear": "🐻 BEAR", "sideways": "↔️ SIDEWAYS",
                    "bull": "🐂 BULL", "bull_hot": "🔥 BULL HOT"}
    macro_icons  = {"risk-on": "🟢 Risk-ON", "risk-off": "🔴 Risk-OFF", "neutral": "🟡 Neutrale"}

    msg  = "🏆 <b>UNIFIED TOP 20 — CONSENSO 3 AGENTI</b>\n"
    msg += f"📅 <i>{now} CET</i>\n"
    msg += "━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    msg += f"📊 Regime: <b>{regime_icons.get(regime, regime)}</b>  Macro: {macro_icons.get(macro, macro)}\n"
    msg += f"🔮 Predittivo · 📐 Murphy · 🏆 Elite  →  <b>Top {len(top25)} titoli</b>\n"
    msg += "━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"

    medals = ["🥇","🥈","🥉"] + [f"{i}." for i in range(4, 26)]
    conf_short = {"high": "H", "medium": "M", "low": "L"}

    for i, p in enumerate(top25):
        ticker  = p["ticker"]
        score   = p["combined_score"]
        trend   = p.get("trend", "—")
        conf    = p.get("confidence", "medium")
        sources = p.get("sources", [])
        pred_s  = p.get("pred_score")
        murph_s = p.get("murphy_score")
        pattern = p.get("pattern", "none")
        t3      = p.get("target_3d_pct", 0)
        t3_s    = "+" if (t3 or 0) >= 0 else ""

        # Scores display
        elite_s = p.get("elite_score")
        scores_parts = []
        if pred_s  is not None: scores_parts.append(f"🔮<code>{pred_s:.0f}</code>")
        if murph_s is not None: scores_parts.append(f"📐<code>{murph_s:.0f}</code>")
        if elite_s is not None: scores_parts.append(f"🏆<code>{elite_s:.0f}</code>")
        scores_str = " ".join(scores_parts) if scores_parts else "—"

        # Pattern short
        pat_short = pattern.replace("_", " ").replace("breakout", "BO").replace("forming", "📐")[:20] if pattern != "none" else ""

        msg += (
            f"{medals[i]} <b>{ticker}</b>  "
            f"Score: <code>{score}</code>  {_src_badge(sources)}\n"
            f"    {scores_str}  {_trend_emoji(trend)}  {_conf_emoji(conf)}\n"
        )
        if pat_short:
            msg += f"    <i>{pat_short}</i>  3g: <code>{t3_s}{t3}%</code>\n"
        else:
            msg += f"    3g: <code>{t3_s}{t3}%</code>\n"

    msg += "\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    msg += "🔮 Predittivo · 📐 Murphy · 🏆 Elite\n"
    msg += "🔮📐🏆 = consenso pieno (+12)  · 🔮📐/🔮🏆/📐🏆 = confluenza (+5)\n"
    msg += "👇 <b>Clicca un ticker per analisi completa + grafico:</b>"
    return msg


def build_top25_keyboard(top25: list) -> InlineKeyboardMarkup:
    """Build 5-column grid of ticker buttons."""
    buttons = [
        InlineKeyboardButton(p["ticker"], callback_data=f"top25|{p['ticker']}")
        for p in top25
    ]
    # 5 per row
    rows = [buttons[i:i+5] for i in range(0, len(buttons), 5)]
    return InlineKeyboardMarkup(rows)


def build_ticker_detail_message(p: dict) -> str:
    """
    Full analysis message for a single ticker from TOP25.
    Shown when user clicks a ticker button.
    """
    ticker  = p["ticker"]
    score   = p["combined_score"]
    pred_s  = p.get("pred_score")
    murph_s = p.get("murphy_score")
    trend   = p.get("trend", "—")
    pattern = p.get("pattern", "none")
    conf    = p.get("confidence", "medium")
    rl      = p.get("rl_action", "watch")
    regime  = p.get("regime", "—")
    sector  = p.get("sector", "general")
    sources = p.get("sources", [])
    price   = p.get("entry_price", 0)
    entry_z = p.get("entry_zone", [price, price])
    stop    = p.get("stop_loss", "—")
    target  = p.get("target", "—")
    t1      = p.get("target_1d_pct", 0) or 0
    t3      = p.get("target_3d_pct", 0) or 0
    t5      = p.get("target_5d_pct", 0) or 0
    rsi     = p.get("rsi", "—")
    vol_r   = p.get("vol_ratio", "—")
    rationale   = p.get("rationale", [])
    win_p       = p.get("meta_win_prob")
    mem         = p.get("memory_estimate", {})
    components  = p.get("components", {})

    tv_url = f"https://www.tradingview.com/chart/?symbol={ticker}"
    t1_s = "+" if t1 >= 0 else ""; t3_s = "+" if t3 >= 0 else ""; t5_s = "+" if t5 >= 0 else ""

    rl_icons  = {"alert": "🔔 ALERT", "watch": "👁 WATCH", "skip": "💤 SKIP"}
    conf_icons = {"high": "🟢 HIGH", "medium": "🟡 MEDIUM", "low": "🔴 LOW"}
    regime_icons = {"crash": "💀 CRASH", "bear": "🐻 Bear", "sideways": "↔️ Sideways",
                    "bull": "🐂 Bull", "bull_hot": "🔥 Bull HOT"}

    msg  = f"┌─────────────────────────────\n"
    msg += f"│ 📊 <b>{ticker}</b>  💲<code>{price}</code>\n"
    msg += f"│ 🔗 <a href='{tv_url}'>Apri su TradingView</a>\n│\n"

    # Combined score
    msg += f"│ 🏆 <b>Combined Score: {score}/100</b>\n"
    filled = int(round(score / 10))
    msg += f"│ {'🟦' * filled}{'⬜' * (10 - filled)}\n│\n"

    # Source scores
    elite_s     = p.get("elite_score")
    elite_stage = p.get("elite_stage")
    elite_rs    = p.get("elite_rs")
    elite_flags = p.get("elite_flags", [])

    if pred_s is not None:
        msg += f"│ 🔮 Predittivo:   <code>{pred_s:.0f}/100</code>\n"
    if murph_s is not None:
        msg += f"│ 📐 Murphy:        <code>{murph_s:.0f}/100</code>\n"
    if elite_s is not None:
        flags_str = f"  [{' · '.join(elite_flags)}]" if elite_flags else ""
        rs_str    = f"  RS: <code>{elite_rs:+.0f}</code>" if elite_rs is not None else ""
        stage_str = f"  Stage {elite_stage}" if elite_stage else ""
        msg += f"│ 🏆 Elite:         <code>{elite_s:.0f}/100</code>{rs_str}{stage_str}{flags_str}\n"

    n_sources = len(sources)
    if n_sources == 3:
        msg += f"│ 🔥 <i>Consenso PIENO: tutti e 3 gli agenti concordano (+12 bonus)</i>\n"
    elif n_sources == 2:
        msg += f"│ ✨ <i>Confluenza: 2 agenti concordano (+5 bonus)</i>\n"
    msg += f"│\n"

    # Trend + Pattern
    msg += f"│ 📈 Trend: <b>{_trend_emoji(trend)} {trend}</b>\n"
    if pattern and pattern != "none":
        msg += f"│ 🔶 Pattern: <b>{pattern.replace('_', ' ').title()}</b>\n"
    msg += f"│ 🌍 Regime: <code>{regime_icons.get(regime, regime)}</code>  Settore: <code>{sector}</code>\n"
    msg += f"│\n"

    # Targets
    msg += f"│ 🎯 <b>Target attesi:</b>\n"
    msg += f"│   1 giorno:  <code>{t1_s}{t1:.1f}%</code>\n"
    msg += f"│   3 giorni:  <code>{t3_s}{t3:.1f}%</code>\n"
    msg += f"│   5 giorni:  <code>{t5_s}{t5:.1f}%</code>\n│\n"

    # Setup
    if entry_z and entry_z[0]:
        msg += f"│ 📌 Entry zone:  <code>{entry_z[0]} — {entry_z[1]}</code>\n"
    if stop and stop != "—":
        msg += f"│ 🔴 Stop Loss:   <code>{stop}</code>\n"
    if target and target != "—":
        msg += f"│ 🟢 Target:      <code>{target}</code>\n"
    msg += f"│\n"

    # Indicators
    msg += f"│ 📈 RSI: <code>{rsi}</code>  Vol: <code>{vol_r}x</code>\n│\n"

    # Rationale (Murphy + signals)
    if rationale:
        msg += f"│ 📖 <b>Analisi tecnica:</b>\n"
        for line in rationale[:5]:
            short = line[:100].replace("<b>", "").replace("</b>", "").replace("<code>", "").replace("</code>", "")
            msg += f"│   • <i>{short}</i>\n"
        msg += f"│\n"

    # Learning intel
    msg += f"│ 🧠 <b>Learning Intel:</b>\n"
    msg += f"│   Confidenza: {conf_icons.get(conf, conf)}\n"
    msg += f"│   RL Signal:  {rl_icons.get(rl, rl)}\n"
    if win_p is not None and win_p != 0.5:
        msg += f"│   Win Prob (AI): <code>{win_p:.0%}</code>\n"
    if mem and mem.get("k_found", 0) >= 3:
        msg += (
            f"│   Memoria ({mem['k_found']} episodi simili): "
            f"<code>{mem.get('estimated_win_rate', 0):.0%}</code> win rate\n"
        )
    msg += f"│\n"
    msg += f"└─────────────────────────────\n"
    msg += f"👇 <b>Scegli il timeframe per il grafico con pattern Murphy:</b>"
    return msg


# ─────────────────────────────────────────────────────────────────────────────
# Save / Load
# ─────────────────────────────────────────────────────────────────────────────

def save_unified_data(top25: list, meta: dict):
    """Save unified top25 to JSON for bot_handler to load later."""
    os.makedirs("data", exist_ok=True)
    output = {
        "timestamp": datetime.now().isoformat(),
        "meta":      meta,
        "top25":     top25,
        # Index by ticker for O(1) lookup
        "by_ticker": {p["ticker"]: p for p in top25},
    }
    with open(UNIFIED_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)


def load_ticker_detail(ticker: str) -> dict | None:
    """Load a single ticker's detail from the saved unified data."""
    if not os.path.exists(UNIFIED_PATH):
        return None
    try:
        with open(UNIFIED_PATH) as f:
            data = json.load(f)
        return data.get("by_ticker", {}).get(ticker)
    except Exception as e:
        logger.warning(f"[unified] load_ticker_detail error: {e}")
        return None


def get_saved_meta() -> dict:
    """Load meta info from saved unified data."""
    if not os.path.exists(UNIFIED_PATH):
        return {}
    try:
        with open(UNIFIED_PATH) as f:
            return json.load(f).get("meta", {})
    except Exception:
        return {}


# ─────────────────────────────────────────────────────────────────────────────
# Main sender
# ─────────────────────────────────────────────────────────────────────────────

async def send_unified_top25(bot_app=None) -> list:
    """
    Build, save, and send the unified TOP25 message.
    bot_app: optional telegram Application instance for send_message with reply_markup.
    Returns the top25 list.
    """
    from src.config import TELEGRAM_CHAT_ID

    top25 = _build_unified_ranking()
    if not top25:
        logger.warning("[unified] No tickers available for unified ranking.")
        await send_text_message("⚠️ <b>Unified Top20</b>: nessun dato disponibile. Assicurati che Predictive, Murphy ed Elite Agent siano già stati eseguiti.")
        return []

    # Determine meta
    meta = {"regime": "—", "macro_bias": "neutral"}
    for path in [MURPHY_PATH, TOP100_PATH, ELITE_PATH]:
        if os.path.exists(path):
            try:
                with open(path) as f:
                    d = json.load(f)
                if meta["regime"] == "—":
                    meta["regime"] = d.get("regime", "—")
                if meta["macro_bias"] == "neutral":
                    meta["macro_bias"] = d.get("macro_bias", d.get("macro", {}).get("macro_bias", "neutral"))
            except Exception:
                pass

    save_unified_data(top25, meta)

    # Build main message + keyboard
    msg      = build_top25_message(top25, meta)
    keyboard = build_top25_keyboard(top25)

    # Send with inline buttons — requires bot_app for reply_markup
    if bot_app is not None:
        try:
            chat_id = TELEGRAM_CHAT_ID or ""
            await bot_app.bot.send_message(
                chat_id=chat_id,
                text=msg,
                parse_mode="HTML",
                reply_markup=keyboard,
                disable_web_page_preview=True,
            )
            logger.info(f"[unified] TOP25 message sent with {len(top25)} buttons.")
        except Exception as e:
            logger.error(f"[unified] send with keyboard failed: {e}")
            await send_text_message(msg)
    else:
        # Fallback: send without buttons
        await send_text_message(msg)

    return top25
