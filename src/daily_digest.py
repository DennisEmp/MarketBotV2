# ─────────────────────────────────────────────────────────────────────────────
# src/daily_digest.py — Digest Giornaliero Unificato
#
# Aggrega i risultati di TUTTI gli agenti in un unico messaggio Telegram:
#   🏆 Elite Agent   (Weinstein/Minervini/Wyckoff/O'Neil)
#   🔮 Predictive    (AI momentum 1-day)
#   📐 Murphy        (Analisi tecnica classica)
#   📈 Screener      (Momentum attuale)
#
# L'utente clicca un ticker → riceve analisi dettagliata + sceglie timeframe
# → riceve il chart con pattern e indicatori.
# ─────────────────────────────────────────────────────────────────────────────

import json
import logging
import os
from collections import defaultdict
from datetime import datetime

import pytz
from telegram import Bot, InlineKeyboardButton, InlineKeyboardMarkup

from src.config import TELEGRAM_TOKEN, TIMEZONE, TELEGRAM_CHAT_ID
from src.sender import send_text_message

logger = logging.getLogger(__name__)

try:
    from learning.ml_classifier import predict_setup_probability
    from learning.feature_extractor import build_feature_vector
    from src.regime_features import compute_market_regime
    _HAS_ML = True
except Exception:
    _HAS_ML = False

# ── Path dei JSON prodotti dagli agenti ──────────────────────────────────────
ELITE_PATH    = "data/elite_premarket.json"
PRED_PATH     = "data/predictive_top100.json"
MURPHY_PATH   = "data/murphy_top20.json"
SCREENER_PATH = "data/screener_top10.json"
DIGEST_PATH   = "data/daily_digest.json"

TOP_PER_SOURCE    = 5    # righe per agente nel messaggio principale
MAX_BUTTONS       = 30   # massimo bottoni nella tastiera (Telegram limit ~100)


# ═════════════════════════════════════════════════════════════════════════════
# 1. CARICAMENTO DATI
# ═════════════════════════════════════════════════════════════════════════════

def _load_elite() -> list:
    if not os.path.exists(ELITE_PATH):
        return []
    try:
        with open(ELITE_PATH) as f:
            d = json.load(f)
        picks = d.get("top20", d.get("top50", []))
        return [
            {
                "ticker":       p["ticker"],
                "source":       "elite",
                "score":        float(p.get("elite_score", 0)),
                "elite_score":  float(p.get("elite_score", 0)),
                "stage":        p.get("stage", 1),
                "rs_raw":       p.get("rs_raw", 0),
                "vcp":          p.get("vcp_detected", False),
                "oops":         p.get("oops", False),
                "holy_grail":   p.get("holy_grail", False),
                "sos":          p.get("sos", False),
                "spring":       p.get("spring", False),
                "breakout_5d":  p.get("breakout_5d", False),
                "triple_bullish": p.get("triple_bullish", False),
                "pocket_pivot": p.get("pocket_pivot", False),
                "gap_pct":      p.get("gap_pct", 0),
                "vol_ratio":    p.get("vol_ratio", 1.0),
                "price":        p.get("price", 0),
                "atr":          p.get("atr", 0),
                "signals":      p.get("signals", []),
                "scores":       p.get("scores", {}),
                "_raw":         p,
            }
            for p in picks if p.get("ticker")
        ]
    except Exception as e:
        logger.warning(f"[digest] load elite failed: {e}")
        return []


def _load_predictive() -> list:
    if not os.path.exists(PRED_PATH):
        return []
    try:
        with open(PRED_PATH) as f:
            d = json.load(f)
        picks = d.get("top100", d.get("top10", []))
        return [
            {
                "ticker":       p["ticker"],
                "source":       "predictive",
                "score":        float(p.get("score_1d", p.get("pred_score", 0))),
                "pred_score":   float(p.get("pred_score", 0)),
                "score_1d":     float(p.get("score_1d", p.get("pred_score", 0))),
                "trend":        p.get("regime", "—"),
                "vol_ratio":    p.get("vol_ratio", "—"),
                "gap_pct":      p.get("gap_open_pct", 0),
                "rsi":          p.get("rsi", "—"),
                "price":        p.get("entry_price", 0),
                "target_1d":    p.get("target_1d_pct", 0),
                "stop_loss":    p.get("setup", {}).get("sl"),
                "target":       p.get("setup", {}).get("tp2"),
                "confidence":   p.get("confidence", "medium"),
                "rl_action":    p.get("rl_action", "watch"),
                "signals":      p.get("signals", [])[:4],
                "pattern":      (p.get("patterns", {}).get("names", ["—"])[0]
                                 if p.get("patterns") else "—"),
                "meta_win_prob": p.get("meta_win_prob"),
                "_raw":         p,
            }
            for p in picks if p.get("ticker")
        ]
    except Exception as e:
        logger.warning(f"[digest] load predictive failed: {e}")
        return []


def _load_murphy() -> list:
    if not os.path.exists(MURPHY_PATH):
        return []
    try:
        with open(MURPHY_PATH) as f:
            d = json.load(f)
        picks = d.get("top20", [])
        return [
            {
                "ticker":       p["ticker"],
                "source":       "murphy",
                "score":        float(p.get("murphy_score", p.get("pred_score", 0))),
                "murphy_score": float(p.get("murphy_score", p.get("pred_score", 0))),
                "trend":        p.get("trend", "—"),
                "pattern":      p.get("pattern", "—"),
                "confidence":   p.get("confidence", "medium"),
                "rl_action":    p.get("rl_action", "watch"),
                "price":        p.get("entry_price", p.get("_meta", {}).get("price", 0)),
                "rsi":          p.get("rsi", p.get("_meta", {}).get("rsi", "—")),
                "vol_ratio":    p.get("vol_ratio", p.get("_meta", {}).get("vol_ratio", "—")),
                "stop_loss":    p.get("stop_loss"),
                "target":       p.get("target"),
                "target_1d":    p.get("target_1d_pct", 0),
                "signals":      p.get("rationale", [])[:4],
                "meta_win_prob": p.get("meta_win_prob"),
                "_raw":         p,
            }
            for p in picks if p.get("ticker")
        ]
    except Exception as e:
        logger.warning(f"[digest] load murphy failed: {e}")
        return []


def _load_screener() -> list:
    if not os.path.exists(SCREENER_PATH):
        return []
    try:
        with open(SCREENER_PATH) as f:
            picks = json.load(f)
        if isinstance(picks, dict):
            picks = picks.get("picks", [])
        return [
            {
                "ticker":    p["ticker"],
                "source":    "screener",
                "score":     float(p.get("score", 0)),
                "rsi":       p.get("rsi", "—"),
                "vol_ratio": p.get("vol_ratio", "—"),
                "price":     p.get("price", 0),
                "tv_url":    p.get("tv_url", ""),
                "signals":   [],
                "_raw":      p,
            }
            for p in picks if p.get("ticker")
        ]
    except Exception as e:
        logger.warning(f"[digest] load screener failed: {e}")
        return []


def _load_meta() -> dict:
    """Legge regime e macro bias dai JSON disponibili."""
    meta = {"regime": "—", "macro_bias": "neutral"}
    for path in [MURPHY_PATH, PRED_PATH]:
        if os.path.exists(path):
            try:
                with open(path) as f:
                    d = json.load(f)
                meta["regime"]     = d.get("regime", meta["regime"])
                meta["macro_bias"] = d.get("macro_bias",
                                           d.get("macro", {}).get("macro_bias", meta["macro_bias"]))
                if meta["regime"] != "—":
                    break
            except Exception:
                pass
    return meta


# ═════════════════════════════════════════════════════════════════════════════
# 2. RANKING COMBINATO E CONFLUENZA
# ═════════════════════════════════════════════════════════════════════════════

def _build_combined(elite, predictive, murphy, screener) -> tuple[list, list, list]:
    """
    Produce:
      - combined_ranking: tutti i ticker unificati con combined_score
      - confluence: ticker in 2+ sorgenti (ordinati per combined_score)
      - by_ticker: dict {ticker: entry} per lookup rapido
    """
    # Peso per sorgente nel combined score
    SOURCE_WEIGHT = {"elite": 0.38, "predictive": 0.28, "murphy": 0.24, "screener": 0.10}

    bucket: dict[str, dict] = {}

    def _merge(picks, source):
        w = SOURCE_WEIGHT[source]
        for p in picks:
            t = p["ticker"]
            if t not in bucket:
                bucket[t] = {
                    "ticker":    t,
                    "sources":   [],
                    "combined_score": 0.0,
                    "price":     p.get("price", 0),
                    "signals":   p.get("signals", []),
                    # Campi per dettaglio
                    "elite_score":   None,
                    "pred_score":    None,
                    "score_1d":      None,
                    "murphy_score":  None,
                    "screener_score":None,
                    "stage":         None,
                    "rs_raw":        None,
                    "vcp":           False,
                    "oops":          False,
                    "holy_grail":    False,
                    "sos":           False,
                    "spring":        False,
                    "breakout_5d":   False,
                    "triple_bullish":False,
                    "pocket_pivot":  False,
                    "gap_pct":       0,
                    "vol_ratio":     "—",
                    "rsi":           "—",
                    "trend":         "—",
                    "pattern":       "—",
                    "confidence":    "medium",
                    "rl_action":     "watch",
                    "stop_loss":     None,
                    "target":        None,
                    "target_1d":     0,
                    "meta_win_prob": None,
                    "atr":           0,
                    "scores":        {},
                    "_sources_data": {},
                }
            e = bucket[t]
            e["sources"].append(source)
            e["combined_score"] += p["score"] * w
            e["_sources_data"][source] = p

            # Copia i campi specifici della sorgente
            if source == "elite":
                e["elite_score"]   = p.get("elite_score")
                e["stage"]         = p.get("stage")
                e["rs_raw"]        = p.get("rs_raw")
                e["vcp"]           = p.get("vcp", False)
                e["oops"]          = p.get("oops", False)
                e["holy_grail"]    = p.get("holy_grail", False)
                e["sos"]           = p.get("sos", False)
                e["spring"]        = p.get("spring", False)
                e["breakout_5d"]   = p.get("breakout_5d", False)
                e["triple_bullish"]= p.get("triple_bullish", False)
                e["pocket_pivot"]  = p.get("pocket_pivot", False)
                e["gap_pct"]       = p.get("gap_pct", 0)
                e["atr"]           = p.get("atr", 0)
                e["scores"]        = p.get("scores", {})
                e["signals"]       = p.get("signals", [])
                e["price"]         = p.get("price") or e["price"]
            elif source == "predictive":
                e["pred_score"]    = p.get("pred_score")
                e["score_1d"]      = p.get("score_1d")
                e["trend"]         = p.get("trend", e["trend"])
                e["vol_ratio"]     = p.get("vol_ratio", e["vol_ratio"])
                e["rsi"]           = p.get("rsi", e["rsi"])
                e["gap_pct"]       = p.get("gap_pct") or e["gap_pct"]
                e["confidence"]    = p.get("confidence", e["confidence"])
                e["rl_action"]     = p.get("rl_action", e["rl_action"])
                e["stop_loss"]     = p.get("stop_loss") or e["stop_loss"]
                e["target"]        = p.get("target") or e["target"]
                e["target_1d"]     = p.get("target_1d") or e["target_1d"]
                e["meta_win_prob"] = p.get("meta_win_prob")
                e["pattern"]       = p.get("pattern", e["pattern"])
                e["price"]         = p.get("price") or e["price"]
                if not e["signals"]:
                    e["signals"]   = p.get("signals", [])
            elif source == "murphy":
                e["murphy_score"]  = p.get("murphy_score")
                e["trend"]         = p.get("trend", e["trend"])
                e["pattern"]       = p.get("pattern", e["pattern"])
                e["confidence"]    = p.get("confidence", e["confidence"])
                e["vol_ratio"]     = p.get("vol_ratio", e["vol_ratio"])
                e["rsi"]           = p.get("rsi", e["rsi"])
                e["stop_loss"]     = p.get("stop_loss") or e["stop_loss"]
                e["target"]        = p.get("target") or e["target"]
                e["target_1d"]     = p.get("target_1d") or e["target_1d"]
                e["meta_win_prob"] = p.get("meta_win_prob") or e["meta_win_prob"]
                e["price"]         = p.get("price") or e["price"]
                if not e["signals"]:
                    e["signals"]   = p.get("signals", [])
            elif source == "screener":
                e["screener_score"] = p.get("score")
                e["rsi"]           = p.get("rsi", e["rsi"])
                e["vol_ratio"]     = p.get("vol_ratio", e["vol_ratio"])
                e["price"]         = p.get("price") or e["price"]

    _merge(elite,      "elite")
    _merge(predictive, "predictive")
    _merge(murphy,     "murphy")
    _merge(screener,   "screener")

    # Bonus confluenza: +5 per ogni sorgente aggiuntiva oltre la prima
    for e in bucket.values():
        n = len(e["sources"])
        if n >= 2:
            e["combined_score"] = min(100.0, e["combined_score"] + (n - 1) * 5)
        e["combined_score"] = round(e["combined_score"], 1)

    ranked = sorted(bucket.values(), key=lambda x: x["combined_score"], reverse=True)
    confluence = [p for p in ranked if len(p["sources"]) >= 2]
    by_ticker = {p["ticker"]: p for p in ranked}

    return ranked, confluence, by_ticker


# ═════════════════════════════════════════════════════════════════════════════
# 3. COSTRUZIONE MESSAGGIO
# ═════════════════════════════════════════════════════════════════════════════

def _trend_icon(trend: str) -> str:
    return {"strong_uptrend": "🚀", "uptrend": "📈", "sideways": "➡️",
            "downtrend": "📉", "strong_downtrend": "⬇️", "bull": "📈",
            "bull_hot": "🚀"}.get(str(trend).lower(), "")


def _conf_icon(conf: str) -> str:
    return {"high": "🟢", "medium": "🟡", "low": "🔴"}.get(conf, "🟡")


def _score_bar(score: float, width: int = 8) -> str:
    filled = max(0, min(width, round(score / 100 * width)))
    return "█" * filled + "░" * (width - filled)


def _flags(p: dict) -> str:
    f = []
    if p.get("vcp"):          f.append("VCP")
    if p.get("oops"):         f.append("OOPS")
    if p.get("holy_grail"):   f.append("HG")
    if p.get("sos"):          f.append("SoS")
    if p.get("spring"):       f.append("Spr")
    if p.get("breakout_5d"):  f.append("BO5d")
    if p.get("triple_bullish"):f.append("3Scr")
    if p.get("pocket_pivot"): f.append("PP")
    return "  [" + " · ".join(f) + "]" if f else ""


def _source_badges(sources: list) -> str:
    badges = {"elite": "🏆", "predictive": "🔮", "murphy": "📐", "screener": "📈"}
    return "".join(badges[s] for s in sources if s in badges)


def build_digest_message(
    elite:      list,
    predictive: list,
    murphy:     list,
    screener:   list,
    confluence: list,
    meta:       dict,
    now_str:    str,
) -> str:

    regime_map = {
        "crash":     "💀 CRASH",
        "bear":      "🐻 BEAR",
        "sideways":  "↔️  SIDEWAYS",
        "bull":      "🐂 BULL",
        "bull_hot":  "🔥 BULL HOT",
    }
    macro_map = {
        "risk-on":  "🟢 Risk-ON",
        "risk-off": "🔴 Risk-OFF",
        "neutral":  "🟡 Neutro",
    }
    regime_str = regime_map.get(meta.get("regime", ""), meta.get("regime", "—"))
    macro_str  = macro_map.get(meta.get("macro_bias", "neutral"), "🟡 Neutro")

    lines = [
        "╔══════════════════════════════╗",
        f"║  🎯 <b>DAILY DIGEST</b>  {now_str}",
        f"║  {regime_str}  ·  {macro_str}",
        "╚══════════════════════════════╝",
        "",
    ]

    medals = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣"]

    # ── CONFLUENZA ─────────────────────────────────────────────────────────
    if confluence:
        lines.append("⭐ <b>CONFLUENZA</b> — 2+ agenti concordano")
        lines.append("─────────────────────────────")
        for p in confluence[:5]:
            badges  = _source_badges(p["sources"])
            score_s = []
            if p.get("elite_score"):     score_s.append(f"🏆{p['elite_score']:.0f}")
            if p.get("pred_score"):      score_s.append(f"🔮{p['pred_score']:.0f}")
            if p.get("murphy_score"):    score_s.append(f"📐{p['murphy_score']:.0f}")
            if p.get("screener_score"):  score_s.append(f"📈{p['screener_score']:.0f}")
            scores_inline = "  ".join(score_s)
            fl = _flags(p)
            gap_s = f"  Gap:{p['gap_pct']:+.1f}%" if p.get("gap_pct") else ""
            lines.append(
                f"  🔥 <b>{p['ticker']}</b>  {badges}  "
                f"Score: <code>{p['combined_score']}</code>\n"
                f"       {scores_inline}{gap_s}{fl}"
            )
        lines.append("")

    # ── ELITE ──────────────────────────────────────────────────────────────
    if elite:
        lines.append("🏆 <b>ELITE</b> — Weinstein · Minervini · Wyckoff · O'Neil")
        lines.append("─────────────────────────────")
        conf_short = {"high": "H", "medium": "M", "low": "L"}
        for i, p in enumerate(elite[:TOP_PER_SOURCE]):
            stage_s = f"S{p.get('stage', '?')}"
            rs_s    = f"RS:{p.get('rs_raw', 0):+.0f}"
            vol_s   = f"Vol:{p.get('vol_ratio', 1.0):.1f}x"
            gap_s   = f"  Gap:{p.get('gap_pct', 0):+.1f}%" if p.get("gap_pct") else ""
            fl      = _flags(p)
            lines.append(
                f"  {medals[i]} <b>{p['ticker']}</b>  "
                f"<code>{p['elite_score']:.0f}</code>  "
                f"{stage_s}  {rs_s}  {vol_s}{gap_s}{fl}"
            )
        lines.append("")

    # ── PREDICTIVO ─────────────────────────────────────────────────────────
    if predictive:
        lines.append("🔮 <b>PREDITTIVO</b> — AI momentum 1-day")
        lines.append("─────────────────────────────")
        for i, p in enumerate(predictive[:TOP_PER_SOURCE]):
            trend_s = _trend_icon(p.get("trend", ""))
            vol_s   = f"Vol:{p.get('vol_ratio', '—')}x" if p.get("vol_ratio") not in ("—", None) else ""
            gap_s   = f"  Gap:{p.get('gap_pct', 0):+.1f}%" if p.get("gap_pct") else ""
            t1_s    = f"  +{p['target_1d']:.1f}%→" if p.get("target_1d") else ""
            conf_s  = _conf_icon(p.get("confidence", "medium"))
            lines.append(
                f"  {medals[i]} <b>{p['ticker']}</b>  "
                f"1D:<code>{p['score_1d']:.0f}</code>  "
                f"{trend_s}  {vol_s}{gap_s}{t1_s}  {conf_s}"
            )
        lines.append("")

    # ── MURPHY ─────────────────────────────────────────────────────────────
    if murphy:
        lines.append("📐 <b>MURPHY</b> — Analisi tecnica classica")
        lines.append("─────────────────────────────")
        for i, p in enumerate(murphy[:TOP_PER_SOURCE]):
            trend_s   = _trend_icon(p.get("trend", ""))
            pattern_s = p.get("pattern", "").replace("_", " ").replace("breakout", "BO")[:18] if p.get("pattern") not in ("—", None) else ""
            conf_s    = _conf_icon(p.get("confidence", "medium"))
            t1_s      = f"  +{p['target_1d']:.1f}%→" if p.get("target_1d") else ""
            lines.append(
                f"  {medals[i]} <b>{p['ticker']}</b>  "
                f"<code>{p['murphy_score']:.0f}</code>  "
                f"{trend_s}  <i>{pattern_s}</i>{t1_s}  {conf_s}"
            )
        lines.append("")

    # ── SCREENER ───────────────────────────────────────────────────────────
    if screener:
        lines.append("📈 <b>SCREENER</b> — Momentum attuale")
        lines.append("─────────────────────────────")
        for i, p in enumerate(screener[:TOP_PER_SOURCE]):
            rsi_s = f"RSI:{p.get('rsi', '—')}" if p.get("rsi") not in ("—", None) else ""
            vol_s = f"Vol:{p.get('vol_ratio', '—')}x" if p.get("vol_ratio") not in ("—", None) else ""
            lines.append(
                f"  {medals[i]} <b>{p['ticker']}</b>  "
                f"Score:<code>{p['score']:.0f}</code>  "
                f"{rsi_s}  {vol_s}"
            )
        lines.append("")

    # ── Footer + istruzione ────────────────────────────────────────────────
    lines += [
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        "🏆=Elite  🔮=Predittivo  📐=Murphy  📈=Screener",
        "👇 <b>Clicca un ticker per analisi completa + grafico:</b>",
    ]

    return "\n".join(lines)


# ═════════════════════════════════════════════════════════════════════════════
# 4. TASTIERA INLINE
# ═════════════════════════════════════════════════════════════════════════════

def build_digest_keyboard(ranked: list) -> InlineKeyboardMarkup:
    """
    Griglia di bottoni con i ticker.
    I ticker in confluenza (2+ sorgenti) appaiono prima, poi gli altri.
    Max MAX_BUTTONS bottoni totali, 5 per riga.
    """
    # Prima la confluenza, poi il resto (già ordinati per combined_score)
    conf   = [p["ticker"] for p in ranked if len(p["sources"]) >= 2]
    others = [p["ticker"] for p in ranked if len(p["sources"]) < 2]

    # Costruisce lista unica senza duplicati, rispettando l'ordine
    seen, ordered = set(), []
    for t in (conf + others):
        if t not in seen:
            seen.add(t)
            ordered.append(t)

    ordered = ordered[:MAX_BUTTONS]

    buttons = [
        InlineKeyboardButton(t, callback_data=f"digest|{t}")
        for t in ordered
    ]
    rows = [buttons[i:i+5] for i in range(0, len(buttons), 5)]
    return InlineKeyboardMarkup(rows)


# ═════════════════════════════════════════════════════════════════════════════
# 5. SCHEDA DETTAGLIO TICKER (mostrata quando utente clicca un bottone)
# ═════════════════════════════════════════════════════════════════════════════

def _sep(title: str = "") -> str:
    if title:
        return f"─── {title} ───"
    return "──────────────────────────────"


def _clean(s: str) -> str:
    for tag in ("<b>", "</b>", "<i>", "</i>", "<code>", "</code>"):
        s = s.replace(tag, "")
    return s


def _sintesi(p: dict) -> str:
    """Genera una riga di sintesi operativa basata su score e setup disponibili."""
    combined = p.get("combined_score", 0)
    sources  = p.get("sources", [])
    sl       = p.get("stop_loss")
    tgt      = p.get("target")
    price    = p.get("price", 0)

    # Calcola quanti segnali convergono in direzione rialzista
    bull_signals = 0
    if p.get("stage") in (2,):                 bull_signals += 1
    if (p.get("rs_raw") or 0) > 5:             bull_signals += 1
    if p.get("vcp") or p.get("holy_grail"):    bull_signals += 1
    if p.get("rl_action") in ("buy", "hold"):  bull_signals += 1
    if p.get("trend", "") in ("uptrend", "strong_uptrend", "bull", "bull_hot"):
        bull_signals += 1
    rsi_v = p.get("rsi")
    if rsi_v not in ("—", None):
        try:
            if 40 <= float(rsi_v) <= 65: bull_signals += 1
        except Exception: pass

    # Calcola R:R se possibile
    rr_s = ""
    if price and sl and tgt and abs(price - sl) > 0:
        rr = abs(tgt - price) / abs(price - sl)
        rr_s = f"  ·  R:R <b>1:{rr:.1f}</b>"

    # Raccomandazione
    n_src = len(sources)
    if combined >= 70 and bull_signals >= 4 and n_src >= 2:
        rec = "🟢 <b>SETUP FORTE</b> — confluenza multipla, condizioni favorevoli"
    elif combined >= 55 and bull_signals >= 3:
        rec = "🟡 <b>SETUP POSITIVO</b> — segnali discreti, rischio controllato"
    elif combined >= 40:
        rec = "🟡 <b>OSSERVARE</b> — potenziale, attendere conferma"
    else:
        rec = "🔴 <b>DEBOLE</b> — segnali contrastanti, cautela"

    return f"{rec}{rr_s}"


def build_digest_ticker_detail(p: dict) -> str:
    """Scheda dettaglio ticker — struttura chiara per leggibilità rapida."""
    ticker   = p["ticker"]
    combined = p.get("combined_score", 0)
    sources  = p.get("sources", [])
    price    = p.get("price", 0)
    signals  = p.get("signals", [])
    tv_url   = f"https://www.tradingview.com/chart/?symbol={ticker}"

    score_emoji = "🟢" if combined >= 65 else ("🟡" if combined >= 40 else "🔴")
    bar         = _score_bar(combined, 10)
    price_s     = f"${price:.2f}" if price else "—"

    # Badge fonti
    src_names = {"elite": "🏆 Elite", "predictive": "🔮 AI",
                 "murphy": "📐 Murphy", "screener": "📈 Screener"}
    badges = "  ".join(src_names[s] for s in sources if s in src_names)

    # ── INTESTAZIONE ──────────────────────────────────────────────────
    lines = [
        f"<b>📊 {ticker}</b>  ·  {price_s}  ·  🔗 <a href='{tv_url}'>TradingView</a>",
        f"{_sep()}",
        # SINTESI OPERATIVA (box prominente)
        _sintesi(p),
        f"{_sep()}",
        # Score + barra visiva
        f"{score_emoji} Score combinato: <b>{combined:.0f}/100</b>  <code>{bar}</code>",
        f"Agenti: {badges}" + (f"  ✨ <i>({len(sources)} confluenti)</i>"
                                if len(sources) >= 2 else ""),
    ]

    # ── 🏆 ELITE ──────────────────────────────────────────────────────
    if p.get("elite_score") is not None:
        stage = p.get("stage", "?")
        rs    = p.get("rs_raw", 0) or 0
        rs_ic = "🟢" if rs > 5 else ("🟡" if rs > 0 else "🔴")
        vol_v = p.get("vol_ratio", "—")
        vol_s = f"  Vol: {vol_v}x" if vol_v not in ("—", None) else ""

        stage_desc = {1: "Base/Accumulo", 2: "Espansione ↑", 3: "Top/Distribuzione", 4: "Declino ↓"}
        stage_s = f"S{stage} — {stage_desc.get(stage, '')}" if stage else "—"

        lines += [
            f"{_sep('🏆 ELITE — Weinstein')}",
            f"Score: <code>{p['elite_score']:.0f}</code>  ·  Fase: <b>{stage_s}</b>",
            f"RS vs SPY: {rs_ic} <code>{rs:+.1f}</code>{vol_s}",
        ]
        fl = []
        if p.get("vcp"):           fl.append("VCP")
        if p.get("oops"):          fl.append("OOPS")
        if p.get("holy_grail"):    fl.append("Holy Grail")
        if p.get("sos"):           fl.append("Sign of Strength")
        if p.get("spring"):        fl.append("Spring (Wyckoff)")
        if p.get("breakout_5d"):   fl.append("Breakout 5d")
        if p.get("triple_bullish"):fl.append("Triple Screen ↑")
        if p.get("pocket_pivot"):  fl.append("Pocket Pivot")
        if fl:
            lines.append(f"🔖 Setup: <b>{' · '.join(fl)}</b>")
        if p.get("gap_pct"):
            g = p["gap_pct"]
            lines.append(f"{'🔼' if g > 0 else '🔽'} Gap: <code>{g:+.1f}%</code>")

    # ── 🔮 AI PREDITTIVO ──────────────────────────────────────────────
    if p.get("pred_score") is not None:
        score_1d = p.get("score_1d", p["pred_score"])
        conf     = p.get("confidence", "medium")
        conf_ic  = _conf_icon(conf)
        conf_lab = {"high": "Alta", "medium": "Media", "low": "Bassa"}.get(conf, conf)
        trend    = p.get("trend", "—")
        rsi_v    = p.get("rsi", "—")
        vol_v    = p.get("vol_ratio", "—")
        win      = p.get("meta_win_prob")

        lines += [
            f"{_sep('🔮 AI PREDITTIVO')}",
            f"Score 1d: <code>{score_1d:.0f}</code>  ·  Confidenza: {conf_ic} {conf_lab}",
            f"Trend: {_trend_icon(trend)} {trend}  ·  RSI: <code>{rsi_v}</code>  ·  Vol: <code>{vol_v}x</code>",
        ]
        if p.get("target_1d"):
            lines.append(f"Target 1d: <code>+{p['target_1d']:.1f}%</code>")
        if win and win != 0.5:
            lines.append(f"🤖 Win-prob ML: <code>{win:.0%}</code>")

    # ── 📐 MURPHY ─────────────────────────────────────────────────────
    if p.get("murphy_score") is not None:
        pattern_s = str(p.get("pattern", "—")).replace("_", " ").title()
        trend     = p.get("trend", "—")
        rsi_v     = p.get("rsi", "—")
        conf_ic   = _conf_icon(p.get("confidence", "medium"))
        lines += [
            f"{_sep('📐 MURPHY — Tecnica Classica')}",
            f"Score: <code>{p['murphy_score']:.0f}</code>  ·  {conf_ic}  ·  Pattern: <b>{pattern_s}</b>",
            f"Trend: {_trend_icon(trend)} {trend}  ·  RSI: <code>{rsi_v}</code>",
        ]

    # ── 📈 SCREENER ───────────────────────────────────────────────────
    if p.get("screener_score") is not None:
        rsi_v = p.get("rsi", "—")
        vol_v = p.get("vol_ratio", "—")
        lines += [
            f"{_sep('📈 SCREENER — Momentum')}",
            f"Score: <code>{p['screener_score']:.0f}</code>  ·  RSI: <code>{rsi_v}</code>  ·  Vol: <code>{vol_v}x</code>",
        ]

    # ── 🎯 SETUP OPERATIVO ─────────────────────────────────────────────
    sl  = p.get("stop_loss")
    tgt = p.get("target")
    atr = p.get("atr", 0)
    if price and (sl or tgt or atr):
        lines.append(f"{_sep('🎯 SETUP')}")
        setup_row = f"Entry <code>{price_s}</code>"
        if sl:
            risk_pct = abs(price - sl) / price * 100
            setup_row += f"  →  Stop <code>${sl:.2f}</code> <i>(−{risk_pct:.1f}%)</i>"
        lines.append(setup_row)
        if tgt:
            reward_pct = abs(tgt - price) / price * 100
            rr_str = ""
            if sl and abs(price - sl) > 0:
                rr = abs(tgt - price) / abs(price - sl)
                rr_col = "🟢" if rr >= 2 else ("🟡" if rr >= 1 else "🔴")
                rr_str = f"  {rr_col} R:R <b>1:{rr:.1f}</b>"
            lines.append(f"Target <code>${tgt:.2f}</code> <i>(+{reward_pct:.1f}%)</i>{rr_str}")
        elif atr and price:
            lines.append(f"Target est. <code>${price + atr*2.5:.2f}</code>  <i>(2.5×ATR)</i>")

    # ── 📢 SEGNALI ─────────────────────────────────────────────────────
    if signals:
        lines.append(f"{_sep('📢 SEGNALI')}")
        for s in signals[:3]:
            lines.append(f"• {_clean(s)[:85]}")

    # ── AZIONE consigliata + footer ────────────────────────────────────
    rl = p.get("rl_action", "watch")
    rl_map = {"buy": "🛒 Acquisto", "hold": "✋ Mantieni", "sell": "📤 Vendita",
              "watch": "👁 Monitora", "avoid": "⛔ Evita"}
    rl_label = rl_map.get(rl, f"👁 {rl.title()}")

    lines += [
        f"{_sep()}",
        f"🤖 Azione suggerita: <b>{rl_label}</b>",
        "👇 <b>Scegli timeframe per il grafico:</b>",
    ]
    return "\n".join(lines)


# ═════════════════════════════════════════════════════════════════════════════
# 6. SALVATAGGIO
# ═════════════════════════════════════════════════════════════════════════════

def save_digest(combined: list, confluence: list, by_ticker: dict, meta: dict):
    os.makedirs("data", exist_ok=True)
    payload = {
        "timestamp":  datetime.now().isoformat(),
        "meta":       meta,
        "combined":   combined[:40],
        "confluence": confluence,
        "by_ticker":  by_ticker,
    }
    with open(DIGEST_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)


def load_digest_ticker(ticker: str) -> dict | None:
    if not os.path.exists(DIGEST_PATH):
        return None
    try:
        with open(DIGEST_PATH) as f:
            return json.load(f).get("by_ticker", {}).get(ticker)
    except Exception:
        return None


# ═════════════════════════════════════════════════════════════════════════════
# 7. ENTRY POINT — chiamato dallo scheduler
# ═════════════════════════════════════════════════════════════════════════════

async def send_daily_digest(bot_app=None) -> list:
    """
    Legge tutti i JSON degli agenti, costruisce il messaggio unificato
    e lo invia su Telegram con tastiera inline.
    Ritorna la lista combined ranking.
    """
    elite      = _load_elite()
    predictive = _load_predictive()
    murphy     = _load_murphy()
    screener   = _load_screener()
    meta       = _load_meta()

    # Verifica che almeno un agente abbia dati
    total = len(elite) + len(predictive) + len(murphy) + len(screener)
    if total == 0:
        await send_text_message(
            "⚠️ <b>Daily Digest</b>: nessun dato dagli agenti.\n"
            "Assicurati che tutti i job mattutini siano stati eseguiti."
        )
        return []

    combined, confluence, by_ticker = _build_combined(elite, predictive, murphy, screener)

    # ── ML probability adjustment ─────────────────────────────────────────
    # Blend combined_score with LightGBM win-probability for elite picks
    if _HAS_ML:
        try:
            regime_data = compute_market_regime()
        except Exception:
            regime_data = {}
        now = datetime.now()
        for entry in combined[:40]:
            raw_elite = entry.get("_sources_data", {}).get("elite", {}).get("_raw", {})
            if not raw_elite:
                continue
            try:
                micro_data = {k: raw_elite.get(k) for k in
                              ("cmf", "tsi", "er", "micro_score", "tsi_cross_zero",
                               "buying_exhaustion", "close_pos_21") if raw_elite.get(k) is not None}
                fv = build_feature_vector(raw_elite, regime_data, micro_data, {}, now)
                p_ml = predict_setup_probability(fv)
                # Blend: 65% rule-based combined_score + 35% ML probability (scaled 0-100)
                adjusted = round(0.65 * entry["combined_score"] + 0.35 * p_ml * 100, 1)
                entry["combined_score"] = adjusted
                entry["ml_win_prob"] = round(p_ml, 3)
            except Exception:
                pass
        # Re-sort after ML adjustment
        combined.sort(key=lambda x: x["combined_score"], reverse=True)
        confluence = [p for p in combined if len(p["sources"]) >= 2]
        by_ticker = {p["ticker"]: p for p in combined}

    save_digest(combined, confluence, by_ticker, meta)

    now_str = datetime.now(pytz.timezone(TIMEZONE)).strftime("%d/%m %H:%M")

    # Prende i top per sezione (già ordinati per score)
    elite_top      = sorted(elite,      key=lambda x: x["score"], reverse=True)
    predictive_top = sorted(predictive, key=lambda x: x["score"], reverse=True)
    murphy_top     = sorted(murphy,     key=lambda x: x["score"], reverse=True)
    screener_top   = sorted(screener,   key=lambda x: x["score"], reverse=True)

    msg      = build_digest_message(elite_top, predictive_top, murphy_top,
                                    screener_top, confluence, meta, now_str)
    keyboard = build_digest_keyboard(combined)

    sent = False
    # Try to send with inline keyboard (always, regardless of bot_app)
    bot_instance = bot_app.bot if bot_app is not None else Bot(token=TELEGRAM_TOKEN)
    try:
        await bot_instance.send_message(
            chat_id      = TELEGRAM_CHAT_ID,
            text         = msg,
            parse_mode   = "HTML",
            reply_markup = keyboard,
            disable_web_page_preview = True,
        )
        sent = True
        logger.info(f"[digest] ✅ Digest inviato con {len(combined)} bottoni inline.")
    except Exception as e:
        logger.error(f"[digest] send with keyboard failed: {e}")

    if not sent:
        await send_text_message(msg)

    # ── Pattern scan silenzioso sui top ticker ─────────────────────────────
    # Eseguito in background: non blocca il digest, non invia messaggi.
    try:
        import asyncio as _asyncio
        loop = _asyncio.get_event_loop()
        from src.pattern_tracker import run_daily_pattern_scan, update_outcomes
        # Run scan in executor so it doesn't block the async loop
        await loop.run_in_executor(None, run_daily_pattern_scan, combined, "1d", 50)
        await loop.run_in_executor(None, update_outcomes, (1, 10))
        logger.info("[digest] Pattern scan giornaliero completato.")
    except Exception as e:
        logger.warning(f"[digest] Pattern scan fallito (non critico): {e}")

    return combined
