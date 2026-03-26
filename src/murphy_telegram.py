# src/murphy_telegram.py — Telegram messages for Murphy Agent top20
import json
import os
import logging
import asyncio
from datetime import datetime

import pytz
from src.sender import send_text_message
from src.config import TIMEZONE

logger = logging.getLogger(__name__)

MURPHY_PATH = "data/murphy_top20.json"


def _trend_emoji(trend: str) -> str:
    return {
        "strong_uptrend": "🚀",
        "uptrend":        "📈",
        "sideways":       "➡️",
        "downtrend":      "📉",
        "strong_downtrend": "⬇️",
    }.get(trend, "➡️")


def _confidence_emoji(confidence: str) -> str:
    return {"high": "🟢", "medium": "🟡", "low": "🔴"}.get(confidence, "🟡")


def _rl_emoji(action: str) -> str:
    return {"alert": "🔔", "watch": "👁", "skip": "💤"}.get(action, "👁")


def build_murphy_header(top20: list, meta: dict) -> str:
    now      = datetime.now(pytz.timezone(TIMEZONE)).strftime("%d/%m/%Y %H:%M")
    regime   = meta.get("regime", "—")
    macro    = meta.get("macro_bias", "neutral")
    analyzed = meta.get("analyzed", 0)

    regime_icons = {
        "crash": "💀 CRASH", "bear": "🐻 BEAR",
        "sideways": "↔️ SIDEWAYS", "bull": "🐂 BULL", "bull_hot": "🔥 BULL HOT"
    }
    macro_icons = {"risk-on": "🟢 Risk-ON", "risk-off": "🔴 Risk-OFF", "neutral": "🟡 Neutrale"}

    msg  = "📐 <b>MURPHY RANKING — TOP 20 TECNICO</b>\n"
    msg += f"📅 <i>{now} CET</i>\n"
    msg += "━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    msg += f"📊 Regime: <b>{regime_icons.get(regime, regime)}</b>  |  Macro: {macro_icons.get(macro, macro)}\n"
    msg += f"🔬 Analizzati: <b>{analyzed}</b> ticker\n"
    msg += "━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    msg += "<i>Metodologia: John J. Murphy — Ch. 3-12, 19</i>\n\n"

    medals = ["🥇","🥈","🥉"] + [f"{i}." for i in range(4, 21)]
    for i, p in enumerate(top20):
        score  = p.get("murphy_score", 0)
        ticker = p.get("ticker", "")
        trend  = p.get("trend", "")
        conf   = p.get("confidence", "medium")
        t3     = p.get("target_3d_pct", 0)
        t3_s   = "+" if t3 >= 0 else ""
        regime_p = p.get("regime", "")
        rl     = p.get("rl_action", "watch")

        msg += (
            f"{medals[i]} <b>{ticker}</b>  "
            f"Score: <code>{score}</code>  "
            f"{_trend_emoji(trend)} {trend}  "
            f"{_confidence_emoji(conf)}  {_rl_emoji(rl)}\n"
            f"    Target 3g: <code>{t3_s}{t3}%</code>\n"
        )

    msg += "\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    msg += "📋 <i>Seguono schede dettagliate ↓</i>"
    return msg


def build_murphy_pick_message(rank: int, p: dict) -> str:
    medals  = ["🥇","🥈","🥉"] + [f"#{i}" for i in range(4, 21)]
    medal   = medals[rank - 1]
    ticker  = p.get("ticker", "")
    score   = p.get("murphy_score", 0)
    trend   = p.get("trend", "")
    pattern = p.get("pattern", "none")
    conf    = p.get("confidence", "medium")
    rl      = p.get("rl_action", "watch")
    price   = p.get("entry_price", p.get("_meta", {}).get("price", "—"))
    rsi     = p.get("rsi", p.get("_meta", {}).get("rsi", "—"))
    vol_r   = p.get("vol_ratio", p.get("_meta", {}).get("vol_ratio", "—"))
    entry_z = p.get("entry_zone", ["—", "—"])
    stop    = p.get("stop_loss", "—")
    target  = p.get("target", "—")
    t1      = p.get("target_1d_pct", 0)
    t3      = p.get("target_3d_pct", 0)
    t5      = p.get("target_5d_pct", 0)
    regime  = p.get("regime", "—")
    win_p   = p.get("meta_win_prob", None)
    mem     = p.get("memory_estimate", {})
    rationale = p.get("rationale", [])

    scores  = p.get("_scores", {})

    tv_url = f"https://www.tradingview.com/chart/?symbol={ticker}"
    t1_s = "+" if t1 >= 0 else ""
    t3_s = "+" if t3 >= 0 else ""
    t5_s = "+" if t5 >= 0 else ""

    msg  = f"┌────────────────────────────\n"
    msg += f"│ {medal} <b>{ticker}</b>  💲<code>{price}</code>\n"
    msg += f"│ 🔗 <a href='{tv_url}'>TradingView</a>\n│\n"

    # Murphy score
    msg += f"│ 📐 <b>Murphy Score: {score}/100</b>  {_confidence_emoji(conf)} {conf.upper()}\n"
    filled = int(round(score / 10))
    msg += f"│ {'🟦' * filled}{'⬜' * (10 - filled)}\n│\n"

    # Trend + Pattern
    msg += f"│ 📊 Trend: <b>{_trend_emoji(trend)} {trend}</b>\n"
    if pattern != "none":
        msg += f"│ 🔶 Pattern: <b>{pattern.replace('_', ' ').title()}</b>\n"
    msg += f"│\n"

    # Score breakdown (Murphy components)
    msg += f"│ 📉 <b>Score breakdown:</b>\n"
    msg += f"│   Trend:    <code>{scores.get('trend', '—')}</code>/40\n"
    msg += f"│   Pattern:  <code>{scores.get('pattern', '—')}</code>/30\n"
    msg += f"│   Volume:   <code>{scores.get('volume', '—')}</code>/10\n"
    msg += f"│   Oscillat: <code>{scores.get('osc', '—')}</code>/18\n"
    msg += f"│   Candele:  <code>{scores.get('candle', '—')}</code>/5\n│\n"

    # Target / setup
    msg += f"│ 🎯 <b>Target attesi:</b>\n"
    msg += f"│   1 giorno:  <code>{t1_s}{t1}%</code>\n"
    msg += f"│   3 giorni:  <code>{t3_s}{t3}%</code>\n"
    msg += f"│   5 giorni:  <code>{t5_s}{t5}%</code>\n"
    msg += f"│\n"
    msg += f"│ 📌 Entry zone:  <code>{entry_z[0]} — {entry_z[1]}</code>\n"
    msg += f"│ 🔴 Stop Loss:   <code>{stop}</code>\n"
    msg += f"│ 🟢 Target:      <code>{target}</code>\n"
    msg += f"│\n"

    # Indicators
    msg += f"│ 📈 RSI: <code>{rsi}</code>  Vol: <code>{vol_r}x</code>\n"
    msg += f"│\n"

    # Learning metadata
    msg += f"│ 🧠 <b>Learning Intel:</b>\n"
    msg += f"│   Regime: <code>{regime}</code>  RL: {_rl_emoji(rl)} <code>{rl}</code>\n"
    if win_p is not None and win_p != 0.5:
        msg += f"│   Win Prob (AI): <code>{win_p:.0%}</code>\n"
    mem_wr = mem.get("estimated_win_rate") if mem else None
    mem_k  = mem.get("k_found", 0) if mem else 0
    if mem_wr is not None and mem_k >= 3:
        msg += f"│   Memoria ({mem_k} simili): <code>{mem_wr:.0%}</code> win rate\n"
    msg += f"│\n"

    # Murphy rationale
    if rationale:
        msg += f"│ 📖 <b>Murphy rationale:</b>\n"
        for line in rationale[:4]:
            short = line[:90] + ("…" if len(line) > 90 else "")
            msg += f"│   • <i>{short}</i>\n"

    msg += f"└────────────────────────────"
    return msg


async def send_murphy_top20():
    """Load murphy_top20.json and send to Telegram."""
    if not os.path.exists(MURPHY_PATH):
        await send_text_message("⚠️ Murphy Agent: file top20 non trovato.")
        return

    with open(MURPHY_PATH) as f:
        data = json.load(f)

    top20 = data.get("top20", [])
    if not top20:
        await send_text_message("⚠️ Murphy Agent: lista top20 vuota.")
        return

    meta = {
        "regime":     data.get("regime", "—"),
        "macro_bias": data.get("macro_bias", "neutral"),
        "analyzed":   data.get("analyzed", 0),
    }

    # Header
    header = build_murphy_header(top20, meta)
    await send_text_message(header)
    await asyncio.sleep(1.5)

    # Individual picks
    for i, pick in enumerate(top20, 1):
        try:
            msg = build_murphy_pick_message(i, pick)
            await send_text_message(msg)
            logger.info(f"[murphy_telegram] [{i:2}/20] {pick['ticker']} inviato")
            await asyncio.sleep(1.2)
        except Exception as e:
            logger.warning(f"[murphy_telegram] [{i}] {pick.get('ticker')} errore: {e}")

    # Footer
    footer = (
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        "📐 <b>Fine Murphy Top20</b>\n"
        "<i>Basato su: Trend (Dow Theory) · Pattern Ch.5-6 · Volume Ch.7 · "
        "Oscillatori Ch.10 · Candele Ch.12 · Checklist Ch.19\n"
        "Non è consulenza finanziaria.</i>"
    )
    await send_text_message(footer)
