# ─────────────────────────────────────────────────────────────────────────────
# elite_agent.py — Elite Agent
#
# Analizza il mercato con le strategie dei migliori trader della storia:
#   Wyckoff · Livermore · Minervini (SEPA/VCP) · Williams (OOPS)
#   O'Neil (IBD/RS) · Raschke (Holy Grail) · Weinstein (Stage)
#   Elder (Triple Screen) · ORB · VWAP ancorato · Float Factor
#
# Notifiche:
#   08:45 CET — Pre-market: Stage, RS, VCP, Wyckoff, Livermore, OOPS,
#                            Holy Grail, Triple Screen, Pocket Pivot
#   15:45 CET — Post-open:  ORB confermato + VWAP intraday + Float Factor
# ─────────────────────────────────────────────────────────────────────────────

import asyncio
import json
import logging
import os
from datetime import datetime, timezone
from typing import Optional

import yfinance as yf
import pandas as pd
import pytz

from src.elite_scorer import (
    compute_elite_premarket_score,
    detect_orb,
    compute_intraday_vwap,
    get_float_factor,
)
from src.universe_manager import get_tradeable_universe
from src.sender import send_text_message

try:
    from src.mtf_analysis import compute_mtf_bias, default_mtf
    _HAS_MTF = True
except ImportError:
    _HAS_MTF = False
    def compute_mtf_bias(ticker): return {"mtf_score": 50, "aligned_bull": False, "aligned_bear": False}
    def default_mtf(): return {"mtf_score": 50, "aligned_bull": False, "aligned_bear": False}

logger = logging.getLogger(__name__)

# ─── Configurazione ──────────────────────────────────────────────────────────
MAX_TICKERS_PREMARKET  = 500     # tickers da analizzare al pre-market
MAX_TICKERS_POSTOPEN   = 50      # top N da ricaricare con dati intraday
TOP_N_OUTPUT           = 20      # picks da mostrare nel messaggio finale
DATA_DIR               = "data"
PREMARKET_JSON         = os.path.join(DATA_DIR, "elite_premarket.json")
POSTOPEN_JSON          = os.path.join(DATA_DIR, "elite_postopen.json")
SPY_TICKER             = "SPY"
DAILY_PERIOD           = "260d"  # ~1 anno di dati giornalieri
INTRADAY_15MIN_PERIOD  = "5d"
INTRADAY_5MIN_PERIOD   = "2d"


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def _clean_df(raw) -> Optional[pd.DataFrame]:
    """Normalizza DataFrame yfinance (gestisce MultiIndex)."""
    if raw is None or raw.empty:
        return None
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.loc[:, ~df.columns.duplicated()]
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Close"])
    return df if len(df) >= 30 else None


def _download_spy() -> Optional[pd.Series]:
    """Scarica SPY una sola volta per il calcolo RS Score."""
    try:
        raw = yf.download(SPY_TICKER, period=DAILY_PERIOD, interval="1d",
                          progress=False, auto_adjust=True)
        df = _clean_df(raw)
        if df is not None and "Close" in df.columns:
            close = df["Close"].astype(float)
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            return close
    except Exception as e:
        logger.warning(f"[elite_agent] SPY download fallito: {e}")
    return None


def _download_daily(ticker: str) -> Optional[pd.DataFrame]:
    """Scarica dati giornalieri 260d per un singolo ticker."""
    try:
        raw = yf.download(ticker, period=DAILY_PERIOD, interval="1d",
                          progress=False, auto_adjust=True)
        return _clean_df(raw)
    except Exception:
        return None


def _download_intraday(ticker: str, interval: str, period: str) -> Optional[pd.DataFrame]:
    """Scarica dati intraday (15min o 5min)."""
    try:
        raw = yf.download(ticker, period=period, interval=interval,
                          progress=False, auto_adjust=True)
        return _clean_df(raw)
    except Exception:
        return None


def _get_float_shares(ticker: str) -> int:
    """Recupera il float in azioni da yfinance (float_shares o sharesFloat)."""
    try:
        info = yf.Ticker(ticker).info
        return int(info.get("floatShares") or info.get("sharesFloat") or 0)
    except Exception:
        return 0


# ─── Formattazione messaggi ───────────────────────────────────────────────────

def _premarket_header(picks: list, ts: str) -> str:
    lines = [
        "🏆 <b>ELITE AGENT — Pre-Market Picks</b>",
        f"📅 {ts}",
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        "",
    ]
    for i, p in enumerate(picks[:TOP_N_OUTPUT], 1):
        stage_icon = "✅" if p["stage"] == 2 else "⚠️"
        flags = []
        if p.get("vcp_detected"):      flags.append("VCP")
        if p.get("oops"):              flags.append("OOPS")
        if p.get("holy_grail"):        flags.append("HG")
        if p.get("pocket_pivot"):      flags.append("PP")
        if p.get("sos"):               flags.append("SoS")
        if p.get("spring"):            flags.append("Spring")
        if p.get("breakout_5d"):       flags.append("LiV5d")
        if p.get("triple_bullish"):    flags.append("3Screen")
        flag_str = f" [{' · '.join(flags)}]" if flags else ""

        gap_str = f"  Gap: <code>{p['gap_pct']:+.1f}%</code>" if p.get("gap_pct") else ""
        lines.append(
            f"{i}. {stage_icon} <b>{p['ticker']}</b>  "
            f"Score: <code>{p['elite_score']}</code>  "
            f"RS: <code>{p['rs_raw']:+.0f}</code>  "
            f"Vol: <code>{p['vol_ratio']}x</code>"
            f"{gap_str}{flag_str}"
        )
    return "\n".join(lines)


def _pick_detail_card(p: dict) -> str:
    """Scheda dettagliata per un singolo pick (pre-market top 5)."""
    stars = "⭐" * min(5, max(1, int(p["elite_score"] / 20)))
    signals_txt = "\n".join(f"  • {s}" for s in p.get("signals", [])[:4])
    scores = p.get("scores", {})
    score_detail = (
        f"  Stage: <code>{scores.get('stage', '-')}</code>  "
        f"RS: <code>{scores.get('rs', '-')}</code>  "
        f"VCP: <code>{scores.get('vcp', '-')}</code>  "
        f"Wyckoff: <code>{scores.get('wyckoff', '-')}</code>\n"
        f"  Livermore: <code>{scores.get('livermore', '-')}</code>  "
        f"OOPS: <code>{scores.get('oops', '-')}</code>  "
        f"HG: <code>{scores.get('holy_grail', '-')}</code>  "
        f"3Screen: <code>{scores.get('triple_screen', '-')}</code>"
    )
    entry   = round(p["price"], 2)
    stop    = round(p["price"] - p.get("atr", p["price"] * 0.02) * 1.5, 2)
    target1 = round(p["price"] + p.get("atr", p["price"] * 0.02) * 2.0, 2)
    target2 = round(p["price"] + p.get("atr", p["price"] * 0.02) * 3.5, 2)

    lines = [
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        f"🏅 <b>{p['ticker']}</b>  {stars}  Elite Score: <code>{p['elite_score']}</code>",
        f"💰 Prezzo: <code>${entry}</code>  ({p.get('pct_today', 0):+.2f}% oggi)",
        f"📊 Stage Weinstein: <code>{p['stage']}</code>  |  "
        f"RS vs SPY: <code>{p['rs_raw']:+.1f}</code>  |  "
        f"Vol: <code>{p['vol_ratio']}x</code>",
        f"",
        f"📐 <b>Punteggi componenti:</b>",
        score_detail,
        f"",
        f"🎯 <b>Setup operativo:</b>",
        f"  Entry:   <code>${entry}</code>",
        f"  Stop:    <code>${stop}</code>  (1.5× ATR)",
        f"  Target1: <code>${target1}</code>  (2.0× ATR — R:R 1.33)",
        f"  Target2: <code>${target2}</code>  (3.5× ATR — R:R 2.33)",
    ]
    if signals_txt:
        lines += ["", f"📢 <b>Segnali rilevati:</b>", signals_txt]

    return "\n".join(lines)


def _postopen_header(picks: list, ts: str) -> str:
    lines = [
        "⚡ <b>ELITE AGENT — Post-Open Confirmed</b>",
        f"📅 {ts}",
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        "",
    ]
    for i, p in enumerate(picks[:TOP_N_OUTPUT], 1):
        orb_icon   = "🟢" if p.get("orb_broken_up") else "⬜"
        vwap_icon  = "💹" if p.get("above_vwap") else "🔻"
        float_icon = "🚀" if p.get("float_factor", 1.0) >= 1.5 else ""
        lines.append(
            f"{i}. {orb_icon}{vwap_icon}{float_icon} <b>{p['ticker']}</b>  "
            f"Score: <code>{p['postopen_score']}</code>  "
            f"VWAP: <code>{p.get('vwap_pct', 0):+.1f}%</code>  "
            f"Float: <code>{p.get('float_factor', 1.0):.1f}×</code>"
        )
    return "\n".join(lines)


# ═════════════════════════════════════════════════════════════════════════════
# ELITE AGENT
# ═════════════════════════════════════════════════════════════════════════════

class EliteAgent:

    # ── PRE-MARKET (08:45 CET) ────────────────────────────────────────────

    async def run_premarket(self, send_telegram: bool = False) -> list:
        """
        Analisi pre-market su top 500 ticker liquidi.
        Scarica SPY + dati giornalieri 260d per ogni ticker, calcola
        elite_score con tutti gli indicatori Weinstein/O'Neil/Minervini/etc.
        Salva top 20 in data/elite_premarket.json.

        send_telegram=False (default): solo calcola e salva — il Daily Digest
            a 10:15 include i risultati nel messaggio unificato.
        send_telegram=True: invia anche i messaggi Telegram individuali
            (utile per test standalone o run manuale).
        """
        _ensure_data_dir()
        ts = datetime.now().strftime("%d/%m/%Y %H:%M")
        logger.info("[elite_agent] ▶ Pre-market run avviato.")

        # ── 1. Scarica SPY ────────────────────────────────────────────────
        spy_close = await asyncio.get_event_loop().run_in_executor(
            None, _download_spy
        )
        if spy_close is None:
            logger.error("[elite_agent] SPY non disponibile — pre-market abortito.")
            return []

        # ── 2. Universo ticker ────────────────────────────────────────────
        universe = get_tradeable_universe()[:MAX_TICKERS_PREMARKET]
        logger.info(f"[elite_agent] Analisi su {len(universe)} ticker.")

        # ── 3. Download + scoring (eseguito in thread pool) ────────────────
        results = []

        def _analyze_ticker(ticker: str) -> Optional[dict]:
            df = _download_daily(ticker)
            if df is None:
                return None
            return compute_elite_premarket_score(df, ticker, spy_close)

        loop = asyncio.get_event_loop()
        tasks = [
            loop.run_in_executor(None, _analyze_ticker, t)
            for t in universe
        ]

        # Processa in batch da 50 per evitare rate-limit yfinance
        BATCH = 50
        for batch_start in range(0, len(tasks), BATCH):
            batch = tasks[batch_start: batch_start + BATCH]
            batch_results = await asyncio.gather(*batch, return_exceptions=True)
            for r in batch_results:
                if isinstance(r, dict) and r is not None:
                    results.append(r)
            await asyncio.sleep(0.5)   # piccola pausa tra batch

        if not results:
            logger.warning("[elite_agent] Nessun risultato dal pre-market scoring.")
            return []

        # ── 4. MTF re-ranking: applica Multi-Timeframe su top 50 ──────────
        # Prima ordinata veloce per selezionare i candidati MTF
        results.sort(key=lambda x: x["elite_score"], reverse=True)
        candidates = results[:MAX_TICKERS_POSTOPEN]

        if _HAS_MTF:
            logger.info(f"[elite_agent] MTF analysis su top {len(candidates)} ticker...")

            def _apply_mtf(p: dict) -> dict:
                try:
                    mtf = compute_mtf_bias(p["ticker"])
                except Exception:
                    mtf = default_mtf()
                mtf_score = mtf.get("mtf_score", 50)
                # Blend: 85% rule-based elite_score + 15% MTF alignment score
                adjusted = round(p["elite_score"] * 0.85 + mtf_score * 0.15, 1)
                return {
                    **p,
                    "elite_score":   adjusted,
                    "mtf_score":     mtf_score,
                    "mtf_aligned_bull": mtf.get("aligned_bull", False),
                    "mtf_aligned_bear": mtf.get("aligned_bear", False),
                }

            mtf_tasks = [loop.run_in_executor(None, _apply_mtf, p) for p in candidates]
            mtf_results = await asyncio.gather(*mtf_tasks, return_exceptions=True)
            candidates = [r for r in mtf_results if isinstance(r, dict)]
            # Merge back: replace top50 candidates, keep rest unchanged
            candidate_tickers = {p["ticker"] for p in candidates}
            rest = [p for p in results if p["ticker"] not in candidate_tickers]
            results = candidates + rest

        # ── 5. Ordina finale e seleziona top 20/50 ────────────────────────
        results.sort(key=lambda x: x["elite_score"], reverse=True)
        top20 = results[:TOP_N_OUTPUT]
        top50 = results[:MAX_TICKERS_POSTOPEN]   # cache per post-open

        logger.info(
            f"[elite_agent] Scoring completato — {len(results)} validi, "
            f"top pick: {top20[0]['ticker']} (elite_score: {top20[0]['elite_score']})"
        )

        # ── 5. Salva JSON ─────────────────────────────────────────────────
        payload = {
            "generated": datetime.now(timezone.utc).isoformat(),
            "count": len(top50),
            "top20": top20,
            "top50": top50,
        }
        with open(PREMARKET_JSON, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)

        # ── 6. Invia su Telegram (solo se richiesto esplicitamente) ──────
        if send_telegram:
            try:
                header = _premarket_header(top20, ts)
                await send_text_message(header)
                await asyncio.sleep(1)

                for p in top20[:5]:
                    card = _pick_detail_card(p)
                    await send_text_message(card)
                    await asyncio.sleep(1.2)

                footer = (
                    "⏰ <b>Post-open update in arrivo alle 15:45 CET</b>\n"
                    "Verranno confermati i setup con ORB + VWAP intraday."
                )
                await send_text_message(footer)
            except Exception as e:
                logger.error(f"[elite_agent] Errore invio Telegram pre-market: {e}", exc_info=True)

        logger.info(f"[elite_agent] ✅ Pre-market completato — {len(top20)} picks calcolati.")
        return top20

    # ── POST-OPEN (15:45 CET) ─────────────────────────────────────────────

    async def run_postopen(self) -> list:
        """
        Aggiornamento post-apertura Wall Street (15:45 CET ≈ 09:45 EST).
        Carica top 50 dal pre-market, scarica dati 15min + 5min per ognuno,
        calcola ORB + VWAP intraday + Float Factor, ri-classifica, invia.
        """
        _ensure_data_dir()
        ts = datetime.now().strftime("%d/%m/%Y %H:%M")
        logger.info("[elite_agent] ▶ Post-open run avviato.")

        # ── 1. Carica pre-market JSON ─────────────────────────────────────
        if not os.path.exists(PREMARKET_JSON):
            logger.warning("[elite_agent] Nessun dato pre-market. Avviare prima run_premarket().")
            return []

        with open(PREMARKET_JSON) as f:
            payload = json.load(f)

        top50 = payload.get("top50", payload.get("top20", []))
        if not top50:
            logger.warning("[elite_agent] Pre-market JSON vuoto.")
            return []

        logger.info(f"[elite_agent] Post-open su {len(top50)} candidati.")

        # ── 2. Download intraday + scoring post-open ──────────────────────
        enriched = []

        def _score_postopen(p: dict) -> dict:
            ticker = p["ticker"]
            premarket_score = float(p.get("elite_score", 50))

            # ORB (15min)
            df_15 = _download_intraday(ticker, "15m", INTRADAY_15MIN_PERIOD)
            orb   = detect_orb(df_15) if df_15 is not None else {"orb_broken_up": False, "score": 40, "signals": []}

            # VWAP (5min, solo sessione odierna)
            df_5  = _download_intraday(ticker, "5m", INTRADAY_5MIN_PERIOD)
            vwap_data = {"above_vwap": None, "score": 50, "vwap_pct": 0.0, "signals": []}
            if df_5 is not None and len(df_5) > 0:
                # Filtra solo candele di oggi
                today_str = datetime.now().strftime("%Y-%m-%d")
                try:
                    df_today = df_5[df_5.index.date == datetime.now().date()]
                    if len(df_today) >= 5:
                        vwap_data = compute_intraday_vwap(df_today)
                    else:
                        vwap_data = compute_intraday_vwap(df_5.tail(30))
                except Exception:
                    vwap_data = compute_intraday_vwap(df_5.tail(30))

            # Float Factor
            float_shares = _get_float_shares(ticker)
            float_factor = get_float_factor(float_shares)

            # Score post-open composito:
            #   50% score pre-market   (qualità setup)
            #   25% ORB score          (conferma breakout apertura)
            #   25% VWAP score         (posizionamento istituzionale)
            #   × float_factor         (moltiplicatore finale)
            raw_postopen = (
                premarket_score * 0.50 +
                orb["score"]    * 0.25 +
                vwap_data["score"] * 0.25
            ) * float_factor

            postopen_score = round(min(100, raw_postopen), 1)

            # Segnali combinati
            signals = list(p.get("signals", []))
            signals.extend(orb.get("signals", []))
            signals.extend(vwap_data.get("signals", []))

            return {
                **p,
                "postopen_score":  postopen_score,
                "orb_broken_up":   orb.get("orb_broken_up"),
                "orb_high":        orb.get("orb_high"),
                "above_vwap":      vwap_data.get("above_vwap"),
                "vwap":            vwap_data.get("vwap"),
                "vwap_pct":        vwap_data.get("vwap_pct", 0.0),
                "float_factor":    round(float_factor, 2),
                "float_shares":    float_shares,
                "signals":         signals[:6],
            }

        loop = asyncio.get_event_loop()
        tasks = [loop.run_in_executor(None, _score_postopen, p) for p in top50]

        BATCH = 20
        for batch_start in range(0, len(tasks), BATCH):
            batch = tasks[batch_start: batch_start + BATCH]
            batch_results = await asyncio.gather(*batch, return_exceptions=True)
            for r in batch_results:
                if isinstance(r, dict):
                    enriched.append(r)
            await asyncio.sleep(0.5)

        if not enriched:
            logger.warning("[elite_agent] Nessun risultato post-open.")
            return []

        # ── 3. Ri-classifica per postopen_score ─────────────────────────
        enriched.sort(key=lambda x: x.get("postopen_score", 0), reverse=True)
        top20_post = enriched[:TOP_N_OUTPUT]

        # ── 4. Salva JSON ─────────────────────────────────────────────────
        payload_out = {
            "generated": datetime.now(timezone.utc).isoformat(),
            "count": len(top20_post),
            "picks": top20_post,
        }
        with open(POSTOPEN_JSON, "w", encoding="utf-8") as f:
            json.dump(payload_out, f, indent=2, default=str)

        # ── 5. Invia su Telegram ─────────────────────────────────────────
        try:
            header = _postopen_header(top20_post, ts)
            await send_text_message(header)
            await asyncio.sleep(1)

            # Dettaglio top 5 post-open
            for p in top20_post[:5]:
                orb_txt = ""
                if p.get("orb_broken_up"):
                    orb_txt = f"  ORB: sopra <code>${p.get('orb_high', '?')}</code> ✅"
                vwap_txt = (
                    f"  VWAP: <code>{p.get('vwap_pct', 0):+.1f}%</code> "
                    f"({'sopra 💹' if p.get('above_vwap') else 'sotto 🔻'})"
                )
                float_txt = (
                    f"  Float Factor: <code>{p.get('float_factor', 1.0):.1f}×</code>"
                    + (" 🚀 piccolo flottante!" if p.get("float_factor", 1.0) >= 1.5 else "")
                )
                signals_txt = "\n".join(f"  • {s}" for s in p.get("signals", [])[:4])
                entry   = p.get("price", 0)
                stop    = round(entry - p.get("atr", entry * 0.02) * 1.5, 2)
                target1 = round(entry + p.get("atr", entry * 0.02) * 2.0, 2)

                card = "\n".join(filter(None, [
                    f"━━━━━━━━━━━━━━━━━━━━━━━━━━━",
                    f"⚡ <b>{p['ticker']}</b>  Post-Open Score: <code>{p['postopen_score']}</code>",
                    f"💰 Prezzo: <code>${entry}</code>  "
                    f"Elite Pre-Market: <code>{p.get('elite_score', '-')}</code>",
                    orb_txt,
                    vwap_txt,
                    float_txt,
                    f"🎯 Stop: <code>${stop}</code>  Target: <code>${target1}</code>",
                    (f"📢 <b>Segnali:</b>\n{signals_txt}" if signals_txt else ""),
                ]))
                await send_text_message(card)
                await asyncio.sleep(1.2)

        except Exception as e:
            logger.error(f"[elite_agent] Errore invio Telegram post-open: {e}", exc_info=True)

        logger.info(f"[elite_agent] ✅ Post-open completato — {len(top20_post)} picks inviati.")
        return top20_post


# ─── Entry point standalone ──────────────────────────────────────────────────

async def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
    )
    agent = EliteAgent()
    now_cet = datetime.now(pytz.timezone("Europe/Rome"))
    hour = now_cet.hour

    if hour < 14:
        # Pre-market (default se lanciato prima del pomeriggio)
        print(f"[elite_agent] Lancio pre-market (ora CET: {hour}:xx)…")
        await agent.run_premarket()
    else:
        # Post-open
        print(f"[elite_agent] Lancio post-open (ora CET: {hour}:xx)…")
        await agent.run_postopen()


if __name__ == "__main__":
    asyncio.run(main())
