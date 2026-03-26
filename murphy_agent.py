# ─────────────────────────────────────────────────────────────────────────────
# murphy_agent.py — Murphy Ranking Agent with Learning Integration
# ─────────────────────────────────────────────────────────────────────────────
#
# Pipeline:
#   1. Carica universo ticker via screener (top 500 per volume)
#   2. Scarica dati OHLCV giornalieri (250 giorni)
#   3. Chiama rank_tickers_by_murphy() → top20 secondo Murphy
#   4. Arricchisce le predizioni con learning metadata (confidence, regime, ecc.)
#   5. Logga predizioni nel DB di learning per backtest futuro
#   6. Salva output in data/murphy_top20.json
#
# Output murphy_top20.json structure:
#   { timestamp, run, regime, macro_bias, top20: [...] }
# ─────────────────────────────────────────────────────────────────────────────

import json
import logging
import os
import time
from datetime import datetime

import pandas as pd
import yfinance as yf

from src.murphy_ranking import rank_tickers_by_murphy
from src.universe_manager import get_tradeable_universe

logger = logging.getLogger(__name__)

MURPHY_PATH    = "data/murphy_top20.json"
MAX_TICKERS    = 500
MIN_BARS       = 60
DOWNLOAD_PERIOD = "260d"


def _download_price_data(tickers: list) -> dict:
    """
    Download OHLCV daily data for all tickers.
    Returns dict {ticker: DataFrame}. Skips failed downloads.
    """
    price_data = {}
    batch_size = 50
    total = len(tickers)

    for i in range(0, total, batch_size):
        batch = tickers[i:i + batch_size]
        try:
            raw = yf.download(
                batch, period=DOWNLOAD_PERIOD, interval="1d",
                progress=False, auto_adjust=True, group_by="ticker",
                threads=True
            )

            if isinstance(raw.columns, pd.MultiIndex):
                for ticker in batch:
                    try:
                        # yfinance moderno: group_by="ticker" → raw[ticker] = DataFrame OHLCV
                        if ticker in raw.columns.get_level_values(0):
                            df = raw[ticker].copy()
                        elif ticker in raw.columns.get_level_values(1):
                            df = raw.xs(ticker, axis=1, level=1).copy()
                        else:
                            continue
                        df = df.dropna(subset=["Close"])
                        if len(df) >= MIN_BARS:
                            price_data[ticker] = df
                    except Exception:
                        continue
            else:
                # Single ticker returned flat
                if len(batch) == 1:
                    df = raw.copy()
                    df.columns = [c if not isinstance(c, tuple) else c[0] for c in df.columns]
                    df = df.dropna(subset=["Close"])
                    if len(df) >= MIN_BARS:
                        price_data[batch[0]] = df

        except Exception as e:
            logger.warning(f"[murphy_agent] Batch {i}-{i+batch_size} download error: {e}")

        if i > 0 and i % 200 == 0:
            logger.info(f"[murphy_agent] Downloaded {i}/{total} — loaded: {len(price_data)}")
            time.sleep(1.0)

    logger.info(f"[murphy_agent] Download complete: {len(price_data)}/{total} tickers loaded")
    return price_data


def _load_macro() -> dict:
    """Load macro context from agent1_output.json."""
    default = {"macro_bias": "neutral", "risk_level": 5, "sector_boosts": []}
    path = "data/agent1_output.json"
    if os.path.exists(path):
        try:
            with open(path) as f:
                data = json.load(f)
                default.update(data)
        except Exception:
            pass
    return default


class MurphyAgent:

    def __init__(self):
        self._orchestrator = None

    def _get_orchestrator(self):
        if self._orchestrator is None:
            try:
                from learning_orchestrator import LearningOrchestrator
                self._orchestrator = LearningOrchestrator()
            except Exception as e:
                logger.warning(f"[murphy_agent] Orchestrator unavailable: {e}")
        return self._orchestrator

    def run(self) -> list:
        """
        Full Murphy analysis pipeline.
        Returns top20 list of dicts.
        """
        logger.info("📐 MURPHY AGENT — Analisi tecnica Murphy avviata")

        # Step 1: Universo ticker (da cache settimanale — stessi 500 di Predictive ed Elite)
        universe = get_tradeable_universe()[:MAX_TICKERS]
        logger.info(f"[murphy_agent] Universo: {len(universe)} ticker (da cache)")

        # Step 2: Download dati
        logger.info("[murphy_agent] Download OHLCV in corso...")
        price_data = _download_price_data(universe)
        logger.info(f"[murphy_agent] Dati pronti per {len(price_data)} ticker")

        if not price_data:
            logger.error("[murphy_agent] Nessun dato disponibile — abort")
            return []

        # Step 3: Murphy ranking
        logger.info("[murphy_agent] Calcolo Murphy score in corso...")
        top20 = rank_tickers_by_murphy(price_data, top_n=20, min_score=40.0)
        logger.info(f"[murphy_agent] Top20 Murphy: {len(top20)} ticker trovati")

        if not top20:
            logger.warning("[murphy_agent] Nessun ticker supera il min_score")
            return []

        # Step 4: Macro context
        macro = _load_macro()
        macro_bias = macro.get("macro_bias", "neutral")

        # Step 5: Arricchimento + learning ingestion
        orch = self._get_orchestrator()
        regime = "sideways"
        if orch:
            regime = orch.get_current_regime()

        enriched_top20 = []
        for p in top20:
            # Aggiungi campi mancanti per compatibilità con learning
            p["source"]        = "murphy"
            p["entry_price"]   = p["_meta"]["price"]
            p["pred_score"]    = p["murphy_score"]
            p["macro_bias"]    = macro_bias
            p["risk_level"]    = macro.get("risk_level", 5)
            p["regime"]        = regime
            p["sector"]        = _infer_sector(p["ticker"])
            p["vol_ratio"]     = p["_meta"].get("vol_ratio", 1.0)
            p["rsi"]           = p["_meta"].get("rsi", 50)
            # Target % basati su ATR implicito (stop_loss → entry)
            entry  = p["entry_price"]
            stop   = p["stop_loss"]
            target = p["target"]
            risk   = abs(entry - stop)
            p["target_1d_pct"] = round((risk * 0.5) / entry * 100, 2)
            p["target_3d_pct"] = round((target - entry) / entry * 100, 2)
            p["target_5d_pct"] = round((target - entry) / entry * 100 * 1.3, 2)
            p["components"]    = {
                "ta":       p["_scores"].get("trend", 50) + p["_scores"].get("osc", 0),
                "pattern":  p["_scores"].get("pattern", 50),
                "momentum": p["_scores"].get("candle", 50),
                "volume":   p["_scores"].get("volume", 50),
            }
            p["signals"] = p.get("rationale", [])[:3]

            # Enrich with learning metadata
            if orch:
                try:
                    p = orch.enrich_prediction(p)
                except Exception as e:
                    logger.debug(f"[murphy_agent] enrich error {p['ticker']}: {e}")

            enriched_top20.append(p)

        # Step 6: Log in learning DB
        if orch and enriched_top20:
            orch.ingest_predictions(enriched_top20, datetime.now().isoformat(), regime)
            logger.info(f"[murphy_agent] {len(enriched_top20)} predizioni Murphy loggate nel DB")

        # Step 7: Salva output
        os.makedirs("data", exist_ok=True)
        output = {
            "timestamp":  datetime.now().isoformat(),
            "regime":     regime,
            "macro_bias": macro_bias,
            "analyzed":   len(price_data),
            "top20":      enriched_top20,
        }
        with open(MURPHY_PATH, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False, default=str)

        logger.info(f"✅ Murphy Agent completato — {len(enriched_top20)} titoli | Saved: {MURPHY_PATH}")
        return enriched_top20


def _infer_sector(ticker: str) -> str:
    mapping = {
        "NVDA":"tech","MSFT":"tech","AAPL":"tech","GOOGL":"tech","META":"tech",
        "AMD":"tech","INTC":"tech","AVGO":"tech","QCOM":"tech","TSM":"tech",
        "XOM":"energy","CVX":"energy","COP":"energy","OXY":"energy","SLB":"energy",
        "LMT":"defense","RTX":"defense","NOC":"defense","GD":"defense",
        "JPM":"finance","GS":"finance","MS":"finance","BAC":"finance",
        "LLY":"healthcare","JNJ":"healthcare","ABBV":"healthcare","MRK":"healthcare",
        "MSTR":"crypto","MARA":"crypto","RIOT":"crypto","COIN":"crypto",
    }
    return mapping.get(ticker, "general")


async def main():
    import asyncio
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    agent = MurphyAgent()
    top20 = agent.run()
    if top20:
        print(f"\n🏆 MURPHY TOP 20:")
        print("─" * 60)
        for i, p in enumerate(top20, 1):
            print(f"  {i:2}. {p['ticker']:<8} Murphy: {p['murphy_score']:>5.1f}  "
                  f"Trend: {p['trend']:<18} Pattern: {p['pattern']}")
        print("─" * 60)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
