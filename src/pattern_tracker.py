# ─────────────────────────────────────────────────────────────────────────────
# src/pattern_tracker.py — Storico analisi pattern per tutti gli agenti
#
# Ogni giorno, dopo il Daily Digest, esegue l'analisi pattern con tutti e 4
# gli agenti su ogni top ticker e salva il risultato.
# Dopo N giorni, confronta con il prezzo reale e calcola win/loss per agente.
# ─────────────────────────────────────────────────────────────────────────────

import json
import logging
import os
from datetime import datetime, timedelta

import numpy as np
import yfinance as yf

logger = logging.getLogger(__name__)

HISTORY_DIR = "data/pattern_history"
ACCURACY_PATH = "data/pattern_history/accuracy.json"
AGENTS = ["generale", "murphy", "elite", "ai"]
OUTCOME_DAYS = [1, 3, 5]   # giorni futuri per valutare l'esito


def _compute_bias(patterns: list) -> dict:
    """Calcola bias direzionale dai pattern rilevati."""
    bull = sum(1 for p in patterns if p["type"] == "bullish")
    bear = sum(1 for p in patterns if p["type"] == "bearish")
    total = bull + bear
    if total == 0:
        direction = "neutral"
    elif bull > bear:
        direction = "bullish"
    elif bear > bull:
        direction = "bearish"
    else:
        direction = "neutral"

    avg_score = (sum(p["score"] for p in patterns) / len(patterns)) if patterns else 0
    return {
        "direction":  direction,
        "bull_count": bull,
        "bear_count": bear,
        "avg_score":  round(avg_score, 1),
        "n_patterns": len(patterns),
    }


def _serialize_patterns(patterns) -> list:
    """Converte Pattern objects in dict serializzabili."""
    result = []
    for p in patterns:
        result.append({
            "name":        p.name,
            "type":        p.type,
            "category":    p.category,
            "score":       round(float(p.score), 1),
            "description": p.description,
            "level":       float(p.level) if p.level is not None else None,
        })
    return result


def run_daily_pattern_scan(combined: list, timeframe: str = "1d",
                           top_n: int = 50) -> dict:
    """
    Esegue l'analisi pattern con tutti e 4 gli agenti sui top N ticker.
    Usa batch da 10 con pausa anti-rate-limit tra batch.
    Salva in data/pattern_history/YYYY-MM-DD.json (append-safe).
    Ritorna un riepilogo {ticker: {agent: bias}}.
    """
    import time
    from src.pattern_detector import detect_all_patterns
    from src.chart_pattern import fetch_ohlcv

    os.makedirs(HISTORY_DIR, exist_ok=True)
    today_str = datetime.now().strftime("%Y-%m-%d")
    path      = os.path.join(HISTORY_DIR, f"{today_str}.json")

    # Carica file esistente se già parzialmente compilato (resume)
    existing: dict = {}
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                existing = json.load(f)
        except Exception:
            existing = {}

    tickers   = [p["ticker"] for p in combined[:top_n] if p.get("ticker")]
    record    = existing.get("tickers", {})
    scan_date = today_str

    # Filtra solo ticker non ancora scansionati oggi
    to_scan = [t for t in tickers if t not in record]
    logger.info(f"[pattern_tracker] Scan {len(to_scan)}/{len(tickers)} ticker su {timeframe}...")

    BATCH_SIZE  = 10
    BATCH_PAUSE = 2.0   # secondi tra batch (anti rate-limit yfinance)

    for batch_start in range(0, len(to_scan), BATCH_SIZE):
        batch = to_scan[batch_start: batch_start + BATCH_SIZE]

        for ticker in batch:
            try:
                df = fetch_ohlcv(ticker, timeframe)
                if df is None or df.empty or len(df) < 30:
                    continue
                price_entry = float(df["Close"].values[-1])

                agents_data = {}
                for agent in AGENTS:
                    try:
                        patterns = detect_all_patterns(df, max_patterns=7, style=agent)
                        agents_data[agent] = {
                            "bias":     _compute_bias(_serialize_patterns(patterns)),
                            "patterns": _serialize_patterns(patterns),
                        }
                    except Exception as e_inner:
                        logger.debug(f"[pattern_tracker] {ticker}/{agent}: {e_inner}")
                        agents_data[agent] = {
                            "bias":     {"direction": "neutral", "bull_count": 0,
                                         "bear_count": 0, "avg_score": 0, "n_patterns": 0},
                            "patterns": [],
                        }

                record[ticker] = {
                    "price_entry": price_entry,
                    "timeframe":   timeframe,
                    "date":        scan_date,
                    "agents":      agents_data,
                    "outcomes":    {str(d): None for d in OUTCOME_DAYS},
                }
                directions = [agents_data[a]["bias"]["direction"] for a in AGENTS]
                logger.info(f"[pattern_tracker] {ticker}: {directions}")

            except Exception as e:
                logger.warning(f"[pattern_tracker] {ticker} ERRORE: {e}")

        # Salvataggio intermedio dopo ogni batch (sicurezza in caso di crash)
        _save_record(path, scan_date, timeframe, record)

        # Pausa anti-rate-limit (solo se ci sono altri batch)
        if batch_start + BATCH_SIZE < len(to_scan):
            time.sleep(BATCH_PAUSE)

    _save_record(path, scan_date, timeframe, record)
    logger.info(f"[pattern_tracker] Completato: {len(record)} ticker → {path}")

    # Riepilogo
    return {
        t: {a: record[t]["agents"][a]["bias"]["direction"]
            for a in AGENTS if a in record[t].get("agents", {})}
        for t in record
    }


def _save_record(path: str, scan_date: str, timeframe: str, record: dict):
    """Scrive il file JSON in modo atomico (write temp → rename)."""
    payload = {
        "date":      scan_date,
        "timeframe": timeframe,
        "n_tickers": len(record),
        "tickers":   record,
    }
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp, path)


def update_outcomes(days_back_range: tuple = (1, 10)) -> dict:
    """
    Apre tutti i file storici nel range di giorni e aggiorna gli outcomes
    confrontando il prezzo attuale con il prezzo di ingresso.
    Ritorna un dict con i risultati aggiornati.
    """
    if not os.path.exists(HISTORY_DIR):
        return {}

    updated_files = 0
    min_days, max_days = days_back_range

    for fname in os.listdir(HISTORY_DIR):
        if not fname.endswith(".json") or fname == "accuracy.json":
            continue
        fdate_str = fname.replace(".json", "")
        try:
            fdate = datetime.strptime(fdate_str, "%Y-%m-%d")
        except ValueError:
            continue

        age_days = (datetime.now() - fdate).days
        if not (min_days <= age_days <= max_days):
            continue

        fpath = os.path.join(HISTORY_DIR, fname)
        try:
            with open(fpath, encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue

        changed = False
        for ticker, tdata in data.get("tickers", {}).items():
            outcomes = tdata.get("outcomes", {})
            null_days = [int(d) for d, v in outcomes.items() if v is None]
            if not null_days:
                continue

            # Scarica prezzo attuale
            try:
                raw = yf.download(ticker, period="7d", interval="1d",
                                  progress=False, auto_adjust=True)
                if raw is None or raw.empty:
                    continue
                if isinstance(raw.columns, __import__("pandas").MultiIndex):
                    raw.columns = raw.columns.droplevel(1)
                current_price = float(raw["Close"].iloc[-1])
            except Exception:
                continue

            entry = tdata.get("price_entry", 0)
            if entry <= 0:
                continue
            pct_change = (current_price - entry) / entry * 100

            for d in null_days:
                if age_days >= d:
                    # Registra outcome per ogni agente
                    agents_outcome = {}
                    for agent in AGENTS:
                        agent_data = tdata.get("agents", {}).get(agent, {})
                        bias = agent_data.get("bias", {}).get("direction", "neutral")
                        if bias == "bullish":
                            win = pct_change > 0
                        elif bias == "bearish":
                            win = pct_change < 0
                        else:
                            win = None  # neutral: non conteggiato
                        agents_outcome[agent] = win

                    outcomes[str(d)] = {
                        "pct_change":     round(pct_change, 2),
                        "current_price":  round(current_price, 2),
                        "agents_outcome": agents_outcome,
                    }
                    changed = True

            if changed:
                tdata["outcomes"] = outcomes

        if changed:
            with open(fpath, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False, default=str)
            updated_files += 1

    logger.info(f"[pattern_tracker] Outcomes aggiornati in {updated_files} file.")
    _rebuild_accuracy()
    return {"updated_files": updated_files}


def _rebuild_accuracy():
    """Ricalcola e salva accuracy.json aggregando tutti i file storici."""
    if not os.path.exists(HISTORY_DIR):
        return

    stats: dict[str, dict[str, dict]] = {
        agent: {str(d): {"win": 0, "loss": 0, "total": 0}
                for d in OUTCOME_DAYS}
        for agent in AGENTS
    }

    for fname in os.listdir(HISTORY_DIR):
        if not fname.endswith(".json") or fname == "accuracy.json":
            continue
        fpath = os.path.join(HISTORY_DIR, fname)
        try:
            with open(fpath, encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue

        for ticker, tdata in data.get("tickers", {}).items():
            for d_str, outcome in tdata.get("outcomes", {}).items():
                if outcome is None or not isinstance(outcome, dict):
                    continue
                for agent, win in outcome.get("agents_outcome", {}).items():
                    if win is None or agent not in stats:
                        continue
                    stats[agent][d_str]["total"] += 1
                    if win:
                        stats[agent][d_str]["win"] += 1
                    else:
                        stats[agent][d_str]["loss"] += 1

    # Calcola win rate
    for agent in stats:
        for d_str in stats[agent]:
            t = stats[agent][d_str]["total"]
            w = stats[agent][d_str]["win"]
            stats[agent][d_str]["win_rate"] = round(w / t * 100, 1) if t > 0 else None

    payload = {
        "updated_at": datetime.now().isoformat(),
        "stats":      stats,
    }
    with open(ACCURACY_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info("[pattern_tracker] accuracy.json aggiornato.")


def get_accuracy_report() -> str:
    """Genera un messaggio Telegram con il report di accuratezza per agente."""
    if not os.path.exists(ACCURACY_PATH):
        return "📊 <b>Pattern Accuracy</b>\n<i>Dati insufficienti — attendi almeno 1-5 giorni.</i>"

    try:
        with open(ACCURACY_PATH, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return "⚠️ Errore lettura accuracy."

    stats     = data.get("stats", {})
    updated   = data.get("updated_at", "—")[:16].replace("T", " ")
    agent_icons = {"generale": "🔍", "murphy": "📐", "elite": "🏆", "ai": "🔮"}

    lines = [
        "📊 <b>Pattern Accuracy — Storico Agenti</b>",
        f"<i>Aggiornato: {updated}</i>",
        "──────────────────────────────",
    ]

    for agent in AGENTS:
        icon  = agent_icons.get(agent, "•")
        label = {"generale": "Generale", "murphy": "Murphy",
                 "elite": "Elite", "ai": "AI Momentum"}[agent]
        lines.append(f"\n{icon} <b>{label}</b>")
        for d in OUTCOME_DAYS:
            s  = stats.get(agent, {}).get(str(d), {})
            t  = s.get("total", 0)
            wr = s.get("win_rate")
            if t == 0:
                lines.append(f"  {d}d: <i>no data</i>")
            else:
                wr_col = "🟢" if (wr or 0) >= 55 else ("🟡" if (wr or 0) >= 45 else "🔴")
                lines.append(
                    f"  {d}d: {wr_col} <b>{wr:.0f}%</b> win rate "
                    f"(<code>{s['win']}W/{s['loss']}L</code>  n={t})"
                )

    # Conta record storici
    n_days = sum(1 for f in os.listdir(HISTORY_DIR)
                 if f.endswith(".json") and f != "accuracy.json")

    lines += [
        "",
        "──────────────────────────────",
        f"📁 Giorni in archivio: <code>{n_days}</code>",
        "<i>Win = bias agente corretto vs movimento effettivo prezzo.</i>",
    ]
    return "\n".join(lines)
