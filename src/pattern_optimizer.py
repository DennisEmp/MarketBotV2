# ─────────────────────────────────────────────────────────────────────────────
# src/pattern_optimizer.py — Auto-ottimizzazione dei pattern
#
# Analizza lo storico degli outcome (data/pattern_history/) e calcola boost
# dinamici per ogni coppia (pattern_name, agente).
#
# Più un pattern ha win rate elevata → score più alto nei giorni successivi.
# Meno performante → score ridotto → compare meno spesso.
#
# Il boost viene applicato in detect_all_patterns() dopo la rilevazione.
# Si aggiorna ogni notte nel learning cycle.
# ─────────────────────────────────────────────────────────────────────────────

import json
import logging
import os
from datetime import datetime

logger = logging.getLogger(__name__)

HISTORY_DIR   = "data/pattern_history"
WEIGHTS_PATH  = "data/pattern_history/learned_weights.json"
MIN_SAMPLES   = 10    # campioni minimi prima di applicare il boost
OUTCOME_DAY   = "1"   # usiamo 1d come segnale primario (più actionable)
BLEND_DAYS    = {"1": 0.55, "3": 0.30, "5": 0.15}  # peso per orizzonte


def _boost_from_win_rate(wr: float) -> float:
    """
    Formula: boost = 0.3 + wr * 1.4
    - 30% win rate → 0.72 (penalizzato)
    - 50% win rate → 1.00 (neutro)
    - 60% win rate → 1.14 (premiato)
    - 75% win rate → 1.35 (forte segnale)
    Limitato a [0.40, 2.00].
    """
    return min(2.0, max(0.40, 0.3 + wr * 1.4))


def learn_from_history() -> dict:
    """
    Legge tutti i file storici e ricalcola i pesi appresi.
    Salva in WEIGHTS_PATH e restituisce un riepilogo.
    """
    if not os.path.exists(HISTORY_DIR):
        return {"status": "no_data"}

    # ── Accumula statistiche per (pattern_name, agent) ─────────────────
    # stats[key] = {"win": n, "loss": n, "by_day": {"1": {win,loss}, ...}}
    pattern_stats: dict[str, dict] = {}
    agent_stats:   dict[str, dict] = {}

    n_files   = 0
    n_records = 0

    for fname in sorted(os.listdir(HISTORY_DIR)):
        if not fname.endswith(".json") or fname in ("accuracy.json", "learned_weights.json"):
            continue
        fpath = os.path.join(HISTORY_DIR, fname)
        try:
            with open(fpath, encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue

        n_files += 1
        for ticker, tdata in data.get("tickers", {}).items():
            outcomes = tdata.get("outcomes", {})
            agents   = tdata.get("agents", {})
            if not outcomes or not agents:
                continue

            # Per ogni orizzonte temporale con outcome disponibile
            for d_str, outcome in outcomes.items():
                if outcome is None or not isinstance(outcome, dict):
                    continue
                pct_change = outcome.get("pct_change", 0)

                for agent, agent_data in agents.items():
                    bias       = agent_data.get("bias", {})
                    direction  = bias.get("direction", "neutral")
                    patterns   = agent_data.get("patterns", [])
                    agents_out = outcome.get("agents_outcome", {})

                    # Win/loss per l'agente in questo orizzonte
                    agent_win = agents_out.get(agent)  # True/False/None
                    if agent_win is None:
                        continue  # neutral bias, non conteggiato

                    # ── Statistiche per agente ──────────────────────────
                    ak = agent
                    if ak not in agent_stats:
                        agent_stats[ak] = {}
                    if d_str not in agent_stats[ak]:
                        agent_stats[ak][d_str] = {"win": 0, "loss": 0}
                    if agent_win:
                        agent_stats[ak][d_str]["win"] += 1
                    else:
                        agent_stats[ak][d_str]["loss"] += 1

                    # ── Statistiche per singolo pattern ─────────────────
                    for pat in patterns:
                        pname     = pat.get("name", "")
                        ptype     = pat.get("type", "neutral")
                        if not pname or ptype == "neutral":
                            continue

                        # Il pattern è "responsabile" solo se allineato al bias
                        if direction == "bullish" and ptype != "bullish":
                            continue
                        if direction == "bearish" and ptype != "bearish":
                            continue

                        # Chiave combinata per distinguere Murphy vs Elite
                        pk = f"{pname}|{agent}"
                        if pk not in pattern_stats:
                            pattern_stats[pk] = {
                                "pattern_name": pname,
                                "agent":        agent,
                                "by_day":       {},
                                "total_win":    0,
                                "total_loss":   0,
                            }
                        if d_str not in pattern_stats[pk]["by_day"]:
                            pattern_stats[pk]["by_day"][d_str] = {"win": 0, "loss": 0}

                        if agent_win:
                            pattern_stats[pk]["by_day"][d_str]["win"]  += 1
                            pattern_stats[pk]["total_win"]             += 1
                        else:
                            pattern_stats[pk]["by_day"][d_str]["loss"] += 1
                            pattern_stats[pk]["total_loss"]            += 1

            n_records += 1

    # ── Calcola boost per pattern ───────────────────────────────────────
    computed_patterns: dict[str, dict] = {}
    for pk, s in pattern_stats.items():
        total = s["total_win"] + s["total_loss"]
        if total < MIN_SAMPLES:
            continue  # troppo pochi dati, non modificare

        # Win rate blended (pesa i diversi orizzonti)
        blended_wr  = 0.0
        total_blend = 0.0
        for d_str, w in BLEND_DAYS.items():
            day_s = s["by_day"].get(d_str, {})
            day_t = day_s.get("win", 0) + day_s.get("loss", 0)
            if day_t > 0:
                blended_wr  += (day_s["win"] / day_t) * w
                total_blend += w
        if total_blend > 0:
            blended_wr /= total_blend
        else:
            blended_wr = s["total_win"] / total

        boost = _boost_from_win_rate(blended_wr)
        computed_patterns[pk] = {
            "pattern_name": s["pattern_name"],
            "agent":        s["agent"],
            "total":        total,
            "win":          s["total_win"],
            "loss":         s["total_loss"],
            "win_rate":     round(blended_wr, 3),
            "boost":        round(boost, 3),
            "by_day":       {
                d_str: {
                    "win":      v.get("win", 0),
                    "loss":     v.get("loss", 0),
                    "win_rate": round(v["win"] / (v["win"] + v["loss"]), 3)
                              if (v["win"] + v["loss"]) > 0 else None,
                }
                for d_str, v in s["by_day"].items()
            },
        }

    # ── Calcola boost per agente ────────────────────────────────────────
    computed_agents: dict[str, dict] = {}
    for agent, days in agent_stats.items():
        computed_agents[agent] = {}
        for d_str, s in days.items():
            t  = s["win"] + s["loss"]
            wr = s["win"] / t if t > 0 else 0.5
            computed_agents[agent][d_str] = {
                "win":      s["win"],
                "loss":     s["loss"],
                "total":    t,
                "win_rate": round(wr, 3),
                "boost":    round(_boost_from_win_rate(wr), 3) if t >= MIN_SAMPLES else 1.0,
            }

    os.makedirs(HISTORY_DIR, exist_ok=True)
    payload = {
        "updated_at":       datetime.now().isoformat(),
        "n_files":          n_files,
        "n_records":        n_records,
        "min_samples":      MIN_SAMPLES,
        "pattern_weights":  computed_patterns,
        "agent_weights":    computed_agents,
    }
    with open(WEIGHTS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    logger.info(
        f"[pattern_optimizer] Appreso: {len(computed_patterns)} pattern, "
        f"{n_records} record storici, {n_files} file."
    )
    return {
        "n_patterns_learned": len(computed_patterns),
        "n_agents_learned":   len(computed_agents),
        "n_records":          n_records,
        "n_files":            n_files,
    }


# ── Cache in-memory per evitare lettura disco ad ogni detect ─────────────────
_weights_cache: dict = {}
_weights_mtime: float = 0.0


def get_learned_boosts() -> dict:
    """
    Carica i pesi appresi dal file JSON, con cache in-memoria.
    Ritorna dict: {pattern_key -> boost_float}
    """
    global _weights_cache, _weights_mtime

    if not os.path.exists(WEIGHTS_PATH):
        return {}

    try:
        mtime = os.path.getmtime(WEIGHTS_PATH)
        if mtime != _weights_mtime:
            with open(WEIGHTS_PATH, encoding="utf-8") as f:
                data = json.load(f)
            _weights_cache = data.get("pattern_weights", {})
            _weights_mtime = mtime
        return _weights_cache
    except Exception:
        return {}


def apply_learned_boosts(patterns: list, agent_style: str) -> list:
    """
    Applica i boost appresi ai pattern dopo la rilevazione.
    Modifica i score in-place e ritorna la stessa lista.
    """
    boosts = get_learned_boosts()
    if not boosts:
        return patterns

    for p in patterns:
        pk = f"{p.name}|{agent_style}"
        if pk in boosts:
            entry = boosts[pk]
            if entry.get("total", 0) >= MIN_SAMPLES:
                old_score = p.score
                p.score   = min(100.0, p.score * entry["boost"])
                logger.debug(
                    f"[optimizer] {p.name} ({agent_style}): "
                    f"score {old_score:.0f} → {p.score:.0f}  "
                    f"(wr={entry['win_rate']:.0%} boost={entry['boost']})"
                )
    return patterns


def get_top_patterns_report() -> str:
    """Genera testo Telegram con i pattern più e meno performanti."""
    if not os.path.exists(WEIGHTS_PATH):
        return "📊 <b>Pattern Optimizer</b>\n<i>Nessun dato — attendi che si accumuli lo storico.</i>"

    try:
        with open(WEIGHTS_PATH, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return "⚠️ Errore lettura pesi."

    weights    = data.get("pattern_weights", {})
    updated    = data.get("updated_at", "—")[:16].replace("T", " ")
    n_records  = data.get("n_records", 0)

    # Solo pattern con abbastanza campioni
    eligible = [(pk, v) for pk, v in weights.items() if v.get("total", 0) >= MIN_SAMPLES]
    if not eligible:
        return (f"📊 <b>Pattern Optimizer</b>\n"
                f"<i>Dati insufficienti (< {MIN_SAMPLES} campioni per pattern).\n"
                f"Record totali: {n_records} — continua ad accumulare storico.</i>")

    eligible.sort(key=lambda x: x[1]["win_rate"], reverse=True)
    top5    = eligible[:5]
    bottom5 = eligible[-5:]

    agent_icons = {"generale": "🔍", "murphy": "📐", "elite": "🏆", "ai": "🔮"}

    lines = [
        "🧠 <b>Pattern Optimizer — Auto-Apprendimento</b>",
        f"<i>Aggiornato: {updated}  |  Record: {n_records}</i>",
        "──────────────────────────────",
        "🏆 <b>Pattern più affidabili:</b>",
    ]
    for pk, v in top5:
        icon = agent_icons.get(v["agent"], "•")
        wr   = v["win_rate"]
        lines.append(
            f"  🟢 {icon} <b>{v['pattern_name']}</b>  "
            f"<code>{wr:.0%}</code> win  "
            f"(n={v['total']}  boost=×{v['boost']:.2f})"
        )

    lines.append("⚠️ <b>Pattern meno affidabili:</b>")
    for pk, v in bottom5:
        icon = agent_icons.get(v["agent"], "•")
        wr   = v["win_rate"]
        lines.append(
            f"  🔴 {icon} <b>{v['pattern_name']}</b>  "
            f"<code>{wr:.0%}</code> win  "
            f"(n={v['total']}  boost=×{v['boost']:.2f})"
        )

    lines += [
        "──────────────────────────────",
        "<i>I boost vengono applicati automaticamente ogni notte.</i>",
        "<i>Pattern con win rate > 50% → score amplificato.</i>",
    ]
    return "\n".join(lines)
