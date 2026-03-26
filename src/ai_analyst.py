# ─────────────────────────────────────────────────────────────────────────────
# src/ai_analyst.py — Agente AI con ragionamento critico via LLM (OpenRouter)
#
# Due funzioni principali:
#   synthesize_ticker(p, regime)  → Sintetizzatore: analisi critica incrociata
#   devil_advocate(p, regime)     → Avvocato del Diavolo: cerca i punti deboli
#
# Usa OpenRouter (OPENROUTER_API_KEY nel .env) con claude-3-haiku:
# veloce, economico, ottimo per analisi strutturata in italiano.
# ─────────────────────────────────────────────────────────────────────────────

import os
import logging
import requests

logger = logging.getLogger(__name__)

OPENROUTER_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL          = "anthropic/claude-haiku-4-5"   # veloce ed economico
TIMEOUT        = 25                              # secondi


# ═════════════════════════════════════════════════════════════════════════════
# HELPER PRIVATI
# ═════════════════════════════════════════════════════════════════════════════

def _call_llm(system: str, user: str, max_tokens: int = 350) -> str:
    """Chiama il modello via OpenRouter. Restituisce stringa vuota in caso di errore."""
    if not OPENROUTER_KEY:
        logger.warning("[ai_analyst] OPENROUTER_API_KEY non configurata")
        return ""
    try:
        resp = requests.post(
            OPENROUTER_URL,
            headers={
                "Authorization": f"Bearer {OPENROUTER_KEY}",
                "Content-Type":  "application/json",
                "HTTP-Referer":  "https://marketbot-local",
                "X-Title":       "MarketBot",
            },
            json={
                "model":       MODEL,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user},
                ],
                "max_tokens":  max_tokens,
                "temperature": 0.3,
            },
            timeout=TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except requests.exceptions.Timeout:
        logger.warning("[ai_analyst] LLM timeout dopo %ds", TIMEOUT)
        return ""
    except Exception as e:
        logger.warning("[ai_analyst] LLM call failed: %s", e)
        return ""


def _build_context(p: dict, regime: str) -> str:
    """Costruisce il contesto strutturato da passare al LLM."""
    ticker   = p.get("ticker", "?")
    price    = p.get("price", 0)
    combined = p.get("combined_score", 0)
    sources  = p.get("sources", [])

    lines = [
        f"Ticker: {ticker}  |  Prezzo: ${price:.2f}  |  Score combinato: {combined:.0f}/100"
        f"  |  Regime mercato: {regime}  |  Agenti concordanti: {', '.join(sources) or 'nessuno'}"
    ]

    # Elite
    if p.get("elite_score") is not None:
        stage_desc = {1: "Base/Accumulo", 2: "Espansione", 3: "Top/Distribuzione", 4: "Declino"}
        stage = p.get("stage", "?")
        flags = [k for k in ("vcp", "oops", "holy_grail", "sos", "spring", "pocket_pivot") if p.get(k)]
        lines.append(
            f"ELITE → score={p['elite_score']:.0f}  "
            f"stage=S{stage}({stage_desc.get(stage, '?')})  "
            f"RS_vs_SPY={p.get('rs_raw', 0):+.1f}  "
            f"vol={p.get('vol_ratio', '?')}x  "
            f"setup=[{', '.join(flags) if flags else 'nessuno'}]"
        )

    # Predictive AI
    if p.get("pred_score") is not None:
        lines.append(
            f"AI PREDICTIVE → score={p.get('pred_score', 0):.0f}  "
            f"confidenza={p.get('confidence', '?')}  "
            f"azione_RL={p.get('rl_action', '?')}  "
            f"target_1d={p.get('target_1d', 0):+.1f}%  "
            f"win_prob={p.get('meta_win_prob') or '?'}"
        )

    # Murphy
    if p.get("murphy_score") is not None:
        lines.append(
            f"MURPHY → score={p.get('murphy_score', 0):.0f}  "
            f"pattern={p.get('pattern', '?')}  "
            f"trend={p.get('trend', '?')}  "
            f"RSI={p.get('rsi', '?')}"
        )

    # Screener
    if p.get("screener_score") is not None:
        lines.append(f"SCREENER → score={p.get('screener_score', 0):.0f}  (momentum puro)")

    # Dati live (fallback quando nessun agente ha dati)
    if p.get("_live_fallback"):
        lines.append(
            f"DATI LIVE → RSI={p.get('rsi', '?')}  "
            f"vol_ratio={p.get('vol_ratio', '?')}x  "
            f"trend={p.get('trend', '?')}  "
            f"var_5d={p.get('chg5d', 0):+.2f}%  "
            f"(nessun agente specializzato disponibile — analisi tecnica diretta)"
        )

    # Setup
    sl  = p.get("stop_loss")
    tgt = p.get("target")
    if sl and tgt and price and abs(price - sl) > 0.001:
        rr = abs(tgt - price) / abs(price - sl)
        lines.append(f"Setup → entry={price:.2f}  SL={sl:.2f}  TP={tgt:.2f}  R:R={rr:.2f}")

    return "\n".join(lines)


# ═════════════════════════════════════════════════════════════════════════════
# SINTETIZZATORE
# ═════════════════════════════════════════════════════════════════════════════

def synthesize_ticker(p: dict, regime: str = "—") -> str:
    """
    Legge gli output di tutti gli agenti e produce un'analisi critica
    in linguaggio naturale: confluenze, contraddizioni, contesto macro.
    Restituisce stringa HTML pronta per Telegram, o "" in caso di errore.
    """
    context = _build_context(p, regime)

    system_prompt = (
        "Sei un analista finanziario esperto. Rispondi SEMPRE in italiano. "
        "Analizza i dati di più sistemi di analisi sullo stesso titolo e scrivi "
        "un commento critico conciso (3-4 frasi). "
        "Concentrati su: gli agenti concordano o si contraddicono? "
        "Il regime di mercato supporta o contrasta il setup? "
        "C'è qualcosa di anomalo o da evidenziare? "
        "Qual è il giudizio complessivo? "
        "NON usare frasi generiche. Sii specifico sui dati forniti. "
        "Formattazione: usa SOLO tag HTML Telegram: <b>testo</b> per grassetto. "
        "NON usare markdown (niente **, *, #, ---)."
    )

    has_agents = bool(p.get("sources"))
    if has_agents:
        user_prompt = (
            f"Analizza questo setup e scrivi un commento critico di 3-4 frasi:\n\n"
            f"{context}\n\n"
            f"Ragiona su confluenze e contraddizioni tra gli agenti. "
            f"Tieni conto del regime di mercato nel giudizio finale."
        )
    else:
        user_prompt = (
            f"Analizza il titolo basandoti sui dati tecnici disponibili:\n\n"
            f"{context}\n\n"
            f"Non hai i dati degli agenti specializzati (il titolo non era nel report odierno). "
            f"Analizza RSI, trend, volume e variazione recente. "
            f"Dai un giudizio tecnico sintetico in 3-4 frasi."
        )

    result = _call_llm(system_prompt, user_prompt, max_tokens=280)
    if not result:
        return ""

    return f"\n─── 🧠 ANALISI AI ───\n{result}"


# ═════════════════════════════════════════════════════════════════════════════
# AVVOCATO DEL DIAVOLO
# ═════════════════════════════════════════════════════════════════════════════

def devil_advocate(p: dict, regime: str = "—") -> str:
    """
    Cerca specificamente tutti i motivi per cui il setup potrebbe fallire.
    Output: lista di bullet point con i rischi concreti.
    Restituisce stringa HTML pronta per Telegram, o "" in caso di errore.
    """
    context = _build_context(p, regime)

    system_prompt = (
        "Sei un analista finanziario scettico che fa l'avvocato del diavolo. "
        "Rispondi SEMPRE in italiano. "
        "Il tuo unico compito è trovare i punti deboli del setup proposto. "
        "Elenca da 3 a 5 rischi concreti, uno per riga, iniziando ogni riga con '• '. "
        "Sii specifico: non scrivere 'il mercato potrebbe scendere', "
        "scrivi PERCHÉ questo specifico setup è vulnerabile in base ai dati. "
        "Considera: segnali contrastanti tra agenti, regime sfavorevole, "
        "R:R insufficiente, stage sbagliato, estensione eccessiva, "
        "volume basso, RSI in zona rischiosa. "
        "Formattazione: usa SOLO tag HTML Telegram: <b>testo</b> per grassetto. "
        "NON usare markdown (niente **, *, #, ---)."
    )

    user_prompt = (
        f"Trova i punti deboli di questo setup, argomenta CONTRO:\n\n"
        f"{context}\n\n"
        f"Elenca da 3 a 5 rischi specifici basati sui dati sopra."
    )

    result = _call_llm(system_prompt, user_prompt, max_tokens=320)
    if not result:
        return ""

    return f"\n─── 😈 AVVOCATO DEL DIAVOLO ───\n{result}"
