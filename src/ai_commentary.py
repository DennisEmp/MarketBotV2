import logging
from openai import OpenAI
from src.config import OPENROUTER_API_KEY

client = OpenAI(
    api_key  = OPENROUTER_API_KEY,
    base_url = "https://openrouter.ai/api/v1"
)


def build_market_prompt(df, macro: dict, fg: dict, pcr: float,
                        cg: dict, picks: list) -> str:

    markets = []
    key_markets = [
        "S&P 500", "Nasdaq", "Dow Jones", "Russell 2000",
        "DAX", "FTSE 100", "CAC 40", "Nikkei", "Hang Seng",
        "BTC", "ETH", "Gold", "Silver", "Oil (WTI)", "VIX"
    ]
    for name in key_markets:
        try:
            if name in df.index:
                row   = df.loc[name]
                pct   = row.get("pct", 0)
                price = row.get("price", "—")
                emoji = "🟢" if pct >= 0.5 else "🔴" if pct <= -0.5 else "⚪"
                markets.append(
                    f"  {emoji} {name}: {price} "
                    f"({'+' if pct >= 0 else ''}{pct}%)"
                )
        except Exception:
            continue
    markets_str = "\n".join(markets) if markets else "  Dati non disponibili"

    vix     = macro.get("VIX",  {}).get("price", "—")
    vix_pct = macro.get("VIX",  {}).get("pct", 0)
    t10     = macro.get("10Y",  {}).get("price", "—")
    t10_pct = macro.get("10Y",  {}).get("pct", 0)
    t2      = macro.get("2Y",   {}).get("price", "—")
    btc     = macro.get("BTC",  {}).get("price", "—")
    btc_pct = macro.get("BTC",  {}).get("pct", 0)

    try:
        spread     = round(float(t10) - float(t2), 2)
        spread_str = f"{spread:+.2f}%"
        if spread < 0:
            spread_str += " ⚠️ curva invertita"
        elif spread < 0.3:
            spread_str += " — curva piatta"
        else:
            spread_str += " — curva normale"
    except Exception:
        spread_str = "N/D"

    try:
        fg_num = float(fg.get("value", 50))
        fg_emoji = "😨" if fg_num <= 25 else "😟" if fg_num <= 45 else "😐" if fg_num <= 55 else "😊" if fg_num <= 75 else "🤑"
    except Exception:
        fg_emoji = "📊"

    fg_val   = fg.get("value", "—")
    fg_label = fg.get("label", "—")
    cg_ratio = cg.get("ratio", "—")
    cg_pct   = cg.get("pct", 0)
    cg_trend = cg.get("trend", "—")

    top_picks_str = ""
    medals = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣"]
    for i, p in enumerate(picks[:5], 1):
        top_picks_str += (
            f"  {medals[i-1]} {p['ticker']} — Score: {p['score']}/100  "
            f"RSI: {p['rsi']}  Vol: {p['vol_ratio']}x  "
            f"Prezzo: ${p.get('price', '—')}  "
            f"Oggi: {'+' if p.get('pct', 0) >= 0 else ''}{p.get('pct', 0)}%\n"
        )
    if not top_picks_str:
        top_picks_str = "  Dati screener non disponibili\n"

    prompt = f"""Sei un analista finanziario senior specializzato in mercati azionari globali.
Scrivi un market commentary professionale ma accessibile, in italiano, per trader attivi.
Tono: diretto, concreto, autorevole. Mai banale o generico.
Lunghezza target: 350-400 parole.

════════════════════════════
SNAPSHOT DI MERCATO — OGGI
════════════════════════════

📊 MERCATI PRINCIPALI:
{markets_str}

📉 MACRO & SENTIMENT:
  VIX: {vix} ({'+' if float(vix_pct) >= 0 else ''}{vix_pct}%) — {'Risk OFF ⚠️' if float(vix) > 25 else 'Risk ON ✅' if float(vix) < 18 else 'Neutro 🟡'}
  Treasury 10Y: {t10}% ({'+' if float(t10_pct) >= 0 else ''}{t10_pct}%)
  Treasury 2Y:  {t2}%
  Spread 2Y-10Y: {spread_str}
  Fear & Greed: {fg_emoji} {fg_val}/100 ({fg_label})
  Put/Call Ratio: {pcr if pcr else 'N/D'}
  Copper/Gold Ratio: {cg_ratio} ({'+' if float(cg_pct) >= 0 else ''}{cg_pct}%) — {cg_trend}
  BTC: ${btc} ({'+' if float(btc_pct) >= 0 else ''}{btc_pct}%)

🎯 TOP TITOLI ALGORITMICI DI OGGI:
{top_picks_str}

════════════════════════════
STRUTTURA DEL COMMENTARY
════════════════════════════

1. APERTURA (2-3 righe): frase ad effetto che cattura il sentiment dominante

2. MACRO & SENTIMENT (4-5 righe): analizza VIX, curva tassi, Fear&Greed e
   Copper/Gold ratio insieme. Rischio sistemico o opportunità?

3. MERCATI (4-5 righe): movimenti più significativi. Quali settori guidano?
   Divergenze interessanti USA/Europa/Asia?

4. CRYPTO & COMMODITIES (2-3 righe): BTC come indicatore risk-on/off,
   oro come safe haven, petrolio come proxy crescita globale

5. TOP PICKS (3-4 righe): commenta i titoli algoritmici nel contesto macro

6. LIVELLI & CATALYST (3-4 righe): 2-3 livelli tecnici chiave da monitorare,
   eventuali eventi/dati macro in agenda

REGOLE:
- NON usare frasi generiche tipo "i mercati sono volatili"
- NON dare consigli di investimento espliciti
- Usa emoji con moderazione per separare le sezioni
- Scrivi come su Bloomberg TV, non su Wikipedia
- Se Fear&Greed in Extreme Fear → citalo come opportunità contrarian
- Se VIX > 25 → menziona contesto risk-off
- Se curva invertita → spiegane le implicazioni
"""
    return prompt


def generate_ai_commentary(df, macro: dict, fg: dict, pcr: float,
                            cg: dict, picks: list) -> str:
    if not OPENROUTER_API_KEY:
        logging.warning("[ai_commentary] OPENROUTER_API_KEY non configurata.")
        return ""

    try:
        prompt   = build_market_prompt(df, macro, fg, pcr, cg, picks)
        response = client.chat.completions.create(
            model = "deepseek/deepseek-chat-v3-0324:free",
            messages = [
                {
                    "role": "system",
                    "content": (
                        "Sei un analista finanziario senior. "
                        "Rispondi sempre in italiano. "
                        "Scrivi in formato adatto a Telegram, "
                        "usa emoji moderatamente."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens  = 600,
            temperature = 0.7,
        )
        commentary = response.choices[0].message.content.strip()

        result = (
            f"🤖 <b>AI Market Commentary</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"{commentary}\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"<i>Generato da LLaMA 3.3 70B — non costituisce consulenza finanziaria</i>"
        )
        logging.info("[ai_commentary] ✅ Commentary generato.")
        return result

    except Exception as e:
        logging.error(f"[ai_commentary] ❌ Errore OpenRouter: {e}", exc_info=True)
        return ""
