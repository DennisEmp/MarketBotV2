from datetime import datetime
import pytz
from src.config import TIMEZONE


def fmt_pct(p: float) -> str:
    return f"+{p}%" if p >= 0 else f"{p}%"


def trend_emoji(p: float) -> str:
    if p >= 1:  return "🟢"
    if p >= 0:  return "🟡"
    if p >= -1: return "🟠"
    return "🔴"


def fg_emoji(v: float) -> str:
    if v >= 75: return "🤑"
    if v >= 55: return "😀"
    if v >= 45: return "😐"
    if v >= 25: return "😨"
    return "🫨"


def pcr_label(pcr: float) -> str:
    if pcr == 0:  return "N/A"
    if pcr > 1.2: return f"{pcr} 🐻 Bearish"
    if pcr > 0.9: return f"{pcr} 😐 Neutrale"
    return f"{pcr} 🐂 Bullish"


def cg_label(d: dict) -> str:
    if not d: return "N/A"
    return f"{d['ratio']} ({fmt_pct(d['pct'])}) — {d['trend']}"


def premarket_msg(df, macro, fg, pcr, cg, alerts) -> str:
    now  = datetime.now(pytz.timezone(TIMEZONE)).strftime("%d/%m/%Y %H:%M")
    msg  = "🌅 <b>PRE-MARKET BRIEFING</b>\n"
    msg += f"📅 <i>{now} CET</i>\n"
    msg += "━━━━━━━━━━━━━━━━━━━━━━\n\n"

    if alerts:
        msg += "🚨 <b>ALERT ATTIVI</b>\n"
        for a in alerts:
            msg += f"  {a}\n"
        msg += "\n"

    msg += "📡 <b>MACRO SNAPSHOT</b>\n"
    for name, d in macro.items():
        msg += f"  {trend_emoji(d['pct'])} <b>{name}:</b> <code>{d['price']}</code>  <i>{fmt_pct(d['pct'])}</i>\n"

    msg += "\n🧠 <b>SENTIMENT</b>\n"
    msg += f"  {fg_emoji(fg['value'])} <b>CNN Fear &amp; Greed:</b> <code>{fg['value']}/100</code> — <i>{fg['label']}</i>\n"
    msg += f"  📊 <b>Put/Call Ratio:</b> {pcr_label(pcr)}\n"
    msg += f"  🥇 <b>Copper/Gold Ratio:</b> {cg_label(cg)}\n"

    msg += "\n📈 <b>TOP GAINERS</b>\n"
    for _, r in df.nlargest(5, "pct").iterrows():
        msg += f"  🟢 <b>{r['label']}</b> <code>{fmt_pct(r['pct'])}</code>\n"

    msg += "\n📉 <b>TOP LOSERS</b>\n"
    for _, r in df.nsmallest(5, "pct").iterrows():
        msg += f"  🔴 <b>{r['label']}</b> <code>{fmt_pct(r['pct'])}</code>\n"

    msg += "\n⏰ <i>Prossimo update: Wall Street Open 15:30</i>"
    return msg


def wallstreet_msg(df, macro, fg, pcr, cg, earnings, alerts) -> str:
    now  = datetime.now(pytz.timezone(TIMEZONE)).strftime("%d/%m/%Y %H:%M")
    msg  = "🔔 <b>WALL STREET OPEN</b>\n"
    msg += f"📅 <i>{now} CET</i>\n"
    msg += "━━━━━━━━━━━━━━━━━━━━━━\n\n"

    if alerts:
        msg += "🚨 <b>ALERT ATTIVI</b>\n"
        for a in alerts:
            msg += f"  {a}\n"
        msg += "\n"

    msg += "📡 <b>MACRO REAL-TIME</b>\n"
    for name, d in macro.items():
        msg += f"  {trend_emoji(d['pct'])} <b>{name}:</b> <code>{d['price']}</code>  <i>{fmt_pct(d['pct'])}</i>\n"

    msg += "\n🧠 <b>SENTIMENT</b>\n"
    msg += f"  {fg_emoji(fg['value'])} <b>CNN Fear &amp; Greed:</b> <code>{fg['value']}/100</code> — <i>{fg['label']}</i>\n"
    msg += f"  📊 <b>Put/Call Ratio:</b> {pcr_label(pcr)}\n"
    msg += f"  🥇 <b>Copper/Gold Ratio:</b> {cg_label(cg)}\n"

    msg += "\n💰 <b>CAPITAL INFLOW — Dove entrano i soldi</b>\n"
    for _, r in df.nlargest(5, "vol_usd").iterrows():
        msg += f"  📈 <b>{r['label']}</b> <code>${r['vol_usd']/1e9:.1f}B</code>  <i>{fmt_pct(r['pct'])}</i>\n"

    msg += "\n🏃 <b>CAPITAL OUTFLOW — Dove escono i soldi</b>\n"
    for _, r in df.nsmallest(5, "vol_usd").iterrows():
        msg += f"  📉 <b>{r['label']}</b> <code>${r['vol_usd']/1e9:.1f}B</code>  <i>{fmt_pct(r['pct'])}</i>\n"

    msg += "\n🔥 <b>SETTORI PIÙ CALDI</b>\n"
    for _, r in df.nlargest(3, "pct").iterrows():
        msg += f"  🟢 <b>{r['label']}</b> <code>{fmt_pct(r['pct'])}</code>\n"

    msg += "\n❄️ <b>SETTORI PIÙ DEBOLI</b>\n"
    for _, r in df.nsmallest(3, "pct").iterrows():
        msg += f"  🔴 <b>{r['label']}</b> <code>{fmt_pct(r['pct'])}</code>\n"

    if earnings:
        msg += "\n📋 <b>EARNINGS DI OGGI</b>\n"
        for e in earnings[:5]:
            msg += f"  🏢 <b>{e['name']}</b> ({e['ticker']}) — EPS est: <code>{e['eps_est']}</code>\n"
    else:
        msg += "\n📋 <b>EARNINGS DI OGGI:</b> Nessuno in calendario\n"

    msg += "\n⏰ <i>Prossimo update: Close USA 22:00</i>"
    return msg


def recap_msg(df, macro, fg, pcr, cg, alerts) -> str:
    now  = datetime.now(pytz.timezone(TIMEZONE)).strftime("%d/%m/%Y %H:%M")
    msg  = "🌙 <b>DAILY RECAP — CHIUSURA USA</b>\n"
    msg += f"📅 <i>{now} CET</i>\n"
    msg += "━━━━━━━━━━━━━━━━━━━━━━\n\n"

    if alerts:
        msg += "🚨 <b>ALERT GIORNATA</b>\n"
        for a in alerts:
            msg += f"  {a}\n"
        msg += "\n"

    msg += "📡 <b>MACRO CHIUSURA</b>\n"
    for name, d in macro.items():
        msg += f"  {trend_emoji(d['pct'])} <b>{name}:</b> <code>{d['price']}</code>  <i>{fmt_pct(d['pct'])}</i>\n"

    y2  = macro.get("2Y",  {}).get("price", 0)
    y10 = macro.get("10Y", {}).get("price", 0)
    if y2 and y10:
        spread   = round(y10 - y2, 2)
        sp_emoji = "⚠️ Curva invertita!" if spread < 0 else "✅ Curva normale"
        msg += f"\n📐 <b>Yield Spread 10Y-2Y:</b> <code>{spread}%</code>  {sp_emoji}\n"

    msg += "\n🧠 <b>SENTIMENT FINALE</b>\n"
    msg += f"  {fg_emoji(fg['value'])} <b>CNN Fear &amp; Greed:</b> <code>{fg['value']}/100</code> — <i>{fg['label']}</i>\n"
    msg += f"  📊 <b>Put/Call Ratio:</b> {pcr_label(pcr)}\n"
    msg += f"  🥇 <b>Copper/Gold Ratio:</b> {cg_label(cg)}\n"

    gainers = len(df[df["pct"] > 0])
    losers  = len(df[df["pct"] < 0])
    flat    = len(df[df["pct"] == 0])
    msg += "\n📊 <b>RIEPILOGO GIORNATA</b>\n"
    msg += f"  🟢 In verde: <b>{gainers}</b> mercati\n"
    msg += f"  🔴 In rosso: <b>{losers}</b> mercati\n"
    msg += f"  ⚪ Invariati: <b>{flat}</b> mercati\n"

    msg += "\n🏆 <b>BEST PERFORMER</b>\n"
    for _, r in df.nlargest(5, "pct").iterrows():
        msg += f"  🟢 <b>{r['label']}</b> <code>{fmt_pct(r['pct'])}</code>  <i>{r['vol_usd']/1e9:.1f}B vol</i>\n"

    msg += "\n💀 <b>WORST PERFORMER</b>\n"
    for _, r in df.nsmallest(5, "pct").iterrows():
        msg += f"  🔴 <b>{r['label']}</b> <code>{fmt_pct(r['pct'])}</code>  <i>{r['vol_usd']/1e9:.1f}B vol</i>\n"

    msg += "\n🌙 <i>Buonanotte. Prossimo update: domani 09:00</i>"
    return msg


def weekly_macro_msg(events: list) -> str:
    now  = datetime.now(pytz.timezone(TIMEZONE)).strftime("%d/%m/%Y")
    msg  = "📅 <b>MACRO CALENDAR SETTIMANALE</b>\n"
    msg += f"🗓 <i>Settimana del {now}</i>\n"
    msg += "━━━━━━━━━━━━━━━━━━━━━━\n\n"
    msg += "⚠️ <i>Questi eventi possono muovere i mercati:</i>\n\n"

    if events:
        msg += "📰 <b>EVENTI IN ARRIVO</b>\n"
        for e in events[:8]:
            msg += f"  • {e['title']}\n"
        msg += "\n"

    msg += (
        "🇺🇸 <b>USA — Appuntamenti fissi</b>\n"
        "  • 📊 CPI / PPI — inflazione\n"
        "  • 💼 NFP — primo venerdì del mese\n"
        "  • 🏦 FOMC Meeting / Fed speeches\n"
        "  • 📉 Initial Jobless Claims — ogni giovedì\n"
        "  • 🛒 Retail Sales\n\n"
        "🇪🇺 <b>EUROPA — Appuntamenti fissi</b>\n"
        "  • 🏦 ECB Meeting / Lagarde speeches\n"
        "  • 🏭 PMI Manifatturiero e Servizi\n"
        "  • 📈 GDP flash estimates\n\n"
        "💡 <i>Orari esatti → investing.com/economic-calendar</i>"
    )
    return msg


def top_picks_msg(picks: list) -> str:
    now  = datetime.now(pytz.timezone(TIMEZONE)).strftime("%d/%m/%Y %H:%M")
    msg  = "🎯 <b>TOP 10 TITOLI BULLISH DEL GIORNO</b>\n"
    msg += f"📅 <i>{now} CET</i>\n"
    msg += "━━━━━━━━━━━━━━━━━━━━━━\n"
    msg += "🤖 <i>Selezione automatica basata su RSI · MACD · Volume · Trend · Momentum · Bollinger</i>\n\n"

    medals = ["🥇","🥈","🥉","4️⃣","5️⃣","6️⃣","7️⃣","8️⃣","9️⃣","🔟"]

    for i, p in enumerate(picks):
        medal   = medals[i] if i < len(medals) else f"{i+1}."
        pct_str = f"+{p['pct']}%" if p["pct"] >= 0 else f"{p['pct']}%"

        filled  = p["score"] // 10
        empty   = 10 - filled
        bar     = "🟩" * filled + "⬜" * empty

        if p["score"] >= 80:
            strength = "🔥 Segnale FORTE"
        elif p["score"] >= 60:
            strength = "✅ Segnale BUONO"
        elif p["score"] >= 40:
            strength = "⚡ Segnale DISCRETO"
        else:
            strength = "👀 Da monitorare"

        if p["rsi"] < 35:
            rsi_label = "oversold 🟢"
        elif p["rsi"] <= 65:
            rsi_label = "neutro ✅"
        else:
            rsi_label = "overbought ⚠️"

        if p["vol_ratio"] >= 2.0:
            vol_label = f"{p['vol_ratio']}x 🔥"
        elif p["vol_ratio"] >= 1.5:
            vol_label = f"{p['vol_ratio']}x 📈"
        else:
            vol_label = f"{p['vol_ratio']}x"

        tv_url = p.get("tv_url", f"https://www.tradingview.com/chart/?symbol={p['ticker']}")

        msg += f"┌─────────────────────────\n"
        msg += f"│ {medal} <b>{p['ticker']}</b>  —  <code>{pct_str}</code> oggi  —  💲<code>{p['price']}</code>\n"
        msg += f"│ 🔗 <a href=\"{tv_url}\">Apri chart su TradingView</a>\n"
        msg += f"│\n"
        msg += f"│ 💪 <b>Forza segnale:</b> {strength}\n"
        msg += f"│ {bar}  <code>{p['score']}/100</code>\n"
        msg += f"│\n"
        msg += f"│ 📊 RSI: <code>{p['rsi']}</code>  <i>{rsi_label}</i>\n"
        msg += f"│ 📦 Volume: <i>{vol_label} rispetto alla media</i>\n"
        msg += f"│\n"
        msg += f"│ 📋 <b>Perché oggi:</b>\n"
        for r in p["reasons"][:2]:
            msg += f"│   • {r}\n"
        msg += f"└─────────────────────────\n\n"

    msg += "━━━━━━━━━━━━━━━━━━━━━━\n"
    return msg

def single_pick_msg(rank: int, pick: dict, analysis: dict) -> str:
    """
    Messaggio completo per un singolo titolo:
    rank + dati screener + analisi profonda + link TV
    """
    ticker  = pick["ticker"]
    score   = pick["score"]
    rsi     = pick.get("rsi", "—")
    vol     = pick.get("vol_ratio", "—")
    pct     = pick.get("pct", 0)
    price   = analysis.get("price", pick.get("price", "—"))
    stage   = analysis.get("stage", "—")
    adx     = analysis.get("adx", "—")
    wr      = analysis.get("williams_r", "—")
    atr_pct = analysis.get("atr_pct", "—")
    pattern = analysis.get("pattern", "—")
    trend   = analysis.get("trend_quality", "—")
    tv_url  = analysis.get("tv_url", pick.get("tv_url", f"https://www.tradingview.com/chart/?symbol={ticker}"))

    setup   = analysis.get("setup", {})
    entry   = setup.get("entry", "—")
    sl      = setup.get("sl", "—")
    tp1     = setup.get("tp1", "—")
    tp2     = setup.get("tp2", "—")
    tp3     = setup.get("tp3", "—")
    rr      = setup.get("rr", "—")

    pct_str  = f"+{pct}%" if isinstance(pct, (int, float)) and pct >= 0 else f"{pct}%"
    medal    = ["🥇", "🥈", "🥉"][rank - 1] if rank <= 3 else f"#{rank}"

    lines = [
        f"{medal} <b>{ticker}</b>  —  <code>${price}</code>  {pct_str}",
        f"",
        f"📊 <b>Score Screener:</b> <code>{score}/100</code>  |  <b>Stage:</b> {stage}",
        f"📈 <b>RSI:</b> <code>{rsi}</code>  |  <b>Volume:</b> <code>{vol}x</code>  |  <b>ADX:</b> <code>{adx}</code>",
        f"🔄 <b>Williams %R:</b> <code>{wr}</code>  |  <b>ATR:</b> <code>{atr_pct}%</code>",
        f"🕯️ <b>Pattern:</b> {pattern}",
        f"📉 <b>Trend:</b> {trend}",
        f"",
        f"🎯 <b>Setup Operativo</b>",
        f"  ▪️ Entry:  <code>{entry}</code>",
        f"  🔴 SL:    <code>{sl}</code>",
        f"  🟢 TP1:   <code>{tp1}</code>",
        f"  🟢 TP2:   <code>{tp2}</code>",
        f"  🟢 TP3:   <code>{tp3}</code>",
        f"  ⚖️ R/R:   <code>{rr}</code>",
        f"",
        f"🔗 <a href='{tv_url}'>Apri su TradingView</a>",
    ]
    return "\n".join(lines)


def deep_analysis_msg(analyses: list) -> str:
    now  = datetime.now(pytz.timezone(TIMEZONE)).strftime("%d/%m/%Y %H:%M")
    msg  = "🔬 <b>ANALISI TECNICA PROFONDA — DAY/SWING</b>\n"
    msg += f"📅 <i>{now} CET</i>\n"
    msg += "━━━━━━━━━━━━━━━━━━━━━━\n"
    msg += "<i>10 indicatori: RSI9 · MACD 5/13 · StochRSI · Williams%R · OBV · VWAP · ATR · ADX · EMA Ribbon · Volume Wyckoff</i>\n\n"

    medals = ["🥇","🥈","🥉","4️⃣","5️⃣","6️⃣","7️⃣","8️⃣","9️⃣","🔟"]

    for i, a in enumerate(analyses):
        if not a:
            continue

        medal  = medals[i] if i < len(medals) else f"{i+1}."
        setup  = a.get("setup", {})
        pct    = a.get("pct", 0.0)
        pct_str = f"+{pct}%" if pct >= 0 else f"{pct}%"

        # Barra score
        filled = a["score"] // 10
        bar    = "🟩" * filled + "⬜" * (10 - filled)

        # Label forza
        if a["score"] >= 75:
            strength = "🔥 FORTE"
        elif a["score"] >= 55:
            strength = "✅ BUONO"
        elif a["score"] >= 35:
            strength = "⚡ DISCRETO"
        else:
            strength = "👀 DEBOLE"

        tv_url = a.get("tv_url", f"https://www.tradingview.com/chart/?symbol={a['ticker']}")

        msg += f"┌─────────────────────────\n"
        msg += f"│ {medal} <b>{a['ticker']}</b>  —  <code>{pct_str}</code>  —  💲<code>{a['price']}</code>\n"
        msg += f"│ 🔗 <a href=\"{tv_url}\">Apri chart su TradingView</a>\n"
        msg += f"│\n"
        msg += f"│ {bar}  <code>{a['score']}/100</code>  {strength}\n"
        msg += f"│\n"

        # Indicatori numerici su una riga compatta
        msg += f"│ 📊 RSI: <code>{a.get('rsi','—')}</code>"
        if a.get("stoch_rsi_k") is not None:
            msg += f"  StochRSI K: <code>{a['stoch_rsi_k']}</code>"
        if a.get("williams_r") is not None:
            msg += f"  W%R: <code>{a['williams_r']}</code>"
        msg += "\n"

        msg += f"│ 💪 ADX: <code>{a.get('adx','—')}</code>"
        if a.get("dmp_dmn"):
            msg += f"  <i>({a['dmp_dmn']})</i>"
        msg += "\n"

        msg += f"│ 📦 Vol: <code>{a.get('vol_ratio','—')}x</code>"
        if a.get("vwap") is not None:
            vwap_pct = a.get("vwap_pct", 0)
            sign = "+" if vwap_pct >= 0 else ""
            msg += f"  VWAP20: <code>{sign}{vwap_pct}%</code>"
        msg += "\n"

        if a.get("ema8") and a.get("ema21") and a.get("ema55"):
            msg += f"│ 📈 EMA: <code>{a['ema8']}</code> / <code>{a['ema21']}</code> / <code>{a['ema55']}</code>\n"

        msg += f"│\n"

        # Segnali bullish (max 3)
        if a["signals"]:
            msg += f"│ ✅ <b>Segnali:</b>\n"
            for s in a["signals"][:3]:
                msg += f"│   • {s}\n"

        # Warning (max 2)
        if a["warnings"]:
            msg += f"│ ⚠️ <b>Attenzione:</b>\n"
            for w in a["warnings"][:2]:
                msg += f"│   • {w}\n"

        # Setup operativo
        if setup:
            horizon = setup.get("horizon", "1–3 giorni")
            msg += f"│\n"
            msg += f"│ 🎯 <b>Setup swing ({horizon}):</b>\n"
            msg += f"│   Entry:  💲<code>{setup.get('entry','—')}</code>\n"
            msg += f"│   Stop:   💲<code>{setup.get('sl','—')}</code>  <i>(1.5x ATR)</i>\n"
            msg += f"│   TP1:    💲<code>{setup.get('tp1','—')}</code>  <i>(RR 1:1)</i>\n"
            msg += f"│   TP2:    💲<code>{setup.get('tp2','—')}</code>  <i>(RR 1:2)</i>\n"
            msg += f"│   TP3:    💲<code>{setup.get('tp3','—')}</code>  <i>(RR 1:3)</i>\n"
            msg += f"│   R/R:    <code>1:{setup.get('rr','—')}</code>\n"

        msg += f"└─────────────────────────\n\n"

    msg += "━━━━━━━━━━━━━━━━━━━━━━\n"
    # msg += "⚠️ <i>Analisi tecnica automatica — non è consulenza finanziaria.</i>"
    return msg
