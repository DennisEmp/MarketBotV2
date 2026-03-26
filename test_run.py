import asyncio
import logging
import datetime
import yfinance as yf
from src.fetcher import (fetch_market_data, fetch_macro, fetch_cnn_fear_greed,
                         fetch_put_call_ratio, fetch_earnings_today,
                         fetch_copper_gold_ratio, check_alerts)
from src.heatmap import build_heatmap
from src.messages import (premarket_msg, single_pick_msg)
from src.sender import send_photo_message, send_text_message
from src.screener import run_screener, _tradingview_url
from src.technical_analysis import compute_deep_analysis
from src.realtime_alerts import check_realtime_alerts
from src.chart_generator import generate_chart


async def test():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    print("\n" + "━"*40)
    print("🚀 MarketBot — Test Run")
    print("━"*40 + "\n")

    # ── [1] Dati mercato ──────────────────────────────────────────────
    print("📡 [1/7] Fetching dati di mercato...")
    df = fetch_market_data()
    print(f"  ✅ Dati ricevuti: {len(df)} mercati\n")

    # ── [2] Macro ─────────────────────────────────────────────────────
    print("📡 [2/7] Fetching macro indicators...")
    macro = fetch_macro()
    for name, d in macro.items():
        print(f"  ✅ {name}: {d['price']}  ({d['pct']}%)")
    print()

    # ── [3] Fear & Greed ──────────────────────────────────────────────
    print("🧠 [3/7] Fetching CNN Fear & Greed...")
    fg = fetch_cnn_fear_greed()
    print(f"  ✅ Valore: {fg['value']}/100 — {fg['label']}\n")

    # ── [4] Put/Call Ratio ────────────────────────────────────────────
    print("📊 [4/7] Fetching Put/Call Ratio...")
    pcr = fetch_put_call_ratio()
    print(f"  {'⚠️  Non disponibile' if pcr == 0.0 else f'✅ PCR: {pcr}'}\n")

    # ── [5] Copper/Gold ───────────────────────────────────────────────
    print("🥇 [5/7] Fetching Copper/Gold Ratio...")
    cg = fetch_copper_gold_ratio()
    print(f"  ✅ Ratio: {cg['ratio']}  ({cg['pct']}%)  {cg['trend']}\n")

    # ── [6] Earnings ──────────────────────────────────────────────────
    print("📋 Fetching Earnings di oggi...")
    earnings = fetch_earnings_today()
    print(f"  {'✅ ' + str(len(earnings)) + ' earnings oggi' if earnings else 'ℹ️  Nessun earnings oggi'}\n")

    # ── [7] Heatmap + Pre-market ──────────────────────────────────────
    print("🖼️  [6/7] Generando heatmap + invio pre-market...")
    alerts = check_alerts(df, macro)
    for a in alerts:
        print(f"  ⚠️  {a}")
    img = build_heatmap(df, "🌅 Global Market Heatmap — Pre-Market")
    msg = premarket_msg(df, macro, fg, pcr, cg, alerts)
    print(f"  ✅ Messaggio: {len(msg)} caratteri")
    await send_photo_message(img, msg)
    print("  ✅ Inviato su Telegram\n")

    # ── [8] Screener ─────────────────────────────────────────────────
    print("🎯 [7/7] Screener Top 10 Bullish (10-15 min)...")
    picks = run_screener(top_n=10)
    print(f"\n  ✅ Trovati {len(picks)} titoli")
    for i, p in enumerate(picks, 1):
        print(f"  {i}. {p['ticker']} — Score: {p['score']}/100  RSI: {p['rsi']}  Vol: {p['vol_ratio']}x")
    print()

    # Header riepilogativo classifica
    header = (
        "🎯 <b>TOP 10 PICKS — Daily Scan</b>\n"
        f"📅 {datetime.datetime.now().strftime('%d/%m/%Y %H:%M')}\n"
        "─────────────────────────\n"
        + "\n".join([
            f"  {i}. <b>{p['ticker']}</b>  "
            f"Score: <code>{p['score']}/100</code>  "
            f"RSI: <code>{p['rsi']}</code>  "
            f"Vol: <code>{p['vol_ratio']}x</code>"
            for i, p in enumerate(picks, 1)
        ])
    )
    await send_text_message(header)
    await asyncio.sleep(1)
    print("  ✅ Header classifica inviato\n")

    # Un messaggio + chart per titolo
    print("  📊 Analisi profonda + chart per ogni titolo...")
    for i, p in enumerate(picks, 1):
        try:
            raw = yf.download(
                p["ticker"], period="60d", interval="1d",
                progress=False, auto_adjust=True
            )
            analysis = {}
            if raw is not None and len(raw) >= 30:
                analysis = compute_deep_analysis(raw, p["ticker"]) or {}
                analysis["tv_url"] = p.get("tv_url", _tradingview_url(p["ticker"]))
                print(f"  ✅ [{i}/10] {p['ticker']} — "
                      f"Score: {analysis.get('score','—')}/100  "
                      f"ADX: {analysis.get('adx','—')}  "
                      f"W%R: {analysis.get('williams_r','—')}")
            else:
                print(f"  ⚠️  [{i}/10] {p['ticker']} — dati insufficienti, invio base")

            msg = single_pick_msg(i, p, analysis)
            chart_bytes = generate_chart(p["ticker"], analysis)

            if chart_bytes:
                await send_photo_message(chart_bytes, msg)
                print(f"         → chart + analisi inviati ✅")
            else:
                await send_text_message(msg)
                print(f"         → solo testo (chart non disponibile) ⚠️")

            await asyncio.sleep(1.5)

        except Exception as e:
            print(f"  ⚠️  [{i}/10] {p['ticker']} saltato: {e}")

    print(f"\n  ✅ Top 10 picks individuali completati\n")

    # ── [BONUS] Real-time alerts ──────────────────────────────────────
    print("⚡ Test real-time alerts...")
    await check_realtime_alerts()
    print("  ✅ Check completato\n")

    print("━"*40)
    print("✅ TEST COMPLETATO — Controlla Telegram!")
    print("━"*40 + "\n")

    # ── [BONUS] AI Market Commentary ─────────────────────────────────
    # print("🤖 Test AI Market Commentary...")
    # from src.ai_commentary import generate_ai_commentary
    # commentary = generate_ai_commentary(df, macro, fg, pcr, cg, picks[:3])
    # if commentary:
    #     await send_text_message(commentary)
    #     print(f"  ✅ Commentary inviato ({len(commentary)} caratteri)\n")
    # else:
    #     print("  ⚠️  Commentary non generato (controlla OPENAI_API_KEY)\n")

if __name__ == "__main__":
    asyncio.run(test())
