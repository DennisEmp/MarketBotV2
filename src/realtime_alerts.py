import json
import os
import time
import logging
import yfinance as yf
import pandas as pd
from src.sender import send_text_message


# ── Base watchlist (sempre monitorata) ───────────────────────────────────────
BASE_WATCHLIST = {
    "SPY":      "S&P 500",
    "QQQ":      "Nasdaq 100",
    "IWM":      "Russell 2000",
    "BTC-USD":  "Bitcoin",
    "ETH-USD":  "Ethereum",
    "GLD":      "Gold",
    "USO":      "Oil (WTI)",
    "^VIX":     "VIX",
    "^TNX":     "10Y Yield",
    "DX-Y.NYB": "Dollaro (DXY)",
}

# ── Soglie VIX fisse (livelli assoluti, non % movimento) ─────────────────────
VIX_WARN  = 25.0
VIX_PANIC = 35.0

# ── Cooldown per volatilità ────────────────────────────────────────────────────
_COOLDOWN_LOW  = 20 * 60   # asset stabili (ATR < 1.5%) → alert più frequenti
_COOLDOWN_MED  = 30 * 60   # default
_COOLDOWN_HIGH = 45 * 60   # asset molto volatili (ATR > 4%) → meno spam

# ── Cache: dati per ticker (pct + prezzo + soglia ATR) ───────────────────────
_ticker_cache: dict = {}   # ticker → {pct, price, atr_thr, ts}
_CACHE_TTL = 90            # secondi

# ── Stato cooldown ────────────────────────────────────────────────────────────
_last_alert: dict[str, float] = {}


def _should_alert(key: str, cooldown: int = _COOLDOWN_MED) -> bool:
    now  = time.time()
    last = _last_alert.get(key, 0)
    if now - last > cooldown:
        _last_alert[key] = now
        return True
    return False


def _fetch_ticker_data(ticker: str) -> tuple:
    """
    Single download per ticker: returns (pct_5min, current_price, atr_threshold_pct).
    atr_threshold = 1.5 × ATR(14 × 5min) as % of price, clamped 0.8–8%.
    Result cached for _CACHE_TTL seconds.
    """
    now    = time.time()
    cached = _ticker_cache.get(ticker)
    if cached and now - cached["ts"] < _CACHE_TTL:
        return cached["pct"], cached["price"], cached["atr_thr"]

    try:
        df = yf.download(ticker, period="5d", interval="5m",
                         progress=False, auto_adjust=True)
        if df is None or len(df) < 15:
            return None, None, 2.5

        close = df["Close"]
        high  = df["High"]
        low   = df["Low"]
        if isinstance(close, pd.DataFrame): close = close.iloc[:, 0]
        if isinstance(high,  pd.DataFrame): high  = high.iloc[:, 0]
        if isinstance(low,   pd.DataFrame): low   = low.iloc[:, 0]

        last_price = float(close.iloc[-1])
        prev_price = float(close.iloc[-2])
        pct = round((last_price - prev_price) / prev_price * 100, 2) if prev_price else None

        # ATR manuale (14 candle da 5min)
        n = min(14, len(close) - 1)
        tr_vals = [
            max(
                float(high.iloc[-(i+1)]) - float(low.iloc[-(i+1)]),
                abs(float(high.iloc[-(i+1)]) - float(close.iloc[-(i+2)])),
                abs(float(low.iloc[-(i+1)])  - float(close.iloc[-(i+2)])),
            )
            for i in range(n)
        ]
        atr_val = sum(tr_vals) / len(tr_vals) if tr_vals else 0
        atr_thr = round(atr_val / last_price * 100 * 1.5, 2) if last_price else 2.5
        atr_thr = max(0.8, min(8.0, atr_thr))

        _ticker_cache[ticker] = {"pct": pct, "price": last_price, "atr_thr": atr_thr, "ts": now}
        return pct, last_price, atr_thr

    except Exception:
        return None, None, 2.5


def _cooldown_for(atr_thr: float) -> int:
    """Return cooldown seconds based on asset volatility (ATR threshold)."""
    if atr_thr > 4.0:
        return _COOLDOWN_HIGH
    if atr_thr < 1.5:
        return _COOLDOWN_LOW
    return _COOLDOWN_MED


def _load_dynamic_watchlist() -> dict:
    """Load top10 tickers from unified_top25.json to extend monitoring."""
    path = "data/unified_top25.json"
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r") as f:
            data = json.load(f)
        result = {}
        for p in data.get("top25", [])[:10]:
            ticker = p.get("ticker", "")
            if ticker and ticker not in BASE_WATCHLIST:
                result[ticker] = f"{ticker} (Top25)"
        return result
    except Exception:
        return {}


async def check_realtime_alerts() -> None:
    """
    Controlla ogni asset della watchlist e invia alert Telegram
    se vengono superate le soglie dinamiche (N × ATR).
    Usa cooldown variabile per volatilità. Watchlist ampliata dai Top25.
    Chiamata dallo scheduler ogni 5 minuti, Lun-Ven 14:30–22:30 CET.
    """
    watchlist = {**BASE_WATCHLIST, **_load_dynamic_watchlist()}
    alerts    = []

    for ticker, name in watchlist.items():

        # ── VIX: check livello assoluto ───────────────────────────────
        if ticker == "^VIX":
            _, level, _ = _fetch_ticker_data("^VIX")
            if level is None:
                continue
            if level >= VIX_PANIC:
                if _should_alert(f"vix_panic_{int(level // 5)}", _COOLDOWN_HIGH):
                    alerts.append(
                        f"🚨 <b>VIX PANICO:</b> <code>{level:.1f}</code> — "
                        f"sell-off violento in corso, massima cautela"
                    )
            elif level >= VIX_WARN:
                if _should_alert(f"vix_warn_{int(level // 5)}", _COOLDOWN_MED):
                    alerts.append(
                        f"⚠️ <b>VIX ELEVATO:</b> <code>{level:.1f}</code> — "
                        f"volatilità alta, gestire il rischio"
                    )
            continue

        # ── Tutti gli altri: variazione % su 5 min vs ATR dinamico ────
        pct, price, atr_thr = _fetch_ticker_data(ticker)
        if pct is None:
            continue

        cooldown  = _cooldown_for(atr_thr)
        price_str = f"  💲<code>{price}</code>" if price else ""

        if pct >= atr_thr:
            if _should_alert(f"{ticker}_up", cooldown):
                alerts.append(
                    f"🟢 <b>BREAKOUT {name}:</b> <code>+{pct}%</code> in 5 min{price_str} "
                    f"<i>(soglia: {atr_thr}%)</i>"
                )
        elif pct <= -atr_thr:
            if _should_alert(f"{ticker}_down", cooldown):
                alerts.append(
                    f"🔴 <b>CROLLO {name}:</b> <code>{pct}%</code> in 5 min{price_str} "
                    f"<i>(soglia: -{atr_thr}%)</i>"
                )

    if not alerts:
        return

    msg  = "⚡ <b>REAL-TIME ALERT</b>\n"
    msg += "━━━━━━━━━━━━━━━━━━━━━━\n\n"
    for a in alerts:
        msg += f"  {a}\n"
    msg += "\n<i>Monitoraggio ogni 5 min · Lun-Ven 14:30–22:30 CET · Soglie dinamiche ATR</i>"

    try:
        await send_text_message(msg)
        logging.info(f"[realtime] ✅ {len(alerts)} alert inviati.")
    except Exception as e:
        logging.error(f"[realtime] ❌ Errore invio alert: {e}", exc_info=True)
