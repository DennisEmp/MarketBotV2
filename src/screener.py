import time
import requests
import yfinance as yf
import pandas as pd
import pandas_ta as ta
from io import StringIO
from src.blacklist import is_blacklisted, add_to_blacklist


def _get_sector_thresholds(sector: str = "general") -> dict:
    """Load per-sector calibrated thresholds. Falls back to static defaults."""
    from learning.sector_calibrator import SECTOR_DEFAULTS, DEFAULT_THRESHOLDS
    defaults = {**DEFAULT_THRESHOLDS, **SECTOR_DEFAULTS.get(sector, {})}
    try:
        from learning_orchestrator import LearningOrchestrator
        orch = LearningOrchestrator()
        row = orch.conn.execute(
            "SELECT rsi_overbought, rsi_oversold, volume_threshold, min_adx "
            "FROM sector_calibration WHERE sector=?", (sector,)
        ).fetchone()
        if row:
            defaults.update({
                "rsi_overbought":   row[0],
                "rsi_oversold":     row[1],
                "volume_threshold": row[2],
                "min_adx":          row[3],
            })
    except Exception:
        pass
    return defaults


# ── Mappa suffix yfinance → exchange TradingView ──────────────────────────────
_TV_EXCHANGE = {
    ".L":   "LSE",
    ".PA":  "EURONEXT",
    ".DE":  "XETRA",
    ".MI":  "MIL",
    ".SW":  "SWX",
    ".MC":  "BME",
    ".AS":  "EURONEXT",
    ".BR":  "EURONEXT",
    ".CO":  "OMXCOP",
    ".ST":  "OMX",
    ".OL":  "OSL",
    ".HE":  "OMXHEX",
    ".VI":  "WBAG",
    ".LS":  "EURONEXT",
    ".WA":  "GPW",
    ".T":   "TSE",
    ".HK":  "HKEX",
    ".KS":  "KRX",
    ".TW":  "TWSE",
    ".NS":  "NSE",
    ".AX":  "ASX",
    ".SI":  "SGX",
    ".JK":  "IDX",
    ".BK":  "SET",
    ".KL":  "KLSE",
}


def _tradingview_url(ticker: str) -> str:
    base = "https://www.tradingview.com/chart/?symbol="
    for suffix, exchange in _TV_EXCHANGE.items():
        if ticker.endswith(suffix):
            symbol = ticker[: -len(suffix)].replace("-", "")
            return f"{base}{exchange}:{symbol}"
    return f"{base}{ticker}"


def fetch_universe() -> list:
    from src.blacklist import reload_cache
    reload_cache() 

    def fetch_nasdaq_csv(url: str, label: str, sep: str = "|") -> list:
        try:
            resp = requests.get(
                url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15
            )
            df = pd.read_csv(StringIO(resp.text), sep=sep)
            if "Symbol" not in df.columns:
                col = [
                    c for c in df.columns
                    if "symbol" in c.lower() or  "ticker" in c.lower()
                ]
                if not col:
                    print(f"[screener] ⚠️ {label}: colonna Symbol non trovata")
                    return []
                df = df.rename(columns={col[0]: "Symbol"})
            syms = df["Symbol"].dropna().tolist()
            filtered = [
                str(s).strip() for s in syms
                if isinstance(s, str)
                and 1 <= len(s) <= 5
                and "$" not in s
                and "^" not in s
                and "." not in s
                and "~" not in s
                and not str(s).strip().endswith("W")      # warrant
                and not str(s).strip().endswith("R")      # rights
                and not str(s).strip().endswith("U")      # SPAC units
                and "TEST" not in str(s).strip().upper()  # ticker di test
                and "ZZT"  not in str(s).strip().upper()  # ticker fittizi
                and str(s).strip() != "Symbol"
                and not is_blacklisted(str(s).strip())    # blacklist
            ]
            print(
                f"[screener] ✅ {label}: {len(filtered)} titoli "
                f"(filtrati da {len(syms)})"
            )
            return filtered
        except Exception as e:
            print(f"[screener] ⚠️ Errore {label}: {e}")
            return []

    tickers = []
    tickers += fetch_nasdaq_csv(
        "https://www.nasdaqtrader.com/dynamic/symdir/nasdaqlisted.txt",
        "NASDAQ Listed"
    )
    tickers += fetch_nasdaq_csv(
        "https://www.nasdaqtrader.com/dynamic/symdir/otherlisted.txt",
        "NYSE/AMEX/ARCA"
    )
    tickers += fetch_nasdaq_csv(
        "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv",
        "S&P500 GitHub",
        sep=","
    )

    # Universo USA pulito da us_universe.py (S&P 1500 + extra curata)
    from src.us_universe import fetch_us_universe
    us_tickers = fetch_us_universe()

    # Merge: CSV NASDAQ/NYSE sopra + universo US (dedup)
    seen   = set()
    unique = []
    for t in (tickers + us_tickers):
        t = str(t).strip().upper()
        if t and t not in seen and "." not in t:
            seen.add(t)
            unique.append(t)

    print(f"[screener] 📊 Universo totale grezzo: {len(unique)} titoli USA")
    return unique


def prefilter_by_volume(universe: list, min_avg_volume: int = 500_000) -> list:
    """Fallback: usato solo se la cache settimanale non è disponibile."""
    print(f"[screener] 🔍 Pre-filtro volume su {len(universe)} titoli...")

    liquid     = []
    batch_size = 500

    for i in range(0, len(universe), batch_size):
        batch = universe[i:i+batch_size]
        try:
            raw = yf.download(
                batch, period="5d", interval="1d",
                group_by="ticker", progress=False,
                auto_adjust=True, threads=True
            )
            for ticker in batch:
                try:
                    vol = (
                        raw[ticker]["Volume"].dropna()
                        if len(batch) > 1
                        else raw["Volume"].dropna()
                    )
                    if vol.mean() >= min_avg_volume:
                        liquid.append(ticker)
                    else:
                        add_to_blacklist(ticker, reason="volume_basso")
                except Exception:
                    add_to_blacklist(ticker, reason="volume_prefiltro")
                    continue
        except Exception as e:
            print(f"[screener] ⚠️ Pre-filtro errore batch: {e}")
            liquid += batch
        time.sleep(0.5)

    print(f"[screener] ✅ Dopo pre-filtro volume: {len(liquid)} titoli liquidi")
    return liquid


def compute_bull_score(df: pd.DataFrame, sector: str = "general") -> dict:
    if len(df) < 52:
        return None

    close  = df["Close"]
    volume = df["Volume"]

    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    if isinstance(volume, pd.DataFrame):
        volume = volume.iloc[:, 0]

    score     = 0
    reasons   = []
    rsi_val   = 50.0
    pct_today = 0.0
    vol_ratio = 0.0

    thr     = _get_sector_thresholds(sector)
    rsi_ob  = thr.get("rsi_overbought", 70.0)
    rsi_os  = thr.get("rsi_oversold",   30.0)
    vol_thr = thr.get("volume_threshold", 1.5)

    try:
        rsi_series = ta.rsi(close, length=14)
        rsi_val    = float(rsi_series.iloc[-1]) if rsi_series is not None else 50.0
        if rsi_os + 10 <= rsi_val <= rsi_ob - 5:
            score += 20
            reasons.append(f"📊 RSI {rsi_val:.1f} — momentum sano (zona {rsi_os+10:.0f}-{rsi_ob-5:.0f})")
        elif rsi_val < rsi_os + 5:
            score += 12
            reasons.append(f"📊 RSI {rsi_val:.1f} — oversold, possibile rimbalzo")
        elif rsi_val > rsi_ob:
            score -= 5
            reasons.append(f"📊 RSI {rsi_val:.1f} — overbought, attenzione")

        macd_df = ta.macd(close, fast=12, slow=26, signal=9)
        if macd_df is not None and len(macd_df) > 1:
            macd_val  = float(macd_df["MACD_12_26_9"].iloc[-1])
            macd_sig  = float(macd_df["MACDs_12_26_9"].iloc[-1])
            macd_prev = float(macd_df["MACD_12_26_9"].iloc[-2])
            sig_prev  = float(macd_df["MACDs_12_26_9"].iloc[-2])
            if macd_val > macd_sig and macd_prev <= sig_prev:
                score += 20
                reasons.append("📈 MACD crossover rialzista — segnale di acquisto")
            elif macd_val > macd_sig:
                score += 12
                reasons.append("📈 MACD sopra signal line — trend positivo")
            else:
                reasons.append("📉 MACD sotto signal line — trend negativo")

        avg_vol   = float(volume.iloc[-21:-1].mean())
        today_vol = float(volume.iloc[-1])
        vol_ratio = round(today_vol / avg_vol, 2) if avg_vol > 0 else 0.0
        if vol_ratio >= vol_thr * 1.3:
            score += 20
            reasons.append(f"🔥 Volume spike {vol_ratio}x media — forte interesse istituzionale")
        elif vol_ratio >= vol_thr:
            score += 14
            reasons.append(f"📊 Volume {vol_ratio}x media — aumento interesse")
        elif vol_ratio >= vol_thr * 0.65:
            score += 6
            reasons.append(f"📊 Volume nella norma ({vol_ratio}x media)")
        else:
            reasons.append(f"📉 Volume basso ({vol_ratio}x media) — poca liquidità")

        sma20 = float(ta.sma(close, length=20).iloc[-1])
        sma50 = float(ta.sma(close, length=50).iloc[-1])
        price = float(close.iloc[-1])
        if price > sma20 > sma50:
            score += 20
            reasons.append("📈 Prezzo > SMA20 > SMA50 — trend rialzista confermato")
        elif price > sma20:
            score += 12
            reasons.append("📈 Prezzo sopra SMA20 — momentum positivo a breve")
        elif price > sma50:
            score += 6
            reasons.append("📈 Prezzo sopra SMA50 — trend medio positivo")
        else:
            reasons.append("📉 Prezzo sotto SMA20 e SMA50 — trend ribassista")

        pct_today = round(
            (float(close.iloc[-1]) - float(close.iloc[-2]))
            / float(close.iloc[-2]) * 100, 2
        )
        if pct_today >= 2.0:
            score += 10
            reasons.append(f"🚀 Momentum forte: +{pct_today}%")
        elif pct_today >= 0.5:
            score += 6
            reasons.append(f"✅ Momentum positivo: +{pct_today}%")
        elif pct_today >= 0:
            score += 2
        else:
            reasons.append(f"⚠️ In calo oggi: {pct_today}%")

        bb = ta.bbands(close, length=20, std=2)
        if bb is not None and not bb.empty:
            bb_cols   = bb.columns.tolist()
            col_lower = [c for c in bb_cols if "BBL" in c]
            col_upper = [c for c in bb_cols if "BBU" in c]
            if col_lower and col_upper:
                bb_lower = float(bb[col_lower[0]].iloc[-1])
                bb_upper = float(bb[col_upper[0]].iloc[-1])
                bb_pos   = (
                    (price - bb_lower) / (bb_upper - bb_lower)
                    if (bb_upper - bb_lower) > 0 else 0.5
                )
                if 0.3 <= bb_pos <= 0.7:
                    score += 10
                    reasons.append("🎯 Prezzo nella banda centrale BB — zona ideale")
                elif bb_pos < 0.2:
                    score += 8
                    reasons.append("🎯 Vicino banda inferiore BB — potenziale rimbalzo")
                elif bb_pos > 0.9:
                    score += 2
                    reasons.append("⚠️ Vicino banda superiore BB — possibile resistenza")

    except Exception as e:
        print(f"[screener] Errore indicatori: {e}")

    return {
        "score":     max(0, min(100, score)),
        "reasons":   reasons,
        "pct":       pct_today,
        "price":     round(float(close.iloc[-1]), 2),
        "rsi":       round(rsi_val, 1),
        "vol_ratio": vol_ratio,
        "tv_url":    _tradingview_url("__TICKER__"),
    }


def compute_bear_score(df: pd.DataFrame, sector: str = "general") -> dict | None:
    """
    Score bearish / short-selling setups.
    Mirror of compute_bull_score with inverted conditions.
    Returns dict with score, reasons, price, rsi, vol_ratio, tv_url.
    """
    if len(df) < 52:
        return None

    close  = df["Close"]
    volume = df["Volume"]
    if isinstance(close,  pd.DataFrame): close  = close.iloc[:, 0]
    if isinstance(volume, pd.DataFrame): volume = volume.iloc[:, 0]

    score     = 0
    reasons   = []
    rsi_val   = 50.0
    pct_today = 0.0
    vol_ratio = 0.0

    thr     = _get_sector_thresholds(sector)
    rsi_ob  = thr.get("rsi_overbought",  70.0)
    vol_thr = thr.get("volume_threshold", 1.5)

    try:
        # ── RSI overbought → short signal ────────────────────────────
        rsi_series = ta.rsi(close, length=14)
        rsi_val    = float(rsi_series.iloc[-1]) if rsi_series is not None else 50.0
        if rsi_val > rsi_ob + 8:
            score += 20
            reasons.append(f"📊 RSI {rsi_val:.1f} — overbought estremo, inversione probabile")
        elif rsi_val > rsi_ob:
            score += 12
            reasons.append(f"📊 RSI {rsi_val:.1f} — overbought, momentum in esaurimento")
        elif 40 <= rsi_val <= 58:
            score += 6   # RSI neutro in downtrend = continuazione

        # ── MACD bearish crossover ────────────────────────────────────
        macd_df = ta.macd(close, fast=12, slow=26, signal=9)
        if macd_df is not None and len(macd_df) > 1:
            macd_val  = float(macd_df["MACD_12_26_9"].iloc[-1])
            macd_sig  = float(macd_df["MACDs_12_26_9"].iloc[-1])
            macd_prev = float(macd_df["MACD_12_26_9"].iloc[-2])
            sig_prev  = float(macd_df["MACDs_12_26_9"].iloc[-2])
            if macd_val < macd_sig and macd_prev >= sig_prev:
                score += 20
                reasons.append("📉 MACD bearish crossover — segnale di vendita")
            elif macd_val < macd_sig:
                score += 12
                reasons.append("📉 MACD sotto signal — pressione ribassista")

        # ── Volume spike su giornata ribassista ───────────────────────
        avg_vol   = float(volume.iloc[-21:-1].mean())
        today_vol = float(volume.iloc[-1])
        vol_ratio = round(today_vol / avg_vol, 2) if avg_vol > 0 else 0.0
        pct_today = round(
            (float(close.iloc[-1]) - float(close.iloc[-2])) / float(close.iloc[-2]) * 100, 2
        )
        if vol_ratio >= vol_thr * 1.3 and pct_today < -1.5:
            score += 20
            reasons.append(f"🔥 Distribuzione volume {vol_ratio}x su -{abs(pct_today):.1f}% — vendita istituzionale")
        elif vol_ratio >= vol_thr and pct_today < 0:
            score += 14
            reasons.append(f"📊 Volume {vol_ratio}x su chiusura negativa — pressione vendita")

        # ── Prezzo < SMA20 < SMA50 → downtrend ───────────────────────
        sma20 = float(ta.sma(close, length=20).iloc[-1])
        sma50 = float(ta.sma(close, length=50).iloc[-1])
        price = float(close.iloc[-1])
        if price < sma20 < sma50:
            score += 20
            reasons.append("📉 Prezzo < SMA20 < SMA50 — downtrend confermato")
        elif price < sma20:
            score += 12
            reasons.append("📉 Prezzo sotto SMA20 — momentum negativo")

        # ── Momentum giornaliero ribassista ───────────────────────────
        if pct_today <= -2.0:
            score += 10
            reasons.append(f"📉 Momentum ribassista forte: {pct_today}%")
        elif pct_today <= -0.5:
            score += 6

        # ── Bollinger: prezzo vicino banda superiore → short ──────────
        bb = ta.bbands(close, length=20, std=2)
        if bb is not None and not bb.empty:
            col_lower = [c for c in bb.columns if "BBL" in c]
            col_upper = [c for c in bb.columns if "BBU" in c]
            if col_lower and col_upper:
                bb_lower = float(bb[col_lower[0]].iloc[-1])
                bb_upper = float(bb[col_upper[0]].iloc[-1])
                bb_pos   = (
                    (price - bb_lower) / (bb_upper - bb_lower)
                    if (bb_upper - bb_lower) > 0 else 0.5
                )
                if bb_pos > 0.85:
                    score += 10
                    reasons.append("⚠️ Prezzo vicino banda superiore BB — zona short ottimale")
                elif bb_pos < 0.20:
                    score -= 8  # penalizza short vicino alla banda inferiore

    except Exception as e:
        print(f"[screener] Errore bear indicatori: {e}")

    return {
        "score":     max(0, min(100, score)),
        "reasons":   reasons,
        "pct":       pct_today,
        "price":     round(float(close.iloc[-1]), 2),
        "rsi":       round(rsi_val, 1),
        "vol_ratio": vol_ratio,
        "tv_url":    _tradingview_url("__TICKER__"),
    }


def run_screener_short(top_n: int = 20) -> list:
    """
    Short screener: identifica i top 20 titoli da shortare.
    Usa la stessa cache liquidity del long screener.
    """
    try:
        from src.universe_manager import get_tradeable_universe
        universe = get_tradeable_universe()
        print(f"[screener_short] 📋 Universo da cache: {len(universe)} titoli")
    except Exception as e:
        print(f"[screener_short] ⚠️ Cache non disponibile ({e}), fallback...")
        universe = prefilter_by_volume(fetch_universe())

    print(f"[screener_short] 📊 Analisi bear su {len(universe)} titoli...")

    all_data   = {}
    batch_size = 100
    batches    = [universe[i:i+batch_size] for i in range(0, len(universe), batch_size)]

    for idx, batch in enumerate(batches):
        for attempt in range(3):
            try:
                raw = yf.download(
                    batch, period="60d", interval="1d",
                    group_by="ticker", progress=False,
                    auto_adjust=True, threads=True, timeout=30
                )
                for ticker in batch:
                    try:
                        df = (
                            raw[ticker][["Close","Volume"]].dropna()
                            if len(batch) > 1
                            else raw[["Close","Volume"]].dropna()
                        )
                        if len(df) >= 52:
                            all_data[ticker] = df
                    except Exception:
                        continue
                break
            except Exception as e:
                if attempt < 2:
                    time.sleep((attempt + 1) * 5)
        time.sleep(1)

    print(f"[screener_short] Calcolo bear score su {len(all_data)} titoli...")

    results = []
    for ticker, df in all_data.items():
        try:
            score_data = compute_bear_score(df)
            if score_data and score_data["score"] > 20:
                score_data["ticker"] = ticker
                score_data["tv_url"] = _tradingview_url(ticker)
                results.append(score_data)
        except Exception:
            continue

    results.sort(key=lambda x: x["score"], reverse=True)
    print(f"[screener_short] ✅ {len(results)} titoli bearish, top {top_n} selezionati.")
    return results[:top_n]


def run_screener(top_n: int = 20) -> list:
    # Usa la cache settimanale già costruita da universe_manager (evita di
    # riscaricare 5d OHLCV per ~6k ticker ogni mattina e bruciare quota yfinance)
    try:
        from src.universe_manager import get_tradeable_universe
        universe = get_tradeable_universe()
        print(f"[screener] 📋 Universo da cache: {len(universe)} titoli liquidi")
    except Exception as e:
        print(f"[screener] ⚠️ Cache non disponibile ({e}), fallback a prefilter...")
        universe = fetch_universe()
        universe = prefilter_by_volume(universe, min_avg_volume=500_000)

    print(f"[screener] 📊 Analisi tecnica su {len(universe)} titoli liquidi...")

    all_data   = {}
    batch_size = 100
    batches    = [universe[i:i+batch_size] for i in range(0, len(universe), batch_size)]

    for idx, batch in enumerate(batches):
        print(f"[screener] Batch {idx+1}/{len(batches)} ({len(batch)} titoli)...")
        for attempt in range(3):
            try:
                raw = yf.download(
                    batch, period="60d", interval="1d",
                    group_by="ticker", progress=False,
                    auto_adjust=True, threads=True, timeout=30
                )
                for ticker in batch:
                    try:
                        df = (
                            raw[ticker][["Close","Volume"]].dropna()
                            if len(batch) > 1
                            else raw[["Close","Volume"]].dropna()
                        )
                        if len(df) >= 52:
                            all_data[ticker] = df
                        else:
                            add_to_blacklist(ticker, reason="dati_insufficienti")
                    except Exception:
                        add_to_blacklist(ticker, reason="download_fallito")
                        continue
                break
            except Exception as e:
                print(f"[screener] ⚠️ Batch {idx+1} tentativo {attempt+1}/3: {e}")
                if attempt < 2:
                    time.sleep((attempt+1) * 5)
                else:
                    print(f"[screener] ❌ Batch {idx+1} saltato.")
        time.sleep(1)

    print(f"[screener] Calcolo indicatori su {len(all_data)} titoli...")

    results = []
    for ticker, df in all_data.items():
        try:
            score_data = compute_bull_score(df)
            if score_data and score_data["score"] > 20:
                score_data["ticker"] = ticker
                score_data["tv_url"] = _tradingview_url(ticker)
                results.append(score_data)
        except Exception:
            continue

    results.sort(key=lambda x: x["score"], reverse=True)
    print(f"[screener] ✅ {len(results)} titoli bullish, top {top_n} selezionati.")
    return results[:top_n]
