import pandas as pd
import pandas_ta as ta
import numpy as np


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


def compute_deep_analysis(df: pd.DataFrame, ticker: str, sector: str = "general") -> dict | None:
    """
    Analisi tecnica profonda orientata al day/swing trading (1-5 giorni).
    10 indicatori: RSI9 · MACD veloce · ATR · ADX · Volume/OBV ·
                   VWAP · StochRSI · Williams%R · OBV Trend · EMA Ribbon
    Richiede almeno 60 barre di dati giornalieri OHLCV.
    """
    if df is None or len(df) < 60:
        return None


    # Fix MultiIndex yfinance — appiattisce sempre le colonne
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Rimuovi colonne duplicate (yfinance a volte le duplica)
    df = df.loc[:, ~df.columns.duplicated()]

    # Cast esplicito a float su tutte le colonne OHLCV
    for col in ["Close", "Open", "High", "Low", "Volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Close", "High", "Low", "Volume"])

    if len(df) < 60:
        return None


    close  = df["Close"].astype(float)
    high   = df["High"].astype(float)
    low    = df["Low"].astype(float)
    volume = df["Volume"].astype(float)
    price  = float(close.iloc[-1])

    result = {
        "ticker":   ticker,
        "price":    round(price, 2),
        "signals":  [],
        "warnings": [],
        "score":    0,
        "pct":      0.0,
    }

    score = 0

    thr     = _get_sector_thresholds(sector)
    rsi_ob  = thr.get("rsi_overbought",   70.0)
    rsi_os  = thr.get("rsi_oversold",     30.0)
    vol_thr = thr.get("volume_threshold",  1.5)
    min_adx = thr.get("min_adx",          20.0)

    # ── 1. RSI 9 + Divergenza bullish/bearish ─────────────────────────
    rsi = ta.rsi(close, length=9)
    rsi_val = float(rsi.dropna().iloc[-1]) if rsi is not None and len(rsi.dropna()) > 0 else 50.0
    result["rsi"] = round(rsi_val, 1)

    # Divergenza: confronto ultimi 10 bar
    rsi_clean = rsi.dropna()
    if len(rsi_clean) >= 10:
        price_lower    = float(close.iloc[-1]) < float(close.iloc[-10])
        rsi_higher     = float(rsi_clean.iloc[-1]) > float(rsi_clean.iloc[-10])
        price_higher   = float(close.iloc[-1]) > float(close.iloc[-10])
        rsi_lower      = float(rsi_clean.iloc[-1]) < float(rsi_clean.iloc[-10])

        if price_lower and rsi_higher:
            score += 18
            result["signals"].append("🔄 <b>Divergenza RSI Bullish</b> — inversione imminente ad alta probabilità")
        elif price_higher and rsi_lower:
            score -= 12
            result["warnings"].append("🔄 Divergenza RSI Bearish — momentum in esaurimento, risk alto")
        elif rsi_os + 10 <= rsi_val <= rsi_ob - 5:
            score += 8
            result["signals"].append(f"📊 RSI <code>{rsi_val:.1f}</code> — zona momentum sano per swing")
        elif rsi_val < rsi_os - 5:
            score += 12
            result["signals"].append(f"📊 RSI <code>{rsi_val:.1f}</code> — oversold estremo, rimbalzo tecnico probabile")
        elif rsi_val > rsi_ob + 10:
            score -= 8
            result["warnings"].append(f"📊 RSI <code>{rsi_val:.1f}</code> — overbought esteso, non inseguire")

    # ── 2. MACD 5/13/1 (versione veloce per swing) ───────────────────
    macd_df = ta.macd(close, fast=5, slow=13, signal=1)
    if macd_df is not None and len(macd_df.dropna()) >= 3:
        cols      = macd_df.columns.tolist()
        macd_col  = [c for c in cols if "MACD_" in c and "h" not in c.lower() and "s" not in c.lower()]
        sig_col   = [c for c in cols if "MACDs" in c]
        hist_col  = [c for c in cols if "MACDh" in c]

        if macd_col and sig_col and hist_col:
            macd_val  = float(macd_df[macd_col[0]].dropna().iloc[-1])
            macd_sig  = float(macd_df[sig_col[0]].dropna().iloc[-1])
            hist_now  = float(macd_df[hist_col[0]].dropna().iloc[-1])
            hist_prev = float(macd_df[hist_col[0]].dropna().iloc[-2])
            hist_2    = float(macd_df[hist_col[0]].dropna().iloc[-3])
            result["macd_hist"] = round(hist_now, 4)

            crossover_up   = macd_val > macd_sig and float(macd_df[macd_col[0]].dropna().iloc[-2]) <= float(macd_df[sig_col[0]].dropna().iloc[-2])
            hist_accel     = hist_now > hist_prev > hist_2 and hist_now > 0
            hist_weakening = hist_now < hist_prev and hist_now > 0

            if crossover_up:
                score += 20
                result["signals"].append("📈 <b>MACD 5/13 Crossover</b> — segnale di acquisto swing attivo")
            elif hist_accel:
                score += 12
                result["signals"].append("📈 Istogramma MACD in accelerazione — momentum in crescita")
            elif macd_val > macd_sig:
                score += 6
                result["signals"].append("📈 MACD sopra signal — bias rialzista a breve")
            if hist_weakening:
                result["warnings"].append("⚠️ Istogramma MACD in calo — valuta uscita posizione")

    # ── 3. Stochastic RSI (14, 3, 3) — Larry Connors ─────────────────
    stoch_rsi = ta.stochrsi(close, length=14, rsi_length=14, k=3, d=3)
    if stoch_rsi is not None and len(stoch_rsi.dropna()) > 0:
        k_cols = [c for c in stoch_rsi.columns if "STOCHRSIk" in c]
        d_cols = [c for c in stoch_rsi.columns if "STOCHRSId" in c]
        if k_cols and d_cols:
            k_now  = float(stoch_rsi[k_cols[0]].dropna().iloc[-1])
            d_now  = float(stoch_rsi[d_cols[0]].dropna().iloc[-1])
            k_prev = float(stoch_rsi[k_cols[0]].dropna().iloc[-2])
            d_prev = float(stoch_rsi[d_cols[0]].dropna().iloc[-2])
            result["stoch_rsi_k"] = round(k_now, 1)
            result["stoch_rsi_d"] = round(d_now, 1)

            cross_up   = k_now > d_now and k_prev <= d_prev
            oversold   = k_now < 20 and d_now < 20
            overbought = k_now > 80 and d_now > 80

            if cross_up and oversold:
                score += 18
                result["signals"].append(f"⚡ <b>StochRSI Crossover in Oversold</b> — setup swing ad alta probabilità (Connors)")
            elif cross_up:
                score += 10
                result["signals"].append(f"⚡ StochRSI K/D cross — momentum positivo a breve")
            elif overbought:
                score -= 6
                result["warnings"].append(f"⚡ StochRSI overbought (<code>{k_now:.0f}</code>) — attendi pullback")

    # ── 4. Williams %R 14 — Larry Williams ───────────────────────────
    willr = ta.willr(high, low, close, length=14)
    if willr is not None and len(willr.dropna()) > 0:
        wr_val = float(willr.dropna().iloc[-1])
        wr_prev = float(willr.dropna().iloc[-2])
        result["williams_r"] = round(wr_val, 1)

        if wr_val > -20:
            score -= 5
            result["warnings"].append(f"📉 Williams %R <code>{wr_val:.1f}</code> — overbought, rischio inversione")
        elif wr_val < -80 and wr_val > wr_prev:
            score += 15
            result["signals"].append(f"📈 <b>Williams %R <code>{wr_val:.1f}</code></b> — oversold + inversione, entry timing preciso")
        elif wr_val < -80:
            score += 8
            result["signals"].append(f"📈 Williams %R <code>{wr_val:.1f}</code> — zona oversold, attendere conferma")

    # ── 5. OBV Trend — Joe Granville ──────────────────────────────────
    obv = ta.obv(close, volume)
    if obv is not None and len(obv.dropna()) >= 10:
        obv_now   = float(obv.dropna().iloc[-1])
        obv_5ago  = float(obv.dropna().iloc[-5])
        obv_10ago = float(obv.dropna().iloc[-10])
        price_5ago = float(close.iloc[-5])

        obv_rising   = obv_now > obv_5ago > obv_10ago
        obv_falling  = obv_now < obv_5ago < obv_10ago
        # Divergenza OBV leading: OBV sale ma prezzo fermo = accumulo
        silent_accum = obv_rising and price <= price_5ago * 1.005

        if silent_accum:
            score += 15
            result["signals"].append("🔍 <b>Accumulo silenzioso (OBV)</b> — volume in entrata senza movimento prezzo, Granville setup")
        elif obv_rising:
            score += 8
            result["signals"].append("📊 OBV in salita — flusso volume supporta il rialzo")
        elif obv_falling:
            score -= 8
            result["warnings"].append("📊 OBV in calo — distribuzione in corso, pressure ribassista")

    # ── 6. VWAP approssimato (daily, ultimi 20 giorni) ────────────────
    # Nota: VWAP reale è intraday. Su dati daily usiamo il VWAP rolling
    # come proxy del "fair value" istituzionale degli ultimi 20 giorni
    typical_price = (high + low + close) / 3
    vwap_20 = float((typical_price * volume).rolling(20).sum().iloc[-1] /
                     volume.rolling(20).sum().iloc[-1])
    result["vwap"] = round(vwap_20, 2)
    vwap_pct = round((price - vwap_20) / vwap_20 * 100, 2)
    result["vwap_pct"] = vwap_pct

    if price > vwap_20 * 1.01:
        score += 10
        result["signals"].append(f"💎 Prezzo sopra VWAP20 <code>(+{vwap_pct}%)</code> — buyer in controllo")
    elif price < vwap_20 * 0.99:
        score -= 5
        result["warnings"].append(f"💎 Prezzo sotto VWAP20 <code>({vwap_pct}%)</code> — seller dominano")
    else:
        result["signals"].append(f"💎 Prezzo vicino al VWAP20 — zona equilibrio, attendere direzionalità")

    # ── 7. ATR 14 — Volatilità e sizing ───────────────────────────────
    atr = ta.atr(high, low, close, length=14)
    if atr is not None and len(atr.dropna()) > 0:
        atr_val   = float(atr.dropna().iloc[-1])
        result["atr"] = round(atr_val, 2)
        move_today = abs(float(close.iloc[-1]) - float(close.iloc[-2]))
        move_sig   = round(move_today / atr_val, 2) if atr_val > 0 else 0
        result["atr_move"] = move_sig

        if move_sig >= 1.5:
            score += 8
            result["signals"].append(f"💥 Movimento <code>{move_sig}x ATR</code> — candela significativa, non rumore")
        elif move_sig < 0.3:
            result["warnings"].append(f"😴 Movimento <code>{move_sig}x ATR</code> — compressione, possibile esplosione imminente")

        # ATR expansion ratio: ATR_now vs ATR_avg_last_5 → >1.4 = esplosione, <0.65 = compressione
        if len(atr.dropna()) >= 8:
            atr_base = float(atr.dropna().iloc[-7:-2].mean())
            atr_expansion = round(atr_val / atr_base, 2) if atr_base > 0 else 1.0
            result["atr_expansion"] = atr_expansion
            if atr_expansion >= 1.5:
                score += 6
                result["signals"].append(f"💥 ATR Expansion <code>{atr_expansion:.1f}x</code> — volatilità in esplosione, follow-through probabile")
            elif atr_expansion <= 0.65:
                result["signals"].append(f"🔔 ATR Contraction <code>{atr_expansion:.1f}x</code> — compressione pre-breakout")

    # ── 8. ADX 14 — Forza del trend (Wilder) ──────────────────────────
    adx_df = ta.adx(high, low, close, length=14)
    if adx_df is not None and len(adx_df.dropna()) > 0:
        adx_cols = [c for c in adx_df.columns if c.startswith("ADX")]
        dmp_cols = [c for c in adx_df.columns if "DMP" in c]
        dmn_cols = [c for c in adx_df.columns if "DMN" in c]
        if adx_cols:
            adx_val = float(adx_df[adx_cols[0]].dropna().iloc[-1])
            result["adx"] = round(adx_val, 1)

            dmp = float(adx_df[dmp_cols[0]].dropna().iloc[-1]) if dmp_cols else 0
            dmn = float(adx_df[dmn_cols[0]].dropna().iloc[-1]) if dmn_cols else 0
            result["dmp_dmn"] = f"+DI {round(dmp,1)} / -DI {round(dmn,1)}"

            if adx_val >= min_adx + 5 and dmp > dmn:
                score += 12
                result["signals"].append(f"💪 ADX <code>{adx_val:.1f}</code> — trend forte, +DI domina: cavalca l'onda")
            elif adx_val >= min_adx:
                score += 6
                result["signals"].append(f"📊 ADX <code>{adx_val:.1f}</code> — trend in sviluppo")
            else:
                result["warnings"].append(f"😴 ADX <code>{adx_val:.1f}</code> — mercato laterale, indicatori trend inaffidabili per ora")

    # ── 9. EMA Ribbon 8/21/55 — Mark Minervini ────────────────────────
    ema8  = ta.ema(close, length=8)
    ema21 = ta.ema(close, length=21)
    ema55 = ta.ema(close, length=55)

    if ema8 is not None and ema21 is not None and ema55 is not None:
        e8  = float(ema8.dropna().iloc[-1])
        e21 = float(ema21.dropna().iloc[-1])
        e55 = float(ema55.dropna().iloc[-1])
        e8_prev = float(ema8.dropna().iloc[-2])
        result["ema8"]  = round(e8, 2)
        result["ema21"] = round(e21, 2)
        result["ema55"] = round(e55, 2)

        ribbon_aligned = e8 > e21 > e55
        price_on_ema8  = abs(price - e8) / e8 < 0.015  # entro 1.5% da EMA8
        ema8_rising    = e8 > e8_prev

        if ribbon_aligned and price_on_ema8 and ema8_rising:
            score += 18
            result["signals"].append("🎯 <b>EMA Ribbon allineato + prezzo su EMA8</b> — setup Minervini ideale per swing entry")
        elif ribbon_aligned:
            score += 10
            result["signals"].append("📈 EMA 8 > 21 > 55 — struttura trending allineata")
        elif e8 < e21 < e55:
            score -= 10
            result["warnings"].append("📉 EMA ribbon inverso — struttura ribassista, evitare long")

    # ── 10. Volume confermato + Pct oggi ──────────────────────────────
    avg_vol_20 = float(volume.iloc[-21:-1].mean())
    today_vol  = float(volume.iloc[-1])
    vol_ratio  = round(today_vol / avg_vol_20, 2) if avg_vol_20 > 0 else 0
    vol_ratio  = min(vol_ratio, 20.0)
    result["vol_ratio"] = vol_ratio

    pct_today = round((float(close.iloc[-1]) - float(close.iloc[-2])) / float(close.iloc[-2]) * 100, 2)
    result["pct"] = pct_today

    if pct_today > 1.5 and vol_ratio >= vol_thr:
        score += 15
        result["signals"].append(f"🔥 <b>Breakout confermato da volume</b> <code>{vol_ratio}x</code> — Wyckoff valido")
    elif pct_today > 1.0 and vol_ratio < vol_thr * 0.5:
        result["warnings"].append(f"⚠️ Rialzo <code>+{pct_today}%</code> senza volume — possibile falso breakout")

    # ── Gap apertura + classificazione tipo ───────────────────────────
    gap_open_pct = 0.0
    gap_type     = "none"
    if "Open" in df.columns and len(df) >= 2:
        try:
            open_today = float(df["Open"].iloc[-1])
            prev_close = float(close.iloc[-2])
            if prev_close > 0:
                gap_open_pct = round((open_today - prev_close) / prev_close * 100, 2)

            # Classifica il tipo di gap (importante per short/long decisione)
            if abs(gap_open_pct) >= 1.5:
                high_52w     = float(high.rolling(min(252, len(high))).max().iloc[-1])
                pct_from_52w = (price - high_52w) / high_52w * 100 if high_52w > 0 else 0
                vol_20_avg   = float(volume.iloc[-21:-1].mean())
                vol_today    = float(volume.iloc[-1])
                vol_r_gap    = vol_today / vol_20_avg if vol_20_avg > 0 else 1.0

                if vol_r_gap >= 1.5 and pct_from_52w < -8:
                    gap_type = "breakaway"   # da base, volume alto → 65% continuazione
                elif pct_from_52w > -4 and vol_r_gap < 1.3:
                    gap_type = "exhaustion"  # vicino ai massimi, volume basso → 75% si chiude
                else:
                    gap_type = "continuation"  # in trend, 55% continuazione
            elif abs(gap_open_pct) >= 0.3:
                gap_type = "common"  # gap piccolo → 85% si chiude

            # Scoring gap per long
            if gap_open_pct > 0:
                if gap_type == "breakaway":
                    score += 15
                    result["signals"].append(
                        f"🚀 <b>Gap Breakaway +{gap_open_pct:.1f}%</b> vol={vol_ratio:.1f}x — 65% continuazione rialzista"
                    )
                elif gap_type == "exhaustion":
                    score -= 10
                    result["warnings"].append(
                        f"⚠️ Gap Exhaustion +{gap_open_pct:.1f}% vicino ai massimi — 75% probabilità chiusura gap: attenzione long"
                    )
                elif gap_type == "continuation":
                    score += 8
                    result["signals"].append(
                        f"📈 Gap Continuation +{gap_open_pct:.1f}% — trend in atto, 55% continuazione"
                    )
        except Exception:
            pass
    result["gap_open_pct"] = gap_open_pct
    result["gap_type"]     = gap_type

    # ── 11. TTM Squeeze — Carter/LazyBear ─────────────────────────────
    # Bollinger Bands (20,2) inside Keltner Channels (20,1.5) → squeeze ON
    # When BB expands outside KC → energy release → breakout
    try:
        bb_sq  = ta.bbands(close, length=20, std=2.0)
        kc_sq  = ta.kc(high, low, close, length=20, scalar=1.5)
        if bb_sq is not None and kc_sq is not None and len(bb_sq.dropna()) >= 5:
            bbu_col = [c for c in bb_sq.columns if "BBU" in c][0]
            bbl_col = [c for c in bb_sq.columns if "BBL" in c][0]
            kcu_col = [c for c in kc_sq.columns if "KCU" in c][0]
            kcl_col = [c for c in kc_sq.columns if "KCL" in c][0]

            bbu_now   = float(bb_sq[bbu_col].dropna().iloc[-1])
            bbl_now   = float(bb_sq[bbl_col].dropna().iloc[-1])
            kcu_now   = float(kc_sq[kcu_col].dropna().iloc[-1])
            kcl_now   = float(kc_sq[kcl_col].dropna().iloc[-1])
            bbl_prev3 = float(bb_sq[bbl_col].dropna().iloc[-4])
            kcl_prev3 = float(kc_sq[kcl_col].dropna().iloc[-4])

            squeeze_on       = bbl_now >= kcl_now and bbu_now <= kcu_now
            squeeze_was_on   = bbl_prev3 >= kcl_prev3
            squeeze_released = not squeeze_on and squeeze_was_on

            # LazyBear momentum: close - avg(midrange_20, sma20)
            hh20     = high.rolling(20).max()
            ll20     = low.rolling(20).min()
            sma20_sq = close.rolling(20).mean()
            ttm_mom  = close - ((hh20 + ll20) / 2 + sma20_sq) / 2
            mom_now  = float(ttm_mom.dropna().iloc[-1])
            mom_prev = float(ttm_mom.dropna().iloc[-2])

            result["ttm_squeeze_on"] = squeeze_on
            result["ttm_momentum"]   = round(mom_now, 4)
            result["ttm_mom_rising"] = bool(mom_now > mom_prev)

            if squeeze_released and mom_now > 0 and mom_now > mom_prev:
                score += 22
                result["signals"].append(
                    f"💥 <b>TTM SQUEEZE RELEASE Bullish</b> — energia compressa rilasciata "
                    f"<code>(mom={mom_now:.3f}↑)</code> — breakout ad alta probabilità (Carter/LazyBear)"
                )
            elif squeeze_on:
                result["signals"].append(
                    "🔔 <b>TTM Squeeze ON</b> — compressione attiva (BB dentro KC), "
                    "breakout imminente: monitora la direzione del rilascio"
                )
            elif squeeze_released and mom_now < 0 and mom_now < mom_prev:
                result["warnings"].append(
                    f"📉 TTM Squeeze Release <b>Bearish</b> <code>(mom={mom_now:.3f}↓)</code> — pressione ribassista"
                )
                result["ttm_bear_squeeze"] = True
    except Exception:
        pass

    # ── 14. IBD RS Formula — O'Neil/Minervini (interna, no benchmark) ─
    # Weighted performance: 40% last 3mo + 20% 6mo + 20% 9mo + 20% 12mo
    # RS > 80: outperformer (stock vincente pre-breakout aveva media 87)
    try:
        def _perf(n):
            return (float(close.iloc[-1]) / float(close.iloc[-n]) - 1) * 100 if len(close) > n else 0.0
        p3  = _perf(63)
        p6  = _perf(126)
        p9  = _perf(189)
        p12 = _perf(252) if len(close) >= 252 else p9
        rs_raw = round(p3 * 0.40 + p6 * 0.20 + p9 * 0.20 + p12 * 0.20, 1)
        result["rs_raw"]     = rs_raw
        result["rs_periods"] = {"3mo": round(p3,1), "6mo": round(p6,1), "9mo": round(p9,1), "12mo": round(p12,1)}

        if rs_raw >= 25:
            score += 12
            result["signals"].append(f"⭐ <b>RS Score {rs_raw:.0f}%</b> — strong outperformer (O'Neil: media vincitori = +87%)")
        elif rs_raw >= 10:
            score += 6
            result["signals"].append(f"📊 RS Score {rs_raw:.0f}% — momentum superiore alla media")
        elif rs_raw <= -20:
            result["warnings"].append(f"📉 RS Score {rs_raw:.0f}% — underperformer cronico, evitare long")
    except Exception:
        pass

    # ── Score 1-day: pesa momentum + volume, penalizza segnali lenti ─
    # Parte dallo score base e ribilancia i contributi.
    score_1d = score

    # Volume spike oggi + gap positivo = segnale 1d molto forte
    if gap_open_pct > 1.0 and vol_ratio >= vol_thr:
        score_1d = min(100, score_1d + 8)

    # Volume spike senza gap (accumulo silenzioso intraday)
    if vol_ratio >= vol_thr * 1.5 and gap_open_pct <= 0.3:
        score_1d = min(100, score_1d + 4)

    # Penalizza se EMA ribbon non allineato (trend lento, meno utile per 1g)
    if result.get("ema8") and result.get("ema21") and result.get("ema55"):
        e8, e21, e55 = result["ema8"], result["ema21"], result["ema55"]
        if not (e8 > e21 > e55):
            score_1d = max(0, score_1d - 5)

    result["score_1d"] = max(0, min(100, score_1d))

    # ── Setup operativo per swing 1-5 giorni ──────────────────────────
    atr_val = result.get("atr", price * 0.02)
    sl      = round(price - 1.5 * atr_val, 2)   # SL più stretto per swing
    tp1     = round(price + 1.5 * atr_val, 2)   # TP1: RR 1:1
    tp2     = round(price + 3.0 * atr_val, 2)   # TP2: RR 1:2
    tp3     = round(price + 4.5 * atr_val, 2)   # TP3: RR 1:3 (se trend forte)
    rr      = round((tp1 - price) / (price - sl), 2) if price > sl else 0

    result["setup"] = {
        "entry": price,
        "sl":    sl,
        "tp1":   tp1,
        "tp2":   tp2,
        "tp3":   tp3,
        "rr":    rr,
        "horizon": "1 giorno" if score_1d >= 65 else "1–3 giorni",
    }

    result["score"] = max(0, min(100, score))

    # ── Bear Score (usato per short picks) ───────────────────────────────────
    # Logica inversa: segnala setup ribassisti per short selling
    bear_score   = 0
    bear_signals = []

    # 1. EMA ribbon inverso = downtrend strutturale (segnale più forte per short)
    e8_v  = result.get("ema8")
    e21_v = result.get("ema21")
    e55_v = result.get("ema55")
    if e8_v and e21_v and e55_v:
        if e8_v < e21_v < e55_v:
            bear_score += 20
            bear_signals.append("📉 <b>EMA Ribbon inverso</b> 8<21<55 — Stage 4 Weinstein, downtrend strutturale")
        if price < e8_v:
            bear_score += 8
            bear_signals.append("📉 Prezzo sotto EMA8 — pressione vendita immediata")

    # 2. RSI overbought o divergenza bearish
    rsi_v = result.get("rsi", 50)
    if rsi_v > 75:
        bear_score += 18
        bear_signals.append(f"⚠️ RSI <code>{rsi_v:.1f}</code> — overbought estremo, inversione probabile")
    elif rsi_v > 68:
        bear_score += 10
        bear_signals.append(f"⚠️ RSI <code>{rsi_v:.1f}</code> — zona overbought")

    # 3. MACD bearish (reusa valori già calcolati)
    mh = result.get("macd_hist")
    if mh is not None and mh < 0:
        bear_score += 14
        bear_signals.append("📉 MACD Histogram negativo — pressione ribassista in corso")

    # 4. Prezzo sotto VWAP20
    vwap_p = result.get("vwap_pct", 0)
    if vwap_p is not None and vwap_p < -2:
        bear_score += 12
        bear_signals.append(f"💎 Prezzo sotto VWAP20 <code>({vwap_p:.1f}%)</code> — seller in controllo")

    # 5. OBV in calo = distribuzione
    # (già rilevato nella sezione OBV sopra — se warnings contiene "OBV" e "distribuzione")
    if any("OBV" in w and "distribuzione" in w for w in result.get("warnings", [])):
        bear_score += 12
        bear_signals.append("📊 OBV in calo — distribuzione istituzionale in corso")

    # 6. Volume spike su giornata ribassista = vendita aggressiva
    pct_v     = result.get("pct", 0)
    vol_r_v   = result.get("vol_ratio", 1.0)
    vol_thr_v = 1.5
    if pct_v < -1.5 and vol_r_v >= vol_thr_v:
        bear_score += 18
        bear_signals.append(f"🔥 <b>Distribuzione Volume</b> {vol_r_v:.1f}x su -{abs(pct_v):.1f}% — vendita istituzionale confermata")
    elif pct_v < -0.8 and vol_r_v >= vol_thr_v:
        bear_score += 10
        bear_signals.append(f"📉 Volume {vol_r_v:.1f}x su giornata negativa — pressione ribassista")

    # 7. TTM Squeeze bearish release
    if result.get("ttm_bear_squeeze"):
        bear_score += 22
        bear_signals.append("💥 <b>TTM Squeeze Release Bearish</b> — energia compressa rilasciata verso il basso, short ad alta probabilità")

    # 8. Gap Exhaustion (gap su vicino a massimi = short opportunity)
    if result.get("gap_type") == "exhaustion" and result.get("gap_open_pct", 0) > 0:
        bear_score += 12
        bear_signals.append(f"⚠️ Gap Exhaustion verso massimi — 75% probabilità di chiusura gap: short su rimbalzo")

    # 9. ATR expansion su trend ribassista = accelerazione ribasso
    atr_exp = result.get("atr_expansion", 1.0)
    if atr_exp >= 1.5 and pct_v < -1.0:
        bear_score += 8
        bear_signals.append(f"💥 ATR Expansion {atr_exp:.1f}x su giornata negativa — momentum ribassista accelera")

    # Short setup operativo
    atr_v_val = result.get("atr", price * 0.02)
    sl_short  = round(price + 1.5 * atr_v_val, 2)   # stop SOPRA il prezzo (copre short)
    tp1_short = round(price - 1.5 * atr_v_val, 2)   # target 1 sotto
    tp2_short = round(price - 3.0 * atr_v_val, 2)   # target 2 sotto

    result["bear_score"]   = max(0, min(100, bear_score))
    result["bear_signals"] = bear_signals
    result["short_setup"]  = {
        "entry": price,
        "sl":    sl_short,
        "tp1":   tp1_short,
        "tp2":   tp2_short,
        "rr":    round((price - tp1_short) / (sl_short - price), 2) if sl_short > price else 0,
        "horizon": "1-3 giorni",
    }

    return result
