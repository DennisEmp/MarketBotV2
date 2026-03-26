# ─────────────────────────────────────────────────────────────────────────────
# src/murphy_ranking.py — Murphy Ranking Engine
# John J. Murphy: "Technical Analysis of the Financial Markets"
# Chapters applied: 3, 4, 5, 6, 7, 8, 9, 10, 12, 19
# ─────────────────────────────────────────────────────────────────────────────
#
# Public API:
#   rank_tickers_by_murphy(price_data, top_n=20) -> list[dict]
#
# price_data: dict { ticker: pd.DataFrame }
#   Each DataFrame must have columns: Open, High, Low, Close, Volume
#   Minimum 50 daily bars (200+ recommended for full scoring)
#
# Output (top_n dicts, sorted by murphy_score descending):
#   {
#     "ticker":       str,
#     "murphy_score": float (0-100),
#     "trend":        str,   # strong_uptrend / uptrend / sideways / downtrend
#     "pattern":      str,   # detected pattern name or "none"
#     "entry_zone":   [float, float],
#     "stop_loss":    float,
#     "target":       float,
#     "confidence":   str,   # high / medium / low
#     "rationale":    list[str],
#     "_scores":      dict,  # per-component breakdown (internal)
#     "_meta":        dict,  # rsi, vol_ratio, price (internal)
#   }
# ─────────────────────────────────────────────────────────────────────────────

import logging
import numpy as np
import pandas as pd
import pandas_ta as ta
from typing import Optional

logger = logging.getLogger(__name__)

# ── Murphy Score weights (Ch. 19: trend → pattern → volume → oscillators → candles) ──
# Each constant is the MAX POSITIVE contribution from that signal.

# Ch. 3-4, 8, 9 — Trend (highest priority)
_W_PRIMARY_UPTREND    = 20   # price > 200 SMA and SMA rising
_W_SECONDARY_UPTREND  = 10   # price > 50 SMA and SMA rising
_W_HH_HL_STRUCTURE    = 10   # higher highs + higher lows (Dow Theory)

# Ch. 5-6 — Patterns
_W_BULL_CONTINUATION  = 15   # ascending triangle, bull flag, rectangle BO
_W_BULL_REVERSAL      = 15   # inverse H&S, double bottom

# Ch. 7 — Volume
_W_VOLUME_BREAKOUT    = 10   # breakout on >= 1.5x average volume

# Ch. 10 — Oscillators
_W_RSI_HEALTHY        = 10   # RSI 40-60, turning up after pullback in uptrend
_W_MACD_BULLISH       =  8   # MACD crossover / histogram expanding bullish

# Ch. 12 — Candlesticks (extra confirmation only at key levels)
_W_CANDLE_BULLISH     =  5   # hammer / engulfing / morning star at support

# Penalties
_P_BEARISH_DIVERGENCE  = -15  # Ch. 10: RSI bearish divergence on new high
_P_TOPPING_PATTERN     = -20  # Ch. 5: H&S or double top completed
_P_PARABOLIC_OVERBOUGHT = -10 # Ch. 10: RSI > 75 with extended parabolic move


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def _clean(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Normalize MultiIndex columns, cast OHLCV to float, drop NaN rows."""
    if df is None or len(df) < 50:
        return None
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.loc[:, ~df.columns.duplicated()]
    for col in ("Open", "High", "Low", "Close", "Volume"):
        if col not in df.columns:
            return None
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    return df if len(df) >= 50 else None


def _pivot_highs(arr: np.ndarray, window: int = 5) -> list:
    """Return indices of swing highs (local maxima) with given window."""
    return [
        i for i in range(window, len(arr) - window)
        if arr[i] == arr[i - window: i + window + 1].max()
    ]


def _pivot_lows(arr: np.ndarray, window: int = 5) -> list:
    """Return indices of swing lows (local minima) with given window."""
    return [
        i for i in range(window, len(arr) - window)
        if arr[i] == arr[i - window: i + window + 1].min()
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Component 1 — Trend (Ch. 3, 4, 8, 9)
# ─────────────────────────────────────────────────────────────────────────────

def _score_trend(df: pd.DataFrame) -> tuple[float, str, list]:
    """
    Ch. 3-4: Dow Theory — trend identified by sequence of HH/HL (or LH/LL).
    Ch. 8:  Long-term chart — 200 SMA approximates primary trend.
    Ch. 9:  Moving averages — 50 SMA secondary trend; golden cross context.

    Scoring:
        +20  primary uptrend  : price > 200 SMA AND SMA rising
        +12  price > 200 SMA, SMA flat/uncertain
        +10  secondary uptrend: price > 50 SMA AND SMA rising
        +10  HH + HL structure (Dow Theory)
        -5   price below 200 SMA (no primary uptrend)

    Returns: (score, trend_label, rationale_lines)
    """
    score     = 0.0
    rationale = []
    close     = df["Close"].astype(float)
    high_arr  = df["High"].astype(float).values
    low_arr   = df["Low"].astype(float).values
    price     = float(close.iloc[-1])
    n         = len(close)

    # ── Ch. 9: 200 SMA — primary trend (Ch. 8 long-term view) ────────
    sma200 = close.rolling(200).mean()
    if n >= 200 and not np.isnan(float(sma200.iloc[-1])):
        s200 = float(sma200.iloc[-1])
        # "Rising" = today's value higher than 10 bars ago
        s200_10 = float(sma200.iloc[-11]) if n >= 211 and not np.isnan(float(sma200.iloc[-11])) else s200
        sma200_rising = s200 > s200_10

        if price > s200 and sma200_rising:
            score += _W_PRIMARY_UPTREND
            rationale.append(
                f"Price ${price:.2f} above 200 SMA ${s200:.2f} (rising) — "
                f"primary uptrend in force (Ch. 4 & 9)"
            )
        elif price > s200:
            score += _W_PRIMARY_UPTREND * 0.6
            rationale.append(
                f"Price above 200 SMA ${s200:.2f} (flat/cautious) — "
                f"primary trend bullish but weakening (Ch. 4 & 9)"
            )
        else:
            score -= 5
            rationale.append(
                f"Price below 200 SMA ${s200:.2f} — no primary uptrend (Ch. 4 & 9)"
            )

    # ── Ch. 9: 50 SMA — secondary trend ──────────────────────────────
    sma50 = close.rolling(50).mean()
    if not np.isnan(float(sma50.iloc[-1])):
        s50      = float(sma50.iloc[-1])
        s50_10   = float(sma50.dropna().iloc[-10]) if len(sma50.dropna()) >= 11 else s50
        sma50_rising = s50 > s50_10

        if price > s50 and sma50_rising:
            score += _W_SECONDARY_UPTREND
            rationale.append(
                f"Price above 50 SMA ${s50:.2f} (rising) — "
                f"secondary uptrend confirmed (Ch. 9)"
            )
        elif price < s50:
            score -= 3

    # ── Ch. 3: HH + HL — Dow Theory trend definition ─────────────────
    # Use last 25 bars to detect structure
    lookback = min(n, 30)
    h_slice  = high_arr[-lookback:]
    l_slice  = low_arr[-lookback:]
    ph = _pivot_highs(h_slice, window=3)
    pl = _pivot_lows(l_slice,  window=3)

    if len(ph) >= 2 and len(pl) >= 2:
        hh = all(
            h_slice[ph[i + 1]] > h_slice[ph[i]]
            for i in range(len(ph) - 1)
        )
        hl = all(
            l_slice[pl[i + 1]] > l_slice[pl[i]]
            for i in range(len(pl) - 1)
        )
        if hh and hl:
            score += _W_HH_HL_STRUCTURE
            rationale.append(
                "Higher highs + higher lows confirmed in recent bars — "
                "textbook uptrend structure (Ch. 3)"
            )
        elif hh:
            score += _W_HH_HL_STRUCTURE * 0.4
            rationale.append("Higher highs present, lows mixed — partial bullish structure (Ch. 3)")

    # ── Trend label ───────────────────────────────────────────────────
    if score >= _W_PRIMARY_UPTREND + _W_SECONDARY_UPTREND + _W_HH_HL_STRUCTURE * 0.8:
        trend = "strong_uptrend"
    elif score >= _W_PRIMARY_UPTREND:
        trend = "uptrend"
    elif score >= 5:
        trend = "sideways"
    elif score >= -2:
        trend = "downtrend"
    else:
        trend = "strong_downtrend"

    return score, trend, rationale


# ─────────────────────────────────────────────────────────────────────────────
# Component 2 — Patterns (Ch. 5, 6)
# ─────────────────────────────────────────────────────────────────────────────

def _score_patterns(df: pd.DataFrame) -> tuple[float, str, list]:
    """
    Ch. 5: Reversal patterns — Double Bottom, Inverse H&S.
    Ch. 6: Continuation patterns — Ascending Triangle, Bull Flag, Rectangle.

    Logic: all detections operate on the last 60 bars.
    Bullish patterns add positive scores; topping patterns apply penalties.

    Returns: (score, best_pattern_name, rationale_lines)
    """
    score     = 0.0
    rationale = []
    best_pat  = "none"

    high_arr  = df["High"].astype(float).values
    low_arr   = df["Low"].astype(float).values
    close_arr = df["Close"].astype(float).values
    n         = len(close_arr)
    price     = close_arr[-1]

    # Limit detection to last 60 bars for performance + relevance
    w = min(n, 60)
    h = high_arr[-w:]
    l = low_arr[-w:]
    c = close_arr[-w:]

    ph = _pivot_highs(h, window=5)
    pl = _pivot_lows(l,  window=5)

    # ── Ch. 5: Double Bottom ──────────────────────────────────────────
    if len(pl) >= 2:
        i1, i2 = pl[-2], pl[-1]
        b1, b2 = l[i1], l[i2]
        # Bottoms within 1.5% of each other, at least 8 bars apart
        if abs(b1 - b2) / b1 < 0.015 and (i2 - i1) >= 8:
            neckline = h[i1:i2].max()
            if price >= neckline * 0.995:          # at or above neckline → confirmed
                score   += _W_BULL_REVERSAL
                best_pat = "double_bottom_breakout"
                rationale.append(
                    f"Double Bottom at ${b1:.2f}/${b2:.2f} — neckline ${neckline:.2f} "
                    f"broken, bullish reversal confirmed (Ch. 5)"
                )
            elif price >= neckline * 0.975:        # approaching neckline → forming
                score   += _W_BULL_REVERSAL * 0.5
                best_pat = "double_bottom_forming"
                rationale.append(
                    f"Double Bottom forming (${b1:.2f}/${b2:.2f}) — "
                    f"watching neckline ${neckline:.2f} for breakout (Ch. 5)"
                )

    # ── Ch. 5: Inverse Head & Shoulders ──────────────────────────────
    if len(pl) >= 3 and best_pat in ("none",):
        p1, p2, p3 = pl[-3], pl[-2], pl[-1]
        ls, head, rs = l[p1], l[p2], l[p3]
        # Head deeper than both shoulders, shoulders roughly equal
        if (head < ls * 0.98 and head < rs * 0.98
                and abs(ls - rs) / ls < 0.03
                and (p3 - p1) >= 15):
            neckline = max(h[p1:p2].max(), h[p2:p3].max())
            if price >= neckline * 0.99:
                score   += _W_BULL_REVERSAL
                best_pat = "inverse_head_shoulders_breakout"
                rationale.append(
                    f"Inverse H&S complete — neckline ${neckline:.2f} broken, "
                    f"target ${neckline + (neckline - head):.2f} (Ch. 5)"
                )

    # ── Ch. 6: Ascending Triangle ─────────────────────────────────────
    if len(ph) >= 2 and len(pl) >= 2:
        # Flat resistance (recent swing highs within 1.2%)
        res_vals = [h[i] for i in ph[-3:]] if len(ph) >= 3 else [h[i] for i in ph[-2:]]
        res_mean = float(np.mean(res_vals))
        res_flat = max(res_vals) / min(res_vals) < 1.012

        # Rising lows (positive slope across last 2-3 swing lows)
        recent_pl = pl[-3:] if len(pl) >= 3 else pl[-2:]
        if len(recent_pl) >= 2:
            lo_start = l[recent_pl[0]]
            lo_end   = l[recent_pl[-1]]
            lows_rising = lo_end > lo_start

            if res_flat and lows_rising:
                if price >= res_mean * 0.99:        # at breakout zone
                    score   += _W_BULL_CONTINUATION
                    best_pat = best_pat if best_pat != "none" else "ascending_triangle_breakout"
                    rationale.append(
                        f"Ascending triangle — flat resistance ${res_mean:.2f}, rising lows — "
                        f"bullish breakout zone (Ch. 6)"
                    )
                else:
                    score   += _W_BULL_CONTINUATION * 0.5
                    best_pat = best_pat if best_pat != "none" else "ascending_triangle"
                    rationale.append(
                        f"Ascending triangle building — resistance ${res_mean:.2f} (Ch. 6)"
                    )

    # ── Ch. 6: Bull Flag / Pennant ────────────────────────────────────
    if len(c) >= 14:
        for start_off in range(len(c) - 14, len(c) - 6):
            impulse_pct = (c[start_off + 5] - c[start_off]) / c[start_off] * 100
            if impulse_pct >= 5.0:
                flag_h = h[start_off + 5:].max()
                flag_l = l[start_off + 5:].min()
                consol = (flag_h - flag_l) / flag_h * 100
                if consol < 4.0:                    # tight consolidation < 4%
                    score   += _W_BULL_CONTINUATION
                    best_pat = best_pat if best_pat not in ("none", "ascending_triangle") else "bull_flag"
                    rationale.append(
                        f"Bull Flag — impulse +{impulse_pct:.1f}%, "
                        f"consolidation {consol:.1f}% — continuation expected (Ch. 6)"
                    )
                    break

    # ── Ch. 6: Rectangle / Range Breakout ────────────────────────────
    if len(ph) >= 2 and len(pl) >= 2 and best_pat == "none":
        # Flat highs AND flat lows = rectangle
        top_vals = [h[i] for i in ph[-3:]] if len(ph) >= 3 else [h[i] for i in ph[-2:]]
        bot_vals = [l[i] for i in pl[-3:]] if len(pl) >= 3 else [l[i] for i in pl[-2:]]
        top_flat = max(top_vals) / min(top_vals) < 1.015
        bot_flat = max(bot_vals) / min(bot_vals) < 1.015
        if top_flat and bot_flat:
            resistance = float(np.mean(top_vals))
            if price >= resistance * 0.99:
                score   += _W_BULL_CONTINUATION * 0.8
                best_pat = "rectangle_breakout"
                rationale.append(
                    f"Rectangle consolidation — breakout above ${resistance:.2f} (Ch. 6)"
                )

    # ── Ch. 5: HEAD & SHOULDERS — penalty ────────────────────────────
    if len(ph) >= 3:
        p1, p2, p3 = ph[-3], ph[-2], ph[-1]
        h_ls, h_hd, h_rs = h[p1], h[p2], h[p3]
        if (h_hd > h_ls * 1.02 and h_hd > h_rs * 1.02
                and abs(h_ls - h_rs) / h_ls < 0.03
                and (p3 - p1) >= 15):
            score += _P_TOPPING_PATTERN
            rationale.append(
                "HEAD & SHOULDERS topping pattern detected — "
                "bearish reversal signal, long positions risky (Ch. 5)"
            )

    # ── Ch. 5: Double Top — penalty ───────────────────────────────────
    if len(ph) >= 2:
        t1_idx, t2_idx = ph[-2], ph[-1]
        t1, t2 = h[t1_idx], h[t2_idx]
        if abs(t1 - t2) / t1 < 0.015 and (t2_idx - t1_idx) >= 8:
            neckline = l[t1_idx:t2_idx].min()
            if price <= neckline * 1.01:            # at or below neckline = confirmed
                score += _P_TOPPING_PATTERN
                rationale.append(
                    f"Double Top with neckline break at ${neckline:.2f} — bearish (Ch. 5)"
                )

    return score, best_pat, rationale


# ─────────────────────────────────────────────────────────────────────────────
# Component 3 — Volume (Ch. 7)
# ─────────────────────────────────────────────────────────────────────────────

def _score_volume(df: pd.DataFrame) -> tuple[float, float, list]:
    """
    Ch. 7: Volume must confirm price moves.
      +10  rising price + volume >= 2x avg (strong institutional participation)
      +7   rising price + volume >= 1.5x avg
      -3   rising price + volume < 0.7x avg (suspicious, possible false breakout)

    Returns: (score, vol_ratio, rationale_lines)
    """
    score     = 0.0
    rationale = []

    volume = df["Volume"].astype(float)
    close  = df["Close"].astype(float)

    if len(volume) < 22:
        return score, 1.0, rationale

    avg_vol   = float(volume.iloc[-21:-1].mean())
    today_vol = float(volume.iloc[-1])
    vol_ratio = round(min(today_vol / avg_vol, 15.0), 2) if avg_vol > 0 else 1.0

    pct_today = (float(close.iloc[-1]) - float(close.iloc[-2])) / float(close.iloc[-2]) * 100

    if vol_ratio >= 2.0 and pct_today > 0.3:
        score += _W_VOLUME_BREAKOUT
        rationale.append(
            f"Price +{pct_today:.1f}% on {vol_ratio:.1f}x avg volume — "
            f"institutional breakout confirmation (Ch. 7)"
        )
    elif vol_ratio >= 1.5 and pct_today > 0.0:
        score += _W_VOLUME_BREAKOUT * 0.7
        rationale.append(
            f"Rising price with elevated volume ({vol_ratio:.1f}x avg) — bullish (Ch. 7)"
        )
    elif vol_ratio < 0.7 and pct_today > 1.0:
        score -= 3
        rationale.append(
            f"Price up +{pct_today:.1f}% on thin volume ({vol_ratio:.1f}x avg) — "
            f"weak breakout, awaiting confirmation (Ch. 7)"
        )

    return score, vol_ratio, rationale


# ─────────────────────────────────────────────────────────────────────────────
# Component 4 — Oscillators (Ch. 10)
# ─────────────────────────────────────────────────────────────────────────────

def _score_oscillators(df: pd.DataFrame) -> tuple[float, float, list]:
    """
    Ch. 10: RSI (14) and MACD (12/26/9) for timing/confirmation.
    Oscillators used to CONFIRM trend, not as standalone signals.

    RSI scoring:
        +10  RSI 40-60 turning up (healthy momentum in uptrend)
        +7   RSI < 35 (oversold, potential reversal — confirm with trend)
        -10  RSI > 75 + extended move (parabolic, avoid chasing)
        -15  Bearish divergence (price HH but RSI LH above 55)
        +8   Bullish divergence (price LL but RSI HL below 50)

    MACD scoring:
        +8   Bullish crossover (signal line)
        +5   Histogram expanding above zero
        +3   MACD above signal (general bullish bias)

    Returns: (score, rsi_val, rationale_lines)
    """
    score     = 0.0
    rsi_val   = 50.0
    rationale = []

    close = df["Close"].astype(float)

    # ── RSI 14 ────────────────────────────────────────────────────────
    rsi_s = ta.rsi(close, length=14)
    if rsi_s is not None:
        rsi_clean = rsi_s.dropna()
        if len(rsi_clean) >= 10:
            rsi_val = float(rsi_clean.iloc[-1])
            rsi_3ago = float(rsi_clean.iloc[-4]) if len(rsi_clean) >= 4 else rsi_val

            # Ch. 10: RSI zones
            if 40 <= rsi_val <= 60:
                rsi_turning_up = rsi_val > rsi_3ago
                if rsi_turning_up:
                    score += _W_RSI_HEALTHY
                    rationale.append(
                        f"RSI {rsi_val:.1f} — healthy zone (40-60) turning up after pullback, "
                        f"momentum building (Ch. 10)"
                    )
                else:
                    score += _W_RSI_HEALTHY * 0.5
                    rationale.append(f"RSI {rsi_val:.1f} — neutral zone (Ch. 10)")

            elif rsi_val < 35:
                score += _W_RSI_HEALTHY * 0.7
                rationale.append(
                    f"RSI {rsi_val:.1f} — oversold level, watch for reversal signal (Ch. 10)"
                )

            elif rsi_val > 75:
                # Ch. 10: Parabolic overbought penalty
                score += _P_PARABOLIC_OVERBOUGHT
                rationale.append(
                    f"RSI {rsi_val:.1f} — extreme overbought/parabolic extension, "
                    f"high reversal risk (Ch. 10)"
                )

            # Ch. 10: Divergence detection over 14 bars
            if len(rsi_clean) >= 14 and len(close) >= 14:
                p_14 = float(close.iloc[-14])
                r_14 = float(rsi_clean.iloc[-14])

                price_hh = float(close.iloc[-1]) > p_14
                rsi_lh   = rsi_val < r_14
                price_ll = float(close.iloc[-1]) < p_14
                rsi_hl   = rsi_val > r_14

                if price_hh and rsi_lh and rsi_val > 55:
                    score += _P_BEARISH_DIVERGENCE
                    rationale.append(
                        "Bearish RSI divergence — price at new high but RSI declining above 55, "
                        "momentum exhaustion signal (Ch. 10)"
                    )
                elif price_ll and rsi_hl and rsi_val < 50:
                    score += _W_RSI_HEALTHY * 0.8
                    rationale.append(
                        "Bullish RSI divergence — price lower but RSI higher below 50, "
                        "hidden strength at support (Ch. 10)"
                    )

    # ── MACD 12/26/9 ─────────────────────────────────────────────────
    macd_df = ta.macd(close, fast=12, slow=26, signal=9)
    if macd_df is not None:
        macd_clean = macd_df.dropna()
        if len(macd_clean) >= 3:
            cols    = macd_df.columns.tolist()
            m_col   = next((c for c in cols if c.startswith("MACD_") and "h" not in c.lower() and "s" not in c.lower()), None)
            sig_col = next((c for c in cols if "MACDs" in c), None)
            hist_col = next((c for c in cols if "MACDh" in c), None)

            if m_col and sig_col and hist_col:
                m_now   = float(macd_clean[m_col].iloc[-1])
                m_prev  = float(macd_clean[m_col].iloc[-2])
                s_now   = float(macd_clean[sig_col].iloc[-1])
                s_prev  = float(macd_clean[sig_col].iloc[-2])
                h_now   = float(macd_clean[hist_col].iloc[-1])
                h_prev  = float(macd_clean[hist_col].iloc[-2])

                cross_up    = m_now > s_now and m_prev <= s_prev
                hist_expand = h_now > h_prev > 0

                if cross_up:
                    score += _W_MACD_BULLISH
                    rationale.append(
                        "MACD bullish crossover (12/26/9) — momentum shift to upside (Ch. 10)"
                    )
                elif hist_expand:
                    score += _W_MACD_BULLISH * 0.6
                    rationale.append(
                        "MACD histogram expanding above zero — positive momentum (Ch. 10)"
                    )
                elif m_now > s_now:
                    score += _W_MACD_BULLISH * 0.35
                    rationale.append("MACD above signal line — bullish bias (Ch. 10)")

    return score, rsi_val, rationale


# ─────────────────────────────────────────────────────────────────────────────
# Component 5 — Candlesticks at Key Levels (Ch. 12)
# ─────────────────────────────────────────────────────────────────────────────

def _score_candles(df: pd.DataFrame) -> tuple[float, list]:
    """
    Ch. 12: Candlestick patterns used ONLY at key support/resistance zones.
    Not standalone — extra confirmation only.

    Key levels checked:
        - Proximity to 50 SMA (±2%)
        - Proximity to 200 SMA (±2%)
        - Proximity to recent swing low (±2.5%)

    Patterns:
        +5  Hammer at support
        +5  Bullish Engulfing at support
        +5  Morning Star (3-candle) at support

    Returns: (score, rationale_lines)
    """
    score     = 0.0
    rationale = []

    if len(df) < 10:
        return score, rationale

    o = df["Open"].astype(float).values
    h = df["High"].astype(float).values
    l = df["Low"].astype(float).values
    c = df["Close"].astype(float).values
    n = len(c)

    close_s = df["Close"].astype(float)
    price   = float(close_s.iloc[-1])

    # Determine if price is near a key support level
    near_support = False

    sma50_s = close_s.rolling(50).mean()
    if not np.isnan(float(sma50_s.iloc[-1])):
        near_support = near_support or abs(price - float(sma50_s.iloc[-1])) / price < 0.02

    if len(df) >= 200:
        sma200_s = close_s.rolling(200).mean()
        if not np.isnan(float(sma200_s.iloc[-1])):
            near_support = near_support or abs(price - float(sma200_s.iloc[-1])) / price < 0.02

    # Recent swing low
    pl = _pivot_lows(l, window=5)
    pl_recent = [i for i in pl if i < n - 2]
    if pl_recent:
        nearest_sup = max(l[i] for i in pl_recent)
        near_support = near_support or abs(price - nearest_sup) / price < 0.025

    # Ch. 12: Only fire candlestick scoring when near a key level
    if not near_support:
        return score, rationale

    # Check last 3 candles for bullish signals
    for i in range(max(0, n - 3), n):
        body   = abs(c[i] - o[i])
        wick_u = h[i] - max(o[i], c[i])
        wick_d = min(o[i], c[i]) - l[i]
        rng    = h[i] - l[i] if h[i] != l[i] else 0.001

        # Hammer (Ch. 12): long lower wick ≥ 2× body, tiny upper wick
        if wick_d >= body * 2 and wick_u <= body * 0.5 and rng > 0:
            score += _W_CANDLE_BULLISH
            rationale.append(
                "Hammer at key support — bullish reversal candle (Ch. 12)"
            )
            break

        # Bullish Engulfing (Ch. 12)
        if i > 0:
            prev_bear = c[i - 1] < o[i - 1]
            curr_bull = c[i] > o[i] and c[i] > o[i - 1] and o[i] < c[i - 1]
            if prev_bear and curr_bull:
                score += _W_CANDLE_BULLISH
                rationale.append(
                    "Bullish Engulfing at support — strong reversal candle (Ch. 12)"
                )
                break

        # Morning Star (3-candle, Ch. 12)
        if i >= 2:
            big_bear   = c[i - 2] < o[i - 2] and abs(c[i - 2] - o[i - 2]) > rng * 0.5
            small_body = abs(c[i - 1] - o[i - 1]) < (h[i - 1] - l[i - 1]) * 0.3
            big_bull   = c[i] > o[i] and abs(c[i] - o[i]) > rng * 0.5
            gapped     = c[i] > (o[i - 2] + c[i - 2]) / 2
            if big_bear and small_body and big_bull and gapped:
                score += _W_CANDLE_BULLISH
                rationale.append(
                    "Morning Star at key support — 3-candle bullish reversal (Ch. 12)"
                )
                break

    return score, rationale


# ─────────────────────────────────────────────────────────────────────────────
# Entry / Stop / Target (Ch. 4: support/resistance + ATR sizing)
# ─────────────────────────────────────────────────────────────────────────────

def _compute_setup(df: pd.DataFrame) -> dict:
    """
    Derive entry zone, stop-loss, and target from:
        - ATR 14 for volatility-based stops (Murphy Ch. 9 sizing context)
        - Nearest support for stop placement (Ch. 4)
        - Nearest resistance for target (Ch. 4)

    Entry zone: [current price × 0.99, current price × 1.005]
    Stop loss:  1.5 × ATR below current price (typical swing stop)
    Target:     nearest resistance or 3 × ATR (R:R 1:2)
    """
    close = df["Close"].astype(float)
    high  = df["High"].astype(float)
    low_s = df["Low"].astype(float)
    price = float(close.iloc[-1])

    # ATR 14
    atr_s = ta.atr(high, low_s, close, length=14)
    atr_v = (
        float(atr_s.dropna().iloc[-1])
        if atr_s is not None and len(atr_s.dropna()) > 0
        else price * 0.02
    )

    entry_low  = round(price * 0.990, 2)
    entry_high = round(price * 1.005, 2)
    stop_loss  = round(price - 1.5 * atr_v, 2)

    # Use nearest resistance (swing high) as primary target
    ph = _pivot_highs(high.values, window=5)
    resistances = [
        float(high.values[i])
        for i in ph
        if float(high.values[i]) > price * 1.005
    ]
    if resistances:
        nearest_res = min(resistances)
        target = round(nearest_res, 2)
    else:
        target = round(price + 3.0 * atr_v, 2)  # default 1:2 R:R

    return {
        "entry_zone": [entry_low, entry_high],
        "stop_loss":  stop_loss,
        "target":     target,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Single-ticker scoring (Ch. 19: integrated checklist)
# ─────────────────────────────────────────────────────────────────────────────

def _compute_murphy_score(ticker: str, df: pd.DataFrame) -> Optional[dict]:
    """
    Ch. 19: Integrated top-down checklist.
    Order of precedence: long-term trend → intermediate trend →
    patterns → volume confirmation → oscillators → candle timing.

    Returns None if data is insufficient or an error occurs.
    """
    df = _clean(df)
    if df is None:
        return None

    try:
        # Ch. 19 top-down: trend is the foundation
        trend_score,   trend_label, trend_rat  = _score_trend(df)
        pattern_score, pattern_name, pat_rat   = _score_patterns(df)
        volume_score,  vol_ratio,   vol_rat    = _score_volume(df)
        osc_score,     rsi_val,     osc_rat    = _score_oscillators(df)
        candle_score,               candle_rat = _score_candles(df)

        raw_total   = trend_score + pattern_score + volume_score + osc_score + candle_score
        murphy_score = round(max(0.0, min(100.0, raw_total)), 1)

        # Rationale: up to 6 most meaningful lines
        all_rationale = trend_rat + pat_rat + vol_rat + osc_rat + candle_rat
        rationale = [r for r in all_rationale if r][:6]

        # Confidence tiers
        if murphy_score >= 72:
            confidence = "high"
        elif murphy_score >= 50:
            confidence = "medium"
        else:
            confidence = "low"

        setup = _compute_setup(df)

        return {
            "ticker":       ticker,
            "murphy_score": murphy_score,
            "trend":        trend_label,
            "pattern":      pattern_name,
            "entry_zone":   setup["entry_zone"],
            "stop_loss":    setup["stop_loss"],
            "target":       setup["target"],
            "confidence":   confidence,
            "rationale":    rationale,
            "_scores": {
                "trend":   round(trend_score,   1),
                "pattern": round(pattern_score, 1),
                "volume":  round(volume_score,  1),
                "osc":     round(osc_score,     1),
                "candle":  round(candle_score,  1),
            },
            "_meta": {
                "rsi":       round(rsi_val,  1),
                "vol_ratio": round(vol_ratio, 2),
                "price":     round(float(df["Close"].astype(float).iloc[-1]), 2),
                "bars":      len(df),
            },
        }

    except Exception as exc:
        logger.debug("[murphy] %s — scoring error: %s", ticker, exc)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────

def rank_tickers_by_murphy(
    price_data: dict,
    top_n:      int   = 20,
    min_score:  float = 35.0,
) -> list:
    """
    Murphy Ranking Engine (Ch. 3-12, 19 — John J. Murphy).

    Parameters
    ----------
    price_data : dict  { ticker_str: pd.DataFrame }
        Each DataFrame: columns Open, High, Low, Close, Volume (daily OHLCV).
        Minimum 50 bars; 200+ bars recommended for full primary-trend scoring.
    top_n      : int   (default 20)  — number of top tickers to return.
    min_score  : float (default 35)  — minimum Murphy score to include.

    Returns
    -------
    list of dicts (≤ top_n), sorted by murphy_score descending.
    Each dict contains: ticker, murphy_score, trend, pattern,
    entry_zone, stop_loss, target, confidence, rationale,
    _scores (per-component), _meta (rsi, vol_ratio, price, bars).

    Scoring priority (Ch. 19 integrated checklist):
        Trend (Ch. 3-4, 8, 9)   max  +40  pts
        Patterns (Ch. 5-6)      max  +30  pts  (penalties up to -40)
        Volume (Ch. 7)          max  +10  pts
        Oscillators (Ch. 10)    max  +18  pts  (penalties up to -25)
        Candles (Ch. 12)        max  + 5  pts
    Gross theoretical max ≈ 103 → capped at 100.
    """
    if not price_data:
        logger.warning("[murphy] rank_tickers_by_murphy called with empty price_data.")
        return []

    results = []
    total   = len(price_data)

    for idx, (ticker, df) in enumerate(price_data.items()):
        record = _compute_murphy_score(ticker, df)
        if record and record["murphy_score"] >= min_score:
            results.append(record)

        if idx > 0 and idx % 2000 == 0:
            logger.info(
                "[murphy] Processed %d/%d tickers — %d candidates (score >= %.0f)",
                idx, total, len(results), min_score,
            )

    results.sort(key=lambda x: x["murphy_score"], reverse=True)
    top = results[:top_n]

    if len(top) < top_n:
        logger.info(
            "[murphy] Only %d tickers met min_score=%.0f (requested %d). "
            "Consider lowering min_score.",
            len(top), min_score, top_n,
        )

    logger.info(
        "[murphy] Ranked %d tickers — %d above min_score=%.0f — returning top %d.",
        total, len(results), min_score, len(top),
    )
    return top
