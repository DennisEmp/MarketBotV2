import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Pattern:
    name:        str
    type:        str          # "bullish" | "bearish" | "neutral"
    category:    str          # "sr" | "structural" | "candle" | "prediction"
    score:       float        # 0-100 relevance score
    description: str
    # Coordinate per il disegno
    lines:       list = field(default_factory=list)   # [(x1,y1,x2,y2), ...]
    zones:       list = field(default_factory=list)   # [(x1,y1,x2,y2), ...]
    markers:     list = field(default_factory=list)   # [(x, y, shape), ...]
    arrow:       Optional[tuple] = None               # (x1,y1,x2,y2)
    level:       Optional[float] = None               # prezzo livello chiave


# ── Utilities ─────────────────────────────────────────────────────────────────

def _pivot_highs(high: np.ndarray, window: int = 5) -> list:
    pivots = []
    for i in range(window, len(high) - window):
        if high[i] == max(high[i-window:i+window+1]):
            pivots.append(i)
    return pivots


def _pivot_lows(low: np.ndarray, window: int = 5) -> list:
    pivots = []
    for i in range(window, len(low) - window):
        if low[i] == min(low[i-window:i+window+1]):
            pivots.append(i)
    return pivots


def _trendline(points_x: list, points_y: list) -> tuple:
    """Restituisce (slope, intercept) della trendline."""
    if len(points_x) < 2:
        return 0, points_y[0] if points_y else 0
    coeffs = np.polyfit(points_x, points_y, 1)
    return coeffs[0], coeffs[1]


def _score_recency(idx: int, total: int) -> float:
    """Pattern più recenti hanno score più alto."""
    return (idx / total) * 40


def _score_proximity(level: float, current_price: float) -> float:
    """Pattern vicini al prezzo attuale hanno score più alto."""
    dist_pct = abs(level - current_price) / current_price * 100
    if dist_pct < 1:   return 30
    if dist_pct < 2:   return 20
    if dist_pct < 5:   return 10
    return 0


# ── Rilevatori individuali ────────────────────────────────────────────────────

def detect_support_resistance(df: pd.DataFrame) -> list:
    patterns = []
    high  = df["High"].values
    low   = df["Low"].values
    close = df["Close"].values
    n     = len(df)
    current = close[-1]

    ph = _pivot_highs(high, window=5)
    pl = _pivot_lows(low,   window=5)

    # Raggruppa livelli simili (±0.5%)
    resistance_levels = []
    for i in ph:
        level = high[i]
        merged = False
        for j, existing in enumerate(resistance_levels):
            if abs(existing - level) / level < 0.005:
                resistance_levels[j] = (existing + level) / 2
                merged = True
                break
        if not merged:
            resistance_levels.append(level)

    support_levels = []
    for i in pl:
        level = low[i]
        merged = False
        for j, existing in enumerate(support_levels):
            if abs(existing - level) / level < 0.005:
                support_levels[j] = (existing + level) / 2
                merged = True
                break
        if not merged:
            support_levels.append(level)

    # Top 3 resistenze più vicine sopra il prezzo
    res_above = sorted(
        [l for l in resistance_levels if l > current * 1.002],
        key=lambda x: x
    )[:2]

    # Top 3 supporti più vicini sotto il prezzo
    sup_below = sorted(
        [l for l in support_levels if l < current * 0.998],
        key=lambda x: -x
    )[:2]

    for level in res_above:
        score = 50 + _score_proximity(level, current)
        patterns.append(Pattern(
            name="Resistenza",
            type="bearish",
            category="sr",
            score=score,
            description=f"Resistenza orizzontale a ${level:.2f}",
            lines=[(0, level, n, level)],
            level=level
        ))

    for level in sup_below:
        score = 50 + _score_proximity(level, current)
        patterns.append(Pattern(
            name="Supporto",
            type="bullish",
            category="sr",
            score=score,
            description=f"Supporto orizzontale a ${level:.2f}",
            lines=[(0, level, n, level)],
            level=level
        ))

    return patterns


def detect_prev_day_levels(df: pd.DataFrame) -> list:
    if len(df) < 2:
        return []
    patterns  = []
    current   = df["Close"].values[-1]
    prev_high = df["High"].values[-2]
    prev_low  = df["Low"].values[-2]
    n         = len(df)

    for level, label, typ in [
        (prev_high, "High ieri", "bearish"),
        (prev_low,  "Low ieri",  "bullish")
    ]:
        score = 60 + _score_proximity(level, current)
        patterns.append(Pattern(
            name=label,
            type=typ,
            category="sr",
            score=score,
            description=f"{label} a ${level:.2f} — livello chiave",
            lines=[(0, level, n, level)],
            level=level
        ))
    return patterns


def detect_ema_levels(df: pd.DataFrame) -> list:
    patterns = []
    close    = df["Close"]
    n        = len(df)
    current  = float(close.iloc[-1])

    ema_configs = [
        (10,  "EMA 10",  "gold"),
        (21,  "EMA 21",  "orange"),
        (60,  "EMA 60",  "cyan"),
        (200, "EMA 200", "magenta"),
    ]

    for period, name, color in ema_configs:
        if len(df) < period:
            continue
        ema_vals = close.ewm(span=period, adjust=False).mean().values
        ema_now  = ema_vals[-1]

        # Conta tocchi recenti (ultimi 20 periodi)
        touches = 0
        for i in range(-20, -1):
            if abs(df["Low"].values[i] - ema_vals[i]) / ema_vals[i] < 0.005:
                touches += 1
            if abs(df["High"].values[i] - ema_vals[i]) / ema_vals[i] < 0.005:
                touches += 1

        prox = _score_proximity(ema_now, current)
        score = 40 + prox + min(touches * 5, 20)

        if prox > 0:  # solo se vicina al prezzo
            patterns.append(Pattern(
                name=f"Terzo Tocco {name}" if touches >= 2 else name,
                type="bullish" if current > ema_now else "bearish",
                category="sr",
                score=score,
                description=(
                    f"{'🔁 Terzo tocco su ' if touches >= 2 else ''}"
                    f"{name} a ${ema_now:.2f} — "
                    f"{'possibile rimbalzo' if current > ema_now else 'possibile breakdown'}"
                ),
                lines=[(0, ema_vals[0], n-1, ema_vals[-1])],
                level=ema_now
            ))

    return patterns


def detect_double_top_bottom(df: pd.DataFrame) -> list:
    patterns = []
    high     = df["High"].values
    low      = df["Low"].values
    close    = df["Close"].values
    n        = len(df)
    current  = close[-1]

    ph = _pivot_highs(high, window=7)
    pl = _pivot_lows(low,   window=7)

    # Double Top
    for i in range(len(ph) - 1):
        for j in range(i + 1, len(ph)):
            h1, h2 = high[ph[i]], high[ph[j]]
            if abs(h1 - h2) / h1 < 0.015 and ph[j] - ph[i] > 10:
                neckline = min(low[ph[i]:ph[j]])
                score    = 65 + _score_recency(ph[j], n) * 0.3
                patterns.append(Pattern(
                    name="Double Top",
                    type="bearish",
                    category="structural",
                    score=score,
                    description=f"Double Top a ${h1:.2f} — neckline ${neckline:.2f}",
                    lines=[
                        (ph[i], h1, ph[j], h2),
                        (ph[i], neckline, n, neckline)
                    ],
                    markers=[(ph[i], h1, "v"), (ph[j], h2, "v")],
                    level=neckline
                ))

    # Double Bottom
    for i in range(len(pl) - 1):
        for j in range(i + 1, len(pl)):
            l1, l2 = low[pl[i]], low[pl[j]]
            if abs(l1 - l2) / l1 < 0.015 and pl[j] - pl[i] > 10:
                neckline = max(high[pl[i]:pl[j]])
                score    = 70 + _score_recency(pl[j], n) * 0.3
                patterns.append(Pattern(
                    name="Double Bottom",
                    type="bullish",
                    category="structural",
                    score=score,
                    description=f"Double Bottom a ${l1:.2f} — neckline ${neckline:.2f}",
                    lines=[
                        (pl[i], l1, pl[j], l2),
                        (pl[i], neckline, n, neckline)
                    ],
                    markers=[(pl[i], l1, "^"), (pl[j], l2, "^")],
                    level=neckline
                ))

    return patterns


def detect_head_and_shoulders(df: pd.DataFrame) -> list:
    patterns = []
    high     = df["High"].values
    low      = df["Low"].values
    n        = len(df)

    ph = _pivot_highs(high, window=7)
    if len(ph) < 3:
        return []

    for i in range(len(ph) - 2):
        ls, head, rs = ph[i], ph[i+1], ph[i+2]
        h_ls, h_head, h_rs = high[ls], high[head], high[rs]

        # H&S classico
        if (h_head > h_ls * 1.02 and h_head > h_rs * 1.02
                and abs(h_ls - h_rs) / h_ls < 0.03):
            neckline = min(
                min(low[ls:head]),
                min(low[head:rs])
            )
            score = 78 + _score_recency(rs, n) * 0.3
            patterns.append(Pattern(
                name="Testa e Spalle",
                type="bearish",
                category="structural",
                score=score,
                description=(
                    f"H&S completato — neckline ${neckline:.2f} "
                    f"target ${neckline - (h_head - neckline):.2f}"
                ),
                lines=[
                    (ls, h_ls, head, h_head),
                    (head, h_head, rs, h_rs),
                    (ls, neckline, n, neckline)
                ],
                markers=[(ls, h_ls, "v"), (head, h_head, "v"), (rs, h_rs, "v")],
                arrow=(n, neckline, n+5, neckline - (h_head - neckline)),
                level=neckline
            ))

    # Inverse H&S
    pl = _pivot_lows(low, window=7)
    if len(pl) < 3:
        return patterns

    for i in range(len(pl) - 2):
        ls, head, rs = pl[i], pl[i+1], pl[i+2]
        l_ls, l_head, l_rs = low[ls], low[head], low[rs]

        if (l_head < l_ls * 0.98 and l_head < l_rs * 0.98
                and abs(l_ls - l_rs) / l_ls < 0.03):
            neckline = max(
                max(high[ls:head]),
                max(high[head:rs])
            )
            score = 78 + _score_recency(rs, n) * 0.3
            patterns.append(Pattern(
                name="Testa e Spalle Inverso",
                type="bullish",
                category="structural",
                score=score,
                description=(
                    f"Inverse H&S — neckline ${neckline:.2f} "
                    f"target ${neckline + (neckline - l_head):.2f}"
                ),
                lines=[
                    (ls, l_ls, head, l_head),
                    (head, l_head, rs, l_rs),
                    (ls, neckline, n, neckline)
                ],
                markers=[(ls, l_ls, "^"), (head, l_head, "^"), (rs, l_rs, "^")],
                arrow=(n, neckline, n+5, neckline + (neckline - l_head)),
                level=neckline
            ))

    return patterns


def detect_triangles(df: pd.DataFrame) -> list:
    patterns = []
    high     = df["High"].values
    low      = df["Low"].values
    close    = df["Close"].values
    n        = len(df)
    current  = close[-1]

    ph = _pivot_highs(high, window=5)
    pl = _pivot_lows(low,   window=5)

    if len(ph) < 3 or len(pl) < 3:
        return []

    recent_ph = ph[-4:]
    recent_pl = pl[-4:]

    slope_h, int_h = _trendline(recent_ph, [high[i] for i in recent_ph])
    slope_l, int_l = _trendline(recent_pl, [low[i]  for i in recent_pl])

    apex_x = int((int_l - int_h) / (slope_h - slope_l)) if slope_h != slope_l else n + 10

    # Symmetrical Triangle
    if slope_h < -0.001 and slope_l > 0.001:
        score = 65 + _score_recency(recent_ph[-1], n) * 0.3
        patterns.append(Pattern(
            name="Triangolo Simmetrico",
            type="neutral",
            category="structural",
            score=score,
            description=f"Triangolo simmetrico — breakout atteso verso {'rialzo' if current > (high[recent_ph[-1]] + low[recent_pl[-1]]) / 2 else 'ribasso'}",
            lines=[
                (recent_ph[0], high[recent_ph[0]], min(apex_x, n+5), slope_h * min(apex_x, n+5) + int_h),
                (recent_pl[0], low[recent_pl[0]],  min(apex_x, n+5), slope_l * min(apex_x, n+5) + int_l),
            ]
        ))

    # Ascending Triangle
    elif abs(slope_h) < 0.0005 and slope_l > 0.001:
        resistance = np.mean([high[i] for i in recent_ph])
        score      = 70 + _score_proximity(resistance, current)
        patterns.append(Pattern(
            name="Triangolo Ascendente",
            type="bullish",
            category="structural",
            score=score,
            description=f"Triangolo ascendente — resistenza ${resistance:.2f}, breakout rialzista probabile",
            lines=[
                (recent_ph[0], resistance, n+5, resistance),
                (recent_pl[0], low[recent_pl[0]], min(apex_x, n+5), slope_l * min(apex_x, n+5) + int_l),
            ],
            arrow=(n, resistance, n+5, resistance * 1.03)
        ))

    # Descending Triangle
    elif slope_h < -0.001 and abs(slope_l) < 0.0005:
        support = np.mean([low[i] for i in recent_pl])
        score   = 68 + _score_proximity(support, current)
        patterns.append(Pattern(
            name="Triangolo Discendente",
            type="bearish",
            category="structural",
            score=score,
            description=f"Triangolo discendente — supporto ${support:.2f}, breakdown ribassista probabile",
            lines=[
                (recent_ph[0], high[recent_ph[0]], min(apex_x, n+5), slope_h * min(apex_x, n+5) + int_h),
                (recent_pl[0], support, n+5, support),
            ],
            arrow=(n, support, n+5, support * 0.97)
        ))

    return patterns


def detect_flag(df: pd.DataFrame) -> list:
    patterns = []
    close    = df["Close"].values
    high     = df["High"].values
    low      = df["Low"].values
    n        = len(df)

    if n < 20:
        return []

    # Cerca un impulso forte nelle ultime 20 candele
    for start in range(n - 20, n - 8):
        move = (close[start + 5] - close[start]) / close[start] * 100

        # Bull Flag
        if move > 5:
            flag_high = max(high[start+5:n])
            flag_low  = min(low[start+5:n])
            consolidation = (flag_high - flag_low) / flag_high * 100

            if consolidation < 5:
                score = 65 + _score_recency(n-1, n) * 0.5
                patterns.append(Pattern(
                    name="Bull Flag",
                    type="bullish",
                    category="structural",
                    score=score,
                    description=f"Bull Flag — impulso +{move:.1f}%, consolidazione {consolidation:.1f}%",
                    zones=[(start+5, flag_low, n, flag_high)],
                    arrow=(n, close[-1], n+5, close[-1] * (1 + move/100 * 0.6))
                ))

        # Bear Flag
        elif move < -5:
            flag_high = max(high[start+5:n])
            flag_low  = min(low[start+5:n])
            consolidation = (flag_high - flag_low) / flag_high * 100

            if consolidation < 5:
                score = 65 + _score_recency(n-1, n) * 0.5
                patterns.append(Pattern(
                    name="Bear Flag",
                    type="bearish",
                    category="structural",
                    score=score,
                    description=f"Bear Flag — impulso {move:.1f}%, consolidazione {consolidation:.1f}%",
                    zones=[(start+5, flag_low, n, flag_high)],
                    arrow=(n, close[-1], n+5, close[-1] * (1 + move/100 * 0.6))
                ))

    return patterns


def detect_candle_patterns(df: pd.DataFrame) -> list:
    patterns = []
    n        = len(df)
    if n < 3:
        return []

    for i in range(n - 3, n):
        o = df["Open"].values[i]
        h = df["High"].values[i]
        l = df["Low"].values[i]
        c = df["Close"].values[i]
        body   = abs(c - o)
        wick_u = h - max(o, c)
        wick_d = min(o, c) - l
        rng    = h - l if h != l else 0.001

        score_base = 55 + _score_recency(i, n) * 0.5

        # Hammer
        if wick_d > body * 2 and wick_u < body * 0.5 and rng > 0:
            patterns.append(Pattern(
                name="Hammer",
                type="bullish",
                category="candle",
                score=score_base + 10,
                description=f"Hammer su candela {i} — potenziale rimbalzo",
                markers=[(i, l, "^")]
            ))

        # Shooting Star
        if wick_u > body * 2 and wick_d < body * 0.5 and rng > 0:
            patterns.append(Pattern(
                name="Shooting Star",
                type="bearish",
                category="candle",
                score=score_base + 10,
                description=f"Shooting Star — potenziale inversione ribassista",
                markers=[(i, h, "v")]
            ))

        # Bullish Engulfing
        if i > 0:
            po = df["Open"].values[i-1]
            pc = df["Close"].values[i-1]
            if pc < po and c > o and c > po and o < pc:
                patterns.append(Pattern(
                    name="Bullish Engulfing",
                    type="bullish",
                    category="candle",
                    score=score_base + 15,
                    description="Bullish Engulfing — inversione rialzista forte",
                    markers=[(i, l, "^")]
                ))

        # Bearish Engulfing
        if i > 0:
            po = df["Open"].values[i-1]
            pc = df["Close"].values[i-1]
            if pc > po and c < o and c < po and o > pc:
                patterns.append(Pattern(
                    name="Bearish Engulfing",
                    type="bearish",
                    category="candle",
                    score=score_base + 15,
                    description="Bearish Engulfing — inversione ribassista forte",
                    markers=[(i, h, "v")]
                ))

        # Inside Bar (compressione)
        if i > 0:
            ph = df["High"].values[i-1]
            pl = df["Low"].values[i-1]
            if h < ph and l > pl:
                patterns.append(Pattern(
                    name="Inside Bar",
                    type="neutral",
                    category="candle",
                    score=score_base,
                    description="Inside Bar — compressione, attesa esplosione volatilità",
                    markers=[(i, (h+l)/2, "D")]
                ))

    return patterns


def detect_three_pushes(df: pd.DataFrame) -> list:
    """Al Brooks — Three Pushes to High/Low (esaurimento trend)."""
    patterns = []
    high     = df["High"].values
    low      = df["Low"].values
    n        = len(df)

    ph = _pivot_highs(high, window=4)
    pl = _pivot_lows(low,   window=4)

    # Three Pushes to High (bearish)
    if len(ph) >= 3:
        p1, p2, p3 = ph[-3], ph[-2], ph[-1]
        h1, h2, h3 = high[p1], high[p2], high[p3]
        if h1 < h2 < h3:
            momentum1 = h2 - h1
            momentum2 = h3 - h2
            if momentum2 < momentum1 * 0.7:  # momentum in calo
                score = 70 + _score_recency(p3, n) * 0.4
                patterns.append(Pattern(
                    name="Three Pushes to High",
                    type="bearish",
                    category="structural",
                    score=score,
                    description="Three Pushes to High — momentum in calo, possibile inversione ribassista",
                    markers=[(p1, h1, "v"), (p2, h2, "v"), (p3, h3, "v")],
                    lines=[(p1, h1, p3, h3)]
                ))

    # Three Pushes to Low (bullish)
    if len(pl) >= 3:
        p1, p2, p3 = pl[-3], pl[-2], pl[-1]
        l1, l2, l3 = low[p1], low[p2], low[p3]
        if l1 > l2 > l3:
            momentum1 = l1 - l2
            momentum2 = l2 - l3
            if momentum2 < momentum1 * 0.7:
                score = 70 + _score_recency(p3, n) * 0.4
                patterns.append(Pattern(
                    name="Three Pushes to Low",
                    type="bullish",
                    category="structural",
                    score=score,
                    description="Three Pushes to Low — momentum in calo, possibile rimbalzo rialzista",
                    markers=[(p1, l1, "^"), (p2, l2, "^"), (p3, l3, "^")],
                    lines=[(p1, l1, p3, l3)]
                ))

    return patterns


def detect_fake_breakout(df: pd.DataFrame) -> list:
    """Finto Breakout (Bud/Viagra) — ScalpingTheBull."""
    patterns = []
    high     = df["High"].values
    low      = df["Low"].values
    close    = df["Close"].values
    n        = len(df)

    if n < 10:
        return []

    # Cerca livelli S/R recenti
    ph = _pivot_highs(high, window=5)
    pl = _pivot_lows(low,   window=5)

    if not ph or not pl:
        return []

    resistance = np.mean([high[i] for i in ph[-3:]])
    support    = np.mean([low[i]  for i in pl[-3:]])

    # Finto breakout rialzista (rotto sopra poi tornato sotto)
    for i in range(n - 5, n - 1):
        if high[i] > resistance * 1.005 and close[i] < resistance:
            score = 72 + _score_recency(i, n) * 0.5
            patterns.append(Pattern(
                name="Finto Breakout Ribassista",
                type="bearish",
                category="structural",
                score=score,
                description=f"Finto breakout sopra ${resistance:.2f} — inversione short",
                markers=[(i, high[i], "v")],
                lines=[(0, resistance, n, resistance)]
            ))

    # Finto breakdown ribassista (rotto sotto poi tornato sopra)
    for i in range(n - 5, n - 1):
        if low[i] < support * 0.995 and close[i] > support:
            score = 72 + _score_recency(i, n) * 0.5
            patterns.append(Pattern(
                name="Finto Breakdown Rialzista",
                type="bullish",
                category="structural",
                score=score,
                description=f"Finto breakdown sotto ${support:.2f} — inversione long",
                markers=[(i, low[i], "^")],
                lines=[(0, support, n, support)]
            ))

    return patterns


# ── Rilevatori esclusivi per agente ──────────────────────────────────────────

def detect_trendline_channel(df: pd.DataFrame) -> list:
    """Murphy EXCLUSIVE: canali di trendline paralleli (sup + resistenza dinamica)."""
    patterns = []
    high  = df["High"].values
    low   = df["Low"].values
    close = df["Close"].values
    n     = len(df)
    if n < 25:
        return []

    ph = _pivot_highs(high, window=6)
    pl = _pivot_lows(low,   window=6)
    if len(ph) < 3 or len(pl) < 3:
        return []

    xs_h = ph[-4:]
    ys_h = [high[i] for i in xs_h]
    slope_h, int_h = _trendline(xs_h, ys_h)

    xs_l = pl[-4:]
    ys_l = [low[i] for i in xs_l]
    slope_l, int_l = _trendline(xs_l, ys_l)

    # Canale valido: slope simile (parallelo) e ampiezza ragionevole
    slope_diff = abs(slope_h - slope_l) / (abs(slope_h) + 0.0001)
    channel_w  = abs((int_h + slope_h * n) - (int_l + slope_l * n))
    price_rng  = high.max() - low.min()

    if slope_diff < 0.5 and channel_w < price_rng * 0.7:
        if slope_h > 0.001 and slope_l > 0.001:
            trend_type, name = "bullish", "Canale Rialzista"
            desc = "Canale ascendente — possibile acquisto sul supporto dinamico"
        elif slope_h < -0.001 and slope_l < -0.001:
            trend_type, name = "bearish", "Canale Ribassista"
            desc = "Canale discendente — vendita sulla resistenza dinamica"
        else:
            trend_type, name = "neutral", "Trading Range"
            desc = "Laterale — operare ai limiti del canale"

        score = 68 + _score_recency(n - 1, n) * 0.4
        support_now = slope_l * (n - 1) + int_l
        if abs(close[-1] - support_now) / max(support_now, 0.01) < 0.015:
            score += 10  # prezzo vicino al supporto → opportunità

        patterns.append(Pattern(
            name=name, type=trend_type, category="structural", score=score,
            description=desc,
            lines=[
                (xs_h[0], ys_h[0], n, slope_h * n + int_h),
                (xs_l[0], ys_l[0], n, slope_l * n + int_l),
            ],
        ))
    return patterns


def detect_vcp(df: pd.DataFrame) -> list:
    """Elite EXCLUSIVE: Volatility Contraction Pattern (Minervini) — contrazioni successive."""
    patterns = []
    close  = df["Close"].values
    high   = df["High"].values
    low    = df["Low"].values
    volume = df["Volume"].values
    n      = len(df)
    if n < 32:
        return []

    seg = max(6, n // 5)
    segs = [
        (n - 4 * seg, n - 3 * seg),
        (n - 3 * seg, n - 2 * seg),
        (n - 2 * seg, n - seg),
        (n - seg,     n),
    ]
    ranges, vols = [], []
    for s, e in segs:
        if s < 0 or s >= e:
            continue
        r = (max(high[s:e]) - min(low[s:e])) / max(close[s], 0.01) * 100
        v = np.mean(volume[s:e])
        ranges.append(r)
        vols.append(v)

    if len(ranges) >= 3:
        contracting = all(ranges[i] > ranges[i + 1] for i in range(len(ranges) - 1))
        vol_dry     = vols[-1] < vols[0] * 0.75
        if contracting and vol_dry:
            contractions_s = " → ".join(f"{r:.1f}%" for r in ranges)
            score = 80 + _score_recency(n - 1, n) * 0.4
            patterns.append(Pattern(
                name="VCP — Contrazione Volatilità",
                type="bullish", category="structural", score=score,
                description=(
                    f"VCP: contrazioni {contractions_s} con volume in calo "
                    f"— setup pre-breakout Minervini"
                ),
                zones=[(n - seg, float(min(low[n - seg:])),
                        n,       float(max(high[n - seg:])))],
                markers=[(n - 1, float(close[-1]), "^")],
            ))
    return patterns


def detect_52w_breakout(df: pd.DataFrame) -> list:
    """Elite EXCLUSIVE: prossimità o breakout del massimo a 52 settimane."""
    patterns = []
    high    = df["High"].values
    close   = df["Close"].values
    n       = len(df)
    if n < 20:
        return []

    w52_high = float(max(high))
    current  = float(close[-1])
    dist_pct = (w52_high - current) / w52_high * 100

    if dist_pct < 3:
        score = min(96, 82 + (3 - dist_pct) * 4)
        patterns.append(Pattern(
            name="Breakout 52w High",
            type="bullish", category="structural", score=score,
            description=(
                f"A {dist_pct:.1f}% dal massimo 52 settimane (${w52_high:.2f}) — "
                f"Stage 2 Weinstein: breakout imminente"
            ),
            lines=[(0, w52_high, n, w52_high)],
            markers=[(n - 1, current, "^")],
            level=w52_high,
        ))
    elif dist_pct < 12:
        patterns.append(Pattern(
            name="Avvicinamento 52w High",
            type="bullish", category="structural", score=62,
            description=f"A {dist_pct:.1f}% dal massimo 52w (${w52_high:.2f}) — monitorare",
            lines=[(0, w52_high, n, w52_high)],
            level=w52_high,
        ))
    return patterns


def _rsi_series(close: np.ndarray, period: int = 14) -> np.ndarray:
    """RSI senza dipendenze esterne (usato internamente nel detector)."""
    delta = np.diff(close, prepend=close[0])
    gain  = np.where(delta > 0, delta, 0.0)
    loss  = np.where(delta < 0, -delta, 0.0)
    ag, al = np.zeros_like(close), np.zeros_like(close)
    ag[period] = gain[1:period + 1].mean()
    al[period] = loss[1:period + 1].mean()
    for i in range(period + 1, len(close)):
        ag[i] = (ag[i - 1] * (period - 1) + gain[i]) / period
        al[i] = (al[i - 1] * (period - 1) + loss[i]) / period
    with np.errstate(invalid="ignore", divide="ignore"):
        rs  = np.where(al == 0, 100.0, ag / al)
    rsi = 100 - (100 / (1 + rs))
    rsi[:period] = np.nan
    return rsi


def detect_rsi_divergence(df: pd.DataFrame) -> list:
    """AI EXCLUSIVE: divergenza RSI-prezzo (bullish/bearish divergence)."""
    patterns = []
    close    = df["Close"].values
    n        = len(df)
    if n < 30:
        return []

    rsi     = _rsi_series(close, 14)
    window  = min(30, n - 5)
    c_sub   = close[-window:]
    r_sub   = rsi[-window:]
    ph_p    = _pivot_highs(c_sub, window=4)
    pl_p    = _pivot_lows(c_sub,  window=4)

    # Bullish divergence: prezzo lower low, RSI higher low
    if len(pl_p) >= 2:
        p1, p2 = pl_p[-2], pl_p[-1]
        if c_sub[p1] > c_sub[p2] and not (np.isnan(r_sub[p1]) or np.isnan(r_sub[p2])):
            if r_sub[p1] < r_sub[p2]:
                score = 76 + _score_recency(n - window + p2, n) * 0.4
                patterns.append(Pattern(
                    name="Divergenza RSI Rialzista",
                    type="bullish", category="prediction", score=score,
                    description=(
                        f"Price lower low, RSI higher low — "
                        f"momentum in recupero, inversione rialzista probabile"
                    ),
                    markers=[(n - window + p2, float(c_sub[p2]), "^")],
                ))

    # Bearish divergence: prezzo higher high, RSI lower high
    if len(ph_p) >= 2:
        p1, p2 = ph_p[-2], ph_p[-1]
        if c_sub[p1] < c_sub[p2] and not (np.isnan(r_sub[p1]) or np.isnan(r_sub[p2])):
            if r_sub[p1] > r_sub[p2]:
                score = 76 + _score_recency(n - window + p2, n) * 0.4
                patterns.append(Pattern(
                    name="Divergenza RSI Ribassista",
                    type="bearish", category="prediction", score=score,
                    description=(
                        f"Price higher high, RSI lower high — "
                        f"momentum in indebolimento, inversione ribassista probabile"
                    ),
                    markers=[(n - window + p2, float(c_sub[p2]), "v")],
                ))
    return patterns


def detect_volume_surge(df: pd.DataFrame) -> list:
    """AI EXCLUSIVE: spike di volume anomalo (accumulazione/distribuzione istituzionale)."""
    patterns = []
    close  = df["Close"].values
    open_  = df["Open"].values
    high   = df["High"].values
    low    = df["Low"].values
    volume = df["Volume"].values
    n      = len(df)
    if n < 20:
        return []

    avg_vol = np.mean(volume[-20:])
    for i in range(max(0, n - 6), n):
        ratio = volume[i] / max(avg_vol, 1)
        if ratio < 2.5:
            continue
        is_bull = close[i] >= open_[i]
        score   = min(90, 65 + _score_recency(i, n) * 0.6 + (ratio - 2.5) * 3)
        label   = "Accumulazione Istituzionale" if is_bull else "Distribuzione Istituzionale"
        patterns.append(Pattern(
            name=f"Volume Spike {ratio:.1f}x — {label}",
            type="bullish" if is_bull else "bearish",
            category="prediction", score=score,
            description=(
                f"Volume {ratio:.1f}x la media a 20 sessioni — "
                f"{'acquisti istituzionali, bias rialzista' if is_bull else 'vendite istituzionali, bias ribassista'}"
            ),
            markers=[(i, float(low[i]) if is_bull else float(high[i]),
                      "^" if is_bull else "v")],
        ))
    return patterns


# ── Profili per agente ────────────────────────────────────────────────────────
# Ogni profilo ha:
#   detectors:      quali funzioni eseguire (diversi per agente)
#   score_boosts:   moltiplicatori per categoria (enfasi diversa)
#   bullish_focus:  se True, pattern bearish scalati a 0.7 (Elite mode)
#   recency_window: se > 0, pattern con marker < (n-window) penalizzati (AI mode)

AGENT_PROFILES = {
    "generale": {
        "detectors": [
            detect_support_resistance, detect_prev_day_levels, detect_ema_levels,
            detect_double_top_bottom, detect_head_and_shoulders, detect_triangles,
            detect_flag, detect_candle_patterns, detect_three_pushes, detect_fake_breakout,
            detect_volume_surge,
        ],
        "score_boosts":    {},           # nessun boost — visione bilanciata
        "bullish_focus":   False,
        "recency_window":  0,
        "label":       "Analisi Generale",
        "description": "Tutti i pattern tecnici: S/R, strutturali, candele, momentum, volume.",
    },
    "murphy": {
        "detectors": [
            detect_support_resistance, detect_prev_day_levels,
            detect_trendline_channel,             # ← ESCLUSIVO Murphy
            detect_double_top_bottom, detect_head_and_shoulders,
            detect_triangles, detect_flag, detect_candle_patterns,
        ],
        "score_boosts":    {"structural": 1.40, "sr": 1.25, "candle": 0.85},
        "bullish_focus":   False,        # mostra entrambe le direzioni
        "recency_window":  0,
        "label":       "Murphy — Analisi Tecnica Classica",
        "description": "S/R orizzontali, canali, H&S, Triangoli, Flag, candele classiche.",
    },
    "elite": {
        "detectors": [
            detect_ema_levels,
            detect_vcp,                           # ← ESCLUSIVO Elite
            detect_52w_breakout,                  # ← ESCLUSIVO Elite
            detect_flag, detect_candle_patterns, detect_fake_breakout,
            detect_support_resistance,
        ],
        "score_boosts":    {"structural": 1.35, "sr": 0.90},
        "bullish_focus":   True,         # penalizza pattern bearish (Stage 2 focus)
        "recency_window":  0,
        "label":       "Elite — Minervini / Weinstein",
        "description": "VCP, Breakout 52w, EMA dinamiche, Bull Flag, Stage 2 focus.",
    },
    "ai": {
        "detectors": [
            detect_rsi_divergence,               # ← ESCLUSIVO AI
            detect_volume_surge,                 # ← ESCLUSIVO AI (in questo profilo)
            detect_three_pushes, detect_fake_breakout,
            detect_ema_levels,
        ],
        "score_boosts":    {"prediction": 1.50, "structural": 1.15, "sr": 0.75},
        "bullish_focus":   False,
        "recency_window":  28,           # penalizza pattern > 28 barre fa
        "label":       "AI Momentum — Predittivo",
        "description": "Divergenze RSI, Volume Spike istituzionale, Three Pushes, Fake Breakout.",
    },
}


def detect_all_patterns(df: pd.DataFrame, max_patterns: int = 7,
                        style: str = "generale") -> list:
    """
    Rileva pattern secondo il profilo dell'agente scelto.
    Ogni profilo usa detector esclusivi, score_boosts e filtri diversi
    → output genuinamente distinti tra gli agenti.
    style: "generale" | "murphy" | "elite" | "ai"
    """
    if len(df) < 30:
        return []

    n       = len(df)
    profile = AGENT_PROFILES.get(style, AGENT_PROFILES["generale"])

    all_patterns: list[Pattern] = []
    for detector in profile["detectors"]:
        try:
            all_patterns.extend(detector(df))
        except Exception:
            continue

    # ── Applica score_boosts per categoria ──────────────────────────────
    boosts = profile.get("score_boosts", {})
    for p in all_patterns:
        b = boosts.get(p.category, 1.0)
        p.score = min(100.0, p.score * b)

    # ── Elite: penalizza pattern bearish (focus Stage 2 rialzista) ──────
    if profile.get("bullish_focus"):
        for p in all_patterns:
            if p.type == "bearish":
                p.score *= 0.65

    # ── AI: penalizza pattern con marker troppo lontani nel passato ──────
    rw = profile.get("recency_window", 0)
    if rw > 0:
        threshold = n - rw
        for p in all_patterns:
            if p.markers:
                last_xi = max(m[0] for m in p.markers)
                if last_xi < threshold:
                    p.score *= 0.50   # dimezza score se il segnale è "vecchio"

    # ── Applica boost appresi dall'ottimizzatore storico ─────────────────
    try:
        from src.pattern_optimizer import apply_learned_boosts
        all_patterns = apply_learned_boosts(all_patterns, style)
    except Exception:
        pass  # ottimizzatore non disponibile: procedi senza boost

    # ── Ordina e deduplica (max per categoria) ───────────────────────────
    all_patterns.sort(key=lambda x: x.score, reverse=True)

    final: list[Pattern] = []
    category_count: dict[str, int] = {}
    cat_limits = {"sr": 3, "structural": 3, "candle": 2, "prediction": 3}

    for p in all_patterns:
        cat   = p.category
        limit = cat_limits.get(cat, 2)
        if category_count.get(cat, 0) < limit:
            final.append(p)
            category_count[cat] = category_count.get(cat, 0) + 1
        if len(final) >= max_patterns:
            break

    return final


def get_agent_label(style: str) -> str:
    return AGENT_PROFILES.get(style, AGENT_PROFILES["generale"])["label"]


def get_agent_description(style: str) -> str:
    return AGENT_PROFILES.get(style, AGENT_PROFILES["generale"])["description"]
