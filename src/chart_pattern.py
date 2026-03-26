import io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
import mplfinance as mpf
import yfinance as yf
from src.pattern_detector import detect_all_patterns, get_agent_label, get_agent_description, Pattern

TIMEFRAME_MAP = {
    "1m": ("1m",  "7d"),
    "5m": ("5m",  "30d"),
    "15m":("15m", "60d"),
    "1h": ("1h",  "120d"),
    "4h": ("1h",  "200d"),   # yfinance non ha 4h, usiamo 1h + più dati
    "1d": ("1d",  "365d"),
    "1w": ("1wk", "1000d"),
}

COLOR_BULL    = "#00C896"
COLOR_BEAR    = "#FF4C6A"
COLOR_NEUTRAL = "#A0A0FF"
COLOR_SR      = "#FFD700"
COLOR_ARROW   = "#FFFFFF"
COLOR_BG      = "#0F1117"
COLOR_PANEL   = "#1A1D2E"


def _color(pattern_type: str) -> str:
    if pattern_type == "bullish": return COLOR_BULL
    if pattern_type == "bearish": return COLOR_BEAR
    return COLOR_NEUTRAL


def fetch_ohlcv(ticker: str, timeframe: str) -> pd.DataFrame:
    interval, period = TIMEFRAME_MAP.get(timeframe.lower(), ("1d", "365d"))
    df = yf.download(
        ticker, period=period, interval=interval,
        progress=False, auto_adjust=True
    )
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()

    # Per 4h aggreghiamo le candele 1h in gruppi di 4
    if timeframe.lower() == "4h":
        df = df.resample("4h").agg({
            "Open": "first", "High": "max",
            "Low": "min", "Close": "last", "Volume": "sum"
        }).dropna()

    return df.tail(80)   # massimo 80 candele per leggibilità


def _calc_macd(close: np.ndarray, fast: int = 12, slow: int = 26,
               signal: int = 9) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Restituisce (macd_line, signal_line, histogram)."""
    s = pd.Series(close)
    ema_fast   = s.ewm(span=fast,   adjust=False).mean().values
    ema_slow   = s.ewm(span=slow,   adjust=False).mean().values
    macd_line  = ema_fast - ema_slow
    sig_line   = pd.Series(macd_line).ewm(span=signal, adjust=False).mean().values
    histogram  = macd_line - sig_line
    return macd_line, sig_line, histogram


def _calc_bbands(close: np.ndarray, period: int = 20,
                 dev: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Restituisce (upper, middle, lower) Bollinger Bands."""
    s   = pd.Series(close)
    mid = s.rolling(period).mean().values
    std = s.rolling(period).std(ddof=0).values
    return mid + dev * std, mid, mid - dev * std


def _calc_rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    delta = np.diff(close, prepend=close[0])
    gain  = np.where(delta > 0, delta, 0.0)
    loss  = np.where(delta < 0, -delta, 0.0)
    # EMA-based smoothing (Wilder)
    avg_gain = np.zeros_like(close)
    avg_loss = np.zeros_like(close)
    avg_gain[period] = gain[1:period+1].mean()
    avg_loss[period] = loss[1:period+1].mean()
    for i in range(period + 1, len(close)):
        avg_gain[i] = (avg_gain[i-1] * (period - 1) + gain[i]) / period
        avg_loss[i] = (avg_loss[i-1] * (period - 1) + loss[i]) / period
    rs  = np.where(avg_loss == 0, 100.0, avg_gain / avg_loss)
    rsi = 100 - (100 / (1 + rs))
    rsi[:period] = np.nan
    return rsi


def generate_pattern_chart(ticker: str, timeframe: str,
                           agent: str = "generale") -> tuple[bytes, str]:
    """
    Genera il chart con pattern e restituisce (image_bytes, caption_text).
    agent: "generale" | "murphy" | "elite" | "ai"
    """
    from src.pattern_detector import get_agent_label, get_agent_description
    df = fetch_ohlcv(ticker, timeframe)
    if df.empty or len(df) < 20:
        return None, "❌ Dati insufficienti per questo ticker/timeframe."

    patterns = detect_all_patterns(df, max_patterns=7, style=agent)
    agent_label = get_agent_label(agent)
    n        = len(df)
    xs       = np.arange(n)
    close    = df["Close"].values
    current  = close[-1]

    # ── Setup figura (4 pannelli: main / RSI / MACD / Volume) ─────────
    fig = plt.figure(figsize=(14, 12), facecolor=COLOR_BG)
    ax      = fig.add_axes([0.06, 0.30, 0.88, 0.62], facecolor=COLOR_PANEL)   # main
    ax_rsi  = fig.add_axes([0.06, 0.19, 0.88, 0.09], facecolor=COLOR_PANEL, sharex=ax)  # RSI
    ax_macd = fig.add_axes([0.06, 0.08, 0.88, 0.09], facecolor=COLOR_PANEL, sharex=ax)  # MACD
    ax_vol  = fig.add_axes([0.06, 0.02, 0.88, 0.04], facecolor=COLOR_PANEL, sharex=ax)  # Vol

    # ── EMA background trend (60 vs 200) ─────────────────────────────
    if len(df) >= 60:
        ema60  = df["Close"].ewm(span=60,  adjust=False).mean().values
        ema200 = df["Close"].ewm(span=200, adjust=False).mean().values if len(df) >= 200 else ema60
        for i in range(1, n):
            color = "#00C89615" if ema60[i] > ema200[i] else "#FF4C6A15"
            ax.axvspan(i-1, i, color=color, linewidth=0)

    # ── Bollinger Bands ───────────────────────────────────────────────
    if len(df) >= 20:
        bb_up, bb_mid, bb_lo = _calc_bbands(close, period=20, dev=2.0)
        valid_bb = ~(np.isnan(bb_up) | np.isnan(bb_lo))
        ax.fill_between(xs[valid_bb], bb_up[valid_bb], bb_lo[valid_bb],
                        color="#4A4A7A", alpha=0.18, zorder=1, label="_nolabel")
        ax.plot(xs[valid_bb], bb_up[valid_bb],  color="#7777BB",
                linewidth=0.8, linestyle="--", alpha=0.55, zorder=2)
        ax.plot(xs[valid_bb], bb_mid[valid_bb], color="#9999CC",
                linewidth=0.7, linestyle=":",  alpha=0.45, zorder=2)
        ax.plot(xs[valid_bb], bb_lo[valid_bb],  color="#7777BB",
                linewidth=0.8, linestyle="--", alpha=0.55, zorder=2)

    # ── Candlestick manuale ───────────────────────────────────────────
    for i in range(n):
        o = df["Open"].values[i]
        h = df["High"].values[i]
        l = df["Low"].values[i]
        c = df["Close"].values[i]
        color = COLOR_BULL if c >= o else COLOR_BEAR
        ax.plot([i, i], [l, h], color=color, linewidth=0.8, zorder=2)
        ax.add_patch(plt.Rectangle(
            (i - 0.35, min(o, c)), 0.7, abs(c - o),
            color=color, zorder=3
        ))

    # ── Volume ────────────────────────────────────────────────────────
    vol_avg = df["Volume"].values[-20:].mean()
    for i in range(n):
        c = df["Close"].values[i]
        o = df["Open"].values[i]
        color = COLOR_BULL if c >= o else COLOR_BEAR
        # Volume sopra media → più opaco
        alpha = 0.9 if df["Volume"].values[i] > vol_avg * 1.5 else 0.5
        ax_vol.bar(i, df["Volume"].values[i], color=color, alpha=alpha, width=0.8)
    # Linea media volume
    ax_vol.axhline(vol_avg, color="#666666", linewidth=0.8, linestyle="--", alpha=0.6)
    ax_vol.set_yticks([])
    ax_vol.spines[:].set_visible(False)
    ax_vol.tick_params(colors="#666666")
    ax_vol.text(0.01, 0.85, "VOL", transform=ax_vol.transAxes,
                color="#666666", fontsize=6, va="top")

    # ── RSI subplot ───────────────────────────────────────────────────
    rsi_vals = _calc_rsi(close, 14)
    valid = ~np.isnan(rsi_vals)
    ax_rsi.plot(xs[valid], rsi_vals[valid], color="#A0A0FF", linewidth=1.3, zorder=3)
    ax_rsi.axhline(70, color=COLOR_BEAR,    linewidth=0.9, linestyle="--", alpha=0.6)
    ax_rsi.axhline(50, color="#555555",     linewidth=0.7, linestyle=":",  alpha=0.5)
    ax_rsi.axhline(30, color=COLOR_BULL,    linewidth=0.9, linestyle="--", alpha=0.6)
    ax_rsi.fill_between(xs[valid], rsi_vals[valid], 70,
                        where=(rsi_vals[valid] >= 70), color=COLOR_BEAR, alpha=0.15)
    ax_rsi.fill_between(xs[valid], rsi_vals[valid], 30,
                        where=(rsi_vals[valid] <= 30), color=COLOR_BULL, alpha=0.15)
    ax_rsi.set_ylim(0, 100)
    ax_rsi.set_yticks([30, 70])
    ax_rsi.tick_params(colors="#666666", labelsize=6)
    ax_rsi.spines[:].set_color("#333333")
    rsi_now   = rsi_vals[~np.isnan(rsi_vals)][-1] if valid.any() else 50
    rsi_color = COLOR_BEAR if rsi_now >= 70 else (COLOR_BULL if rsi_now <= 30 else "#A0A0FF")
    ax_rsi.text(0.01, 0.70, f"RSI14  {rsi_now:.0f}", transform=ax_rsi.transAxes,
                color=rsi_color, fontsize=7, va="center", fontweight="bold")

    # ── MACD subplot ──────────────────────────────────────────────────
    macd_line, sig_line, histogram = _calc_macd(close)
    # Colora istogramma: verde se macd > signal, rosso altrimenti
    bar_colors = [COLOR_BULL if h >= 0 else COLOR_BEAR for h in histogram]
    ax_macd.bar(xs, histogram, color=bar_colors, alpha=0.60, width=0.8, zorder=2)
    ax_macd.plot(xs, macd_line, color="#FFD700",   linewidth=1.2, zorder=3, label="MACD")
    ax_macd.plot(xs, sig_line,  color="#FF8C00",   linewidth=1.0, linestyle="--",
                 zorder=3, label="Signal")
    ax_macd.axhline(0, color="#555555", linewidth=0.7, linestyle="-", alpha=0.5)
    ax_macd.set_yticks([])
    ax_macd.spines[:].set_color("#333333")
    ax_macd.tick_params(axis="x", colors="#888888", labelsize=7)
    # Label MACD
    macd_now = macd_line[-1]
    sig_now  = sig_line[-1]
    cross_txt = "▲ Cross" if macd_now > sig_now else "▼ Cross"
    cross_col = COLOR_BULL if macd_now > sig_now else COLOR_BEAR
    ax_macd.text(0.01, 0.80, f"MACD  {cross_txt}",
                 transform=ax_macd.transAxes,
                 color=cross_col, fontsize=7, va="top", fontweight="bold")

    # Etichette asse X solo su ax_macd (il più basso con labels)
    step    = max(1, n // 10)
    xticks  = list(range(0, n, step))
    xlabels = [df.index[i].strftime("%d/%m" if timeframe in ["1d", "1w"] else "%H:%M")
               for i in xticks]
    ax_macd.set_xticks(xticks)
    ax_macd.set_xticklabels(xlabels, color="#888888", fontsize=7)

    # ── Limiti Y espliciti (prima di disegnare pattern) ───────────────
    y_lo = df["Low"].min()
    y_hi = df["High"].max()
    y_pad = (y_hi - y_lo) * 0.06
    ax.set_ylim(y_lo - y_pad, y_hi + y_pad)
    # Offset marker: usa price_range, NON current (evita spostamenti enormi)
    price_range = y_hi - y_lo
    marker_off  = price_range * 0.025   # 2.5% del range visibile

    # ── Disegna linee, zone, marker di ogni pattern ──────────────────
    for p in patterns:
        col = _color(p.type)

        for (x1, y1, x2, y2) in p.lines:
            style = "--" if p.category == "sr" else "-"
            lw    = 2.0 if p.category == "sr" else 2.2
            ax.plot([x1, x2], [y1, y2], color=col, linestyle=style,
                    linewidth=lw, alpha=0.90, zorder=4, clip_on=True)
            if y1 == y2:
                ax.text(min(x2 + 0.4, n - 1), y1, f"${y1:.2f}",
                        color=col, fontsize=7, va="center", fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.12", fc=COLOR_BG+"DD", ec=col, lw=0.6),
                        clip_on=True, zorder=8)

        for (x1, y1, x2, y2) in p.zones:
            ax.add_patch(mpatches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=1.5, edgecolor=col,
                facecolor=col + "20", zorder=3, clip_on=True
            ))

        for (xi, yi, shape) in p.markers:
            sign   = -1 if shape in ["v", "D"] else 1
            y_mark = yi + marker_off * sign
            ax.scatter(xi, y_mark, marker=shape, color=col,
                       s=90, zorder=6, alpha=0.95, clip_on=True)

        if p.arrow:
            x1, y1, x2, y2 = p.arrow
            ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                        arrowprops=dict(arrowstyle="->", color=col,
                                        lw=2.0, connectionstyle="arc3,rad=0.1"),
                        zorder=7, clip_on=True)

    # ── EMA lines ─────────────────────────────────────────────────────
    ema_styles = [
        (8,   "#FFD700", 1.3, "--"),
        (21,  "#FF8C00", 1.3, "--"),
        (55,  "#00FFFF", 1.6, "-"),
        (200, "#FF69B4", 1.6, "-"),
    ]
    ema_values = {}
    for period, color, lw, ls in ema_styles:
        if len(df) >= period:
            ema = df["Close"].ewm(span=period, adjust=False).mean().values
            ema_values[period] = ema
            ax.plot(xs, ema, color=color, linewidth=lw,
                    linestyle=ls, alpha=0.80, zorder=5,
                    label=f"EMA{period}", clip_on=True)

    # ── Label pattern SULLE candele — pixel offset fisso (indip. dalla scala) ──
    # Per ogni pattern, metti il testo sopra/sotto la candela specifica con
    # textcoords='offset points': offset in PIXEL, mai dipende dal prezzo.
    labeled_xi: set[int] = set()
    for p in sorted(patterns, key=lambda x: -x.score):
        col  = _color(p.type)
        icon = "▲" if p.type == "bullish" else ("▼" if p.type == "bearish" else "●")
        label = f"{icon} {p.name}"

        if p.markers:
            # Usa il marker più recente (indice più alto)
            xi_f, yi_f, shape = max(p.markers, key=lambda m: m[0])
            xi_int = int(round(xi_f))
            if xi_int < 0 or xi_int >= n:
                continue
            if xi_int in labeled_xi:
                continue
            labeled_xi.add(xi_int)

            is_down = shape in ["v", "D"]
            if is_down:
                # bearish: ancora sul LOW della candela, testo 14px sotto
                anchor_y = float(df["Low"].values[xi_int])
                px_off, va = -14, "top"
            else:
                # bullish: ancora sull'HIGH della candela, testo 14px sopra
                anchor_y = float(df["High"].values[xi_int])
                px_off, va = +14, "bottom"

            ax.annotate(
                label,
                xy=(xi_int, anchor_y),
                xycoords="data",
                xytext=(0, px_off),
                textcoords="offset points",
                color=col, fontsize=7, ha="center", va=va,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22",
                          fc=COLOR_BG + "D8", ec=col, lw=0.9),
                zorder=9,
                annotation_clip=True,
            )

        elif p.lines and p.category not in ("sr",):
            # Pattern strutturale senza markers (es. trendline, triangolo):
            # label al centro della linea più lunga
            longest = max(p.lines, key=lambda l: abs(l[2] - l[0]))
            x1, y1, x2, y2 = longest
            xm = (x1 + x2) / 2
            ym = (y1 + y2) / 2
            xi_int = int(round(xm))
            if xi_int in labeled_xi:
                continue
            labeled_xi.add(xi_int)
            ax.annotate(
                label,
                xy=(xm, ym),
                xycoords="data",
                xytext=(0, +14),
                textcoords="offset points",
                color=col, fontsize=7, ha="center", va="bottom",
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22",
                          fc=COLOR_BG + "D8", ec=col, lw=0.9),
                zorder=9,
                annotation_clip=True,
            )

    # ── Freccia trend dominante (EMA8 vs EMA21 vs EMA55) ─────────────
    e8  = ema_values.get(8,  np.array([current]))[-1]
    e21 = ema_values.get(21, np.array([current]))[-1]
    e55 = ema_values.get(55, np.array([current]))[-1]
    if e8 > e21 and e21 > e55:
        trend_sym, trend_txt, trend_col = "▲", "UPTREND",   COLOR_BULL
    elif e8 < e21 and e21 < e55:
        trend_sym, trend_txt, trend_col = "▼", "DOWNTREND", COLOR_BEAR
    elif e8 > e21:
        trend_sym, trend_txt, trend_col = "↗", "BULLISH",   COLOR_BULL
    elif e8 < e21:
        trend_sym, trend_txt, trend_col = "↘", "BEARISH",   COLOR_BEAR
    else:
        trend_sym, trend_txt, trend_col = "→", "SIDEWAYS",  COLOR_NEUTRAL

    ax.text(0.01, 0.03, f"{trend_sym} {trend_txt}",
            transform=ax.transAxes,
            color=trend_col, fontsize=9, ha="left", va="bottom",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.30", fc=COLOR_BG+"CC", ec=trend_col, lw=1.3),
            zorder=10)

    # ── Prezzo attuale ────────────────────────────────────────────────
    ax.axhline(current, color="#FFFFFF", linewidth=0.9,
               linestyle=":", alpha=0.55, zorder=4)
    ax.text(n - 0.5, current,
            f"  ${current:.2f}",
            color="white", fontsize=8, va="center", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", fc=COLOR_PANEL, ec="white", lw=0.8),
            clip_on=True, zorder=9)

    # ── Nascondi x-labels su tutti i pannelli tranne ax_macd ─────────
    plt.setp(ax.get_xticklabels(),     visible=False)
    plt.setp(ax_rsi.get_xticklabels(), visible=False)
    plt.setp(ax_vol.get_xticklabels(), visible=False)
    ax.tick_params(colors="#888888")
    ax_rsi.tick_params(axis="x", colors="#888888")
    ax.spines[:].set_color("#333333")
    ax_rsi.spines[:].set_color("#333333")
    ax.set_xlim(-1, n + 1)
    ax_rsi.set_xlim(-1, n + 1)
    ax_macd.set_xlim(-1, n + 1)
    ax_vol.set_xlim(-1, n + 1)

    # ── Grid sottile sul pannello principale ─────────────────────────
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#2A2D3E", linewidth=0.5, linestyle="--", alpha=0.7)
    ax.xaxis.grid(True, color="#2A2D3E", linewidth=0.4, linestyle=":",  alpha=0.5)

    # ── Mini stats box top-right ──────────────────────────────────────
    rsi_v = rsi_vals[~np.isnan(rsi_vals)][-1] if valid.any() else 50
    vol_ratio_now = df["Volume"].values[-1] / vol_avg if vol_avg > 0 else 1.0
    bb_width_now  = ""
    if len(df) >= 20:
        bb_up2, _, bb_lo2 = _calc_bbands(close, 20, 2.0)
        if not np.isnan(bb_up2[-1]):
            bw = (bb_up2[-1] - bb_lo2[-1]) / close[-1] * 100
            bb_width_now = f"BB {bw:.1f}%"
    stats_txt = (f"RSI {rsi_v:.0f}  |  Vol {vol_ratio_now:.1f}x"
                 + (f"  |  {bb_width_now}" if bb_width_now else ""))
    ax.text(0.99, 0.97, stats_txt,
            transform=ax.transAxes,
            color="#AAAACC", fontsize=7, ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.30", fc=COLOR_BG+"CC", ec="#333344", lw=0.8),
            zorder=10)

    # ── Legenda EMA ───────────────────────────────────────────────────
    ax.legend(loc="upper left", fontsize=7, framealpha=0.35,
              facecolor=COLOR_PANEL, edgecolor="#444444",
              labelcolor="white", ncol=4)

    # ── Titolo ───────────────────────────────────────────────────────
    pct = (current - df["Close"].values[-2]) / df["Close"].values[-2] * 100
    agent_label = get_agent_label(agent)
    # Agent accent colors
    _AGENT_COLORS = {
        "generale": "#FFFFFF",
        "murphy":   "#4FC3F7",   # light blue
        "elite":    "#FFD700",   # gold
        "ai":       "#CE93D8",   # purple
    }
    agent_color = _AGENT_COLORS.get(agent, "#FFFFFF")

    fig.text(0.5, 0.997, f"{ticker.upper()}  •  {timeframe.upper()}",
             color="white", fontsize=14, fontweight="bold",
             ha="center", va="top", transform=fig.transFigure)
    pct_sign = "+" if pct >= 0 else ""
    fig.text(0.5, 0.978,
             f"${current:.2f}  {pct_sign}{pct:.2f}%   ·   [ {agent_label} ]",
             color=agent_color, fontsize=9, fontweight="bold",
             ha="center", va="top", transform=fig.transFigure)

    # ── Watermark ─────────────────────────────────────────────────────
    ax.text(0.995, 0.03, "MarketBot", transform=ax.transAxes,
            color="#333344", fontsize=8, ha="right", va="bottom")

    # ── Salva in bytes (dimensioni fisse, no tight) ────────────────────
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=130,
                facecolor=COLOR_BG, edgecolor="none")
    plt.close(fig)
    buf.seek(0)

    # ── Costruisci caption ─────────────────────────────────────────────
    caption = _build_caption(ticker, timeframe, current, pct, patterns, agent)

    return buf.read(), caption


def _build_caption(ticker: str, timeframe: str, price: float,
                   pct: float, patterns: list, agent: str = "generale") -> str:
    from src.pattern_detector import get_agent_label, get_agent_description
    pct_sign  = "+" if pct >= 0 else ""
    pct_emoji = "🟢" if pct >= 0 else "🔴"
    agent_label = get_agent_label(agent)
    agent_desc  = get_agent_description(agent)

    _AGENT_ICONS = {"generale": "🔍", "murphy": "📐", "elite": "🏆", "ai": "🔮"}
    agent_icon = _AGENT_ICONS.get(agent, "🔍")

    lines = [
        f"{pct_emoji} <b>{ticker.upper()} — {timeframe.upper()}</b>"
        f"  ·  💲<b>${price:.2f}</b>  ({pct_sign}{pct:.2f}%)",
        f"{agent_icon} <b>{agent_label}</b>",
        f"<i>{agent_desc}</i>",
        "──────────────────────────────",
    ]

    # ── Pattern candela (hammer, engulfing, ecc.) ─────────────────────
    candle_p = [p for p in patterns if p.category == "candle"]
    if candle_p:
        lines.append("🕯 <b>Pattern candela:</b>")
        for p in candle_p:
            icon = "🟢" if p.type == "bullish" else ("🔴" if p.type == "bearish" else "⚪")
            arr  = " ↑" if p.type == "bullish" else (" ↓" if p.type == "bearish" else "")
            lines.append(f"  {icon} <b>{p.name}{arr}</b>  —  <i>{p.description}</i>")

    # ── Pattern strutturali (H&S, triangoli, flag, ecc.) ─────────────
    struct_p = [p for p in patterns if p.category in ("structural", "prediction")]
    if struct_p:
        lines.append("📐 <b>Pattern strutturale:</b>")
        for p in struct_p:
            icon = "🟢" if p.type == "bullish" else ("🔴" if p.type == "bearish" else "⚪")
            arr  = " ↑" if p.type == "bullish" else (" ↓" if p.type == "bearish" else "")
            lines.append(f"  {icon} <b>{p.name}{arr}</b>  —  <i>{p.description}</i>")

    # ── Livelli S/R chiave ─────────────────────────────────────────────
    sr_p = [p for p in patterns if p.category == "sr" and p.level is not None]
    if sr_p:
        lines.append("📏 <b>Livelli chiave:</b>")
        for p in sr_p:
            icon = "🔴" if p.type == "bearish" else "🟢"
            dist = abs(p.level - price) / price * 100
            lines.append(f"  {icon} {p.name}: <code>${p.level:.2f}</code>  ({dist:.1f}% dal prezzo)")

    if not patterns:
        lines.append("  <i>Nessun pattern significativo rilevato.</i>")

    # ── Bias dominante ────────────────────────────────────────────────
    bull = sum(1 for p in patterns if p.type == "bullish")
    bear = sum(1 for p in patterns if p.type == "bearish")
    if bull > bear:
        bias_line = "📊 Bias grafico: 🟢 <b>Rialzista</b>"
    elif bear > bull:
        bias_line = "📊 Bias grafico: 🔴 <b>Ribassista</b>"
    else:
        bias_line = "📊 Bias grafico: ⚪ <b>Neutro / Misto</b>"

    lines += [
        "──────────────────────────────",
        bias_line,
        "<i>Pattern rilevati da analisi tecnica algoritmica.</i>",
        "<i>Analisi agenti AI (Elite/Murphy/ecc.) → messaggio sopra.</i>",
    ]

    return "\n".join(lines)
