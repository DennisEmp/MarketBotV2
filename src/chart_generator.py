import io
import pandas as pd
import numpy as np
import mplfinance as mpf
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import yfinance as yf
import pandas_ta as ta


def _detect_patterns(df: pd.DataFrame) -> list[dict]:
    """
    Rileva alcuni pattern base e restituisce una lista di dict:
    {"idx": int, "label": str, "color": str, "y_offset": float}
    """
    patterns = []
    close = df["Close"]
    open_ = df["Open"]
    high = df["High"]
    low = df["Low"]

    for i in range(2, len(df)):
        body = abs(close.iloc[i] - open_.iloc[i])
        range_ = high.iloc[i] - low.iloc[i]
        prev_body = abs(close.iloc[i - 1] - open_.iloc[i - 1])

        # Hammer
        lower_shadow = open_.iloc[i] - low.iloc[i] if close.iloc[i] >= open_.iloc[i] else close.iloc[i] - low.iloc[i]
        upper_shadow = high.iloc[i] - close.iloc[i] if close.iloc[i] >= open_.iloc[i] else high.iloc[i] - open_.iloc[i]
        if range_ > 0 and lower_shadow > 2 * body and upper_shadow < body:
            patterns.append({
                "idx": i,
                "label": "HAMMER",
                "color": "#f1e05a",
                "y_offset": 1.01,
            })

        # Shooting star
        if range_ > 0 and upper_shadow > 2 * body and lower_shadow < body:
            patterns.append({
                "idx": i,
                "label": "SHOOTING",
                "color": "#ff7b72",
                "y_offset": 1.03,
            })

        # Bullish engulfing
        if (close.iloc[i - 1] < open_.iloc[i - 1] and
            close.iloc[i] > open_.iloc[i] and
            close.iloc[i] >= open_.iloc[i - 1] and
            open_.iloc[i] <= close.iloc[i - 1] and
            body > prev_body * 0.8):
            patterns.append({
                "idx": i,
                "label": "B. ENGULF",
                "color": "#3fb950",
                "y_offset": 1.06,
            })

        # Bearish engulfing
        if (close.iloc[i - 1] > open_.iloc[i - 1] and
            close.iloc[i] < open_.iloc[i] and
            close.iloc[i] <= open_.iloc[i - 1] and
            open_.iloc[i] >= close.iloc[i - 1] and
            body > prev_body * 0.8):
            patterns.append({
                "idx": i,
                "label": "B. ENGULF-",
                "color": "#ff7b72",
                "y_offset": 1.06,
            })

    # Tieni solo gli ultimi 15 pattern per non sporcare troppo il chart
    return patterns[-15:]


def generate_chart(ticker: str, analysis: dict) -> bytes | None:
    """
    Genera un chart tecnico professionale per il ticker dato.
    Include: Candlestick + EMA 8/21/55 + Volume + RSI + MACD + pattern evidenziati.
    Restituisce i bytes PNG da inviare su Telegram.
    """
    try:
        df = yf.download(
            ticker,
            period="60d",
            interval="1d",
            progress=False,
            auto_adjust=True
        )
        if df is None or len(df) < 30:
            return None

        # Fix MultiIndex
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.loc[:, ~df.columns.duplicated()]
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])

        # Ultimi 40 giorni per leggibilità
        df = df.tail(40)

        close = df["Close"]

        # ── Indicatori ────────────────────────────────────────────────
        ema8 = ta.ema(close, length=8)
        ema21 = ta.ema(close, length=21)
        ema55 = ta.ema(close, length=55)
        rsi = ta.rsi(close, length=9)
        macd_df = ta.macd(close, fast=5, slow=13, signal=1)

        macd_line = None
        macd_hist = None
        macd_sig = None
        if macd_df is not None:
            mc = [c for c in macd_df.columns if "MACD_" in c and "h" not in c.lower() and "s" not in c.lower()]
            mh = [c for c in macd_df.columns if "MACDh" in c]
            ms = [c for c in macd_df.columns if "MACDs" in c]
            if mc:
                macd_line = macd_df[mc[0]]
            if mh:
                macd_hist = macd_df[mh[0]]
            if ms:
                macd_sig = macd_df[ms[0]]

        # ── Pattern ───────────────────────────────────────────────────
        patterns = _detect_patterns(df)

        # ── Layout ────────────────────────────────────────────────────
        plt.style.use("dark_background")
        fig = plt.figure(figsize=(14, 10), facecolor="#0d1117")
        gs = gridspec.GridSpec(
            4,
            1,
            height_ratios=[4, 1.2, 1.2, 1.2],
            hspace=0.08
        )

        ax_candle = fig.add_subplot(gs[0])
        ax_vol = fig.add_subplot(gs[1], sharex=ax_candle)
        ax_rsi = fig.add_subplot(gs[2], sharex=ax_candle)
        ax_macd = fig.add_subplot(gs[3], sharex=ax_candle)

        for ax in [ax_candle, ax_vol, ax_rsi, ax_macd]:
            ax.set_facecolor("#0d1117")
            ax.tick_params(colors="#8b949e", labelsize=8)
            ax.yaxis.label.set_color("#8b949e")
            for spine in ax.spines.values():
                spine.set_edgecolor("#21262d")

        x = np.arange(len(df))

        # ── Candlestick manuale ───────────────────────────────────────
        for i, (_, row) in enumerate(df.iterrows()):
            color = "#26a641" if row["Close"] >= row["Open"] else "#f85149"
            # Body
            ax_candle.bar(
                i,
                abs(row["Close"] - row["Open"]),
                bottom=min(row["Open"], row["Close"]),
                color=color,
                width=0.7,
                zorder=3
            )
            # Wick più visibile
            ax_candle.plot(
                [i, i],
                [row["Low"], row["High"]],
                color=color,
                linewidth=1.4,
                zorder=2
            )

        # ── EMA Ribbon ────────────────────────────────────────────────
        if ema8 is not None:
            ax_candle.plot(
                x,
                ema8.tail(40).values,
                color="#58a6ff",
                linewidth=1.6,
                label="EMA8",
                zorder=4
            )
        if ema21 is not None:
            ax_candle.plot(
                x,
                ema21.tail(40).values,
                color="#f0883e",
                linewidth=1.6,
                label="EMA21",
                zorder=4
            )
        if ema55 is not None:
            ax_candle.plot(
                x,
                ema55.tail(40).values,
                color="#bc8cff",
                linewidth=1.6,
                label="EMA55",
                zorder=4
            )

        # Score + info titolo
        score = analysis.get("score", 0)
        pct = analysis.get("pct", 0)
        pct_str = f"+{pct}%" if pct >= 0 else f"{pct}%"
        price = analysis.get("price", "")
        stage = analysis.get("stage", "")

        ax_candle.set_title(
            f"{ticker}  |  ${price}  |  {pct_str} oggi  |  Score: {score}/100  |  {stage}",
            color="#e6edf3",
            fontsize=12,
            fontweight="bold",
            pad=12
        )
        ax_candle.legend(
            loc="upper left",
            fontsize=8,
            facecolor="#161b22",
            edgecolor="#21262d",
            labelcolor="#e6edf3"
        )
        ax_candle.set_ylabel("Price", color="#8b949e", fontsize=8)
        plt.setp(ax_candle.get_xticklabels(), visible=False)

        # ── Pattern overlay (etichette + frecce) ──────────────────────
        if patterns:
            y_max = df["High"].max()
            for p in patterns:
                idx = p["idx"]
                if idx >= len(df):
                    continue
                price_y = df["High"].iloc[idx] * p.get("y_offset", 1.02)
                label = p["label"]
                color = p["color"]

                ax_candle.annotate(
                    label,
                    xy=(idx, price_y),
                    xytext=(idx, price_y * 1.02),
                    fontsize=8.5,
                    color="#0d1117",
                    ha="center",
                    va="bottom",
                    bbox=dict(
                        boxstyle="round,pad=0.25",
                        fc=color,
                        ec="#0d1117",
                        lw=0.8,
                        alpha=0.95,
                    ),
                    arrowprops=dict(
                        arrowstyle="-|>",
                        color=color,
                        lw=1.1,
                        shrinkA=0,
                        shrinkB=4,
                        alpha=0.9,
                    ),
                    zorder=5,
                )

        # ── Volume ────────────────────────────────────────────────────
        avg_vol = df["Volume"].mean()
        vol_colors = [
            "#26a641" if df["Close"].iloc[i] >= df["Open"].iloc[i] else "#f85149"
            for i in range(len(df))
        ]
        ax_vol.bar(
            x,
            df["Volume"].values,
            color=vol_colors,
            alpha=0.8,
            width=0.7
        )
        ax_vol.axhline(
            avg_vol,
            color="#8b949e",
            linewidth=0.8,
            linestyle="--",
            alpha=0.6
        )
        ax_vol.set_ylabel("Volume", color="#8b949e", fontsize=8)
        ax_vol.yaxis.set_major_formatter(
            plt.FuncFormatter(
                lambda v, _: f"{v/1e6:.1f}M" if v >= 1e6 else f"{v/1e3:.0f}K"
            )
        )
        plt.setp(ax_vol.get_xticklabels(), visible=False)

        # ── RSI ───────────────────────────────────────────────────────
        if rsi is not None:
            rsi_vals = rsi.tail(40).values
            ax_rsi.plot(
                x,
                rsi_vals,
                color="#58a6ff",
                linewidth=1.4
            )
            ax_rsi.axhline(
                70,
                color="#f85149",
                linewidth=0.8,
                linestyle="--",
                alpha=0.7
            )
            ax_rsi.axhline(
                30,
                color="#26a641",
                linewidth=0.8,
                linestyle="--",
                alpha=0.7
            )
            ax_rsi.axhline(
                50,
                color="#8b949e",
                linewidth=0.6,
                linestyle=":",
                alpha=0.5
            )
            ax_rsi.fill_between(
                x,
                rsi_vals,
                70,
                where=(rsi_vals >= 70),
                alpha=0.18,
                color="#f85149"
            )
            ax_rsi.fill_between(
                x,
                rsi_vals,
                30,
                where=(rsi_vals <= 30),
                alpha=0.18,
                color="#26a641"
            )
            ax_rsi.set_ylim(0, 100)
            ax_rsi.set_ylabel("RSI 9", color="#8b949e", fontsize=8)
            rsi_now = rsi_vals[-1] if len(rsi_vals) > 0 else 50
            ax_rsi.text(
                0.01,
                0.75,
                f"RSI: {rsi_now:.1f}",
                transform=ax_rsi.transAxes,
                color="#58a6ff",
                fontsize=8,
            )
        plt.setp(ax_rsi.get_xticklabels(), visible=False)

        # ── MACD ──────────────────────────────────────────────────────
        if macd_line is not None and macd_hist is not None:
            ml = macd_line.tail(40).values
            mh = macd_hist.tail(40).values
            ms_vals = macd_sig.tail(40).values if macd_sig is not None else None

            hist_colors = ["#26a641" if v >= 0 else "#f85149" for v in mh]
            ax_macd.bar(
                x,
                mh,
                color=hist_colors,
                alpha=0.75,
                width=0.7
            )
            ax_macd.plot(
                x,
                ml,
                color="#58a6ff",
                linewidth=1.2,
                label="MACD"
            )
            if ms_vals is not None:
                ax_macd.plot(
                    x,
                    ms_vals,
                    color="#f0883e",
                    linewidth=1.0,
                    label="Signal"
                )
            ax_macd.axhline(
                0,
                color="#8b949e",
                linewidth=0.6,
                linestyle=":",
                alpha=0.5
            )
            ax_macd.set_ylabel("MACD", color="#8b949e", fontsize=8)
            ax_macd.legend(
                loc="upper left",
                fontsize=7,
                facecolor="#161b22",
                edgecolor="#21262d",
                labelcolor="#e6edf3"
            )

        # ── Asse X con date ───────────────────────────────────────────
        step = max(1, len(df) // 8)
        xticks = x[::step]
        xlabs = [df.index[i].strftime("%d/%m") for i in xticks]
        ax_macd.set_xticks(xticks)
        ax_macd.set_xticklabels(xlabs, color="#8b949e", fontsize=8)

        # ── Setup operativo sul chart ─────────────────────────────────
        setup = analysis.get("setup", {})
        if setup:
            sl = setup.get("sl", 0)
            tp1 = setup.get("tp1", 0)
            tp2 = setup.get("tp2", 0)

            if sl:
                ax_candle.axhline(
                    sl,
                    color="#f85149",
                    linewidth=1.0,
                    linestyle="--",
                    alpha=0.9,
                    label=f"SL {sl}"
                )
            if tp1:
                ax_candle.axhline(
                    tp1,
                    color="#3fb950",
                    linewidth=1.0,
                    linestyle="--",
                    alpha=0.9,
                    label=f"TP1 {tp1}"
                )
            if tp2:
                ax_candle.axhline(
                    tp2,
                    color="#3fb950",
                    linewidth=0.9,
                    linestyle=":",
                    alpha=0.7,
                    label=f"TP2 {tp2}"
                )
            ax_candle.legend(
                loc="upper left",
                fontsize=7,
                facecolor="#161b22",
                edgecolor="#21262d",
                labelcolor="#e6edf3"
            )

        # Watermark
        fig.text(
            0.99,
            0.01,
            "MarketBot Pro",
            color="#21262d",
            fontsize=8,
            ha="right",
            va="bottom",
        )

        try:
            plt.tight_layout(pad=1.0)
        except Exception:
            pass

        buf = io.BytesIO()
        plt.savefig(
            buf,
            format="png",
            dpi=180,
            facecolor="#0d1117",
            bbox_inches="tight"
        )
        plt.close(fig)
        buf.seek(0)
        return buf.read()

    except Exception as e:
        print(f"[chart] ❌ {ticker}: {e}")
        return None
