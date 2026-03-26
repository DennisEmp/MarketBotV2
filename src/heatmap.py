import plotly.graph_objects as go
import squarify
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from io import BytesIO
import pandas as pd


def pct_to_color(p: float) -> str:
    if p >= 4:    return "#003d00"
    if p >= 2:    return "#006400"
    if p >= 0.5:  return "#228B22"
    if p >= 0:    return "#90EE90"
    if p >= -0.5: return "#FF9999"
    if p >= -2:   return "#DC143C"
    if p >= -4:   return "#8B0000"
    return "#4a0000"


def build_heatmap(df: pd.DataFrame, title: str) -> bytes:
    sizes  = squarify.normalize_sizes(df["vol_usd"].clip(lower=1e6).tolist(), 100, 100)
    colors = [pct_to_color(p) for p in df["pct"]]

    fig, ax = plt.subplots(1, 1, figsize=(16, 9))
    fig.patch.set_facecolor("#0d0d1a")
    ax.set_facecolor("#0d0d1a")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    squarify.plot(
        sizes=df["vol_usd"].clip(lower=1e6).tolist(),
        label=[
            f"{row['label']}\n{'+' if row['pct'] >= 0 else ''}{row['pct']}%\n${row['vol_usd']/1e9:.1f}B"
            for _, row in df.iterrows()
        ],
        color=colors,
        ax=ax,
        text_kwargs={
            "fontsize":   7,
            "color":      "white",
            "fontweight": "bold",
            "wrap":       True,
            "clip_on":    True,
        },
        edgecolor="#0d0d1a",
        linewidth=1.5
    )

    ax.set_title(title, color="white", fontsize=16,
                 fontweight="bold", pad=15)

    buf = BytesIO()
    plt.savefig(buf, format="png", dpi=150,
                bbox_inches="tight", facecolor="#0d0d1a")
    plt.close(fig)
    buf.seek(0)
    return buf.read()
