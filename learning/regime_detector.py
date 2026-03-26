# learning/regime_detector.py — Market Regime Detection (5 regimes)
# Uses VIX, yield curve spread, SPX 20-day return to classify market state.
import logging
from datetime import datetime
import yfinance as yf
import pandas as pd

logger = logging.getLogger(__name__)

REGIMES = {
    "crash":    "Crash / Extreme Fear",
    "bear":     "Bear Market / Risk-Off",
    "sideways": "Sideways / Uncertain",
    "bull":     "Bull Market / Risk-On",
    "bull_hot": "Bull Hot / High Momentum",
}


def fetch_regime_inputs() -> dict:
    """
    Download VIX, SPY, TLT, SHY to compute regime inputs.
    Returns dict with vix, spx_20d_return, spread_2y10y, adx_approx.
    Falls back to neutral defaults on any error.
    """
    defaults = {"vix": 20.0, "spx_20d_return": 0.0, "spread_2y10y": 0.5, "adx_approx": 20.0}
    try:
        tickers = ["^VIX", "SPY", "^TNX", "^IRX"]
        data = yf.download(tickers, period="60d", interval="1d", progress=False, auto_adjust=True)
        if isinstance(data.columns, pd.MultiIndex):
            close = data["Close"]
        else:
            close = data

        vix = float(close["^VIX"].dropna().iloc[-1]) if "^VIX" in close.columns else 20.0

        spy = close["SPY"].dropna() if "SPY" in close.columns else pd.Series()
        spx_20d_return = 0.0
        if len(spy) >= 21:
            spx_20d_return = (float(spy.iloc[-1]) - float(spy.iloc[-21])) / float(spy.iloc[-21]) * 100

        tnx = float(close["^TNX"].dropna().iloc[-1]) if "^TNX" in close.columns else 4.0
        irx = float(close["^IRX"].dropna().iloc[-1]) if "^IRX" in close.columns else 4.5
        spread_2y10y = tnx - (irx / 10.0)  # IRX is in basis points / 100

        # Approximate ADX using SPY price range variance as volatility proxy
        adx_approx = 20.0
        if len(spy) >= 14:
            returns = spy.pct_change().dropna()
            adx_approx = float(returns.tail(14).std() * 100 * 15)  # rough scale

        return {
            "vix":           round(vix, 2),
            "spx_20d_return": round(spx_20d_return, 2),
            "spread_2y10y":  round(spread_2y10y, 3),
            "adx_approx":    round(adx_approx, 1),
        }
    except Exception as e:
        logger.warning(f"[regime] fetch_regime_inputs error: {e} — using defaults")
        return defaults


def classify_regime(inputs: dict) -> str:
    """
    Classify market regime based on inputs.
    Priority: crash → bear → bull_hot → bull → sideways
    """
    vix   = inputs.get("vix", 20.0)
    ret20 = inputs.get("spx_20d_return", 0.0)

    if vix >= 35:
        return "crash"
    if vix >= 25 and ret20 < 0:
        return "bear"
    if vix < 20 and ret20 > 5:
        return "bull_hot"
    if ret20 > 0 and vix < 25:
        return "bull"
    return "sideways"


def detect_current_regime(conn=None) -> str:
    """
    Detect and log current regime. If conn is provided, saves to DB.
    Returns regime string.
    """
    inputs = fetch_regime_inputs()
    regime = classify_regime(inputs)

    if conn is not None:
        try:
            conn.execute(
                """INSERT INTO regime_history (date, regime, vix, spread_2y10y, spx_20d_return, adx_avg, label)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (datetime.now().isoformat(), regime,
                 inputs["vix"], inputs["spread_2y10y"],
                 inputs["spx_20d_return"], inputs["adx_approx"],
                 REGIMES.get(regime, regime))
            )
            conn.commit()
        except Exception as e:
            logger.warning(f"[regime] DB write error: {e}")

    logger.info(f"[regime] Current regime: {regime} (VIX={inputs['vix']}, SPX20d={inputs['spx_20d_return']:.1f}%)")
    return regime


def get_latest_regime(conn) -> str:
    """Get the most recently logged regime from DB, or detect fresh if empty."""
    try:
        row = conn.execute(
            "SELECT regime FROM regime_history ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row:
            return row["regime"]
    except Exception:
        pass
    return detect_current_regime(conn)
