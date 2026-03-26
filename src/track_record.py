# src/track_record.py — Track Record ufficiale del SupervisorAgent
#
# Responsabilità:
#   1. log_daily_picks()       — salva i pick del Daily Digest in daily_picks_log
#   2. verify_pick_outcomes()  — scarica prezzi reali e riempie i campi outcome
#   3. compute_weekly_stats()  — aggrega win rate / alpha / Sharpe per agente e regime
#   4. build_weekly_report_message() — formatta il report Telegram

import json
import logging
import os
from datetime import datetime, timedelta, date
from typing import Optional

import yfinance as yf
import numpy as np

logger = logging.getLogger(__name__)

WIN_THRESHOLD_PCT = 1.5   # gain >= 1.5% = "win"
STALE_DAYS_1D     = 1     # verifica outcome dopo 1 giorno di borsa
STALE_DAYS_3D     = 3     # verifica outcome dopo 3 giorni


# ── Helpers ───────────────────────────────────────────────────────────────────

def _business_days_ago(n: int) -> date:
    """Restituisce la data di n giorni lavorativi fa."""
    d = date.today()
    count = 0
    while count < n:
        d -= timedelta(days=1)
        if d.weekday() < 5:   # lun-ven
            count += 1
    return d


def _fetch_close_price(ticker: str, as_of_date: date) -> Optional[float]:
    """
    Scarica il prezzo di chiusura di un ticker per una data specifica.
    Usa una finestra di 5 giorni per gestire weekend/festivi.
    """
    try:
        start = (as_of_date - timedelta(days=5)).isoformat()
        end   = (as_of_date + timedelta(days=1)).isoformat()
        raw = yf.download(ticker, start=start, end=end,
                          interval="1d", progress=False, auto_adjust=True)
        if raw is None or raw.empty:
            return None
        if isinstance(raw.columns, __import__("pandas").MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        closes = raw["Close"].dropna()
        # Prendi la chiusura più vicina alla data richiesta (non futura)
        closes = closes[closes.index.date <= as_of_date]
        if closes.empty:
            return None
        return float(closes.iloc[-1])
    except Exception as e:
        logger.debug(f"[track_record] fetch_close {ticker} {as_of_date}: {e}")
        return None


def _fetch_spy_return(from_date: date, to_date: date) -> float:
    """Ritorna il rendimento percentuale di SPY tra due date."""
    try:
        from learning.feedback_loop import _get_spy_return
        return _get_spy_return(from_date.isoformat(), to_date.isoformat())
    except Exception:
        pass
    try:
        start = (from_date - timedelta(days=3)).isoformat()
        end   = (to_date   + timedelta(days=1)).isoformat()
        raw = yf.download("SPY", start=start, end=end,
                          interval="1d", progress=False, auto_adjust=True)
        if raw is None or raw.empty:
            return 0.0
        if isinstance(raw.columns, __import__("pandas").MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        closes = raw["Close"].dropna()
        if len(closes) < 2:
            return 0.0
        return float((closes.iloc[-1] - closes.iloc[0]) / closes.iloc[0] * 100)
    except Exception:
        return 0.0


def _get_conn():
    from learning.db import init_db
    return init_db()


# ── 1. Log pick giornalieri ────────────────────────────────────────────────────

def log_daily_picks(
    combined: list,
    trade_date: str = None,
    regime: str = "unknown",
) -> int:
    """
    Salva i pick del Daily Digest in daily_picks_log.
    Idempotente: usa INSERT OR IGNORE, sicuro se chiamato più volte.
    Ritorna il numero di righe inserite.
    """
    if not combined:
        return 0

    conn = _get_conn()
    if trade_date is None:
        trade_date = date.today().isoformat()

    inserted = 0
    for rank, entry in enumerate(combined, 1):
        ticker = entry.get("ticker", "")
        if not ticker:
            continue

        # Sorgente principale (prima nella lista, o 'multi' se confluenza)
        sources = entry.get("sources", [])
        source  = sources[0] if len(sources) == 1 else ("multi" if len(sources) > 1 else "unknown")

        # Prezzo entry: priorità alla sorgente elite, poi generica
        price = entry.get("price", 0.0)
        raw_elite = entry.get("_sources_data", {}).get("elite", {}).get("_raw", {})
        if raw_elite.get("price"):
            price = float(raw_elite["price"])

        # Settore
        sector = "general"
        for src_data in entry.get("_sources_data", {}).values():
            s = src_data.get("_raw", {}).get("sector") or src_data.get("sector")
            if s and s != "general":
                sector = s
                break

        signals = entry.get("signals", [])

        try:
            conn.execute(
                """INSERT OR IGNORE INTO daily_picks_log
                   (trade_date, ticker, source, rank, combined_score,
                    entry_price, regime, sector, signals_json, ml_win_prob)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (trade_date, ticker, source, rank,
                 round(float(entry.get("combined_score", 0)), 2),
                 round(float(price), 4),
                 regime, sector,
                 json.dumps(signals[:5]),
                 entry.get("ml_win_prob"))
            )
            inserted += 1
        except Exception as e:
            logger.debug(f"[track_record] insert {ticker}: {e}")

    conn.commit()
    logger.info(f"[track_record] Logged {inserted} picks for {trade_date}.")
    return inserted


# ── 2. Verifica outcome reali ─────────────────────────────────────────────────

def verify_pick_outcomes(conn=None, max_picks: int = 150) -> dict:
    """
    Trova i pick non ancora verificati e ne scarica i prezzi reali.
    Riempie outcome_1d_pct, alpha_1d, outcome_3d_pct, alpha_3d, outcome_label.
    Ritorna: {"checked": N, "newly_verified": M, "errors": K}
    """
    if conn is None:
        conn = _get_conn()

    today = date.today()
    cutoff_1d = _business_days_ago(STALE_DAYS_1D)
    cutoff_3d = _business_days_ago(STALE_DAYS_3D)

    # Pick con outcome 1d mancante e trade_date abbastanza vecchia
    rows = conn.execute(
        """SELECT id, ticker, trade_date, entry_price
           FROM daily_picks_log
           WHERE outcome_1d_pct IS NULL
             AND trade_date <= ?
           ORDER BY trade_date ASC
           LIMIT ?""",
        (cutoff_1d.isoformat(), max_picks)
    ).fetchall()

    checked = 0
    verified = 0
    errors = 0

    for row in rows:
        checked += 1
        try:
            trade_dt  = date.fromisoformat(row["trade_date"])
            entry_px  = float(row["entry_price"] or 0)
            if entry_px <= 0:
                continue

            # ── 1d outcome ────────────────────────────────────────────
            date_1d   = _business_days_ago_from(trade_dt, 1)
            price_1d  = _fetch_close_price(row["ticker"], date_1d)
            spy_1d    = _fetch_spy_return(trade_dt, date_1d)

            pct_1d  = None
            alpha_1d = None
            if price_1d:
                pct_1d  = round((price_1d - entry_px) / entry_px * 100, 3)
                alpha_1d = round(pct_1d - spy_1d, 3)

            # ── 3d outcome (solo se la data è abbastanza vecchia) ─────
            pct_3d   = None
            alpha_3d = None
            if trade_dt <= cutoff_3d:
                date_3d  = _business_days_ago_from(trade_dt, 3)
                price_3d = _fetch_close_price(row["ticker"], date_3d)
                spy_3d   = _fetch_spy_return(trade_dt, date_3d)
                if price_3d:
                    pct_3d  = round((price_3d - entry_px) / entry_px * 100, 3)
                    alpha_3d = round(pct_3d - spy_3d, 3)

            # ── Label outcome ─────────────────────────────────────────
            label = _classify(pct_1d, alpha_1d)

            conn.execute(
                """UPDATE daily_picks_log
                   SET outcome_1d_pct=?, alpha_1d=?,
                       outcome_3d_pct=?, alpha_3d=?,
                       outcome_label=?, verified_at=?
                   WHERE id=?""",
                (pct_1d, alpha_1d, pct_3d, alpha_3d,
                 label, datetime.now().isoformat(), row["id"])
            )
            verified += 1

        except Exception as e:
            logger.debug(f"[track_record] verify {row['ticker']}: {e}")
            errors += 1

    conn.commit()
    logger.info(f"[track_record] Verified {verified}/{checked} picks ({errors} errors).")
    return {"checked": checked, "newly_verified": verified, "errors": errors}


def _business_days_ago_from(from_date: date, n: int) -> date:
    """N giorni lavorativi dopo from_date."""
    d = from_date
    count = 0
    while count < n:
        d += timedelta(days=1)
        if d.weekday() < 5:
            count += 1
    return d


def _classify(pct: Optional[float], alpha: Optional[float]) -> str:
    if pct is None:
        return "pending"
    if pct >= WIN_THRESHOLD_PCT and (alpha or 0) >= 0:
        return "overperform"
    if pct >= WIN_THRESHOLD_PCT:
        return "hit"
    if pct >= 0:
        return "underperform"
    if pct < -WIN_THRESHOLD_PCT:
        return "miss_total"
    return "miss_direction"


# ── 3. Calcola statistiche settimanali ────────────────────────────────────────

def compute_weekly_stats(conn=None, week_start: str = None) -> dict:
    """
    Aggrega daily_picks_log per la settimana lun-ven indicata.
    Scrive una riga in supervisor_weekly_stats.
    Ritorna il dict con tutte le metriche.
    """
    if conn is None:
        conn = _get_conn()

    if week_start is None:
        # Lunedì della settimana scorsa
        today = date.today()
        last_mon = today - timedelta(days=today.weekday() + 7)
        week_start = last_mon.isoformat()

    week_end_dt = date.fromisoformat(week_start) + timedelta(days=4)  # venerdì
    week_end    = week_end_dt.isoformat()

    rows = conn.execute(
        """SELECT ticker, source, regime, combined_score,
                  outcome_1d_pct, alpha_1d, outcome_3d_pct, alpha_3d, outcome_label
           FROM daily_picks_log
           WHERE trade_date >= ? AND trade_date <= ?""",
        (week_start, week_end)
    ).fetchall()

    n_picks    = len(rows)
    n_verified = sum(1 for r in rows if r["outcome_1d_pct"] is not None)

    stats = {
        "week_start":   week_start,
        "computed_at":  datetime.now().isoformat(),
        "n_picks":      n_picks,
        "n_verified":   n_verified,
    }

    if n_verified < 3:
        stats.update({
            "win_rate_1d": None, "win_rate_3d": None,
            "avg_alpha_1d": None, "avg_alpha_3d": None,
            "sharpe_1d": None, "sharpe_3d": None,
            "best_source": None, "best_regime": None,
            "regime_breakdown_json": "{}",
            "source_breakdown_json": "{}",
        })
        return stats

    verified = [r for r in rows if r["outcome_1d_pct"] is not None]

    alphas_1d = [r["alpha_1d"] for r in verified if r["alpha_1d"] is not None]
    alphas_3d = [r["alpha_3d"] for r in verified if r["alpha_3d"] is not None]
    wins_1d   = [r for r in verified if (r["outcome_1d_pct"] or 0) >= WIN_THRESHOLD_PCT]
    wins_3d   = [r for r in verified if (r["outcome_3d_pct"] or 0) >= WIN_THRESHOLD_PCT]

    def _sharpe(alphas):
        if len(alphas) < 3:
            return None
        a = np.array(alphas)
        std = a.std()
        if std < 1e-6:
            return None
        return round(float(a.mean() / std * (252 / 5) ** 0.5), 2)

    # Per-sorgente breakdown
    source_map: dict = {}
    for r in verified:
        src = r["source"]
        if src not in source_map:
            source_map[src] = {"wins": 0, "total": 0, "alphas": []}
        source_map[src]["total"] += 1
        if (r["outcome_1d_pct"] or 0) >= WIN_THRESHOLD_PCT:
            source_map[src]["wins"] += 1
        if r["alpha_1d"] is not None:
            source_map[src]["alphas"].append(r["alpha_1d"])

    source_breakdown = {
        src: {
            "win_rate": round(v["wins"] / v["total"], 3) if v["total"] else 0,
            "avg_alpha": round(float(np.mean(v["alphas"])), 3) if v["alphas"] else 0,
            "n": v["total"],
        }
        for src, v in source_map.items()
    }

    best_source = max(source_breakdown, key=lambda s: source_breakdown[s]["win_rate"],
                      default=None) if source_breakdown else None

    # Per-regime breakdown
    regime_map: dict = {}
    for r in verified:
        reg = r["regime"] or "unknown"
        if reg not in regime_map:
            regime_map[reg] = {"wins": 0, "total": 0}
        regime_map[reg]["total"] += 1
        if (r["outcome_1d_pct"] or 0) >= WIN_THRESHOLD_PCT:
            regime_map[reg]["wins"] += 1

    regime_breakdown = {
        reg: {
            "win_rate": round(v["wins"] / v["total"], 3) if v["total"] else 0,
            "n": v["total"],
        }
        for reg, v in regime_map.items()
    }

    best_regime = max(regime_breakdown, key=lambda r: regime_breakdown[r]["win_rate"],
                      default=None) if regime_breakdown else None

    stats.update({
        "win_rate_1d":  round(len(wins_1d) / n_verified, 3) if n_verified else None,
        "win_rate_3d":  round(len(wins_3d) / len([r for r in verified if r["outcome_3d_pct"] is not None]), 3)
                        if any(r["outcome_3d_pct"] is not None for r in verified) else None,
        "avg_alpha_1d": round(float(np.mean(alphas_1d)), 3) if alphas_1d else None,
        "avg_alpha_3d": round(float(np.mean(alphas_3d)), 3) if alphas_3d else None,
        "sharpe_1d":    _sharpe(alphas_1d),
        "sharpe_3d":    _sharpe(alphas_3d),
        "best_source":  best_source,
        "best_regime":  best_regime,
        "regime_breakdown_json": json.dumps(regime_breakdown),
        "source_breakdown_json": json.dumps(source_breakdown),
    })

    # Scrivi snapshot nel DB
    try:
        conn.execute(
            """INSERT OR REPLACE INTO supervisor_weekly_stats
               (week_start, computed_at, n_picks, n_verified,
                win_rate_1d, win_rate_3d, avg_alpha_1d, avg_alpha_3d,
                sharpe_1d, sharpe_3d, best_source, best_regime,
                regime_breakdown_json, source_breakdown_json)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (stats["week_start"], stats["computed_at"], stats["n_picks"],
             stats["n_verified"], stats["win_rate_1d"], stats["win_rate_3d"],
             stats["avg_alpha_1d"], stats["avg_alpha_3d"],
             stats["sharpe_1d"], stats["sharpe_3d"],
             stats["best_source"], stats["best_regime"],
             stats["regime_breakdown_json"], stats["source_breakdown_json"])
        )
        conn.commit()
    except Exception as e:
        logger.debug(f"[track_record] save weekly stats: {e}")

    return stats


# ── 4. Report Telegram ────────────────────────────────────────────────────────

def build_weekly_report_message(stats: dict) -> str:
    """
    Costruisce un report settimanale chiaro e completo per Telegram.
    Linguaggio semplice — comprensibile anche a chi non è tecnico.
    """
    week_dt  = stats.get("week_start", "—")
    n_picks  = stats.get("n_picks", 0)
    n_ver    = stats.get("n_verified", 0)

    def pct(v):
        return f"{v:.1%}" if v is not None else "—"

    def signed(v):
        if v is None: return "—"
        return f"{v:+.2f}%"

    def val(v, fmt=".2f"):
        return f"{v:{fmt}}" if v is not None else "—"

    wr1  = stats.get("win_rate_1d")
    wr3  = stats.get("win_rate_3d")
    a1   = stats.get("avg_alpha_1d")
    a3   = stats.get("avg_alpha_3d")
    sh1  = stats.get("sharpe_1d")
    best = stats.get("best_source", "—")

    # Emoji performance globale
    if wr1 is not None:
        perf_icon = "🟢" if wr1 >= 0.55 else ("🟡" if wr1 >= 0.45 else "🔴")
    else:
        perf_icon = "⚪"

    source_bd = {}
    regime_bd = {}
    try:
        source_bd = json.loads(stats.get("source_breakdown_json") or "{}")
        regime_bd = json.loads(stats.get("regime_breakdown_json") or "{}")
    except Exception:
        pass

    source_labels = {
        "elite": "🏆 Elite", "predictive": "🔮 Predittivo",
        "murphy": "📐 Murphy", "screener": "📈 Screener", "multi": "🔥 Confluenza"
    }

    lines = [
        "📋 <b>SUPERVISOR — Report Settimanale</b>",
        f"📅 Settimana del {week_dt}",
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        "",
        f"{perf_icon} <b>Performance Globale</b>",
        f"   Pick inviati:     <code>{n_picks}</code>",
        f"   Pick verificati:  <code>{n_ver}</code>",
        f"   Win Rate (1d):    <code>{pct(wr1)}</code>   ({'✅ sopra media' if wr1 and wr1 >= 0.55 else '⚠️ nella norma' if wr1 and wr1 >= 0.45 else '❌ sotto media' if wr1 else '—'})",
        f"   Win Rate (3d):    <code>{pct(wr3)}</code>",
        f"   Alpha medio (1d): <code>{signed(a1)}</code>   (extra-rendimento vs SPY)",
        f"   Alpha medio (3d): <code>{signed(a3)}</code>",
    ]

    if sh1 is not None:
        lines.append(f"   Sharpe (annlz.):  <code>{val(sh1)}</code>   ({'ottimo 🌟' if sh1 >= 1.5 else 'buono ✅' if sh1 >= 0.8 else 'sufficiente' if sh1 >= 0.3 else 'debole ⚠️'})")

    lines += ["", "📊 <b>Per Agente</b>"]
    if source_bd:
        for src, v in sorted(source_bd.items(), key=lambda x: x[1]["win_rate"], reverse=True):
            label = source_labels.get(src, src.capitalize())
            icon = "🥇" if src == best else "  "
            lines.append(
                f"   {icon} {label}:  "
                f"WR=<code>{pct(v['win_rate'])}</code>  "
                f"Alpha=<code>{signed(v.get('avg_alpha'))}</code>  "
                f"({v['n']} pick)"
            )
    else:
        lines.append("   Dati non ancora disponibili.")

    lines += ["", "🌍 <b>Per Regime di Mercato</b>"]
    if regime_bd:
        for reg, v in sorted(regime_bd.items(), key=lambda x: x[1]["win_rate"], reverse=True):
            lines.append(
                f"   {reg.capitalize()}: "
                f"WR=<code>{pct(v['win_rate'])}</code>  "
                f"({v['n']} pick)"
            )
    else:
        lines.append("   Dati non ancora disponibili.")

    if n_ver < 5:
        lines += [
            "",
            "ℹ️ <i>Dati ancora limitati — il report diventa statisticamente",
            "significativo dopo 4-6 settimane di operatività.</i>",
        ]

    if stats.get("best_source") and wr1 and wr1 >= 0.50:
        bl = source_labels.get(stats["best_source"], stats["best_source"])
        lines += ["", f"🏆 <b>Migliore questa settimana:</b> {bl}"]

    lines += [
        "",
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        "🤖 <i>SupervisorAgent — monitoring attivo</i>",
    ]

    return "\n".join(lines)
