# learning/news_tracker.py — Track news impact on predictions
import json
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

NEWS_CATEGORIES = {
    "earnings":    ["earnings", "revenue", "eps", "beat", "miss", "guidance"],
    "macro":       ["fed", "ecb", "rate", "inflation", "gdp", "cpi", "nfp"],
    "upgrade":     ["upgrade", "overweight", "buy rating", "target raised", "outperform"],
    "downgrade":   ["downgrade", "sell rating", "underperform", "target cut"],
    "guidance":    ["guidance", "outlook", "forecast", "warns", "raises outlook"],
    "partnership": ["partnership", "contract", "deal", "agreement", "supply"],
    "legal":       ["lawsuit", "sec", "investigation", "fine", "fraud", "recall"],
    "social":      ["reddit", "wsb", "short squeeze", "retail"],
}


def categorize_news(title: str, summary: str = "") -> tuple:
    """
    Classify news into category and sentiment.
    Returns (category, sentiment) where sentiment: 1=pos, -1=neg, 0=neutral.
    """
    text = (title + " " + summary).lower()

    category = "general"
    for cat, keywords in NEWS_CATEGORIES.items():
        if any(kw in text for kw in keywords):
            category = cat
            break

    # Sentiment
    pos_words = ["beat", "surge", "rally", "upgrade", "raised", "strong", "growth", "record", "buy"]
    neg_words = ["miss", "fall", "drop", "downgrade", "cut", "weak", "loss", "bankruptcy", "sell", "recall", "investigation"]

    pos_count = sum(1 for w in pos_words if w in text)
    neg_count = sum(1 for w in neg_words if w in text)

    if pos_count > neg_count:
        sentiment = 1
    elif neg_count > pos_count:
        sentiment = -1
    else:
        sentiment = 0

    return category, sentiment


def log_news_for_prediction(conn, prediction_id: int, ticker: str, news_list: list):
    """
    Associate relevant news articles with a prediction at time of logging.
    news_list: list of dicts with 'title', 'source', 'date' (optional summary).
    """
    if not news_list or prediction_id < 0:
        return

    relevant = []
    ticker_upper = ticker.upper()
    ticker_clean = ticker.split(".")[0].upper()  # remove exchange suffix

    for article in news_list:
        title = article.get("title", "")
        summary = article.get("summary", "")
        text = (title + " " + summary).lower()

        # Include if ticker mentioned or if it's high-score macro news
        is_ticker_news = ticker_clean.lower() in text
        is_macro_news  = article.get("score", 0) >= 50

        if is_ticker_news or is_macro_news:
            category, sentiment = categorize_news(title, summary)
            relevant.append({
                "title":    title[:200],
                "source":   article.get("source", ""),
                "category": category,
                "date":     article.get("date", datetime.now().isoformat()),
                "sentiment": sentiment,
                "score":    article.get("score", 0),
            })

    for item in relevant[:5]:  # max 5 news per prediction
        try:
            conn.execute(
                """INSERT INTO news_impact
                   (prediction_id, ticker, news_title, news_source, news_category,
                    news_date, sentiment)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (prediction_id, ticker, item["title"], item["source"],
                 item["category"], item["date"], item["sentiment"])
            )
        except Exception as e:
            logger.debug(f"[news_tracker] insert error: {e}")

    if relevant:
        conn.commit()


def update_news_impact(conn, prediction_id: int, actual_alpha: float, outcome: str):
    """
    After verification, mark whether news was predictive.
    was_predictive = 1 if there was positive news AND the outcome was positive.
    """
    try:
        rows = conn.execute(
            "SELECT id, sentiment, news_category FROM news_impact WHERE prediction_id=?",
            (prediction_id,)
        ).fetchall()

        positive_outcome = outcome in ("hit", "overperform") and actual_alpha > 0
        negative_outcome = outcome in ("miss_direction", "miss_total") or actual_alpha < -2

        for row in rows:
            sentiment = row["sentiment"]
            # A news was predictive if it matched the actual direction
            was_predictive = int(
                (sentiment == 1 and positive_outcome) or
                (sentiment == -1 and negative_outcome)
            )
            amplified = int(was_predictive and abs(actual_alpha) > 3)

            conn.execute(
                """UPDATE news_impact SET actual_impact=?, was_predictive=?, amplified_technical=?
                   WHERE id=?""",
                (round(actual_alpha, 3), was_predictive, amplified, row["id"])
            )

        conn.commit()
    except Exception as e:
        logger.warning(f"[news_tracker] update_news_impact error: {e}")


def get_news_reliability_stats(conn) -> dict:
    """
    Compute reliability of each news category and source.
    Returns dict with category stats and source stats.
    """
    try:
        cat_rows = conn.execute(
            """SELECT news_category,
                      COUNT(*) as total,
                      SUM(was_predictive) as predictive,
                      AVG(actual_impact) as avg_impact
               FROM news_impact
               WHERE was_predictive IS NOT NULL
               GROUP BY news_category
               ORDER BY predictive * 1.0 / MAX(total, 1) DESC"""
        ).fetchall()

        src_rows = conn.execute(
            """SELECT news_source,
                      COUNT(*) as total,
                      SUM(was_predictive) as predictive
               FROM news_impact
               WHERE was_predictive IS NOT NULL
               GROUP BY news_source
               ORDER BY predictive * 1.0 / MAX(total, 1) DESC"""
        ).fetchall()

        return {
            "by_category": [dict(r) for r in cat_rows],
            "by_source":   [dict(r) for r in src_rows],
        }
    except Exception as e:
        logger.warning(f"[news_tracker] get_reliability_stats error: {e}")
        return {}


def get_source_weight(conn, source: str) -> float:
    """
    Returns reliability multiplier for a news source (0.5–2.0).
    Based on historical predictiveness vs actual price moves.
    Returns 1.0 (neutral) when fewer than 10 tracked outcomes.
    """
    try:
        row = conn.execute(
            """SELECT COUNT(*) as total, SUM(was_predictive) as predictive
               FROM news_impact
               WHERE news_source=? AND was_predictive IS NOT NULL""",
            (source,)
        ).fetchone()
        if row and row["total"] >= 10:
            rate   = row["predictive"] / row["total"]
            weight = 0.5 + rate * 1.5   # 0% predictive → 0.5, 100% → 2.0
            return round(min(2.0, max(0.5, weight)), 3)
    except Exception as e:
        logger.debug(f"[news_tracker] get_source_weight error for {source}: {e}")
    return 1.0


def get_news_score_adjustment(conn, sector: str, macro_bias: str, recent_news: list) -> float:
    """
    Compute a score adjustment based on current news sentiment and historical reliability.
    Returns float in range [-10, +10].
    """
    if not recent_news:
        return 0.0

    try:
        adjustment = 0.0

        for article in recent_news[:10]:
            title   = article.get("title", "")
            summary = article.get("summary", "")
            cat, sentiment = categorize_news(title, summary)

            # Get historical reliability of this category
            row = conn.execute(
                """SELECT predictive * 1.0 / MAX(total, 1) as reliability, total
                   FROM news_impact WHERE news_category=? AND was_predictive IS NOT NULL
                   GROUP BY news_category""",
                (cat,)
            ).fetchone()

            reliability = 0.5  # prior if no data
            if row and row["total"] >= 5:
                reliability = row["reliability"]

            # Weight by reliability and sentiment
            contribution = sentiment * reliability * 2.0  # max ±2 per article
            adjustment += contribution

        return round(max(-10.0, min(10.0, adjustment)), 2)

    except Exception as e:
        logger.debug(f"[news_tracker] get_news_score_adjustment error: {e}")
        return 0.0
