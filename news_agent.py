# ─────────────────────────────────────────────────────────────────────────────
# news_agent.py  —  AGENTE 1: News Macro + Social + Auto-Miglioramento
# ─────────────────────────────────────────────────────────────────────────────
# Funzione principale: raccoglie notizie finanziarie/macro/geopolitiche da RSS,
# Reddit, StockTwits, Twitter (opzionale), filtra solo quelle rilevanti,
# impara dai run precedenti e migliora nel tempo.
# Output: data/agent1_output.json  →  consumato da Agente 2 (screener)
# ─────────────────────────────────────────────────────────────────────────────

import feedparser
import asyncio
import json
import logging
import os
import re
import time
from datetime import datetime, timedelta, timezone

logger = logging.getLogger(__name__)

# ── Percorsi file persistenti ─────────────────────────────────────────────────
OUTPUT_PATH    = "data/agent1_output.json"
KNOWLEDGE_PATH = "data/agent1_knowledge.json"

# ── RSS feeds: solo fonti di qualità verificata ───────────────────────────────
RSS_FEEDS = {
    # CORE AFFIDABILI (funzionano sempre)
    "bloomberg_markets"  : "https://feeds.bloomberg.com/markets/news.rss",
    "cnbc_markets"       : "https://www.cnbc.com/id/100727362/device/rss/rss.html",
    "marketwatch"        : "https://feeds.marketwatch.com/marketwatch/topstories/",
    "investing_news"     : "https://www.investing.com/rss/news.rss",
    "ft_markets"         : "https://www.ft.com/markets?format=rss",
    "sole24ore"          : "https://www.ilsole24ore.com/rss/homepage.xml",
    "ecb_press"          : "https://www.ecb.europa.eu/rss/pressen.rss.html?locale=en",
    "fed_releases"       : "https://www.federalreserve.gov/feeds/pressreleases.xml",
    "yahoo_headline"     : "https://feeds.finance.yahoo.com/rss/2.0/headline",
    "oilprice"           : "https://oilprice.com/rss",
    "reuters_business"   : "https://feeds.reuters.com/reuters/businessNews",
    "ansa_economia"      : "https://www.ansa.it/sito/rss/argomenti/economia.xml",
    # NUOVE FONTI
    "wsj_markets"        : "https://feeds.a.dj.com/rss/RSSMarketsMain.xml",
    "ap_business"        : "https://feeds.apnews.com/rss/apf-business",
    "seekingalpha"       : "https://seekingalpha.com/market_currents.xml",
    "benzinga"           : "https://www.benzinga.com/feed",
    "zerohedge"          : "https://feeds.feedburner.com/zerohedge/feed",
    "thestreet"          : "https://www.thestreet.com/rss/01_latest_news.xml",
    "barrons"            : "https://www.barrons.com/xml/rss/3_7619.xml",
    "nasdaq_news"        : "https://www.nasdaq.com/feed/rssoutbound?category=Markets",
}

# ── Keywords iniziali (si espandono automaticamente col tempo) ────────────────
BASE_KEYWORDS = [
    # Banche Centrali
    "fed", "ecb", "powell", "lagarde", "interest rate", "rate hike", "rate cut",
    "monetary policy", "quantitative tightening", "quantitative easing",
    # Macro Economia
    "inflation", "cpi", "ppi", "gdp", "recession", "unemployment",
    "consumer confidence", "pmi", "nfp", "non farm payroll",
    # Geopolitica
    "war", "conflict", "sanction", "ukraine", "russia", "china", "taiwan",
    "middle east", "israel", "oil embargo", "nato",
    # Mercati
    "stock market", "crash", "rally", "bear market", "bull market",
    "earnings", "bankruptcy", "ipo", "merger", "acquisition",
    # Commodity
    "oil", "gold", "silver", "copper", "natural gas", "energy",
    # Crypto
    "bitcoin", "ethereum", "crypto", "blockchain",
]

# ── Sentiment keywords ────────────────────────────────────────────────────────
BULLISH_KEYWORDS = [
    "rally", "surge", "breakout", "beat", "strong", "upgrade", "record",
    "growth", "deal", "approved", "recovery", "stimulus", "profit", "boom", "cut",
]
BEARISH_KEYWORDS = [
    "crash", "recession", "war", "sanction", "hike", "decline", "miss",
    "downgrade", "layoff", "default", "crisis", "collapse", "bankruptcy",
    "tariff", "inflation",
]

# ── Fear / Greed keyword lists ────────────────────────────────────────────────
FEAR_KEYWORDS = [
    "crash", "collapse", "panic", "crisis", "fear", "plunge", "recession",
    "default", "bankruptcy", "war", "sanction", "bear", "selloff", "risk",
]
GREED_KEYWORDS = [
    "rally", "surge", "boom", "bull", "breakout", "record", "high", "gain",
    "profit", "growth", "optimism", "opportunity", "buy",
]

# ── Known tickers for extraction ──────────────────────────────────────────────
KNOWN_TICKERS = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "GOOG", "META", "AMZN", "TSLA", "AMD",
    "INTC", "JPM", "BAC", "GS", "MS", "WFC", "C", "XOM", "CVX", "COP", "BP",
    "LLY", "ABBV", "JNJ", "MRNA", "PFE", "BMY", "GILD", "NFLX", "DIS", "WBD",
    "V", "MA", "PYPL", "COIN", "MSTR", "BTC", "ETH", "SPY", "QQQ", "IWM",
    "VIX", "GLD", "SLV", "USO", "TLT", "HYG", "ARKK", "BABA", "JD", "PDD",
    "NKE", "SBUX", "MCD", "KO", "PEP", "WMT", "TGT", "COST", "HD", "LOW",
    "BA", "LMT", "RTX", "NOC", "GD", "CAT", "DE", "F", "GM", "RIVN", "LCID",
    "UBER", "LYFT", "ABNB", "DASH", "SNAP", "PINS", "TWTR", "HOOD", "SOFI",
]


# ─────────────────────────────────────────────────────────────────────────────
# KNOWLEDGE BASE  —  memoria persistente dell'agente
# ─────────────────────────────────────────────────────────────────────────────

def load_knowledge() -> dict:
    """Carica la memoria dell'agente da disco.
    Se non esiste, inizializza struttura base."""
    if os.path.exists(KNOWLEDGE_PATH):
        with open(KNOWLEDGE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "keywords"           : BASE_KEYWORDS.copy(),
        "blacklisted_sources": [],
        "trusted_sources"    : [],
        "learned_patterns"   : {},
        "run_history"        : [],
        "total_runs"         : 0,
        "total_news_seen"    : 0,
    }

def save_knowledge(kb: dict):
    """Salva la memoria aggiornata su disco."""
    os.makedirs("data", exist_ok=True)
    with open(KNOWLEDGE_PATH, "w", encoding="utf-8") as f:
        json.dump(kb, f, indent=2, ensure_ascii=False)


# ─────────────────────────────────────────────────────────────────────────────
# RSS SCRAPING  —  scarica articoli dalle fonti
# ─────────────────────────────────────────────────────────────────────────────

def scrape_rss(kb: dict) -> list:
    """Scarica articoli da tutti gli RSS.
    Salta le fonti in blacklist. Max 48h di profondità."""
    all_articles = []
    cutoff = datetime.now() - timedelta(hours=48)

    for name, url in RSS_FEEDS.items():

        if name in kb.get("blacklisted_sources", []):
            print(f"  [SKIP] {name} (blacklisted)")
            continue

        try:
            feed = feedparser.parse(url, request_headers={"User-Agent": "Mozilla/5.0"})
            count = 0

            for entry in feed.entries[:30]:
                if hasattr(entry, "published_parsed") and entry.published_parsed:
                    pub = datetime(*entry.published_parsed[:6])
                    if pub < cutoff:
                        continue

                all_articles.append({
                    "title"  : entry.get("title", "").strip(),
                    "summary": entry.get("summary", "")[:400].strip(),
                    "source" : name,
                    "link"   : entry.get("link", ""),
                    "date"   : entry.get("published", ""),
                })
                count += 1

            if count > 5 and name not in kb["trusted_sources"]:
                kb["trusted_sources"].append(name)

            print(f"  [RSS] {name}: {count} articoli")

            time.sleep(0.5)

        except Exception as e:
            print(f"  [WARN] {name}: {e}")

            history = kb["run_history"]
            fails = sum(1 for r in history[-5:] if name in r.get("failed_sources", []))
            if fails >= 3 and name not in kb["blacklisted_sources"]:
                kb["blacklisted_sources"].append(name)
                print(f"  [BLACKLIST] {name} aggiunto in blacklist (3+ fallimenti)")

    print(f"\n[RSS] Totale grezzi: {len(all_articles)} articoli")
    return all_articles


# ─────────────────────────────────────────────────────────────────────────────
# REDDIT SCRAPING  —  usa PRAW
# ─────────────────────────────────────────────────────────────────────────────

def scrape_reddit(kb: dict) -> list:
    """Scarica top 20 post hot (ultimi 24h) da subreddit finanziari.
    Richiede env vars: REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET, REDDIT_USER_AGENT.
    Se le credenziali mancano, ritorna [] con warning."""
    client_id     = os.getenv("REDDIT_CLIENT_ID")
    client_secret = os.getenv("REDDIT_CLIENT_SECRET")
    user_agent    = os.getenv("REDDIT_USER_AGENT", "MarketBot/1.0")

    if not client_id or not client_secret:
        logger.warning("[reddit] Credenziali mancanti (REDDIT_CLIENT_ID / REDDIT_CLIENT_SECRET). Salto Reddit.")
        return []

    try:
        import praw
    except ImportError:
        logger.warning("[reddit] Modulo 'praw' non installato. Salto Reddit.")
        return []

    subreddits = [
        "wallstreetbets", "investing", "stocks", "economics",
        "geopolitics", "worldnews", "finance", "StockMarket",
    ]

    articles = []
    cutoff_ts = time.time() - 86400  # 24h fa

    try:
        reddit = praw.Reddit(
            client_id=client_id,
            client_secret=client_secret,
            user_agent=user_agent,
        )

        for sub_name in subreddits:
            try:
                sub = reddit.subreddit(sub_name)
                count = 0
                for post in sub.hot(limit=20):
                    if post.created_utc < cutoff_ts:
                        continue
                    if post.score < 50:
                        continue
                    articles.append({
                        "title"   : post.title.strip(),
                        "summary" : (post.selftext[:300] if post.selftext else "").strip(),
                        "source"  : f"reddit_{sub_name}",
                        "link"    : post.url,
                        "date"    : datetime.utcfromtimestamp(post.created_utc).isoformat(),
                        "score"   : post.score,
                        "num_comments": post.num_comments,
                    })
                    count += 1
                print(f"  [Reddit] r/{sub_name}: {count} post")
            except Exception as e:
                logger.warning(f"[reddit] r/{sub_name} fallito: {e}")

        print(f"  [Reddit] Totale: {len(articles)} post da {len(subreddits)} subreddit")

    except Exception as e:
        logger.warning(f"[reddit] Connessione fallita: {e}")
        return []

    return articles


# ─────────────────────────────────────────────────────────────────────────────
# STOCKTWITS SCRAPING  —  trending symbols + messaggi
# ─────────────────────────────────────────────────────────────────────────────

def scrape_stocktwits(kb: dict) -> list:
    """Scarica i simboli trending da StockTwits e gli ultimi 10 messaggi per ognuno.
    Nessuna autenticazione richiesta (API pubblica).
    Gestisce rate limit 429 saltando il simbolo."""
    try:
        import requests
    except ImportError:
        logger.warning("[stocktwits] Modulo 'requests' non disponibile.")
        return []

    articles = []

    try:
        resp = requests.get(
            "https://api.stocktwits.com/api/2/trending/symbols.json",
            timeout=10,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        if resp.status_code != 200:
            logger.warning(f"[stocktwits] trending endpoint HTTP {resp.status_code}")
            return []

        data    = resp.json()
        symbols = [s["symbol"] for s in data.get("symbols", [])[:20]]
        print(f"  [StockTwits] {len(symbols)} simboli trending: {symbols[:10]}")

    except Exception as e:
        logger.warning(f"[stocktwits] Errore trending fetch: {e}")
        return []

    for symbol in symbols:
        try:
            time.sleep(0.5)
            r = requests.get(
                f"https://api.stocktwits.com/api/2/streams/symbol/{symbol}.json",
                timeout=10,
                headers={"User-Agent": "Mozilla/5.0"},
            )
            if r.status_code == 429:
                logger.warning(f"[stocktwits] Rate limit su {symbol}, salto.")
                continue
            if r.status_code != 200:
                continue

            stream   = r.json()
            messages = stream.get("messages", [])[:10]

            for msg in messages:
                body      = msg.get("body", "").strip()
                sentiment = "neutral"
                ent       = msg.get("entities", {})
                sent_data = ent.get("sentiment")
                if isinstance(sent_data, dict):
                    basic = sent_data.get("basic", "")
                    if basic == "Bullish":
                        sentiment = "bullish"
                    elif basic == "Bearish":
                        sentiment = "bearish"

                articles.append({
                    "title"    : body[:100],
                    "summary"  : body[:400],
                    "source"   : "stocktwits",
                    "link"     : f"https://stocktwits.com/symbol/{symbol}",
                    "date"     : msg.get("created_at", ""),
                    "symbol"   : symbol,
                    "sentiment": sentiment,
                })

        except Exception as e:
            logger.warning(f"[stocktwits] Errore su {symbol}: {e}")

    print(f"  [StockTwits] Totale: {len(articles)} messaggi")
    return articles


# ─────────────────────────────────────────────────────────────────────────────
# TWITTER/X SCRAPING  —  opzionale, usa tweepy
# ─────────────────────────────────────────────────────────────────────────────

def scrape_twitter(kb: dict) -> list:
    """Cerca tweet rilevanti tramite Twitter API v2 (tweepy).
    Richiede env var: TWITTER_BEARER_TOKEN.
    Se non configurato, ritorna [] silenziosamente."""
    bearer_token = os.getenv("TWITTER_BEARER_TOKEN")
    if not bearer_token:
        return []

    try:
        import tweepy
    except ImportError:
        logger.warning("[twitter] Modulo 'tweepy' non installato. Salto Twitter.")
        return []

    queries = [
        "(#stocks OR #trading OR #investing OR #finance) -is:retweet",
        "(#geopolitics OR #war OR #sanctions OR #OPEC) -is:retweet",
        "(#Fed OR #ECB OR #inflation OR #interestrates) -is:retweet",
    ]

    articles = []
    start_time = datetime.now(timezone.utc) - timedelta(hours=24)

    try:
        client = tweepy.Client(bearer_token=bearer_token, wait_on_rate_limit=False)

        for query in queries:
            try:
                resp = client.search_recent_tweets(
                    query=query,
                    max_results=100,
                    start_time=start_time,
                    tweet_fields=["created_at", "author_id", "public_metrics", "lang"],
                    expansions=["author_id"],
                    user_fields=["username"],
                )
                if not resp.data:
                    continue

                # Build author map
                author_map = {}
                if resp.includes and "users" in resp.includes:
                    for u in resp.includes["users"]:
                        author_map[u.id] = u.username

                for tweet in resp.data:
                    metrics    = tweet.public_metrics or {}
                    like_count = metrics.get("like_count", 0)
                    if like_count < 10:
                        continue

                    author = author_map.get(tweet.author_id, "unknown")
                    articles.append({
                        "title"      : tweet.text[:100],
                        "summary"    : tweet.text[:400],
                        "source"     : "twitter",
                        "link"       : f"https://twitter.com/i/web/status/{tweet.id}",
                        "date"       : tweet.created_at.isoformat() if tweet.created_at else "",
                        "author"     : author,
                        "like_count" : like_count,
                    })

                print(f"  [Twitter] Query '{query[:40]}...': {len(resp.data)} tweet")

            except tweepy.errors.TooManyRequests:
                logger.warning("[twitter] Rate limit raggiunto, salto query.")
                break
            except Exception as e:
                logger.warning(f"[twitter] Query fallita: {e}")

    except Exception as e:
        logger.warning(f"[twitter] Connessione fallita: {e}")
        return []

    print(f"  [Twitter] Totale: {len(articles)} tweet")
    return articles


# ─────────────────────────────────────────────────────────────────────────────
# DEDUPLICATION  —  rimuove articoli con titoli troppo simili
# ─────────────────────────────────────────────────────────────────────────────

def deduplicate_articles(articles: list) -> list:
    """Rimuove articoli duplicati basandosi sulla similarità del titolo.
    Usa semplice sovrapposizione di n-gram di 3 parole."""
    seen_ngrams = []
    unique      = []

    def title_ngrams(title: str) -> set:
        words = re.findall(r"\b[a-z]{3,}\b", title.lower())
        if len(words) < 3:
            return set(words)
        return {" ".join(words[i:i+3]) for i in range(len(words) - 2)}

    for art in articles:
        ngrams = title_ngrams(art.get("title", ""))
        if not ngrams:
            unique.append(art)
            continue

        is_dup = False
        for seen in seen_ngrams:
            overlap = len(ngrams & seen)
            if overlap >= 2 and overlap / max(len(ngrams), len(seen)) > 0.5:
                is_dup = True
                break

        if not is_dup:
            seen_ngrams.append(ngrams)
            unique.append(art)

    return unique


# ─────────────────────────────────────────────────────────────────────────────
# SENTIMENT SCORING  —  punteggio + classificazione bullish/bearish
# ─────────────────────────────────────────────────────────────────────────────

def score_article(article: dict, keywords: list, source_weights: dict = None) -> dict:
    """Assegna punteggio 0-100 e classificazione sentiment a ogni articolo.
    Ritorna dict con 'score' e 'sentiment'."""
    text  = (article.get("title", "") + " " + article.get("summary", "")).lower()
    score = 0

    # +10 per ogni keyword trovata
    for kw in keywords:
        if kw.lower() in text:
            score += 10

    # Bonus fonte autorevole (banche centrali)
    if article.get("source") in ["fed_releases", "ecb_press"]:
        score += 15

    # Bonus dati con numeri percentuali
    if re.search(r"\d+\.?\d*\s*%", text):
        score += 10

    # Penalty notizie soft (opinion)
    soft_words = ["opinion", "says", "believes", "thinks", "wonders"]
    if any(w in text for w in soft_words):
        score -= 5

    # Moltiplica per affidabilità storica della fonte
    if source_weights:
        weight = source_weights.get(article.get("source", ""), 1.0)
        score  = int(score * weight)

    score = max(0, min(100, score))

    # Sentiment bullish/bearish
    # Preferisci il campo 'sentiment' già presente (es. da StockTwits)
    if article.get("sentiment") in ("bullish", "bearish"):
        sentiment = article["sentiment"]
    else:
        bullish_count = sum(1 for kw in BULLISH_KEYWORDS if kw in text)
        bearish_count = sum(1 for kw in BEARISH_KEYWORDS if kw in text)
        if bullish_count > bearish_count:
            sentiment = "bullish"
        elif bearish_count > bullish_count:
            sentiment = "bearish"
        else:
            sentiment = "neutral"

    return {"score": score, "sentiment": sentiment}


def filter_relevant_news(articles: list, kb: dict) -> list:
    """Filtra e ordina articoli per rilevanza.
    Impara nuovi pattern e keywords automaticamente."""
    source_weights: dict = {}
    try:
        from learning_orchestrator import LearningOrchestrator
        from learning.news_tracker import get_source_weight
        orch = LearningOrchestrator()
        for name in RSS_FEEDS:
            w = get_source_weight(orch.conn, name)
            source_weights[name] = w
        if any(w != 1.0 for w in source_weights.values()):
            logger.info(
                "[news_agent] Source weights caricati: "
                + str({k: v for k, v in source_weights.items() if v != 1.0})
            )
    except Exception:
        pass

    scored = []

    for article in articles:
        result = score_article(article, kb["keywords"], source_weights)
        if result["score"] > 0:
            article["score"]     = result["score"]
            article["sentiment"] = result["sentiment"]
            scored.append(article)

    scored.sort(key=lambda x: x["score"], reverse=True)

    # AUTO-LEARNING KEYWORDS
    top_titles = " ".join([a["title"].lower() for a in scored[:20]])
    words      = re.findall(r"\b[a-z]{5,}\b", top_titles)
    word_freq  = {}
    for w in words:
        word_freq[w] = word_freq.get(w, 0) + 1

    stop_words = {"which", "their", "there", "about", "after", "before",
                  "would", "could", "should", "these", "those", "other"}
    new_kws = [w for w, c in word_freq.items()
               if c >= 3 and w not in kb["keywords"] and w not in stop_words]

    if new_kws:
        kb["keywords"].extend(new_kws[:5])
        print(f"[AutoLearn] Nuove keywords: {new_kws[:5]}")

    print(f"[Filter] Rilevanti (score>0): {len(scored)} | Top score: {scored[0]['score'] if scored else 0}")
    return scored[:150]


# ─────────────────────────────────────────────────────────────────────────────
# TICKER EXTRACTION  —  individua ticker menzionati nelle news
# ─────────────────────────────────────────────────────────────────────────────

def extract_tickers(articles: list) -> dict:
    """Scansiona titolo+summary di ogni articolo cercando ticker noti.
    Ritorna dict: {ticker: {mentions, sentiment_score, sources}}."""
    ticker_data: dict = {}

    for art in articles:
        text    = art.get("title", "") + " " + art.get("summary", "")
        sources = art.get("source", "")
        sent    = art.get("sentiment", "neutral")
        sent_v  = 1.0 if sent == "bullish" else (-1.0 if sent == "bearish" else 0.0)

        for ticker in KNOWN_TICKERS:
            # Word boundary match, uppercase
            pattern = r"\b" + re.escape(ticker) + r"\b"
            if re.search(pattern, text):
                if ticker not in ticker_data:
                    ticker_data[ticker] = {
                        "mentions"       : 0,
                        "sentiment_score": 0.0,
                        "sources"        : [],
                    }
                ticker_data[ticker]["mentions"]        += 1
                ticker_data[ticker]["sentiment_score"] += sent_v
                if sources not in ticker_data[ticker]["sources"]:
                    ticker_data[ticker]["sources"].append(sources)

    # Normalizza sentiment_score come media
    for ticker, data in ticker_data.items():
        if data["mentions"] > 0:
            data["sentiment_score"] = round(data["sentiment_score"] / data["mentions"], 3)

    return ticker_data


# ─────────────────────────────────────────────────────────────────────────────
# ANALISI MACRO  —  interpreta le news in output per AG2
# ─────────────────────────────────────────────────────────────────────────────

def analyze_macro(articles: list, ticker_signals: dict = None,
                  reddit_articles: list = None,
                  stocktwits_articles: list = None,
                  twitter_articles: list = None) -> dict:
    """Interpreta le news filtrate e produce segnali macro per AG2."""
    titles      = " ".join([a["title"].lower() for a in articles[:30]])
    all_text    = " ".join([a["title"].lower() + " " + a.get("summary", "").lower()
                            for a in articles])

    # Bias generale
    risk_off_signals = ["recession", "war", "crash", "inflation", "hike", "crisis"]
    risk_on_signals  = ["rally", "recovery", "cut", "stimulus", "growth", "boom"]
    risk_off_count   = sum(1 for w in risk_off_signals if w in titles)
    risk_on_count    = sum(1 for w in risk_on_signals  if w in titles)
    macro_bias       = "risk-off" if risk_off_count > risk_on_count else "risk-on"

    # Settori boostati
    sector_map = {
        "defense" : ["war", "military", "nato", "defense", "weapon"],
        "energy"  : ["oil", "gas", "opec", "energy", "pipeline"],
        "tech"    : ["ai", "semiconductor", "nvidia", "tech", "chip"],
        "gold"    : ["gold", "safe haven", "inflation hedge"],
        "pharma"  : ["fda", "drug", "vaccine", "clinical trial"],
        "finance" : ["bank", "fed", "rate", "ecb", "interest"],
    }
    boosted = []
    for sector, kws in sector_map.items():
        if any(kw in titles for kw in kws):
            boosted.append(sector)

    # Fed/ECB stance
    fed_hawkish = any(w in titles for w in ["hike", "hawkish", "tightening", "powell"])
    ecb_hawkish = any(w in titles for w in ["ecb", "lagarde", "hawkish", "hike"])

    # Risk level 1-10
    risk_level = min(10, risk_off_count * 2)

    # Fear / Greed count su tutti gli articoli
    fear_count  = sum(1 for w in FEAR_KEYWORDS  if w in all_text)
    greed_count = sum(1 for w in GREED_KEYWORDS if w in all_text)

    # Social sentiment (Reddit + StockTwits + Twitter aggregati)
    social_arts = []
    if reddit_articles:
        social_arts.extend(reddit_articles)
    if stocktwits_articles:
        social_arts.extend(stocktwits_articles)
    if twitter_articles:
        social_arts.extend(twitter_articles)

    social_sentiment = 0.5  # default neutro
    if social_arts:
        bullish_count = sum(1 for a in social_arts if a.get("sentiment") == "bullish")
        total_with_s  = sum(1 for a in social_arts if a.get("sentiment") in ("bullish", "bearish"))
        if total_with_s > 0:
            social_sentiment = round(bullish_count / total_with_s, 3)

    # News velocity: articoli nelle ultime 6h vs 24h
    now = datetime.now()
    cutoff_6h  = now - timedelta(hours=6)
    cutoff_24h = now - timedelta(hours=24)
    count_6h   = 0
    count_24h  = 0
    for a in articles:
        date_str = a.get("date", "")
        if not date_str:
            continue
        try:
            # Prova parsing flessibile
            from email.utils import parsedate_to_datetime
            pub = parsedate_to_datetime(date_str).replace(tzinfo=None)
        except Exception:
            try:
                pub = datetime.fromisoformat(date_str[:19])
            except Exception:
                continue
        if pub >= cutoff_24h:
            count_24h += 1
        if pub >= cutoff_6h:
            count_6h += 1

    news_velocity = round(count_6h / max(count_24h, 1), 3)

    # Top 10 trending tickers
    trending_tickers = []
    if ticker_signals:
        sorted_tickers = sorted(
            ticker_signals.items(),
            key=lambda x: x[1]["mentions"],
            reverse=True,
        )[:10]
        for ticker, data in sorted_tickers:
            sentiment_label = "neutral"
            if data["sentiment_score"] > 0.2:
                sentiment_label = "bullish"
            elif data["sentiment_score"] < -0.2:
                sentiment_label = "bearish"
            trending_tickers.append({
                "ticker"   : ticker,
                "mentions" : data["mentions"],
                "sentiment": sentiment_label,
            })

    return {
        "macro_bias"      : macro_bias,
        "sector_boosts"   : boosted,
        "central_banks"   : {
            "fed": "hawkish" if fed_hawkish else "dovish",
            "ecb": "hawkish" if ecb_hawkish else "neutral",
        },
        "risk_level"      : risk_level,
        "social_sentiment": social_sentiment,
        "trending_tickers": trending_tickers,
        "fear_signals"    : fear_count,
        "greed_signals"   : greed_count,
        "news_velocity"   : news_velocity,
    }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN  —  funzione chiamata da scheduler.py e da AG2
# ─────────────────────────────────────────────────────────────────────────────

async def agent1_macro_news() -> dict:
    print("=" * 60)
    print("AGENTE 1 — News Macro + Social + Auto-Miglioramento")
    print("=" * 60)

    # Carica memoria agente
    kb = load_knowledge()
    kb["total_runs"] += 1
    print(f"[KB] Run #{kb['total_runs']} | Keywords: {len(kb['keywords'])} | Trusted: {len(kb['trusted_sources'])}")

    sources_used = []

    # 1. Scarica RSS
    print("\n[RSS] Scraping RSS feeds...")
    articles_rss = scrape_rss(kb)
    kb["total_news_seen"] += len(articles_rss)
    if articles_rss:
        sources_used.append("rss")

    # 2. Reddit
    print("\n[Reddit] Scraping Reddit...")
    articles_reddit = []
    try:
        articles_reddit = scrape_reddit(kb)
        if articles_reddit:
            sources_used.append("reddit")
    except Exception as e:
        logger.warning(f"[reddit] Errore inatteso: {e}")

    # 3. StockTwits
    print("\n[StockTwits] Scraping StockTwits...")
    articles_stocktwits = []
    try:
        articles_stocktwits = scrape_stocktwits(kb)
        if articles_stocktwits:
            sources_used.append("stocktwits")
    except Exception as e:
        logger.warning(f"[stocktwits] Errore inatteso: {e}")

    # 4. Twitter (opzionale)
    print("\n[Twitter] Scraping Twitter/X (opzionale)...")
    articles_twitter = []
    try:
        articles_twitter = scrape_twitter(kb)
        if articles_twitter:
            sources_used.append("twitter")
    except Exception as e:
        logger.warning(f"[twitter] Errore inatteso: {e}")

    # 5. Combina e deduplica
    all_articles = articles_rss + articles_reddit + articles_stocktwits + articles_twitter
    print(f"\n[Combine] Totale grezzo combinato: {len(all_articles)} articoli")
    all_articles = deduplicate_articles(all_articles)
    print(f"[Dedup]   Dopo deduplicazione: {len(all_articles)} articoli")

    # 6. Filtra + auto-learn
    print("\n[Filter] Filtro intelligente...")
    articles_filtered = filter_relevant_news(all_articles, kb)

    # 7. Estrai ticker
    ticker_signals = extract_tickers(articles_filtered)
    print(f"[Tickers] Ticker trovati: {len(ticker_signals)}")

    # 8. Analisi macro estesa
    macro = analyze_macro(
        articles_filtered,
        ticker_signals=ticker_signals,
        reddit_articles=articles_reddit,
        stocktwits_articles=articles_stocktwits,
        twitter_articles=articles_twitter,
    )

    print(f"\n[Macro] Bias        : {macro['macro_bias'].upper()}")
    print(f"[Macro] Settori     : {macro['sector_boosts']}")
    print(f"[Macro] Fed/ECB     : {macro['central_banks']}")
    print(f"[Macro] Risk Level  : {macro['risk_level']}/10")
    print(f"[Macro] Social Sent.: {macro['social_sentiment']:.2f}")
    print(f"[Macro] Velocity    : {macro['news_velocity']:.2f}")
    print(f"[Macro] Fear/Greed  : {macro['fear_signals']}/{macro['greed_signals']}")

    # 9. Costruisci output arricchito
    output = {
        "timestamp"        : datetime.now().isoformat(),
        "run_number"       : kb["total_runs"],
        "news_raw"         : len(articles_rss),
        "news_filtered"    : len(articles_filtered),
        # Campi macro esistenti (backward compat)
        "macro_bias"       : macro["macro_bias"],
        "sector_boosts"    : macro["sector_boosts"],
        "central_banks"    : macro["central_banks"],
        "risk_level"       : macro["risk_level"],
        "top_news"         : [
            {
                "title"    : a["title"],
                "source"   : a["source"],
                "score"    : a["score"],
                "sentiment": a.get("sentiment", "neutral"),
            }
            for a in articles_filtered[:10]
        ],
        "keywords_count"   : len(kb["keywords"]),
        # Nuovi campi
        "ticker_signals"   : ticker_signals,
        "social_sentiment" : macro["social_sentiment"],
        "trending_tickers" : macro["trending_tickers"],
        "fear_greed_news"  : {
            "fear" : macro["fear_signals"],
            "greed": macro["greed_signals"],
        },
        "sources_used"     : sources_used,
        "reddit_posts"     : len(articles_reddit),
        "stocktwits_msgs"  : len(articles_stocktwits),
        "twitter_tweets"   : len(articles_twitter),
        "news_velocity"    : macro["news_velocity"],
    }

    # 10. Salva output
    os.makedirs("data", exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    # Aggiorna memoria (storico run)
    kb["run_history"].append({
        "date"           : datetime.now().isoformat(),
        "news_raw"       : len(articles_rss),
        "news_filtered"  : len(articles_filtered),
        "macro_bias"     : macro["macro_bias"],
        "failed_sources" : [n for n in RSS_FEEDS if n not in kb["trusted_sources"]],
    })
    kb["run_history"] = kb["run_history"][-30:]
    save_knowledge(kb)

    # Learning module (fallback silenzioso)
    try:
        from learning_orchestrator import LearningOrchestrator
        orch   = LearningOrchestrator()
        regime = orch.get_current_regime()
        logger.info(f"[agent1] News context pronto per regime={regime}")
    except Exception:
        pass

    # Stats finali a console
    print(f"\n[Stats] Sources usate    : {sources_used}")
    print(f"[Stats] Totale articoli  : {len(articles_filtered)}")
    print(f"[Stats] Reddit posts     : {len(articles_reddit)}")
    print(f"[Stats] StockTwits msgs  : {len(articles_stocktwits)}")
    print(f"[Stats] Twitter tweets   : {len(articles_twitter)}")
    print(f"[Stats] Ticker signals   : {len(ticker_signals)}")
    print(f"\n[Done] AG1 COMPLETATO — Output: {OUTPUT_PATH}")
    print("=" * 60)

    return output


if __name__ == "__main__":
    asyncio.run(agent1_macro_news())
