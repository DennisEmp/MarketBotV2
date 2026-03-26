import json
import os
import logging
from datetime import datetime
import yfinance as yf

BLACKLIST_PATH = "data/blacklist.json"

# ── Cache in memoria ──────────────────────────────────────────────────────────
_cache: dict | None = None


def _load() -> dict:
    global _cache
    if _cache is None:
        if not os.path.exists(BLACKLIST_PATH):
            _cache = {}
        else:
            with open(BLACKLIST_PATH, "r") as f:
                _cache = json.load(f)
    return _cache


def _save(data: dict):
    global _cache
    _cache = data
    os.makedirs("data", exist_ok=True)
    with open(BLACKLIST_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def reload_cache():
    """Forza il ricaricamento da disco — chiamare una volta ad inizio run."""
    global _cache
    _cache = None
    _load()


# ── API pubblica ──────────────────────────────────────────────────────────────

def is_blacklisted(ticker: str) -> bool:
    return ticker in _load()


def add_to_blacklist(ticker: str, reason: str = "unknown"):
    data = _load()
    if ticker not in data:
        data[ticker] = {
            "added":      datetime.now().isoformat(),
            "reason":     reason,
            "failures":   1,
            "last_check": datetime.now().isoformat()
        }
        logging.debug(f"[blacklist] ➕ {ticker} aggiunto ({reason})")
    else:
        data[ticker]["failures"]  += 1
        data[ticker]["last_check"] = datetime.now().isoformat()
    _save(data)


def remove_from_blacklist(ticker: str):
    data = _load()
    if ticker in data:
        del data[ticker]
        _save(data)
        logging.info(f"[blacklist] ✅ {ticker} rimosso — tornato attivo")


def get_blacklist() -> dict:
    return _load()


def check_and_clean_blacklist() -> dict:
    """
    Testa tutti i ticker in blacklist.
    Restituisce {"recovered": [...], "still_dead": [...]}
    """
    reload_cache()  # parte sempre da dati freschi
    data = _load()

    if not data:
        logging.info("[blacklist] ✅ Blacklist vuota, nulla da controllare.")
        return {"recovered": [], "still_dead": []}

    recovered  = []
    still_dead = []

    logging.info(f"[blacklist] 🔍 Controllo {len(data)} ticker in blacklist...")

    for ticker in list(data.keys()):
        try:
            raw = yf.download(
                ticker, period="5d", interval="1d",
                progress=False, auto_adjust=True
            )
            if (raw is not None
                    and len(raw) >= 1
                    and raw["Close"].dropna().shape[0] > 0):
                remove_from_blacklist(ticker)
                recovered.append(ticker)
            else:
                data[ticker]["failures"]  += 1
                data[ticker]["last_check"] = datetime.now().isoformat()
                still_dead.append(ticker)
        except Exception:
            data[ticker]["failures"]  += 1
            data[ticker]["last_check"] = datetime.now().isoformat()
            still_dead.append(ticker)

    _save(data)
    logging.info(
        f"[blacklist] ✅ Recuperati: {len(recovered)} | "
        f"Ancora morti: {len(still_dead)}"
    )
    return {"recovered": recovered, "still_dead": still_dead}
