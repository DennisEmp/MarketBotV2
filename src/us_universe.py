# ─────────────────────────────────────────────────────────────────────────────
# src/us_universe.py — Universo USA pulito (~1800-2000 ticker)
#
# Fonti:
#   1. S&P 500  — GitHub dataset (già usato, affidabile)
#   2. S&P 400 MidCap — Wikipedia
#   3. S&P 600 SmallCap — Wikipedia
#   4. Extra curata — ~300 growth/momentum stock fuori dall'S&P ma attivamente
#      seguiti da trader istituzionali e retail
#
# Esclusi:
#   - ETF (nessun suffisso, ma filtro esplicito su nomi noti)
#   - Crypto (COIN, MSTR, MARA, RIOT esclusi dalla extra — già in S&P o no)
#   - Titoli esteri (nessun suffisso .MI .DE .PA ecc.)
#   - Delisted noti (lista statica aggiornabile)
# ─────────────────────────────────────────────────────────────────────────────

import io
import logging
import time

import pandas as pd
import requests

logger = logging.getLogger(__name__)

# ── Ticker noti come delisted / acquisiti / falliti ──────────────────────────
_DELISTED = {
    "SQ","HES","PXD","SGEN","IRBT","IOTV","LILM","EVTOL","BLDE","MPNP",
    "GATO","LTHM","NOVA","VSLR","SPWR","RIDE","NKLA","HYLN","GOEV","XL",
    "AMZO","AAOX","HLXX","IBX","NBRG","MUZE","NOEQ","HLF","TWTR","FB",
    "CELG","AGN","RTN","UTX","BEAM","EDIT","FATE","RCKT",
}

# ── ETF comuni che potrebbero filtrare via come azioni ────────────────────────
_ETF_NAMES = {
    "SPY","QQQ","IWM","DIA","VTI","VOO","IVV","GLD","SLV","USO","TLT",
    "HYG","LQD","EFA","EEM","VEA","VWO","XLF","XLK","XLE","XLV","XLI",
    "XLY","XLP","XLU","XLRE","XLB","XLC","ARKK","ARKW","ARKG","ARKF",
    "SOXX","SMH","IBB","XBI","KRE","KBE","ITB","XHB","XRT","MSOS",
    "TQQQ","SQQQ","SPXL","SPXS","SOXL","SOXS","UVXY","VXX","SVXY",
    "JETS","AWAY","BETZ","HERO","ESPO","NERD","CLOU","SKYY","WCLD",
    "ICLN","QCLN","TAN","BLOK","BTCO","IBIT","FBTC","GBTC",
}

# ── Extra curata: growth/momentum stocks fuori dall'S&P ma molto seguiti ──────
_EXTRA_CURATED = [
    # AI & Semiconduttori (non ancora in S&P o recenti aggiunte)
    "PLTR","SMCI","ARM","ASML","TSM","SOUN","BBAI","GFAI","CEVA","AMBA",
    "AEHR","ONTO","ACLS","COHU","FORM","MKSI","WOLF","ENTG","LSCC","MCHP",

    # Cloud & Cybersecurity growth
    "ZS","NET","CRWD","PANW","OKTA","DDOG","SNOW","MDB","CFLT","GTLB",
    "ESTC","FROG","DT","HUBS","FRSH","DOCN","MNDY","BILL","BRZE",

    # Fintech
    "AFRM","UPST","SOFI","LC","DAVE","HOOD","IREN","COUR","LMND",

    # Biotech high-interest
    "MRNA","BNTX","ALNY","INCY","EXEL","CRSP","NTLA","PACB","ILMN",
    "RXRX","VERA","IMVT","ROIV","KROS","ARWR","ACAD","FOLD","PTGX",
    "NRIX","REGN","VRTX","SRPT","BMRN","RARE","BLUE","IONS","PRAX",

    # EV & Clean Energy (ancora liquidi)
    "RIVN","LCID","NIO","XPEV","LI","TSLA","CHPT","BLNK","EVGO","WKHS",
    "GOEV","ARVL","FSR","SOLO","AYRO","KNDI",
    "ENPH","SEDG","FSLR","RUN","ARRY","BE","PLUG","STEM","FLNC",

    # Space & Defense tech
    "RKLB","ASTS","LUNR","MNTS","SPCE","JOBY","ACHR","LILM",
    "KTOS","AXON","CACI","LDOS","SAIC",

    # Consumer/Social growth
    "SNAP","PINS","RDDT","BMBL","MTCH","SPOT","DKNG","PENN","GENI",
    "SKLZ","GLBE","CART","CELH","NTST","ELF","HIMS",

    # Commodity & Materials growth
    "MP","UUUU","DNN","CCJ","UEC","NXE","LEU","URG",
    "LAC","LICY","ABML","ALTM","GFAI",

    # Healthcare growth
    "TDOC","ACCD","HIMS","DOCS","OSCR","ALHC","CANO","CLOV",

    # REIT tech/industrial
    "IIPR","COLD","STAG","REXR","EGP","FR","TRNO",

    # Financial growth
    "AEIS","CSWC","MAIN","ARCC","OBDC","GBDC","HTGC","TPVG",
    "COIN","MSTR","MARA","RIOT","CLSK","HUT","WULF","CORZ",

    # Momentum & popular trades
    "GME","AMC","BBBY","EXPR","FIZZ","OLPX","LAZR","VLDR","OUST",
    "MVST","NKLA","HYLN","INDI","XOS","CENAQ",

    # Industrial/Infrastructure
    "GNRC","ATEC","ESAB","GTLS","RBC","AIXI","GFF","IIIN",

    # Insurance & Financial
    "RYAN","AON","MMC","HIG","CB","TRV","WR","RLI","KMPR",
]


def _fetch_nasdaq_trader(url: str, label: str) -> list:
    """
    Scarica un CSV da NASDAQ Trader (nasdaqlisted.txt o otherlisted.txt).
    Usa la colonna 'ETF' per escludere ETF in modo preciso.
    Esclude anche warrant (W), rights (R), units (U), SPAC.
    """
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        df = pd.read_csv(io.StringIO(resp.text), sep="|")

        # Normalizza nome colonne
        df.columns = [c.strip() for c in df.columns]

        # Trova colonna ticker
        sym_col = next(
            (c for c in df.columns if c.lower() in ("symbol", "act symbol", "ticker")),
            None
        )
        if not sym_col:
            logger.warning(f"[us_universe] {label}: colonna Symbol non trovata")
            return []

        # Trova colonna ETF (se presente)
        etf_col = next((c for c in df.columns if "etf" in c.lower()), None)

        tickers = []
        for _, row in df.iterrows():
            t = str(row[sym_col]).strip().upper()
            # Filtri base
            if not (1 <= len(t) <= 5 and t.isalpha()):
                continue
            if t in _ETF_NAMES or t in _DELISTED:
                continue
            # Filtro ETF tramite colonna dedicata
            if etf_col and str(row.get(etf_col, "N")).strip().upper() == "Y":
                continue
            # Filtro warrant/rights/units/test
            if t.endswith(("W", "R", "U")) or "TEST" in t or "ZZT" in t:
                continue
            tickers.append(t)

        logger.info(f"[us_universe] {label}: {len(tickers)} ticker (equity puri)")
        return tickers
    except Exception as e:
        logger.warning(f"[us_universe] {label} fallito: {e}")
        return []


def _fetch_sp500() -> list:
    """S&P 500 da GitHub dataset (stessa fonte già usata in screener.py)."""
    try:
        resp = requests.get(
            "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv",
            timeout=15
        )
        df = pd.read_csv(io.StringIO(resp.text))
        col = next((c for c in df.columns if "symbol" in c.lower() or "ticker" in c.lower()), None)
        if not col:
            return []
        tickers = [str(s).strip().upper().replace(".", "-") for s in df[col].dropna()]
        tickers = [t for t in tickers if 1 <= len(t) <= 6 and t not in _ETF_NAMES]
        logger.info(f"[us_universe] S&P 500: {len(tickers)} ticker")
        return tickers
    except Exception as e:
        logger.warning(f"[us_universe] S&P 500 fallito: {e}")
        return []


def _fetch_sp_index_wikipedia(url: str, label: str) -> list:
    """
    Scarica i componenti di un indice S&P dalla pagina Wikipedia.
    Usa pandas.read_html() che funziona con lxml o html5lib.
    """
    try:
        headers = {"User-Agent": "Mozilla/5.0 (MarketBot research tool)"}
        resp = requests.get(url, headers=headers, timeout=20)
        tables = pd.read_html(io.StringIO(resp.text))

        tickers = []
        for table in tables:
            # Cerca la colonna con il ticker
            col = next(
                (c for c in table.columns
                 if any(k in str(c).lower() for k in ["ticker", "symbol", "stock"])),
                None
            )
            if col and len(table) > 50:  # tabella abbastanza grande = quella giusta
                for val in table[col].dropna():
                    t = str(val).strip().upper().replace(".", "-")
                    if 1 <= len(t) <= 6 and t.isalpha() and t not in _ETF_NAMES:
                        tickers.append(t)
                break

        logger.info(f"[us_universe] {label}: {len(tickers)} ticker")
        return tickers
    except Exception as e:
        logger.warning(f"[us_universe] {label} Wikipedia fallito: {e}")
        return []


def _fetch_sp400() -> list:
    return _fetch_sp_index_wikipedia(
        "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
        "S&P 400 MidCap"
    )


def _fetch_sp600() -> list:
    return _fetch_sp_index_wikipedia(
        "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies",
        "S&P 600 SmallCap"
    )


def fetch_us_universe() -> list:
    """
    Ritorna lista pulita di ~3000 ticker azionari USA (Russell 3000 standard).
    Fonti in ordine di priorità:
      1. Russell 1000 (iShares IWB) — top 1000 per market cap
      2. Russell 2000 (iShares IWM) — posizioni 1001-3000
      3. S&P 500 da GitHub (fallback se Russell non disponibile)
      4. S&P 400 + S&P 600 da Wikipedia (fallback)
      5. Extra curata — growth stock fuori dagli indici
    Nessun ETF, nessun ticker estero, nessun delisted.
    """
    seen = set()
    result = []

    def add(tickers: list):
        for t in tickers:
            t = str(t).strip().upper()
            if (t and t not in seen
                    and t not in _DELISTED
                    and t not in _ETF_NAMES
                    and "." not in t
                    and 1 <= len(t) <= 5):
                seen.add(t)
                result.append(t)

    logger.info("[us_universe] Costruzione universo USA...")

    # ── Tier 1: S&P 1500 (base istituzionale) ────────────────────────────────
    add(_fetch_sp500())
    time.sleep(0.5)
    add(_fetch_sp400())
    time.sleep(0.5)
    add(_fetch_sp600())
    time.sleep(0.5)

    # ── Tier 2: NASDAQ listed (con filtro ETF preciso) ────────────────────────
    add(_fetch_nasdaq_trader(
        "https://www.nasdaqtrader.com/dynamic/symdir/nasdaqlisted.txt",
        "NASDAQ Listed"
    ))
    time.sleep(0.5)

    # ── Tier 3: NYSE / AMEX / ARCA listed ────────────────────────────────────
    add(_fetch_nasdaq_trader(
        "https://www.nasdaqtrader.com/dynamic/symdir/otherlisted.txt",
        "NYSE/AMEX/ARCA"
    ))
    time.sleep(0.5)

    # ── Extra curata: growth/momentum fuori dagli indici ─────────────────────
    add(_EXTRA_CURATED)

    logger.info(f"[us_universe] ✅ Universo USA finale: {len(result)} ticker")
    return result
