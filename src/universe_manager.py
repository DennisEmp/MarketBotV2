# ─────────────────────────────────────────────────────────────────────────────
# src/universe_manager.py — Global ticker universe (~50k) + weekly liquidity cache
# ─────────────────────────────────────────────────────────────────────────────
#
# Due livelli:
#   Tier 1 (settimanale, domenica 01:00):
#     fetch_global_universe() → ~50k ticker da tutte le fonti
#     refresh_liquidity_cache(universe) → scarica 5d volume per tutti, salva
#     quelli liquidi in data/liquid_cache.json
#
#   Tier 2 (giornaliero, ogni Agent2):
#     get_tradeable_universe() → legge cache → ~3-5k ticker già pre-filtrati
#     Se cache assente/scaduta → fallback vecchio metodo (prefilter_by_volume)
#
# Fonti ticker:
#   US   : NASDAQ Trader (già in screener.py) + SEC EDGAR company_tickers.json
#   AU   : ASX Listed Companies CSV
#   IN   : NSE India EQUITY_L.csv
#   CA   : lista curata TSX/TSXV
#   EU/UK: espansione lista curata
#   LatAm: Brasile B3 + Messico BMV curata
#   Altri: già coperti da curated lists in screener.py
# ─────────────────────────────────────────────────────────────────────────────

import io
import json
import logging
import os
import time
from datetime import datetime, timedelta

import requests
import yfinance as yf
import pandas as pd

from src.blacklist import is_blacklisted

logger = logging.getLogger(__name__)

LIQUID_CACHE_PATH  = "data/liquid_cache.json"
CACHE_MAX_AGE_DAYS = 7       # giorni prima che la cache venga considerata scaduta
MIN_VOL_USA        = 500_000
MIN_VOL_FOREIGN    = 50_000
MIN_ATR_PCT        = 0.30    # escludi titoli con movimento < 0.3% al giorno


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 1 — Fetch ticker da fonti globali
# ═════════════════════════════════════════════════════════════════════════════

def _fetch_sec_edgar() -> list:
    """US: tutti i titoli registrati SEC (~12.000 aziende pubbliche)."""
    try:
        resp = requests.get(
            "https://www.sec.gov/files/company_tickers.json",
            headers={"User-Agent": "MarketBot/1.0 (trading research)"},
            timeout=15
        )
        data = resp.json()
        tickers = []
        for item in data.values():
            t = str(item.get("ticker", "")).strip().upper()
            if (1 <= len(t) <= 5
                    and t.isalpha()
                    and not is_blacklisted(t)):
                tickers.append(t)
        logger.info(f"[universe] SEC EDGAR: {len(tickers)} ticker")
        return tickers
    except Exception as e:
        logger.warning(f"[universe] SEC EDGAR fallito: {e}")
        return []


def _fetch_asx_australia() -> list:
    """Australia: ASX Listed Companies CSV (~2.200 aziende, suffix .AX)."""
    try:
        resp = requests.get(
            "https://www.asx.com.au/asx/research/ASXListedCompanies.csv",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=15
        )
        # Prima riga è metadata ASX → skiprows=1
        df = pd.read_csv(io.StringIO(resp.text), skiprows=1)
        col = next((c for c in df.columns if "asx" in c.lower() and "code" in c.lower()), None)
        if not col:
            col = next((c for c in df.columns if "code" in c.lower()), None)
        if not col:
            return []
        tickers = []
        for s in df[col].dropna():
            t = str(s).strip().upper()
            if 1 <= len(t) <= 5 and t.isalpha():
                tickers.append(t + ".AX")
        logger.info(f"[universe] ASX Australia: {len(tickers)} ticker")
        return tickers
    except Exception as e:
        logger.warning(f"[universe] ASX fallito: {e}")
        return []


def _fetch_nse_india() -> list:
    """India: NSE equity list (~2.000 aziende, suffix .NS)."""
    try:
        resp = requests.get(
            "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
            headers={
                "User-Agent": "Mozilla/5.0",
                "Referer": "https://www.nseindia.com/"
            },
            timeout=20
        )
        df = pd.read_csv(io.StringIO(resp.text))
        col = next((c for c in df.columns if "symbol" in c.lower()), None)
        if not col:
            return []
        tickers = []
        for s in df[col].dropna():
            t = str(s).strip().upper()
            if 1 <= len(t) <= 15 and not t.endswith("-BE"):
                tickers.append(t + ".NS")
        logger.info(f"[universe] NSE India: {len(tickers)} ticker")
        return tickers
    except Exception as e:
        logger.warning(f"[universe] NSE India fallito: {e}")
        return []


def _get_canada_curated() -> list:
    """Canada TSX/TSXV: lista curata ~250 aziende, suffix .TO / .V"""
    tsx = [
        # Banking & Insurance
        "RY.TO","TD.TO","BNS.TO","BMO.TO","CM.TO","NA.TO","MFC.TO","SLF.TO",
        "GWO.TO","FFH.TO","POW.TO","IAG.TO","EQB.TO","CWB.TO","LB.TO",
        # Oil & Gas
        "CNQ.TO","CVE.TO","SU.TO","IMO.TO","TOU.TO","ARX.TO","ERF.TO","PEY.TO",
        "MEG.TO","BTE.TO","TVE.TO","CPG.TO","WCP.TO","POU.TO","BIR.TO",
        # Pipelines
        "ENB.TO","TRP.TO","PPL.TO","KEY.TO","GEI.TO","SPB.TO",
        # Gold & Silver
        "ABX.TO","AEM.TO","FNV.TO","K.TO","YRI.TO","PVG.TO","AG.TO",
        "NGT.TO","OR.TO","MAG.TO","WPM.TO","EDR.TO","SSL.TO","CG.TO",
        # Base Metals
        "LUN.TO","TCK-B.TO","FM.TO","CS.TO","PAAS.TO","HBM.TO","ERO.TO",
        # Uranium
        "CCO.TO","DML.TO","NXE.TO","FCU.TO","URE.TO",
        # Tech
        "SHOP.TO","CSU.TO","OTEX.TO","BB.TO","LSPD.TO","KXS.TO","DCBO.TO",
        "DSG.TO","NVEI.TO","REAL.TO","CAND.TO","ALYA.TO","TSAT.TO","PHO.TO",
        # Cannabis
        "ACB.TO","WEED.TO","OGI.TO","CRON.TO","VFF.TO","APHA.TO",
        # Pharma/Healthcare
        "WELL.TO","CXI.TO","LOIS.TO","PMED.TO","CTE.TO",
        # Industrials/Rail
        "CNR.TO","CP.TO","FTT.TO","WSP.TO","STN.TO","SNC.TO","MDA.TO",
        # Retail/Consumer
        "ATD.TO","MRU.TO","L.TO","EMP-A.TO","CTC-A.TO","DOL.TO","PBH.TO",
        "QSR.TO","MTY.TO","SRU-UN.TO","BYD.TO",
        # REITs
        "REI-UN.TO","HR-UN.TO","CHP-UN.TO","SRU-UN.TO","CAR-UN.TO",
        "AP-UN.TO","GRT-UN.TO","AAR-UN.TO","NWH-UN.TO","SMU-UN.TO",
        # Utilities & Telecom
        "FTS.TO","EMA.TO","H.TO","BCE.TO","T.TO","RCI-B.TO","QBR-B.TO",
        # Alternative Asset Managers
        "BAM.TO","BN.TO","BIP-UN.TO","BEP-UN.TO","BIPC.TO","BEPC.TO",
        # ETF Canada
        "XIU.TO","XIC.TO","ZSP.TO","VFV.TO","HXT.TO","XEF.TO","ZEB.TO",
    ]
    tsxv = [
        "LME.V","MAX.V","PGM.V","SVM.V","GGD.V","AMX.V","TUF.V","TLIS.V",
        "OGC.V","VGX.V","RZZ.V","PGM.V","AAZ.V","VEN.V","VLT.V",
    ]
    return tsx + tsxv


def _get_latam_curated() -> list:
    """LatAm: Brasile B3 + Messico BMV top aziende."""
    brazil = [
        "VALE3.SA","PETR4.SA","PETR3.SA","ITUB4.SA","BBDC4.SA","ABEV3.SA",
        "B3SA3.SA","WEGE3.SA","RENT3.SA","MGLU3.SA","VBBR3.SA","NTCO3.SA",
        "SUZB3.SA","LREN3.SA","BEEF3.SA","ELET3.SA","ELET6.SA","CSAN3.SA",
        "RDOR3.SA","HAPV3.SA","SBSP3.SA","CMIN3.SA","CSNA3.SA","USIM5.SA",
        "GGBR4.SA","PRIO3.SA","RECV3.SA","3R3.SA","RRRP3.SA","CYRE3.SA",
        "MRVE3.SA","EVEN3.SA","EZTC3.SA","JHSF3.SA","EGIE3.SA","ENEV3.SA",
        "TAEE11.SA","CPFE3.SA","TRPL4.SA","VIVT3.SA","TIMS3.SA","RAIZ4.SA",
        "AZUL4.SA","GOLL4.SA","EMBR3.SA","EMAE4.SA","SMTO3.SA","TOTS3.SA",
    ]
    mexico = [
        "AMXL.MX","FEMSAUBD.MX","WALMEX*.MX","GFNORTEO.MX","CEMEXCPO.MX",
        "GMEXICOB.MX","ALFAA.MX","GRUMAB.MX","BIMBOA.MX","KIMBERA.MX",
        "TLEVICPO.MX","PINFRA*.MX","GAPB.MX","OMAB.MX","ASURB.MX",
        "CHDRAUIB.MX","LABB.MX","MEGACPO.MX","ORBIA*.MX","VOLARA.MX",
    ]
    return brazil + mexico


def _get_extra_europe_curated() -> list:
    """Europa: espansione oltre le liste già in screener.py."""
    # Scandinavia extra
    scandinavia = [
        "CARL-B.CO","NZYM-B.CO","ROCK-B.CO","DEMANT.CO","NNIT.CO",
        "NOVO-B.CO","CHR.CO","COLO-B.CO","GN.CO","NETC.CO",
        "EQNR.OL","MOWI.OL","SCATC.OL","NEL.OL","REC.OL","SATS.OL",
        "SUBC.OL","WWL.OL","KAHOT.OL","MPCC.OL","GOGL.OL","2020.OL",
        "VOLV-A.ST","INVE-A.ST","SWMA.ST","TELIA.ST","NDA-SE.ST",
        "ABB.ST","ALFA.ST","HUSQ-B.ST","LIAB.ST","NIBE-B.ST",
    ]
    # Central & Eastern Europe
    cee = [
        "PKN.WA","PZU.WA","PKO.WA","KGH.WA","LPP.WA","CDR.WA",
        "PGE.WA","PEKAO.WA","SPL.WA","ATC.WA","CPS.WA","DNP.WA",
        "OPF.OL","STB.OL","BWLPG.OL",
        "ERSTE.VI","OMV.VI","VER.VI","AMS.VI","CAI.VI","POST.VI",
        "RBI.VI","SBO.VI","TKA.VI","VIG.VI","WIE.VI",
    ]
    # Svizzera extra
    swiss_extra = [
        "ABBN.SW","CSGN.SW","UBS.SW","CLTN.SW","LOGN.SW","PGHN.SW",
        "CFR.SW","BAER.SW","KNIN.SW","LISN.SW","CMBN.SW","BUCN.SW",
        "DKSH.SW","HIAG.SW","MOBN.SW","IMPN.SW","SIGN.SW",
    ]
    # Spagna extra
    spain_extra = [
        "ACS.MC","FER.MC","ACX.MC","CLNX.MC","MRL.MC","VIS.MC",
        "NTGY.MC","RED.MC","ENG.MC","COL.MC","LOG.MC","MVC.MC",
        "IDR.MC","PHM.MC","TRE.MC","SOL.MC","CIE.MC",
    ]
    # Paesi Bassi extra
    nl_extra = [
        "RAND.AS","HEIA.AS","URW.AS","AKZA.AS","DSM.AS","IMCD.AS",
        "BESI.AS","GLPG.AS","BRNL.AS","TKWY.AS","QIAGEN.AS",
    ]
    return scandinavia + cee + swiss_extra + spain_extra + nl_extra


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 2 — Universo globale unificato
# ═════════════════════════════════════════════════════════════════════════════

def fetch_global_universe() -> list:
    """
    Universo USA pulito: S&P 500 + S&P 400 + S&P 600 + extra curata.
    ~1800-2000 ticker azionari USA, niente ETF, niente esteri.
    """
    from src.us_universe import fetch_us_universe

    all_tickers = fetch_us_universe()

    # Deduplicazione + blacklist check
    seen, unique = set(), []
    for t in all_tickers:
        t = str(t).strip().upper()
        if t and t not in seen and not is_blacklisted(t):
            seen.add(t)
            unique.append(t)

    logger.info(f"[universe] 🇺🇸 Universo USA: {len(unique)} ticker")
    return unique


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 3 — Liquidity cache (refresh settimanale)
# ═════════════════════════════════════════════════════════════════════════════

def _load_cache() -> dict | None:
    """Carica cache se esiste ed è < CACHE_MAX_AGE_DAYS giorni vecchia."""
    if not os.path.exists(LIQUID_CACHE_PATH):
        return None
    try:
        with open(LIQUID_CACHE_PATH, "r") as f:
            cache = json.load(f)
        updated = datetime.fromisoformat(cache.get("updated", "2000-01-01"))
        if datetime.now() - updated > timedelta(days=CACHE_MAX_AGE_DAYS):
            logger.info("[universe] Cache scaduta — richiesto refresh.")
            return None
        return cache
    except Exception:
        return None


def refresh_liquidity_cache(universe: list = None) -> int:
    """
    Job settimanale: scarica 5d OHLCV per ~50k ticker in batch,
    mantiene solo quelli con volume sufficiente e ATR% > MIN_ATR_PCT.
    Salva data/liquid_cache.json. Ritorna numero di ticker liquidi.
    """
    if universe is None:
        universe = fetch_global_universe()

    logger.info(f"[universe] 🔄 Refresh cache su {len(universe)} ticker...")

    liquid = {}
    batch_size = 200
    batches = [universe[i:i+batch_size] for i in range(0, len(universe), batch_size)]
    total = len(batches)

    for idx, batch in enumerate(batches):
        if idx % 10 == 0:
            logger.info(f"[universe]   Batch {idx+1}/{total} ...")
        try:
            raw = yf.download(
                batch, period="5d", interval="1d",
                group_by="ticker", progress=False,
                auto_adjust=True, threads=True, timeout=20
            )
            if raw is None or raw.empty:
                continue

            for ticker in batch:
                try:
                    if len(batch) > 1:
                        if ticker not in raw.columns.get_level_values(0):
                            continue
                        close  = raw[ticker]["Close"].dropna()
                        volume = raw[ticker]["Volume"].dropna()
                        high   = raw[ticker]["High"].dropna()
                        low    = raw[ticker]["Low"].dropna()
                    else:
                        close  = raw["Close"].dropna()
                        volume = raw["Volume"].dropna()
                        high   = raw["High"].dropna()
                        low    = raw["Low"].dropna()

                    if len(close) < 3 or len(volume) < 3:
                        continue

                    avg_vol = float(volume.mean())
                    # Soglia volume: USA vs esteri
                    min_vol = MIN_VOL_USA if "." not in ticker else MIN_VOL_FOREIGN
                    if avg_vol < min_vol:
                        continue

                    # ATR% medio
                    if len(high) >= 2 and len(low) >= 2:
                        price = float(close.iloc[-1])
                        tr_vals = [
                            float(high.iloc[i]) - float(low.iloc[i])
                            for i in range(len(high))
                        ]
                        atr = sum(tr_vals) / len(tr_vals)
                        atr_pct = atr / price * 100 if price > 0 else 0
                    else:
                        atr_pct = 1.0

                    if atr_pct < MIN_ATR_PCT:
                        continue

                    liquid[ticker] = {
                        "avg_vol":    round(avg_vol),
                        "atr_pct":    round(atr_pct, 2),
                        "last_close": round(float(close.iloc[-1]), 2),
                    }
                except Exception:
                    continue

        except Exception as e:
            logger.debug(f"[universe] Batch {idx+1} errore: {e}")

        time.sleep(0.3)

    # Salva cache
    os.makedirs("data", exist_ok=True)
    cache = {
        "updated":      datetime.now().isoformat(),
        "next_refresh": (datetime.now() + timedelta(days=CACHE_MAX_AGE_DAYS)).isoformat(),
        "count":        len(liquid),
        "tickers":      liquid,
    }
    with open(LIQUID_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, separators=(",", ":"))

    logger.info(f"[universe] ✅ Cache salvata: {len(liquid)} ticker liquidi su {len(universe)} analizzati")
    return len(liquid)


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 4 — Universo giornaliero (usa cache se disponibile)
# ═════════════════════════════════════════════════════════════════════════════

def get_tradeable_universe(
    min_vol: int = None,
    min_atr_pct: float = MIN_ATR_PCT
) -> list:
    """
    Ritorna la lista di ticker liquidi dalla cache settimanale.
    Se la cache è assente o scaduta, esegue il refresh on-the-fly.
    Ordina per volume decrescente (i più liquidi per primi).
    """
    cache = _load_cache()

    if cache is None:
        logger.info("[universe] Cache assente — eseguo refresh (può richiedere 5-10 min)...")
        refresh_liquidity_cache()
        cache = _load_cache()

    if cache and cache.get("tickers"):
        tickers_data = cache["tickers"]

        # Applica filtri aggiuntivi se richiesti
        if min_vol or min_atr_pct > MIN_ATR_PCT:
            tickers_data = {
                t: d for t, d in tickers_data.items()
                if (not min_vol or d["avg_vol"] >= min_vol)
                and d["atr_pct"] >= min_atr_pct
            }

        # Ordina per volume (più liquidi per primi → analizzati prima)
        sorted_tickers = sorted(
            tickers_data.keys(),
            key=lambda t: tickers_data[t]["avg_vol"],
            reverse=True
        )
        logger.info(f"[universe] 📋 Universo giornaliero: {len(sorted_tickers)} ticker (da cache)")
        return sorted_tickers

    # Fallback finale: vecchio metodo
    logger.warning("[universe] Cache non disponibile — fallback a prefilter_by_volume()")
    from src.screener import fetch_universe, prefilter_by_volume
    return prefilter_by_volume(fetch_universe())


def get_cache_stats() -> dict:
    """Ritorna statistiche della cache corrente."""
    cache = _load_cache()
    if not cache:
        return {"status": "missing_or_stale"}
    return {
        "status":       "ok",
        "updated":      cache.get("updated"),
        "next_refresh": cache.get("next_refresh"),
        "count":        cache.get("count", 0),
    }
