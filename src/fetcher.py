import requests
import yfinance as yf
import pandas as pd
from io import StringIO
from datetime import datetime, date
from src.config import SECTORS, MACRO_TICKERS


def fetch_market_data() -> pd.DataFrame:
    tickers = list(SECTORS.values())
    raw = yf.download(tickers, period="2d", interval="1d",
                      group_by="ticker", progress=False, auto_adjust=True)
    if len(tickers) == 1:
        raw = {tickers[0]: raw}
    rows = []
    for label, ticker in SECTORS.items():
        try:
            closes  = raw[ticker]["Close"].dropna()
            volumes = raw[ticker]["Volume"].dropna()
            if len(closes) < 2:
                continue
            pct = (closes.iloc[-1] - closes.iloc[-2]) / closes.iloc[-2] * 100
            vol = float(volumes.iloc[-1]) * float(closes.iloc[-1])
            rows.append({
                "label":   label,
                "ticker":  ticker,
                "pct":     round(float(pct), 2),
                "vol_usd": vol,
                "price":   round(float(closes.iloc[-1]), 2)
            })
        except Exception as e:
            print(f"[fetcher] Errore su {ticker}: {e}")
    return pd.DataFrame(rows).sort_values("pct", ascending=False).reset_index(drop=True)


def fetch_macro() -> dict:
    result = {}
    for name, ticker in MACRO_TICKERS.items():
        try:
            hist   = yf.Ticker(ticker).history(period="2d")
            closes = hist["Close"].dropna()
            if len(closes) >= 2:
                pct = (closes.iloc[-1] - closes.iloc[-2]) / closes.iloc[-2] * 100
                result[name] = {
                    "price": round(float(closes.iloc[-1]), 2),
                    "pct":   round(float(pct), 2)
                }
        except Exception as e:
            print(f"[fetcher] Macro errore {name}: {e}")
    return result


def fetch_cnn_fear_greed() -> dict:
    try:
        url = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Referer": "https://www.cnn.com/"
        }
        r = requests.get(url, headers=headers, timeout=8)
        data = r.json()
        # prova entrambe le strutture possibili
        if "fear_and_greed" in data:
            val = round(float(data["fear_and_greed"]["score"]), 1)
            rat = data["fear_and_greed"]["rating"]
        elif "score" in data:
            val = round(float(data["score"]), 1)
            rat = data.get("rating", "N/A")
        else:
            print(f"[CNN F&G] struttura inattesa: {list(data.keys())}")
            return {"value": 0, "label": "N/A"}
        return {"value": val, "label": rat}
    except Exception as e:
        print(f"[CNN F&G] errore: {e}")
        return {"value": 0, "label": "N/A"}


def fetch_put_call_ratio() -> float:
    try:
        url  = "https://www.cboe.com/publish/scheduledtask/mktdata/datahouse/equitypc.csv"
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        # Salta le righe di header fino a trovare "DATE"
        lines = [l for l in resp.text.splitlines() if l.strip() and not l.startswith('"')]
        clean = "\n".join(lines)
        df    = pd.read_csv(StringIO(clean))
        df.columns = [c.strip().upper() for c in df.columns]
        col_pcr = [c for c in df.columns if "PUT" in c or "P/C" in c or "RATIO" in c]
        if not col_pcr:
            return 0.0
        val = float(df[col_pcr[0]].dropna().iloc[-1])
        return round(val, 2)
    except Exception as e:
        print(f"[Put/Call] errore: {e}")
        return 0.0



def fetch_earnings_today() -> list:
    """Earnings di oggi via yfinance — top aziende S&P 500."""
    watchlist = [
        "AAPL","MSFT","NVDA","GOOGL","AMZN","META","TSLA","JPM",
        "V","UNH","XOM","JNJ","WMT","BAC","PG","MA","HD","CVX",
        "MRK","ABBV","LLY","PEP","KO","AVGO","COST","TMO","MCD",
        "ACN","DHR","NEE","NFLX","AMD","INTC","QCOM","TXN","CRM"
    ]
    today   = date.today().strftime("%Y-%m-%d")
    results = []
    for ticker in watchlist:
        try:
            cal = yf.Ticker(ticker).calendar
            if cal is None or cal.empty:
                continue
            # Earnings Date può essere colonna o indice
            if "Earnings Date" in cal.columns:
                ed = str(cal["Earnings Date"].iloc[0])[:10]
            elif "Earnings Date" in cal.index:
                ed = str(cal.loc["Earnings Date"].iloc[0])[:10]
            else:
                continue
            if ed == today:
                info = yf.Ticker(ticker).info
                results.append({
                    "ticker": ticker,
                    "name":   info.get("shortName", ticker),
                    "eps_est": info.get("forwardEps", "N/A")
                })
        except Exception:
            continue
    return results


def fetch_economic_calendar() -> list:
    """Calendario macro da investing.com RSS (gratuito, no key)."""
    try:
        url = "https://www.investing.com/rss/economic_calendar.rss"
        headers = {"User-Agent": "Mozilla/5.0"}
        r = requests.get(url, headers=headers, timeout=8)
        events = []
        import xml.etree.ElementTree as ET
        root = ET.fromstring(r.content)
        for item in root.findall(".//item")[:8]:
            title = item.findtext("title", "").strip()
            desc  = item.findtext("description", "").strip()
            if title:
                events.append({"title": title, "desc": desc})
        return events
    except Exception as e:
        print(f"[fetcher] Economic calendar errore: {e}")
        return []


def fetch_copper_gold_ratio() -> dict:
    try:
        copper = yf.Ticker("HG=F").history(period="5d")["Close"].dropna()
        gold   = yf.Ticker("GC=F").history(period="5d")["Close"].dropna()
        if len(copper) >= 2 and len(gold) >= 2:
            ratio      = round(float(copper.iloc[-1]) / float(gold.iloc[-1]) * 1000, 4)
            ratio_prev = round(float(copper.iloc[-2]) / float(gold.iloc[-2]) * 1000, 4)
            pct        = round((ratio - ratio_prev) / ratio_prev * 100, 2)
            trend      = "📈 Espansione" if pct > 0 else "📉 Contrazione"
            return {"ratio": ratio, "pct": pct, "trend": trend}
        else:
            print(f"[Copper/Gold] dati insufficienti: copper={len(copper)}, gold={len(gold)}")
    except Exception as e:
        print(f"[Copper/Gold] errore: {e}")
    return {}


def fetch_btp_bund_spread() -> float:
    """Spread BTP-Bund (approssimato da ETF proxy)."""
    try:
        btp  = yf.Ticker("BTPS.MI").history(period="2d")["Close"].dropna()
        bund = yf.Ticker("^TNX").history(period="2d")["Close"].dropna()
        if len(btp) >= 1 and len(bund) >= 1:
            return round(float(btp.iloc[-1]) - float(bund.iloc[-1]), 2)
    except Exception:
        pass
    return 0.0


def check_alerts(df: pd.DataFrame, macro: dict) -> list:
    """Genera alert automatici per VIX spike e circuit breaker."""
    alerts = []
    vix = macro.get("VIX", {}).get("price", 0)
    if vix >= 30:
        alerts.append(f"🚨 *VIX SPIKE ESTREMO:* {vix} — Panico di mercato!")
    elif vix >= 25:
        alerts.append(f"⚠️ *VIX ALERT:* {vix} — Alta volatilità!")

    for _, row in df.iterrows():
        if row["pct"] <= -3:
            alerts.append(f"🔴 *CIRCUIT BREAKER:* {row['label']} -{abs(row['pct'])}% oggi")
        elif row["pct"] >= 3:
            alerts.append(f"🟢 *BREAKOUT:* {row['label']} +{row['pct']}% oggi")

    return alerts
