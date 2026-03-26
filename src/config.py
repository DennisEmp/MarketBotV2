import os
from dotenv import load_dotenv
import sys
import os


load_dotenv()

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
CHAT_ID        = os.getenv("CHAT_ID")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")


if not TELEGRAM_TOKEN or not CHAT_ID:
    print("❌ ERRORE: TELEGRAM_TOKEN o CHAT_ID mancanti nel .env")
    sys.exit(1)

load_dotenv()

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
CHAT_ID        = os.getenv("CHAT_ID")
TIMEZONE       = "Europe/Rome"

SECTORS = {
    "S&P 500":       "SPY",
    "NASDAQ":        "QQQ",
    "Dow Jones":     "DIA",
    "Russell 2000":  "IWM",
    "Europe":        "VGK",
    "Germany":       "EWG",
    "Italy":         "EWI",
    "Japan":         "EWJ",
    "China":         "FXI",
    "India":         "INDA",
    "Brazil":        "EWZ",
    "Emerging Mkt":  "EEM",
    "Tech":          "XLK",
    "Financials":    "XLF",
    "Energy":        "XLE",
    "Healthcare":    "XLV",
    "Consumer Disc": "XLY",
    "Consumer Stap": "XLP",
    "Industrials":   "XLI",
    "Real Estate":   "XLRE",
    "Materials":     "XLB",
    "Utilities":     "XLU",
    "Comm. Serv.":   "XLC",
    "Gold":          "GLD",
    "Silver":        "SLV",
    "Oil (WTI)":     "USO",
    "Nat. Gas":      "UNG",
    "Bonds 10Y":     "TLT",
    "Bonds 2Y":      "SHY",
    "HY Bonds":      "HYG",
    "Bitcoin":       "IBIT",
    "Ethereum":      "ETHE",
}

MACRO_TICKERS = {
    "VIX":  "^VIX",
    "DXY":  "DX-Y.NYB",
    "10Y":  "^TNX",
    "2Y":   "^IRX",
    "Gold": "GC=F",
    "Oil":  "CL=F",
    "BTC":  "BTC-USD",
}

