"""
bot.py — Avvia il bot Telegram in polling continuo.

Esecuzione:  venv/Scripts/python bot.py
"""
import sys, os

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

sys.path.insert(0, ".")
from src.bot_handler import start_bot

if __name__ == "__main__":
    logging.info("🤖 MarketBot avviato.")
    start_bot()
