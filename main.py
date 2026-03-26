import asyncio
import logging
import signal
import sys
import threading

# Fix encoding Windows per emoji nei log
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
from src.scheduler import start_scheduler
from src.bot_handler import start_bot


async def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s"
    )
    logging.info("🚀 MarketBot avviato.")

    # ── Bot Telegram polling (thread separato) ────────────────────────
    bot_thread = threading.Thread(target=start_bot, daemon=True)
    bot_thread.start()
    logging.info("🤖 Bot handler avviato in background.")

    # ── Scheduler jobs ────────────────────────────────────────────────
    scheduler = start_scheduler()

    # ── Gestione SIGTERM (solo dove supportato) ───────────────────────
    stop = asyncio.Event()
    try:
        loop = asyncio.get_running_loop()
        if sys.platform != "win32":
            loop.add_signal_handler(signal.SIGTERM, stop.set)
    except (NotImplementedError, RuntimeError):
        pass

    try:
        # Su Windows rimane semplicemente in attesa finché non chiudi il processo
        await stop.wait()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        scheduler.shutdown()
        logging.info("🛑 Bot fermato.")


if __name__ == "__main__":
    asyncio.run(main())
