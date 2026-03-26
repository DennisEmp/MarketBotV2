import asyncio
from telegram import Bot
from telegram.error import TimedOut, NetworkError
from telegram.request import HTTPXRequest
from src.config import TELEGRAM_TOKEN, CHAT_ID


def _get_bot() -> Bot:
    """Bot con timeout esteso — necessario dopo operazioni lunghe (screener)."""
    request = HTTPXRequest(
        connect_timeout = 30,
        read_timeout    = 60,
        write_timeout   = 60,
        pool_timeout    = 30,
    )
    return Bot(token=TELEGRAM_TOKEN, request=request)


def _split_text(text: str, max_length: int = 4096) -> list:
    if len(text) <= max_length:
        return [text]
    chunks     = []
    current    = ""
    paragraphs = text.split("\n\n")
    for para in paragraphs:
        if len(current) + len(para) + 2 <= max_length:
            current += para + "\n\n"
        else:
            if current:
                chunks.append(current.strip())
            if len(para) > max_length:
                for i in range(0, len(para), max_length):
                    chunks.append(para[i:i + max_length])
                current = ""
            else:
                current = para + "\n\n"
    if current:
        chunks.append(current.strip())
    return chunks


async def _send_with_retry(coro_fn, retries: int = 3, delay: float = 5.0):
    """Esegue una coroutine con retry automatico su Timeout/NetworkError."""
    for attempt in range(retries):
        try:
            return await coro_fn()
        except (TimedOut, NetworkError) as e:
            if attempt < retries - 1:
                print(f"[sender] ⚠️ Tentativo {attempt+1}/{retries} fallito: {e} — retry in {delay}s")
                await asyncio.sleep(delay)
            else:
                print(f"[sender] ❌ Tutti i tentativi falliti: {e}")
                raise


async def send_photo_message(image_bytes: bytes, caption: str) -> None:
    chunks = _split_text(caption)
    async with _get_bot() as bot:
        await _send_with_retry(lambda: bot.send_photo(
            chat_id = CHAT_ID,
            photo   = image_bytes,
        ))
        for i, chunk in enumerate(chunks):
            await _send_with_retry(lambda c=chunk: bot.send_message(
                chat_id    = CHAT_ID,
                text       = c,
                parse_mode = "HTML"
            ))
            if i < len(chunks) - 1:   # ← fix: delay solo tra chunk, non dopo l'ultimo
                await asyncio.sleep(0.5)



async def send_text_message(text: str) -> None:
    chunks = _split_text(text)
    async with _get_bot() as bot:
        for i, chunk in enumerate(chunks):
            await _send_with_retry(lambda c=chunk: bot.send_message(
                chat_id    = CHAT_ID,
                text       = c,
                parse_mode = "HTML"
            ))
            if i < len(chunks) - 1:
                await asyncio.sleep(0.5)
