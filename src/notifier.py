import asyncio
import telegram


async def send_telegram(text: str, bot_token: str, chat_id: str) -> None:
    """Invia messaggi Telegram spezzando automaticamente se > 4096 caratteri."""
    max_length = 4096

    if len(text) <= max_length:
        chunks = [text]
    else:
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
                        chunks.append(para[i:i+max_length])
                else:
                    current = para + "\n\n"
        if current:
            chunks.append(current.strip())

    async with telegram.Bot(token=bot_token) as bot:
        for i, chunk in enumerate(chunks):
            await bot.send_message(
                chat_id    = chat_id,
                text       = chunk,
                parse_mode = "HTML"
            )
            if i < len(chunks) - 1:
                await asyncio.sleep(0.5)


def notify(text: str, bot_token: str, chat_id: str) -> None:
    """Wrapper sincrono — chiamalo da qualsiasi punto del codice."""
    asyncio.run(send_telegram(text, bot_token, chat_id))
