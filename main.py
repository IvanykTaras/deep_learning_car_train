"""Bot do treningu i rozpoznawania samochodów."""
import asyncio
import logging
import os

from dotenv import load_dotenv
from telegram import ReplyKeyboardMarkup
from telegram.ext import Application, MessageHandler, filters

from src.classifier import MODELS, ROOT, brand, checkpoint, load, predict, train

ENV = ROOT / ".env"
HELP = """<b>Rozpoznawanie aut</b>
Wyślij zdjęcie jednego auta, ciasno wykadrowane. Otrzymasz trzy najbardziej prawdopodobne wyniki.

<b>SYNOPSIS</b>
<pre>/train [model|all]
/use model
/marki [marka]</pre>
Nawiasy oznaczają opcjonalny argument.

<b>Trening i wybór sieci</b>
/models — sprawdź, które sieci są gotowe
/train — otwórz wybór sieci
/status — sprawdź postęp i aktywną sieć
/use — wybierz wytrenowaną sieć

<b>Dostępne modele</b>
<code>inception</code> · Inception v3
<code>resnet</code> · ResNet18
<code>vgg</code> · Tiny VGG
<code>cnn</code> · CNN

<b>Przykłady do skopiowania</b>
<code>/train cnn</code> — trenuj CNN
<code>/train all</code> — trenuj kolejno wszystkie sieci
<code>/use inception</code> — włącz Inception
<code>/marki Audi</code> — modele i roczniki Audi

<b>Katalog i pomoc</b>
/marki — marki znane aktywnej sieci
/start lub /help — pokaż tę instrukcję"""
ALIASES = {v.lower(): k for k, v in MODELS.items()}


def catalog(labels, query):
    makes = sorted({brand(label) for label in labels}, key=str.lower)
    if not query:
        return ", ".join(makes) + "\n\nPrzykład: /marki Audi"
    matches = [label for label in labels if brand(label).casefold() == query.casefold()]
    return "\n".join(matches) or "Nie znam tej marki. Sprawdź /marki."


class CarBot:
    def __init__(self):
        self.active = next((k for k in MODELS if checkpoint(k).exists()), None)
        self.progress = "Gotowy"
        self.busy = False

    async def ready(self, app):
        print("Bot działa.", flush=True)

    def update_progress(self, text):
        self.progress = text

    async def training(self, message, keys):
        reports = []
        try:
            for key in keys:
                try:
                    report = await asyncio.to_thread(train, key, self.update_progress)
                    self.active = key
                    reports.append(report)
                except Exception as error:
                    logging.error("Trening %s: %s", key, type(error).__name__)
                    reports.append(f"{key} • błąd treningu. Sprawdź dane, wagi i pamięć.")
            self.progress = "\n".join(reports)
        finally:
            self.busy = False
        await message.reply_text(self.progress + "\n/status pokaże aktywną sieć.")

    async def training_menu(self, msg):
        rows = [["/train inception", "/train resnet"], ["/train vgg", "/train cnn"], ["/train all"]]
        prompt = "Wybierz sieć do treningu."
        options = "Inception v3 • ResNet18 • Tiny VGG • CNN • Wszystkie"
        return await msg.reply_text(f"{prompt}\n{options}", reply_markup=ReplyKeyboardMarkup(
            rows, one_time_keyboard=True, resize_keyboard=True))

    async def handle(self, update, context):
        msg = update.message
        if not msg or msg.chat.type != "private" or not msg.from_user:
            return
        text = (msg.text or "").strip()
        training = text.lower().partition(" ")[0].split("@")[0] in ("/train", "train", "/trenuj", "trenuj")
        cmd, _, arg = text.lower().partition(" ")
        cmd = cmd.split("@")[0]
        arg = arg.strip()
        key = ALIASES.get(arg, arg)
        if cmd in ("/help", "/start"):
            return await msg.reply_text(HELP, parse_mode="HTML")
        if cmd == "/models":
            return await msg.reply_text("\n".join(
                f"{k} • {v} • " + ("gotowy" if checkpoint(k).exists() else "do treningu")
                for k, v in MODELS.items()))
        if cmd == "/status":
            return await msg.reply_text(f"{self.progress}\nAktywna sieć: {MODELS.get(self.active, 'brak')}")
        if training:
            if self.busy:
                return await msg.reply_text("Trwa trening. Sprawdź /status.")
            if key not in MODELS and key != "all":
                return await self.training_menu(msg)
            self.busy = True
            self.progress = "Rozpoczynam trening"
            context.application.create_task(self.training(msg, list(MODELS) if key == "all" else [key]))
            return await msg.reply_text("Trening uruchomiony. Postęp sprawdzisz przez /status.")
        if cmd == "/use":
            if not key:
                rows = [[f"/use {k}"] for k in MODELS if checkpoint(k).exists()]
                if not rows:
                    return await msg.reply_text("Najpierw wytrenuj sieć przez /train.")
                return await msg.reply_text("Wybierz gotową sieć.", reply_markup=ReplyKeyboardMarkup(
                    rows, one_time_keyboard=True, resize_keyboard=True))
            if key not in MODELS or not checkpoint(key).exists():
                return await msg.reply_text("Wybierz gotową sieć z /models lub uruchom /train.")
            self.active = key
            return await msg.reply_text(f"Wybrano {MODELS[key]}. Wyślij zdjęcie.")
        if not self.active:
            return await msg.reply_text("Najpierw wytrenuj sieć przez /train.")
        if cmd in ("/marki", "/brands"):
            saved = await asyncio.to_thread(load, self.active)
            return await msg.reply_text(catalog(saved["classes"], arg))
        if not msg.photo:
            return await msg.reply_text("Wyślij obraz jako zdjęcie lub wpisz /help.")
        if self.busy:
            return await msg.reply_text("Wyślij zdjęcie po zakończeniu treningu. Sprawdź /status.")
        photo = msg.photo[-1]
        if (photo.file_size or 0) > 10_000_000 or photo.width * photo.height > 20_000_000:
            return await msg.reply_text("Zmniejsz zdjęcie do 10 MB i 20 megapikseli.")
        file = await photo.get_file()
        raw = await file.download_as_bytearray()
        try:
            results = await asyncio.to_thread(predict, self.active, raw)
        except (ValueError, OSError):
            return await msg.reply_text("Nie udało się odczytać obrazu. Spróbuj wysłać JPG.")
        lines = [f"{i}. {label} • {score:.1%}" for i, (label, score) in enumerate(results, 1)]
        await msg.reply_text(MODELS[self.active] + "\n" + "\n".join(lines)
                             + "\nTo wyniki sieci. Auto może być spoza zbioru.")


async def report_error(update, context):
    logging.error("Błąd bota: %s", type(context.error).__name__)
    if update and update.message:
        await update.message.reply_text("Błąd obsługi. Sprawdź /status i spróbuj ponownie.")


def main():
    load_dotenv(ENV)
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise SystemExit("Uzupełnij TELEGRAM_BOT_TOKEN w .env obok main.py.")
    bot = CarBot()
    app = Application.builder().token(token).post_init(bot.ready).build()
    app.add_handler(MessageHandler(filters.ChatType.PRIVATE, bot.handle))
    app.add_error_handler(report_error)
    app.run_polling(allowed_updates=["message"])


if __name__ == "__main__":
    main()
