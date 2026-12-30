# Rozpoznawanie aut w Telegramie

1. W środowisku projektu zainstaluj zależności przez `python -m pip install -r requirements-bot.txt`.
2. Skopiuj `.env.example` do `.env`, jeśli lokalny plik jeszcze nie istnieje. Wpisz token osobnego bota z BotFathera tylko w `.env`. Ten sam token może obsługiwać jeden proces pobierający wiadomości.
3. Uruchom `python main.py`. W Telegramie naciśnij Start, aby wyświetlić pomoc. Każdy użytkownik w prywatnym czacie może uruchomić trening i zmienić wspólny aktywny model.
4. Wpisz `/models`. Wybierz gotową sieć przez `/use inception` lub uruchom `/train`. Możesz też napisać „trenuj modele”. Trening obejmuje 5 epok na zbiorze treningowym po odłożeniu 20% każdej klasy do walidacji. Dane i gotowe filtry wymagają internetu przy pierwszym pobraniu. Zapisy w `output/bot` są lokalne. ResNet18 i Inception v3 używają też wag torchvision.
5. Sprawdź `/status`, następnie `/marki` i np. `/marki Audi`. Wyślij jedno ciasno wykadrowane auto jako zdjęcie. Bot nie wykrywa położenia samochodu. Przy zdjęciach spoza zbioru również wybiera trzy znane klasy. Procenty to wyniki softmax.
6. `/help` pokazuje wszystkie polecenia. Zatrzymanie procesu wyłącza bota. Testy lokalne uruchom przez `python -m unittest discover -s tests`.
