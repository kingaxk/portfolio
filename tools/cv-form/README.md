# Formularz pobierania CV – konfiguracja

Formularz na stronie wysyła odpowiedzi do małego skryptu Google Apps Script (`Code.gs`).
Skrypt sprawdza e-mail, wysyła powiadomienie na `kingaxkornacka@gmail.com` i zwraca link do CV
(albo wysyła CV na podany adres – patrz `DELIVERY`).

## 1. Wgraj CV na Dysk Google
1. Wgraj `Kinga-Kornacka-CV.pdf` na swój Dysk Google.
2. Udostępnij plik: **Każda osoba mająca link → Wyświetlający** (potrzebne tylko w trybie `download`).
3. Skopiuj ID pliku – to fragment linku między `/d/` a `/view`.

## 2. Utwórz skrypt
1. Wejdź na https://script.google.com → **Nowy projekt**, nazwij go np. „CV form – kingakornacka.com”.
2. Wklej całą zawartość `Code.gs` w miejsce domyślnego kodu i zapisz.
3. **Ustawienia projektu** (ikona koła zębatego) → **Właściwości skryptu** → dodaj:
   - `CV_FILE_ID` – ID pliku z kroku 1 (wymagane),
   - `DELIVERY` – `download` (link do pobrania od razu) albo `email` (CV wysyłane na podany adres – wtedy masz pewność, że adres istnieje),
   - `NOTIFY_EMAIL` – opcjonalnie, domyślnie `kingaxkornacka@gmail.com`,
   - `SHEET_ID` – opcjonalnie, ID arkusza Google, w którym zapisze się lista pobrań.
4. W edytorze wybierz funkcję `testSetup` i kliknij **Uruchom**. Zaakceptuj uprawnienia (Gmail, Dysk, Arkusze).
   Powinien przyjść testowy e-mail z powiadomieniem.

## 3. Opublikuj jako aplikację internetową
1. **Wdróż → Nowe wdrożenie** → typ: **Aplikacja internetowa**.
2. Wykonaj jako: **Ja**. Kto ma dostęp: **Każdy**.
3. Skopiuj adres URL aplikacji (kończy się na `/exec`).

## 4. Podłącz formularz na stronie
W pliku `script.js` na górze wklej adres w miejsce pustego tekstu:

```js
var CV_ENDPOINT = 'https://script.google.com/macros/s/.../exec';
```

Dopóki adres jest pusty, formularz zamiast CV pokazuje link „napisz do mnie” (mailto).

## Zmiana CV w przyszłości
Podmień plik na Dysku przez **Zarządzaj wersjami → Prześlij nową wersję** – ID zostaje to samo, nic więcej nie trzeba zmieniać.
Po zmianie kodu `Code.gs` zrób **Wdróż → Zarządzaj wdrożeniami → Edytuj → Nowa wersja**, żeby adres `/exec` się nie zmienił.
