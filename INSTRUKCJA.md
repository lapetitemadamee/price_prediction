# Instrukcja uruchomienia projektu (dla osoby nietechnicznej)

Projekt przewiduje ceny **sprzedaży** i **najmu** mieszkań w Polsce. Składa się z:

- **analizy danych** (wykresy i tabele w folderze `outputs`),
- **treningu modeli uczenia maszynowego** (potok / „pipeline"),
- **aplikacji w przeglądarce**, w której wpisujesz parametry mieszkania i od razu widzisz przewidywaną cenę,
- **prezentacji** (`prezentacja.pdf`).

Instrukcja jest napisana dla systemu **Windows 10/11**. Nie musisz umieć programować – wystarczy
wykonywać kroki po kolei i przepisywać (lub kopiować) polecenia.

---

## Którą ścieżkę wybrać?

| Chcę... | Co zrobić | Czas |
|---|---|---|
| **Tylko zobaczyć działającą aplikację** (folder `models` już jest w projekcie) | Kroki **1 → 2 → 3 → 4** | ok. 15 min (głównie instalacja) |
| **Odtworzyć całość od zera** (analiza + trening + aplikacja) | Kroki 1 → 2 → 3, potem **5**, potem 4 | ok. 1 godzina (większość to praca komputera) |
| **Przebudować prezentację PDF** | Krok **6** (opcjonalny) | ok. 15 min |

> Sam PDF (`prezentacja.pdf`) jest już gotowy – wystarczy go otworzyć. Krok 6 jest potrzebny tylko wtedy, gdy zmieniasz treść prezentacji.

> **Projekt pobrany z GitHuba nie zawiera folderu `models`** (plik modelu najmu waży 130 MB, więcej niż pozwala GitHub, więc jest wyłączony przez `.gitignore`).
> W takim przypadku aplikacja pokaże komunikat „Brak wytrenowanych modeli" i musisz najpierw wykonać **Krok 5** (trening ok. 30–45 min).

## Czego potrzebujesz

- Komputer z Windows 10 lub 11 (64-bit).
- Ok. **3 GB** wolnego miejsca na dysku i **8 GB pamięci RAM** (zalecane).
- **Internet** – tylko do jednorazowej instalacji. Potem wszystko działa offline.
- Cały folder projektu (`price_prediction`) w jednym miejscu, np. `C:\Users\TwojaNazwa\Documents\price_prediction`.
  W środku muszą być m.in.: folder `data` (19 plików `.csv`), folder `models` (modele), pliki `app.py`, `main.py`, `ml_pipeline.py`, `export_models.py`, `requirements.txt`.

---

## Krok 1. Instalacja Pythona (jednorazowo)

Python to program, który uruchamia cały projekt.

1. Wejdź na stronę **https://www.python.org/downloads/windows/**
2. Pobierz **Python 3.11** (np. „Python 3.11.9", wersja *Windows installer (64-bit)*).
   Projekt był testowany na wersji 3.11.9.
3. Uruchom pobrany plik. **BARDZO WAŻNE:** na pierwszym ekranie instalatora zaznacz
   na dole okienko **„Add python.exe to PATH"** (Dodaj Pythona do PATH).
4. Kliknij **„Install Now"** i poczekaj do napisu „Setup was successful". Kliknij „Close".

**Sprawdzenie, czy się udało** (patrz Krok 2, aby otworzyć okno poleceń):

```
python --version
```

Powinno pojawić się: `Python 3.11.x`.

---

## Krok 2. Otwarcie okna poleceń w folderze projektu

„Okno poleceń" to czarne/niebieskie okno, w które wpisuje się polecenia.

1. Otwórz **Eksplorator plików** i wejdź do folderu projektu (`price_prediction`) – takiego, w którym widzisz plik `app.py`.
2. Kliknij **w pasek adresu** na górze okna (tam, gdzie jest ścieżka do folderu).
3. Zaznacz całą ścieżkę, wpisz **`powershell`** i naciśnij **Enter**.
4. Otworzy się niebieskie okno. Na początku linii powinna być ścieżka kończąca się na `price_prediction`, np.:
   `PS C:\Users\Jan\Documents\price_prediction>`

To jest okno, w którym wykonasz kolejne kroki. **Ważne:** polecenia muszą być uruchamiane z tego okna (z folderu projektu).

Teraz sprawdź Pythona:

```
python --version
```

Powinno wyświetlić `Python 3.11.x`. Jeśli pojawi się błąd – zobacz sekcję „Rozwiązywanie problemów".

---

## Krok 3. Instalacja bibliotek (jednorazowo)

Biblioteki to gotowe „klocki" (analiza danych, wykresy, uczenie maszynowe, aplikacja). Wszystkie są wypisane w pliku `requirements.txt`.

W oknie PowerShell wpisz (lub wklej prawym przyciskiem myszy) i naciśnij Enter:

```
python -m pip install -r requirements.txt
```

- Instalacja trwa zwykle **3–10 minut**. Na ekranie przewija się dużo tekstu – to normalne.
- Na końcu powinien być napis zaczynający się od **`Successfully installed ...`**.
- Żółte lub niebieskie napisy `[notice] A new release of pip is available` **możesz zignorować**.

**Sprawdzenie instalacji:**

```
python -c "import pandas, sklearn, streamlit; print('OK - wszystko zainstalowane')"
```

Powinno wyświetlić: `OK - wszystko zainstalowane`.

---

## Krok 4. Uruchomienie aplikacji (wizualizacji)

### Sposób A – dwuklik (najprostszy)

W folderze projektu **kliknij dwukrotnie plik `START_APLIKACJA.bat`**.

- Otworzy się czarne okno (nie zamykaj go – to ono „trzyma" aplikację przy życiu).
- Po 10–20 sekundach **sama otworzy się przeglądarka** ze stroną aplikacji (adres `http://localhost:8501`).
- Gdyby Windows pokazał ostrzeżenie „SmartScreen": kliknij **„Więcej informacji"** → **„Uruchom mimo to"** (plik jest częścią projektu).
- Gdyby Zapora Windows zapytała o dostęp do sieci: możesz kliknąć **„Anuluj"** – aplikacja działa lokalnie na Twoim komputerze i nie potrzebuje dostępu z zewnątrz.

### Sposób B – z okna poleceń

```
python -m streamlit run app.py
```

(Jeśli zostaniesz zapytany o adres e-mail – po prostu naciśnij **Enter**.)

### Jak korzystać z aplikacji

Po lewej stronie jest **panel „Parametry mieszkania"**. Zmieniasz tam wartości, a wynik po prawej **odświeża się sam**.

1. Wybierz **miasto**, **powierzchnię**, **liczbę pokoi**, piętro, rok budowy, odległość od centrum itd.
   Jeśli czegoś nie wiesz – zaznacz „Nie znam..." albo wybierz „(nie wiem)".
2. Zakładka **„Predykcja"** – przewidywana **cena sprzedaży** i **czynsz najmu** dla tego mieszkania,
   przedział, w którym cena prawdopodobnie się mieści (90%), cena za m² oraz szacunkowa rentowność najmu.
   Pod spodem wykres porównujący trzy modele.
3. Zakładka **„Co jeśli?"** – wybierasz jedną cechę (np. powierzchnię) i widzisz, jak zmienia się cena, gdy tylko ona rośnie lub maleje. Gwiazdka ★ to Twoje mieszkanie.
4. Zakładka **„Porównanie miast"** – to samo mieszkanie „przeniesione" do wszystkich 15 miast.
5. Zakładka **„O modelach"** – jak dokładne są modele i które cechy są najważniejsze.

**Przykład na rozgrzewkę:** zostaw domyślne ustawienia i wybierz Warszawę, 55 m² – zobaczysz ok. 850 tys. PLN
oraz ok. 3,5 tys. PLN/mies. Następnie zmień miasto na Łódź – cena spadnie do ok. 450 tys. PLN (czynsz ok. 2 tys. PLN/mies.).

### Jak zamknąć aplikację

Zamknij czarne okno (albo naciśnij w nim **Ctrl + C**). Przeglądarkę możesz zamknąć jak zwykle.
Aby uruchomić ponownie – znów dwuklik w `START_APLIKACJA.bat`.

> Aplikacja działa **tylko na Twoim komputerze**. Żadne dane nie są wysyłane do internetu.

---

## Krok 5. Odtworzenie całego potoku (analiza + trening modeli)

Ten krok jest potrzebny, jeśli chcesz, aby komputer **sam od początku** przeliczył wszystko: wykresy, modele, wyniki.
Jeśli masz już folder `models` i chcesz tylko zobaczyć aplikację – pomiń go.

### Sposób A – dwuklik

Kliknij dwukrotnie **`START_PIPELINE.bat`**. Wykona on po kolei trzy kroki:

| Krok | Program | Co robi | Orientacyjny czas |
|---|---|---|---|
| 1/3 | `main.py` | analiza danych (EDA): rozkłady cen, korelacje, wartości odstające, porównanie miast | ok. 1 min |
| 2/3 | `ml_pipeline.py` | trening i ocena modeli, wykresy diagnostyczne | **25–45 min** |
| 3/3 | `export_models.py` | zapis modeli dla aplikacji | ok. 1–2 min |

- **Nie zamykaj okna**, dopóki nie zobaczysz napisu **`GOTOWE`**.
- Komputer **nie może przejść w tryb uśpienia** – ustaw to w *Ustawienia → System → Zasilanie → Ekran i uśpienie* (wybierz „Nigdy" na czas obliczeń).
- Podczas kroku 2 wentylator może głośno pracować, a komputer może zwolnić – to normalne (modele używają wszystkich rdzeni procesora). Zamknij inne ciężkie programy.
- W kroku 2 przez kilkanaście minut może nie pojawiać się nowy tekst (trwa strojenie modelu) – to nie awaria.

### Sposób B – ręcznie, polecenie po poleceniu

W oknie PowerShell (w folderze projektu), **w tej kolejności**:

```
python main.py
python ml_pipeline.py
python export_models.py
```

### Co powstaje

- `outputs\` – wykresy (`.png`) i tabele (`.csv`) z analizy danych,
- `outputs\ml\` – wykresy i tabele z modelowania (porównanie modeli, błędy, ważność cech, wpływ zmiennych),
- `models\` – zapisane modele dla aplikacji.

### Uwaga: tryb `--fast` (tylko do testu)

`python ml_pipeline.py --fast` liczy się ok. 1 minuty na małej próbce danych, ale **nadpisuje wyniki i wykresy wynikami próbnymi**
i powoduje, że `export_models.py` zgłosi błąd. Używaj go tylko do sprawdzenia, że wszystko się uruchamia.
Jeśli go użyłeś – **uruchom ponownie pełne** `python ml_pipeline.py`, a potem `python export_models.py`.

Kolejność jest ważna: `export_models.py` korzysta z wyników zapisanych przez `ml_pipeline.py`.

---

## Krok 6 (opcjonalny). Przebudowa prezentacji PDF

Tylko jeśli edytujesz plik `prezentacja.tex`.

1. Zainstaluj **MiKTeX** (program do składu dokumentów): **https://miktex.org/download** → *Basic MiKTeX Installer*.
   Przy instalacji zostaw domyślne opcje. Na pytanie o instalowanie brakujących pakietów „w locie" wybierz **„Yes"** (tak).
2. Zamknij i ponownie otwórz okno PowerShell (Krok 2), aby system „zobaczył" nowy program.
3. Wpisz **dwa razy** (dwa przebiegi budują spis treści):

```
pdflatex prezentacja.tex
pdflatex prezentacja.tex
```

Pierwsze uruchomienie może trwać kilka minut (MiKTeX dociąga pakiety). Wynik: odświeżony plik `prezentacja.pdf` (ok. 45 slajdów).

---

## Co jest czym w folderze projektu

| Plik / folder | Do czego służy |
|---|---|
| `START_APLIKACJA.bat` | **dwuklik: uruchamia aplikację** |
| `START_PIPELINE.bat` | dwuklik: przelicza wszystko od zera |
| `INSTRUKCJA.md` | ta instrukcja |
| `DOKUMENTACJA_PROJEKTU.md` | szczegółowe wyjaśnienie, jak działa każdy program i algorytm |
| `requirements.txt` | lista bibliotek (używana w kroku 3) |
| `app.py` | aplikacja w przeglądarce |
| `main.py` | etap 1: analiza danych (EDA) |
| `ml_pipeline.py` | etap 2: trening i ocena modeli |
| `export_models.py` | zapis modeli dla aplikacji |
| `data\` | dane wejściowe (19 plików CSV z ofertami: sprzedaż i najem, 2023–2024) |
| `models\` | zapisane modele (ok. 136 MB) |
| `outputs\`, `outputs\ml\` | wygenerowane wykresy i tabele |
| `prezentacja.tex` / `prezentacja.pdf` | prezentacja (źródło i gotowy plik) |

---

## Rozwiązywanie problemów

| Co widzisz | Przyczyna | Co zrobić |
|---|---|---|
| `python : The term 'python' is not recognized...` | Python nie jest w „PATH" | Odinstaluj Pythona (Ustawienia → Aplikacje), zainstaluj ponownie i **zaznacz „Add python.exe to PATH"**. Potem zamknij i otwórz nowe okno PowerShell. |
| Po wpisaniu `python` otwiera się Microsoft Store | Windows podstawia „atrapę" Pythona | Zainstaluj Pythona ze strony python.org (Krok 1). Opcjonalnie: *Ustawienia → Aplikacje → Zaawansowane ustawienia aplikacji → Aliasy wykonywania aplikacji* → wyłącz „python.exe". |
| `ERROR: Could not find a version that satisfies the requirement ...` | Zła wersja Pythona (za stara lub 32-bitowa) | Sprawdź `python --version`. Zainstaluj **64-bitowy Python 3.11**. |
| `ModuleNotFoundError: No module named '...'` | Biblioteki nie są zainstalowane (lub zainstalowane dla innego Pythona) | Powtórz Krok 3 w tym samym oknie, z którego uruchamiasz projekt. |
| Aplikacja pokazuje „Brak wytrenowanych modeli" | Brak folderu `models` lub pliku `models\meta.json` | Uruchom `START_PIPELINE.bat` (lub `python export_models.py`, jeśli wcześniej był już zrobiony `ml_pipeline.py`). |
| Przeglądarka się nie otworzyła | Otwarcie przeglądarki mogło zostać zablokowane | Ręcznie wpisz w przeglądarce: `http://localhost:8501` |
| `Port 8501 is already in use` | Aplikacja jest już uruchomiona w innym oknie | Zamknij stare czarne okno albo uruchom na innym porcie: `python -m streamlit run app.py --server.port 8502` |
| Aplikacja długo „się ładuje" przy pierwszym wejściu | Wczytywanie modelu najmu (130 MB) | Poczekaj ok. 20 s. Kolejne zmiany parametrów są już szybkie. |
| `FileNotFoundError` albo `Wczytano 0 plikow` | Brakuje folderu `data` lub plików CSV | Folder `data` musi leżeć obok `main.py` i zawierać 19 plików `apartments_*.csv`. |
| `AssertionError: inny podzial niz w raporcie!` w `export_models.py` | Wcześniej użyto `--fast` | Uruchom pełne `python ml_pipeline.py`, potem ponownie `python export_models.py`. |
| `MemoryError` lub komputer „zamarza" w trakcie treningu | Za mało pamięci RAM | Zamknij inne programy (przeglądarka, Excel) i uruchom ponownie. Zalecane 8 GB RAM. |
| Dziwne znaki zamiast polskich liter w czarnym oknie | Kodowanie konsoli | Nieszkodliwe – wyniki i pliki są poprawne. |
| Ostrzeżenie o niezgodności wersji `scikit-learn` przy wczytywaniu modeli | Zainstalowano inne wersje bibliotek niż w `requirements.txt` | Powtórz Krok 3 (instaluje dokładnie te wersje) albo uruchom `python export_models.py`, aby zapisać modele ponownie. |
| `pdflatex : The term 'pdflatex' is not recognized` | MiKTeX niezainstalowany lub okno otwarte przed instalacją | Zainstaluj MiKTeX (Krok 6) i otwórz **nowe** okno PowerShell. |
| `Font ... not found` / błąd przy `pdflatex` | Problem z czcionkami MiKTeX | Uruchom *MiKTeX Console* → *Updates* → zaktualizuj; w razie potrzeby wybierz „Install missing packages: Always". Plik `.tex` używa czcionek `lmodern`, które nie wymagają generowania bitmap. |

Jeśli żadne z powyższych nie pomaga: skopiuj **ostatnie ~20 linii** komunikatu błędu z czarnego/niebieskiego okna – wskazują dokładnie, co poszło nie tak.

---

## Najczęstsze pytania

**Czy potrzebuję internetu do używania aplikacji?** Nie. Internet jest potrzebny tylko do instalacji Pythona i bibliotek.

**Czy aplikacja wysyła gdzieś moje dane?** Nie. Działa lokalnie, a zbieranie statystyk użycia Streamlita jest wyłączone w `.streamlit\config.toml`.

**Czy muszę uruchamiać trening (Krok 5), aby korzystać z aplikacji?** Nie, jeśli folder `models` jest w projekcie. Krok 5 jest potrzebny tylko, żeby odtworzyć wyniki od zera.

**Czy wyniki po ponownym treningu będą identyczne?** Tak – we wszystkich miejscach użyto stałego „ziarna" losowości (42), więc podział danych i wyniki są powtarzalne (z dokładnością do ewentualnych różnic między wersjami bibliotek).

**Jak całkowicie usunąć projekt?** Usuń folder `price_prediction`. Biblioteki Pythona możesz odinstalować przez *Ustawienia → Aplikacje* (Python) – to wszystko.
