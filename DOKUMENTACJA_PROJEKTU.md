# Dokumentacja projektu: predykcja cen mieszkań w Polsce

Ten dokument ma jeden cel: **po jego przeczytaniu potrafisz odpowiedzieć na pytanie o dowolną część projektu** –
od danych, przez każdy wzór i algorytm, po to, co dokładnie robi każdy plik i dlaczego podjęto daną decyzję.
Jak uruchomić projekt – patrz `INSTRUKCJA.md`.

## Spis treści

1. [Projekt w pigułce i mapa plików](#1-projekt-w-pigułce-i-mapa-plików)
2. [Dane](#2-dane)
3. [Etap 1 – `main.py`: analiza danych (EDA)](#3-etap-1--mainpy-analiza-danych-eda)
4. [Etap 2 – `ml_pipeline.py`: modelowanie](#4-etap-2--ml_pipelinepy-modelowanie)
5. [Algorytmy krok po kroku (Ridge, Random Forest, Gradient Boosting)](#5-algorytmy-krok-po-kroku)
6. [Ocena modeli: metryki, bootstrap, diagnostyka](#6-ocena-modeli)
7. [Wyniki liczbowe](#7-wyniki-liczbowe)
8. [Wpływ zmiennych: ważność cech, PDP, efekt miast](#8-wpływ-zmiennych)
9. [`export_models.py` i aplikacja `app.py`](#9-export_modelspy-i-aplikacja-apppy)
10. [Prezentacja `prezentacja.tex` i pliki `.bat`](#10-prezentacja-i-pliki-bat)
11. [Ograniczenia projektu (uczciwie)](#11-ograniczenia-projektu)
12. [Pytania i odpowiedzi (przygotowanie do obrony)](#12-pytania-i-odpowiedzi)
13. [Ściągawka: kluczowe liczby](#13-ściągawka-kluczowe-liczby)
14. [Słownik pojęć](#14-słownik-pojęć)

---

## 1. Projekt w pigułce i mapa plików

**Problem.** Mamy ogłoszenia mieszkań w 15 polskich miastach (2023–2024) w dwóch segmentach: **sprzedaż** (cena w PLN)
i **najem** (czynsz w PLN/miesiąc). Chcemy:

1. zrozumieć dane (rozkład cen, zależności, błędy, różnice między miastami) – **EDA**,
2. zbudować modele **przewidujące cenę** na podstawie cech mieszkania – **ML**,
3. ocenić je uczciwie (bez „oszukiwania"), zrozumieć, **co wpływa na cenę**, i udostępnić w **aplikacji**.

**Decyzja o dwóch metodach.** Rynki sprzedaży i najmu mają różną skalę i różny szum, więc modelujemy je **osobno**:

| Rynek | Metoda główna | Porównujemy też z |
|---|---|---|
| Sprzedaż | **Gradient Boosting** (HistGradientBoosting) | Random Forest, Ridge, model naiwny |
| Najem | **Random Forest** | Gradient Boosting, Ridge, model naiwny |

**Przepływ pracy (od danych do aplikacji):**

```
data/*.csv ──► main.py ───────────────► outputs/*.png, *.csv           (EDA)
     │
     └──────► ml_pipeline.py ─────────► outputs/ml/*.png, *.csv, run_summary.json
                    │                              │
                    │                              ▼
                    └──(te same funkcje)──► export_models.py ──► models/*.joblib + meta.json
                                                                       │
                                                                       ▼
                                                              app.py (Streamlit)
prezentacja.tex ◄── liczby i wykresy z outputs/ i outputs/ml ──► prezentacja.pdf
```

**Mapa plików:**

| Plik | Rola | Główne wyniki |
|---|---|---|
| `main.py` | EDA: profilowanie, rozkłady cen, korelacje, outliery, porównanie miast | `outputs/` |
| `ml_pipeline.py` | trening, strojenie, ocena, diagnostyka i wizualizacje modeli | `outputs/ml/` |
| `export_models.py` | odtwarza modele główne + Ridge i zapisuje je dla aplikacji | `models/` |
| `app.py` | aplikacja Streamlit z predykcją „na żywo" | – |
| `prezentacja.tex/.pdf` | prezentacja naukowa (45 slajdów) | – |
| `START_APLIKACJA.bat`, `START_PIPELINE.bat` | uruchamianie dwuklikiem | – |
| `requirements.txt` | dokładne wersje bibliotek | – |

---

## 2. Dane

- **Źródło:** zbiór z Kaggle (oferty mieszkań w Polsce). 19 plików CSV w folderze `data/`:
  - sprzedaż: `apartments_pl_YYYY_MM.csv` – 11 plików (2023-08 … 2024-06),
  - najem: `apartments_rent_pl_YYYY_MM.csv` – 8 plików (2023-11 … 2024-06).
- **Rozmiar:** 266 415 wierszy (sprzedaż 195 568, najem 70 847), 28 kolumn w pliku + 2 dodane przez program (`market`, `period`).
- **Unikalne ogłoszenia:** sprzedaż 92 967, najem 37 941. Czyli to samo ogłoszenie pojawia się średnio ok. 2 razy
  (w różnych miesiącach) – **to ma kluczowe znaczenie dla walidacji** (rozdz. 4.4).
- **Cena (`price`):** sprzedaż – cena całkowita w PLN; najem – czynsz miesięczny w PLN. To **ceny ofertowe**, a nie transakcyjne.

**Kolumny (cechy):**

| Grupa | Kolumny |
|---|---|
| Identyfikacja | `id` (unikalny identyfikator ogłoszenia) |
| Lokalizacja | `city`, `latitude`, `longitude`, `centreDistance` (km od centrum) |
| Mieszkanie | `squareMeters`, `rooms`, `floor`, `floorCount`, `buildYear` |
| Budynek | `type` (blok/apartamentowiec/kamienica), `ownership`, `buildingMaterial` (cegła/płyta), `condition` (standard) |
| Okolica | `poiCount` (liczba punktów użyteczności w pobliżu), odległości do: szkoły, przychodni, poczty, przedszkola, restauracji, uczelni, apteki |
| Udogodnienia (tak/nie) | `hasParkingSpace`, `hasBalcony`, `hasElevator`, `hasSecurity`, `hasStorageRoom` |
| Zmienna celu | `price` |

**Braki danych (najważniejsze):** `condition` 74,3%, `buildingMaterial` 39,9%, `type` 22,2%, `buildYear` 19,5%,
`floor` 16,2%, `hasElevator` 5,1%. Cechy przestrzenne (współrzędne, odległości) są niemal kompletne.

---

## 3. Etap 1 – `main.py`: analiza danych (EDA)

EDA (*Exploratory Data Analysis*) to „zapoznanie się z danymi przed modelowaniem". Odpowiada na pytania: *jak wyglądają
dane? co jest nietypowe? co z czym się wiąże?* Program składa się z funkcji uruchamianych po kolei przez `main()`.

### 3.1 `load_dataset()` – wczytanie i scalenie

Czyta wszystkie pliki, dla każdego dodaje kolumny: `market` (`sale`/`rent`) i `period` (np. `2024_06`, wyciągnięte z nazwy pliku),
po czym skleja je w jedną tabelę.

### 3.2 `profile_data()` – profilowanie

Dla każdej kolumny liczy: typ danych, liczbę i procent braków, liczbę wartości unikalnych (`profile_columns.csv`) oraz
statystyki opisowe cech numerycznych osobno dla sprzedaży i najmu (`profile_describe.csv`). Rysuje wykres braków (`01_missing_values.png`).

Współczynnik braków dla kolumny *j*:  `r_j = (1/n) · Σ 1[x_ij = brak]`.

### 3.3 `analyze_price_distribution()` – rozkład cen

Dla cen (osobno sprzedaż i najem) liczy **momenty rozkładu**:

| Wielkość | Wzór | Co mówi |
|---|---|---|
| Średnia | `ȳ = (1/n) Σ yᵢ` | środek ciężkości |
| Odchylenie standardowe | `s = √[ (1/(n−1)) Σ (yᵢ−ȳ)² ]` | rozrzut |
| Współczynnik zmienności | `CV = s / ȳ` | rozrzut względny (porównywalny między rynkami) |
| Skośność | `g₁ = [(1/n)Σ(yᵢ−ȳ)³] / [(1/n)Σ(yᵢ−ȳ)²]^{3/2}` | `g₁>0`: długi „ogon" po stronie wysokich cen |
| Kurtoza nadwyżkowa | `g₂ = [(1/n)Σ(yᵢ−ȳ)⁴] / [(1/n)Σ(yᵢ−ȳ)²]² − 3` | `g₂>0`: „cięższe ogony" niż rozkład normalny |

**Wyniki:**

| | Sprzedaż | Najem |
|---|---|---|
| średnia / mediana | 784 183 / 699 000 PLN | 3 853 / 3 100 PLN |
| CV | 0,522 | 0,618 |
| skośność `g₁` | 1,757 | 2,546 |
| kurtoza `g₂` | 4,526 | 8,646 |
| skośność po `ln` | **0,074** | **0,596** |

**Wniosek:** ceny są silnie prawoskośne (średnia > mediana). Po **logarytmie naturalnym** skośność spada niemal do zera
(sprzedaż) – rozkład jest bliski **log-normalnemu** (czyli `ln(cena)` ma rozkład zbliżony do normalnego).

**Test normalności D'Agostino–Pearsona** (`scipy.stats.normaltest`, na próbce 5000 obserwacji): łączy skośność i kurtozę w statystykę
`K² = Z₁(g₁)² + Z₂(g₂)² ~ χ²(2)` przy hipotezie zerowej o normalności. Dla cen surowych `p ≈ 0` (odrzucamy normalność);
dla `ln(cena)` sprzedaży `p = 0,028` (dużo bliżej normalności), dla najmu `p ≈ 4·10⁻⁷⁸`. Przy dużej próbie test odrzuca nawet
drobne odstępstwa, więc **ważniejsza od p-value jest skośność** (0,07 – praktycznie symetryczny).

Wykresy: histogram + KDE (estymator gęstości jądrowej), boxplot, wykres kwantyl-kwantyl (QQ) dla `ln(cena)`, porównanie rynków
(`02_…`, `03_…`).

### 3.4 `correlation_maps()` – korelacje Pearsona i Spearmana

Liczy macierze korelacji dla cech numerycznych (15 zmiennych razem z ceną), osobno dla każdego rynku.

- **Pearson** – zależność **liniowa**:
  `r = Σ(xᵢ−x̄)(yᵢ−ȳ) / [ √Σ(xᵢ−x̄)² · √Σ(yᵢ−ȳ)² ]`, zakres [−1, 1]. Wrażliwy na wartości odstające.
- **Spearman** – zależność **monotoniczna** (czy „im więcej X, tym więcej Y", niekoniecznie liniowo) – to Pearson liczony
  na **rangach** (pozycjach po posortowaniu):
  `ρ = 1 − 6 Σdᵢ² / [n(n²−1)]`, gdzie `dᵢ` = różnica rang. Odporny na outliery.

**Dlaczego oba?** Gdy `ρ` znacząco różni się od `r`, to sygnał nieliniowości lub wpływu outlierów. Przykład: `buildYear` w sprzedaży –
Pearson 0,141, Spearman 0,234 (zależność rosnąca, ale nieliniowa: ceny rosną głównie dla budynków po 2000 r.).

**Wyniki (korelacja z ceną, Pearson/Spearman):**

| Cecha | Sprzedaż | Najem |
|---|---|---|
| `squareMeters` | 0,638 / 0,586 | 0,766 / 0,677 |
| `rooms` | 0,495 / 0,470 | 0,644 / 0,608 |
| `buildYear` | 0,141 / 0,234 | −0,004 / 0,031 |
| `restaurantDistance` | −0,106 / −0,164 | −0,155 / −0,240 |

Najsilniejszy jest metraż. Odległości do punktów użyteczności korelują **ujemnie** (dalej od infrastruktury = taniej).
Cechy skorelowane między sobą (np. `rooms` i `squareMeters`) to **współliniowość** – ważna przy modelach liniowych.

### 3.5 `detect_outliers()` – wartości odstające

Dwie klasyczne metody (plus wariant na logarytmie):

1. **Reguła IQR (Tukey):** `IQR = Q₃ − Q₁`; obserwacja jest odstająca, gdy `y < Q₁ − 1,5·IQR` lub `y > Q₃ + 1,5·IQR`.
   Nieparametryczna (nie zakłada rozkładu).
2. **Z-score:** `z = (y − ȳ)/s`, odstająca gdy `|z| > 3`. Zakłada rozkład zbliżony do normalnego.
3. **Z-score na `ln(y)`** – odporniejszy przy skośności.

| | n | IQR [%] | `|z|>3` [%] | `|z_log|>3` [%] |
|---|---|---|---|---|
| Sprzedaż | 195 568 | 5,53 | 1,84 | 0,14 |
| Najem | 70 847 | 7,75 | 2,64 | 0,96 |

(Granice IQR: sprzedaż `[−95 000; 1 545 000]`, najem `[−485; 7 475]`.)

**Wniosek:** IQR i z-score na surowej cenie „widzą" dużo outlierów głównie dlatego, że rozkład jest prawoskośny (wysokie ceny
są po prostu rzadkie, nie błędne). Po `ln` outlierów jest ≤ 1%. **Dlatego w modelowaniu outlierów nie usuwamy** – logarytm
ogranicza ich wpływ, a usuwanie „drogich" mieszkań uczyłoby model ignorowania luksusu.

### 3.6 `compare_cities()` – porównanie miast

- **Normalizacja:** `u = cena / powierzchnia` (PLN/m²) – bo cena całkowita zależy od metrażu.
- **Mediana zamiast średniej** (odporność na prawoskośność).
- Tabele (`city_stats_*.csv`), rankingi, boxploty i zestawienie sprzedaż vs najem.
- **Rentowność najmu brutto** miasta *c*:
  `Yield_c = 12 · med(u_najem,c) / med(u_sprzedaż,c) · 100%` – ile procent ceny zakupu zwraca się w rocznym czynszu
  (bez kosztów, podatków i pustostanów).

**Wyniki:** najdroższe są Warszawa (mediana 16 900 PLN/m²), Kraków (15 357), Gdańsk (13 422); najtańsze Częstochowa (6 392),
Bydgoszcz (7 579), Katowice (7 886). Hierarchia miast jest podobna dla sprzedaży i najmu. Rentowność jest **odwrotnie** związana
z ceną: najwyższa w tańszych miastach (Radom 7,6%, Katowice 7,4%), najniższa w drogich (Kraków 5,1%, Warszawa 5,7%).

---

## 4. Etap 2 – `ml_pipeline.py`: modelowanie

### 4.1 Sformułowanie problemu

To **regresja nadzorowana**: mamy pary (cechy `x`, cena `y`) i chcemy nauczyć funkcję `f`, aby `y ≈ f(x)`.

**Zmienna celu = `ln(cena)`**, czyli `t = ln y`. Modelujemy więc: `t = f(x) + ε`, a przewidywaną cenę odzyskujemy jako
`ŷ = exp(f̂(x))`.

*Dlaczego logarytm?*
1. Rozkład ceny jest prawoskośny; `ln` czyni go niemal symetrycznym (patrz 3.3).
2. Błędy stają się **względne** (procentowe): błąd 0,1 w skali `ln` to ok. 10% ceny, niezależnie czy mieszkanie kosztuje 300 tys. czy 2 mln.
   Bez logarytmu model „optymalizowałby" głównie drogie mieszkania (bo ich błędy w PLN są największe).
3. Zależność ceny od cech jest bardziej **multiplikatywna** (np. +10 m² to „+X%", a nie „+X PLN").

*Poprawka na powrót do PLN.* Jeśli `ε ~ N(0, σ²)`, to `E[y|x] = exp(f(x))·exp(σ²/2)`; czyli `exp(f̂)` estymuje **medianę warunkową**,
a nie średnią. Przy uzyskanym `σ ≈ 0,12` (sprzedaż) i `0,16` (najem) czynnik `exp(σ²/2)` to ok. **1,007** i **1,012**
(0,7% i 1,2%) – pomijamy go.

*Interpretacja RMSE w skali ln:* `RMSE_ln = δ` oznacza typowy błąd względny ok. `e^δ − 1` (np. `0,118 → ≈12,5%`).

### 4.2 Cechy i `add_features()`

Wszystkie transformacje cech są **częścią pipeline'u**, więc uczą się wyłącznie na zbiorze treningowym (zapobiega wyciekowi informacji).
Funkcja `add_features()` jest bezstanowa i działa na surowych kolumnach:

| Nowa cecha | Wzór | Po co |
|---|---|---|
| `floorRatio` | `floor / floorCount` | względne położenie na piętrze (parter vs. ostatnie piętro) |
| `sqmPerRoom` | `squareMeters / rooms` | przestronność (duży metraż przy małej liczbie pokoi) |
| `lnSqm` | `ln(squareMeters)` | relacja log-log dla modelu liniowego |
| `monthIdx` | liczba miesięcy od 2023-08 | dryf cen w czasie (inflacja ofert) |

Dodatkowo: odpowiedzi „yes/no" → `1/0` (brak = NaN), a braki w kategoriach → osobna kategoria `"missing"`.
Łącznie model widzi **30 cech wejściowych** (16 surowych liczbowych + 4 zbudowane + 5 tak/nie + 5 kategorycznych).

### 4.3 Przygotowanie danych dla modeli (`make_pipeline()`)

Pipeline = ciąg kroków: **inżynieria cech → preprocessing → model**. Preprocessing zależy od modelu:

| Model | Liczby (braki) | Kategorie | Skalowanie |
|---|---|---|---|
| Ridge | mediana + **wskaźnik braku** (kolumna 0/1 „było NaN") | one-hot | **tak** (standaryzacja `z=(x−x̄)/s`) |
| Random Forest | mediana + wskaźnik braku | one-hot | nie (drzewa są niewrażliwe na skalę) |
| Gradient Boosting | **NaN obsługiwane natywnie** | kodowanie porządkowe jako zmienne kategoryczne | nie |

- **Imputacja medianą + wskaźnik braku:** brak zastępujemy medianą (odporna na outliery), a dodatkowa kolumna mówi modelowi
  *„tu brakowało"* – bo sam brak informacji (np. nieznany stan mieszkania) bywa informacyjny.
- **One-hot:** kategoria → kolumny 0/1 (np. `city_krakow`). Nieznana w treningu kategoria daje same zera (`handle_unknown="ignore"`).
- **Gradient Boosting natywnie:** przy każdym podziale sam „uczy się", w którą stronę kierować brakujące wartości.

### 4.4 Podział danych – dlaczego grupowy po `id`

Skoro to samo ogłoszenie występuje w kilku miesiącach (np. 92 967 unikalnych `id` na 195 568 wierszy), to **zwykły losowy podział wierszy**
wrzuciłby kopie tego samego mieszkania do zbioru treningowego i testowego. Model „zapamiętałby" je, a my mierzylibyśmy pamięć,
a nie zdolność przewidywania (**wyciek danych**, *data leakage* → zawyżone wyniki).

Dlatego:
- **`GroupShuffleSplit`** 80/20 wg `id` (ziarno 42) – wszystkie wiersze danego ogłoszenia trafiają **w całości** do train *albo* test.
  Program sprawdza to asercją (`assert not set(groups[tr]) & set(groups[te])`).
- **`GroupKFold`** (K = 5) w walidacji krzyżowej – ta sama zasada wewnątrz treningu.

Rozmiary: sprzedaż train 156 596 / test 38 972; najem train 56 818 / test 14 029.

**Zbiór testowy używamy dokładnie raz** – po wyborze modeli i hiperparametrów – do uczciwej, końcowej oceny.

### 4.5 Walidacja krzyżowa i strojenie hiperparametrów

**Hiperparametry** to ustawienia modelu wybierane *przed* treningiem (np. głębokość drzew, siła regularyzacji) – inaczej niż parametry, które model uczy się z danych.

**K-fold CV (K=5):** zbiór treningowy dzielimy na 5 części (grupowo). 5 razy trenujemy na 4 częściach i oceniamy na piątej;
wynikiem jest średnia ocena:

```
CV(θ) = (1/K) Σ_k RMSE_k ,   θ̂ = argmin_θ CV(θ)
```

Wybieramy hiperparametry o najmniejszym `CV` (RMSE na skali ln). Zaleta: ocena na danych niewidzianych podczas treningu danego modelu, bez dotykania zbioru testowego.

| Model | Strojenie |
|---|---|
| Ridge | `GridSearchCV`: 11 wartości `α` z siatki `10⁻² … 10³` (skala logarytmiczna); wybrano `α = 0,0316` (oba rynki) |
| Gradient Boosting (sprzedaż) | `RandomizedSearchCV`, 10 losowych konfiguracji z 384 możliwych: `learning_rate ∈ {0,03; 0,05; 0,08; 0,12}`, `max_leaf_nodes ∈ {31; 63; 127; 255}`, `min_samples_leaf ∈ {20; 50; 100}`, `l2_regularization ∈ {0; 0,1; 1; 10}`, `max_depth ∈ {brak; 12}` → wybrano `lr=0,05`, `max_leaf_nodes=255`, `min_samples_leaf=20`, `l2=0`, bez limitu głębokości |
| Random Forest (najem) | `RandomizedSearchCV`, 6 z 18 konfiguracji: `max_features ∈ {0,3; 0,5; 0,8}`, `min_samples_leaf ∈ {1; 2; 4}`, `max_depth ∈ {brak; 25}` → wybrano `max_features=0,3`, `min_samples_leaf=1`, bez limitu głębokości; 200 drzew, każde na 70% próby |
| Modele „referencyjne" (RF dla sprzedaży, GB dla najmu) | stałe parametry, ocenione CV (`cross_val_score`) bez strojenia – po to, by porównanie rynków było możliwe |

Losowe przeszukiwanie (*random search*) jest zwykle efektywniejsze od pełnej siatki przy wielu hiperparametrach.

### 4.6 Struktura `ml_pipeline.py` (funkcje)

| Funkcja | Co robi |
|---|---|
| `load_market(market)` | wczytuje pliki jednego rynku, odrzuca wiersze z `price ≤ 0` lub `squareMeters ≤ 0` |
| `add_features(X)` | inżynieria cech (4.2) |
| `make_pipeline(kind, estimator)` | składa pipeline: cechy → preprocessing → model (4.3) |
| `NaiveCityPricePerSqm` | model naiwny: mediana PLN/m² w mieście × metraż |
| `metrics(y, p)` | MAE, RMSE, R², MAPE (w PLN) oraz R² i RMSE na skali ln |
| `bootstrap_ci(y, p)` | 95% przedziały ufności metryk |
| `search_space(fast)` | konfiguracja strojenia (pełna lub szybka) |
| `hgb_estimator`, `rf_estimator` | fabryki modeli z ustawieniami domyślnymi |
| `fit_models(...)` | strojenie i trening Ridge, GB i RF dla jednego rynku |
| `plot_model_comparison`, `plot_pred_vs_actual`, `plot_residuals`, `plot_error_by_city`, `plot_error_by_decile`, `plot_permutation_importance` | wykresy diagnostyczne |
| `predict_grid`, `feature_effects`, `plot_city_and_heatmap` | wpływ zmiennych (rozdz. 8) |
| `run_market(market, ...)` | pełny przebieg dla jednego rynku (podział → modele → test → wykresy) |
| `main()` | uruchamia sprzedaż, potem najem, na końcu wykresy zbiorcze i `run_summary.json` |

Tryb `--fast` uruchamia to samo na ok. 8% danych i z mniejszym strojeniem (do testu). **Nadpisuje wyniki** – nie używać do wyników końcowych.

---

## 5. Algorytmy krok po kroku

### 5.1 Model naiwny (punkt odniesienia)

Dla każdego miasta liczymy w zbiorze treningowym **medianę ceny za m²**, a predykcja to ta mediana × powierzchnia mieszkania:

```
ŷ = med( cena/m² w mieście ) × squareMeters
```

*Przykład:* mediana w Krakowie ≈ 15 325 PLN/m² (zbiór treningowy), mieszkanie 60 m² → ŷ ≈ 919 500 PLN.
Model używa tylko **dwóch** informacji (miasto, metraż). Jeśli zaawansowany model nie jest od niego wyraźnie lepszy,
cały wysiłek nie ma sensu – dlatego to najważniejszy „próg wiarygodności".

### 5.2 Ridge (regresja grzbietowa)

Model liniowy w skali ln: `ln(cena) = β₀ + β₁x₁ + … + β_p x_p`. Zwykła metoda najmniejszych kwadratów (OLS) minimalizuje sumę kwadratów błędów;
**Ridge dodaje karę za duże współczynniki**:

```
β̂ = argmin_β  ‖t − Xβ‖²  +  λ ‖β‖²        =>   β̂ = (XᵀX + λI)⁻¹ Xᵀ t
```

- `λ` (w sklearn: `alpha`) – siła kary. `λ = 0` to OLS; duże `λ` „ściska" współczynniki do zera.
- **Po co kara?** Gdy cechy są silnie skorelowane (np. odległości do punktów użyteczności, `rooms` i `squareMeters`),
  współczynniki OLS stają się niestabilne (duża wariancja). Kara stabilizuje estymację kosztem niewielkiego obciążenia
  (kompromis **obciążenie–wariancja**).
- Cechy muszą być **wystandaryzowane**, aby kara traktowała je sprawiedliwie (inaczej cecha w „kilometrach" i w „metrach" karana byłaby inaczej).
- Wybrane `λ ≈ 0,032` – bardzo słaba regularyzacja. To normalne: mamy dużo obserwacji (`n ≫ p`), więc przeuczenie nie jest główną
  wadą Ridge; jego problemem jest **ograniczenie do zależności liniowych** (nie uwzględni np. interakcji „metraż × miasto").

### 5.3 Drzewo regresyjne (cegiełka dla lasu i boostingu)

Drzewo dzieli przestrzeń cech serią pytań „tak/nie" (np. *„`squareMeters` ≤ 54?"*, *„`city` = Warszawa?"*). W każdym „liściu" przewiduje
**średnią** wartości celu z obserwacji, które tam trafiły. Wybór pytania w węźle `S` maksymalizuje **redukcję wariancji**:

```
ΔI = Var(S) − (|S_L|/|S|)·Var(S_L) − (|S_R|/|S|)·Var(S_R)
```

(czyli szuka podziału, po którym obie grupy są jak najbardziej „jednorodne" pod względem ceny). Pojedyncze głębokie drzewo
świetnie dopasowuje dane treningowe, ale jest **niestabilne** (zmiana kilku obserwacji zmienia drzewo) – wysoka wariancja.

### 5.4 Random Forest (las losowy) – metoda dla najmu

**Pomysł: uśrednić wiele różnych drzew.**

```
f̂(x) = (1/B) Σ_{b=1..B} T_b(x) ,    B = 200
```

Różnorodność drzew zapewniają dwa mechanizmy:
1. **Bootstrap (bagging):** każde drzewo uczy się na losowej próbie obserwacji ze zwracaniem (u nas 70% wielkości zbioru).
2. **Losowanie cech:** w każdym podziale drzewo rozważa tylko losowy podzbiór cech (u nas `max_features = 0,3` → 30% cech).

**Dlaczego uśrednianie działa?** Dla `B` drzew o wariancji `σ²` i średniej wzajemnej korelacji `ρ`:

```
Var( f̂ ) = ρ·σ² + (1 − ρ)/B · σ²
```

*Przykład:* `σ²=1, ρ=0,5, B=200` → `Var = 0,5 + 0,0025 = 0,5025`, czyli połowa wariancji pojedynczego drzewa. Dalsza redukcja
wymaga **obniżenia korelacji `ρ`** – do tego służy losowanie cech (stąd mały `max_features`). Głębokie drzewa (`min_samples_leaf = 1`)
mają małe **obciążenie**, a uśrednianie zbija ich wariancję.

**Zalety:** odporny, mało wrażliwy na hiperparametry, radzi sobie z nieliniowościami i interakcjami, nie wymaga skalowania.
**Wady:** nie ekstrapoluje poza zakres danych (poza zakresem „płaska" predykcja), duży rozmiar modelu (u nas 130 MB), słabiej od boostingu
wykorzystuje subtelne zależności.

*Dlaczego dla najmu:* mniejsza próba (ok. 57 tys.) i większy szum ogłoszeń (CV = 0,62) – metoda uśredniająca jest tu naturalnie odporna na wariancję.

### 5.5 Gradient Boosting – metoda dla sprzedaży

**Pomysł: budować model stopniowo, każde nowe drzewo poprawia błędy poprzednich.**

1. Start: `F₀ = średnia(t)` (stała predykcja).
2. Dla `k = 1, 2, …, K`:
   - policz **residua** (błędy bieżącego modelu): `r_ik = t_i − F_{k−1}(x_i)`
     (to jest **ujemny gradient** funkcji straty `L = ½(t−F)²` – stąd nazwa „gradient boosting"),
   - dopasuj małe drzewo `h_k` do tych residuów,
   - zaktualizuj: `F_k = F_{k−1} + ν · h_k`, gdzie `ν` (`learning_rate`, u nas 0,05) to „krok".

Wynik końcowy: `F_K(x) = F₀ + ν · Σ h_k(x)`.

**Przykład liczbowy (intuicja).** Trzy mieszkania, `t = (13,0; 13,4; 14,0)`. `F₀ = 13,467`, residua `(−0,467; −0,067; +0,533)`.
Jeśli `h₁` odtworzy residua idealnie, to po jednym kroku z `ν = 0,05` model naprawia 5% błędu:
`F₁ = (13,443; 13,463; 13,493)`. Po `k` krokach nieskorygowana część błędu to `(1−ν)^k = 0,95^k`; po 100 krokach `≈ 0,6%`.
Małe `ν` + wiele drzew = **ostrożne, stabilne uczenie** (zmniejsza ryzyko przeuczenia).

**Wersja histogramowa** (`HistGradientBoostingRegressor`): wartości cech są grupowane w maks. 255 przedziałów (*binning*), dzięki czemu
szukanie podziałów jest bardzo szybkie nawet przy 150 tys. wierszy. **Zysk z podziału** (z gradientem `G`, hesjanem `H`, karą `λ₂`):

```
Gain = ½ [ G_L²/(H_L+λ₂) + G_R²/(H_R+λ₂) − (G_L+G_R)²/(H_L+H_R+λ₂) ]
```

Dla straty kwadratowej `G` to suma residuów w grupie, a `H` – liczba obserwacji.

**Wczesne zatrzymanie (early stopping):** 10% danych treningowych jest odkładane jako walidacja; trening kończy się, gdy przez 25 kolejnych
iteracji wynik na walidacji się nie poprawia (maks. 1000 iteracji) – to zabezpieczenie przed przeuczeniem.

**Zalety:** zwykle najdokładniejszy na danych tabelarycznych, natywna obsługa braków i kategorii, szybki.
**Wady:** więcej hiperparametrów, wrażliwy na ich dobór, trudniejszy w interpretacji niż las.

*Dlaczego dla sprzedaży:* duża próba (ok. 157 tys.) pozwala boostingowi wykorzystać złożone interakcje (np. metraż × lokalizacja × rok budowy).
CV to potwierdza: GB `0,1206` vs RF `0,1285` (RMSE_ln).

### 5.6 Obciążenie i wariancja (podsumowanie porównania metod)

| Metoda | Obciążenie (uproszczenie) | Wariancja | Uwagi |
|---|---|---|---|
| Ridge | wysokie (tylko liniowość) | niska | stabilny, interpretowalny, najsłabszy tu wynikowo |
| Random Forest | niskie | zbijana uśrednianiem | solidny „domyślny" wybór |
| Gradient Boosting | najniższe (iteracyjna korekta) | kontrolowana (`ν`, regularyzacja, early stopping) | najdokładniejszy przy dużych danych |

---

## 6. Ocena modeli

### 6.1 Metryki (liczone w PLN po powrocie z ln)

| Metryka | Wzór | Interpretacja |
|---|---|---|
| **MAE** | `(1/n) Σ |yᵢ − ŷᵢ|` | typowy błąd w PLN (łatwy do zrozumienia) |
| **RMSE** | `√[(1/n) Σ (yᵢ − ŷᵢ)²]` | jak MAE, ale **mocniej karze duże błędy** |
| **R²** | `1 − Σ(yᵢ−ŷᵢ)² / Σ(yᵢ−ȳ)²` | jaką część zmienności cen model wyjaśnia (1 = idealnie, 0 = tak jak stała średnia) |
| **MAPE** | `(100%/n) Σ |yᵢ−ŷᵢ|/yᵢ` | błąd **procentowy** – porównywalny między sprzedażą i najmem |
| RMSE_ln, R²_ln | jak wyżej, ale na `ln y` | błąd w skali, w której model był uczony |

Różne metryki, bo każda pokazuje coś innego: MAE i MAPE są intuicyjne, RMSE wykrywa „duże pomyłki", R² jest bezwymiarowe.

### 6.2 Przedziały ufności metryk – bootstrap

Metryka policzona na jednym zbiorze testowym to **jedna liczba**, a chcemy wiedzieć, jak bardzo mogłaby się zmienić przy innej próbie.
**Bootstrap percentylowy:** `B = 300` razy losujemy ze zwracaniem zbiór testowy (tej samej wielkości), liczymy metrykę, a przedział 95%
to percentyle 2,5% i 97,5% z 300 wyników. Pozwala to sprawdzić, czy różnica między modelami jest „realna" czy mieści się w szumie
(np. gdy przedziały się nie pokrywają, różnica jest wiarygodna).

### 6.3 Diagnostyka modelu głównego

| Wykres | Co sprawdza |
|---|---|
| Predykcja vs rzeczywistość (`11_…`) | czy punkty układają się wzdłuż przekątnej; rozkład błędu względnego |
| Reszty vs wartości dopasowane (`12_…`) | czy błąd nie zależy od poziomu ceny (**homoskedastyczność**) i nie ma wzorca (brak obciążenia) |
| Histogram reszt + QQ-plot (`12_…`) | czy reszty są ok. normalne (ciężkie ogony = pojedyncze „dziwne" ogłoszenia) |
| Błąd wg miasta (`13_…`) | gdzie model radzi sobie gorzej; porównanie z modelem naiwnym |
| Błąd wg decyla ceny (`14_…`) | czy model zaniża drogie i zawyża tanie mieszkania |
| Permutation importance (`15_…`) | które cechy są naprawdę ważne (rozdz. 8) |

**Co wyszło:**
- Reszty wyśrodkowane (średnia ≈ 0: `−0,0003` sprzedaż, `+0,0028` najem), odchylenie `0,118` / `0,156`, skośność `0,04` / `0,19`,
  kurtoza `3,48` / `1,71` – czyli model **nie jest systematycznie obciążony**, są lekkie „grube ogony".
- Błąd ma kształt **litery U** względem decyla ceny: największy dla najtańszych i najdroższych mieszkań. Obciążenie: najtańsze są
  **zawyżane** (D1: +4,5% sprzedaż, +7,5% najem), najdroższe **zaniżane** (D10: −4,3% sprzedaż). To klasyczna **regresja do średniej**:
  modele „ściągają" skrajne wartości do środka.
- Błąd wg miast: sprzedaż 7,6% (Lublin) … 11,3% (Katowice); najem 9,6% (Gdańsk) … 16,9% (Białystok, n=89). W małych miastach
  (np. Radom w najmie, n=46) model naiwny bywa lepszy – zbyt mała próba.

---

## 7. Wyniki liczbowe

### 7.1 Zbiór testowy (po jednokrotnym użyciu)

**Sprzedaż** (n_test = 38 972):

| Model | MAE [PLN] | RMSE [PLN] | R² | MAPE [%] | RMSE_ln |
|---|---|---|---|---|---|
| Naiwny | 154 566 | 227 210 | 0,696 | 18,93 | 0,238 |
| Ridge | 115 247 | 179 428 | 0,811 | 14,03 | 0,180 |
| Random Forest | 72 184 | 119 711 | 0,916 | 9,03 | 0,125 |
| **Gradient Boosting** | **68 905** | **110 812** | **0,928** | **8,69** | **0,118** |

**Najem** (n_test = 14 029):

| Model | MAE [PLN/mies.] | RMSE | R² | MAPE [%] | RMSE_ln |
|---|---|---|---|---|---|
| Naiwny | 787 | 1 204 | 0,722 | 20,38 | 0,254 |
| Ridge | 656 | 1 074 | 0,779 | 16,08 | 0,207 |
| Gradient Boosting | 475 | 777 | 0,884 | 11,92 | 0,159 |
| **Random Forest** | **459** | **750** | **0,892** | **11,61** | **0,156** |

95% przedziały ufności (bootstrap): sprzedaż GB – MAPE `[8,60; 8,77]`, R² `[0,925; 0,931]`; najem RF – MAPE `[11,43; 11,80]`, R² `[0,886; 0,899]`.

**Poprawa względem modelu naiwnego (MAPE):** sprzedaż 18,9% → 8,7% (spadek o 54%); najem 20,4% → 11,6% (spadek o 43%).

### 7.2 Walidacja krzyżowa (RMSE na skali ln, średnia ± odch. std. z 5 foldów)

| Rynek | Ridge | Random Forest | Gradient Boosting |
|---|---|---|---|
| Sprzedaż | 0,1765 ± 0,0008 | 0,1285 ± 0,0010 (bez strojenia) | **0,1206 ± 0,0017** (strojony) |
| Najem | 0,2090 ± 0,0025 | **0,1610 ± 0,0022** (strojony) | 0,1599 ± 0,0022 (bez strojenia) |

### 7.3 Uczciwa interpretacja

- **Sprzedaż:** GB wyraźnie lepszy od RF (różnica `≫` odchylenie z foldów, przedziały bootstrap się nie pokrywają).
- **Najem:** RF i GB są **praktycznie remisem** (CV: 0,1599 vs 0,1610 – w granicach błędu; na teście RF minimalnie lepszy, przedziały
  ufności częściowo się pokrywają; różnica MAE ≈ 17 PLN/mies.). RF wybrano jako drugą, odmienną metodę projektu (zgodnie z założeniem
  „dwie metody dla dwóch rynków"), co jest opisane w prezentacji – nie twierdzimy, że RF jest zdecydowanie lepszy.
- Wszystkie modele zaawansowane wyraźnie przewyższają Ridge (R² 0,88–0,93 vs 0,78–0,81) → w danych są silne **nieliniowości i interakcje**.

---

## 8. Wpływ zmiennych

### 8.1 Permutation importance (ważność permutacyjna)

Pytanie: *o ile pogorszy się model, jeśli „zepsujemy" daną cechę?* Algorytm: dla cechy *j* losowo **tasujemy** jej wartości w zbiorze
testowym (cecha traci związek z ceną), liczymy RMSE (skala ln) i odejmujemy RMSE bez tasowania; powtarzamy 5 razy i uśredniamy:

```
PI_j = (1/R) Σ_r RMSE( X z przetasowaną cechą j ) − RMSE( X ),    R = 5
```

Duże `PI` = cecha ważna. Liczone na 8000 losowych obserwacji testowych; tasowane są **surowe kolumny**, więc ważność cech pochodnych
(np. `lnSqm`) „wpada" do cechy źródłowej (`squareMeters`).

| Cecha | Sprzedaż (GB) | Najem (RF) |
|---|---|---|
| `squareMeters` | 0,287 | 0,257 |
| `city` | 0,280 | 0,142 |
| `longitude` | 0,082 | 0,052 |
| `buildYear` | 0,056 | 0,037 |
| `centreDistance` | 0,031 | 0,021 |

**Uwaga interpretacyjna:** cechy skorelowane (miasto, szerokość i długość geograficzna – wszystkie opisują lokalizację) **dzielą się** ważnością,
więc każda osobno wygląda na mniej ważną niż „lokalizacja jako całość".

### 8.2 Krzywe zależności cząstkowej (PDP) i ICE

Pytanie: *jak zmienia się przewidywana cena, gdy zmieniamy tylko jedną cechę?* Dla cechy *j* i wartości odniesienia `v₀` (mediana) liczymy
dla `N = 1500` mieszkań z testu średni **względny** efekt:

```
Δ_j(v) = (100/N) Σ_i ( exp[ f̂(v, x_{i,−j}) − f̂(v₀, x_{i,−j}) ] − 1 )   [%]
```

(`x_{i,−j}` = wszystkie pozostałe cechy i-tego mieszkania bez zmian). Każde pojedyncze mieszkanie daje własną krzywą (**ICE**);
pasmo 10–90% na wykresie pokazuje rozrzut efektu między mieszkaniami, a linia to średnia (**PDP**).

**Wyniki (zmiana ceny względem mediany cechy):**

| Cecha | Sprzedaż | Najem |
|---|---|---|
| Powierzchnia (28 → 120 m²) | −36% → +90% | −21% → +97% |
| Rok budowy (1950 → 2022) | ≈ 0% → +20% (efekt głównie po 2000 r.) | −5% → +12% |
| Odległość od centrum (0,4 → 11 km) | +7% → −5% | +6% → −3,5% |
| Liczba pokoi (1 → 5, przy stałym metrażu) | −2,5% → +1% | −4% → +7% |
| Piętro | < 1% | < 1% |

**Elastyczność względem powierzchni** (`Δ ln ŷ / Δ ln a`, z krańców zakresu): ok. **0,74** (sprzedaż) i ok. **0,60** (najem). Wartości `< 1`
oznaczają, że cena rośnie **wolniej niż metraż**, czyli cena za m² maleje wraz z powierzchnią (większe mieszkania są „tańsze za metr").

**Ostrożnie:** efekt „liczby pokoi" jest mały, bo liczony przy **stałym metrażu** (metraż już „wyjaśnia" większość). Takie efekty ceteris paribus
przy skorelowanych cechach interpretujemy z ostrożnością.

### 8.3 Efekt miasta i mapa cieplna

- **Efekt miasta:** ta sama próba mieszkań wyceniana jest tak, jakby leżała w każdym z miast (zmieniana jest tylko etykieta `city`).
  Wynik zgadza się z EDA (Warszawa > Kraków/Gdańsk/Wrocław ≫ Częstochowa/Radom w sprzedaży). **Zastrzeżenie:** współrzędne i odległość od centrum
  pozostają z miasta oryginalnego, więc ten efekt jest **dolnym oszacowaniem** wpływu lokalizacji (szczególnie w najmie, gdzie RF część informacji
  o mieście czerpie ze współrzędnych).
- **Mapa cieplna powierzchnia × odległość od centrum** (siatka 20×20, próba 500 mieszkań): poziomice są niemal pionowe – o cenie decyduje
  głównie metraż; bliskość centrum podnosi cenę przede wszystkim dużych mieszkań (interakcja).

---

## 9. `export_models.py` i aplikacja `app.py`

### 9.1 `export_models.py`

Po co: `ml_pipeline.py` nie zapisuje modeli (RF ma ok. 130 MB), a aplikacja ich potrzebuje.

1. Wczytuje `outputs/ml/run_summary.json` (najlepsze hiperparametry z pełnego przebiegu).
2. **Odtwarza ten sam podział train/test** (ziarno 42) i sprawdza asercją, że liczności zgadzają się z raportem.
3. Trenuje model główny (GB dla sprzedaży, RF dla najmu) z najlepszymi parametrami, a także Ridge.
4. **Weryfikuje**: oblicza metryki testowe i drukuje je (zgadzają się z raportem: MAPE 8,69% i 11,61%; R² 0,9278 i 0,8924) – dowód, że to dokładnie te same modele.
5. Zapisuje: `models/sale_hgb.joblib` (13 MB), `models/rent_rf.joblib` (130 MB), Ridge dla obu rynków oraz `models/meta.json`.

`meta.json` zawiera m.in.: **kwantyle reszt** (do przedziałów predykcji), mediany PLN/m² do modelu naiwnego, domyślne wartości cech dla każdego miasta
(mediany), listy dostępnych kategorii i okresów.

### 9.2 Aplikacja `app.py` (Streamlit)

**Streamlit** pozwala zbudować aplikację webową w Pythonie: skrypt jest **uruchamiany ponownie przy każdej zmianie widżetu**, więc wyniki
odświeżają się „na żywo". Modele ładowane są raz (`@st.cache_resource`).

**Przepływ po zmianie parametru:**
1. `sidebar_inputs()` zbiera wartości z panelu (miasto, metraż, rok itd.); pola „nie wiem" → NaN.
2. `build_rows()` buduje jednowierszową tabelę z **tymi samymi kolumnami** co dane treningowe (w tym domyślne medianowe wartości współrzędnych i odległości dla miasta).
3. `predict_all()` wywołuje pipeline (cechy → preprocessing → model), potem `exp(·)` zamienia ln-predykcję na PLN. Dla porównania liczy też Ridge i model naiwny.
4. **Przedział predykcji 90%:** `[ŷ·exp(q₅%), ŷ·exp(q₉₅%)]`, gdzie `q` to kwantyle reszt ln z **zbioru testowego** (sprzedaż: −0,188 … +0,188 → ok. −17% … +21%;
   najem: −0,249 … +0,264 → ok. −22% … +30%). To przybliżenie: zakłada podobną niepewność dla każdego mieszkania.
5. Rentowność: `12·czynsz/cena·100%`.

**Zakładki:**
- *Predykcja* – oba rynki naraz, przedziały, cena za m², rentowność, porównanie trzech modeli.
- *Co jeśli?* – wybrana cecha przebiega siatkę wartości (reszta bez zmian), wykres z przedziałem 90% i gwiazdką dla bieżącego mieszkania.
- *Porównanie miast* – to samo mieszkanie w 15 miastach (zmieniane: miasto + mediany współrzędnych i odległości; odległość od centrum i POI z panelu).
- *O modelach* – metryki testowe i wykresy ważności cech.

**Dobre do wiedzy:**
- W danych najmu występuje tylko jedna wartość `ownership` (kondominium), więc inne opcje formy własności model najmu ignoruje (nie ma na co wpływać).
- Okres ofert steruje cechą `monthIdx`; model uczono na miesiącach 2023-08 … 2024-06, więc nie przewiduje przyszłości poza tym zakresem.
- Warszawa 55 m², ustawienia domyślne → ok. 851 tys. PLN i ok. 3 530 PLN/mies.; Łódź 55 m² → ok. 454 tys. PLN i ok. 2 040 PLN/mies.

---

## 10. Prezentacja i pliki `.bat`

**`prezentacja.tex`** (LaTeX/Beamer, ok. 45 slajdów, ton naukowy) – sekcje: wprowadzenie, profilowanie danych, rozkłady cen, korelacje, outliery, porównanie miast,
**sformułowanie problemu ML**, **modele i matematyka**, **wyniki testowe**, **diagnostyka**, **wpływ zmiennych**, ograniczenia, wnioski.
Zawiera wzory (momenty, korelacje, IQR, Ridge, wariancja lasu, gain boostingu, metryki, bootstrap, PDP) i wykresy z `outputs/` oraz `outputs/ml/`.
Kompilacja: `pdflatex prezentacja.tex` (dwukrotnie). Używa pakietu `lmodern` (czcionki wektorowe).

**`START_APLIKACJA.bat`** – ustawia (jeśli trzeba) plik Streamlita pomijający pytanie o e-mail, sprawdza obecność `models\meta.json` i uruchamia `python -m streamlit run app.py`.
**`START_PIPELINE.bat`** – uruchamia kolejno `main.py` → `ml_pipeline.py` → `export_models.py`, przerywa przy błędzie.

---

## 11. Ograniczenia projektu

1. **Ceny ofertowe, nie transakcyjne.** Rzeczywiste ceny sprzedaży bywają niższe; modele odzwierciedlają to, za ile mieszkania *wystawiano*.
2. **Krótki horyzont czasowy** (sprzedaż 11 miesięcy, najem 8). Test jest losowy po ogłoszeniach (grupowo), a **nie czasowy**; nie wiemy, jak model
   zadziała na przyszłych miesiącach (to wymagałoby podziału „stare → nowe").
3. **Możliwy wyciek resztkowy:** to samo mieszkanie może zostać ponownie wystawione pod nowym `id` – wtedy wyniki są nieco optymistyczne.
4. **Ograniczone strojenie:** 10 (GB) i 6 (RF) konfiguracji; wybrane `max_leaf_nodes = 255` leży na granicy siatki – szersze strojenie mogłoby dać niewielką poprawę.
5. **Wybór metody dla najmu:** różnica RF–GB mieści się w niepewności (rozdz. 7.3).
6. **Przedziały predykcji** są przybliżone (jedne kwantyle reszt dla wszystkich mieszkań; w rzeczywistości niepewność bywa większa dla nietypowych mieszkań).
7. **Efekt miasta** w analizie „te same mieszkania w innych miastach" jest dolnym oszacowaniem (współrzędne pozostają).
8. **Małe miasta** (Radom, Białystok, Częstochowa w najmie) mają niską liczność – większe błędy, mniejsza wiarygodność.
9. **Regresja do średniej:** skrajnie tanie mieszkania są zawyżane, a skrajnie drogie zaniżane.
10. Metoda **nie wyjaśnia przyczynowości** – PDP i ważność cech opisują zależności w danych i w modelu, a nie „co by się stało, gdybyśmy faktycznie zmienili daną cechę".

---

## 12. Pytania i odpowiedzi

**O dane i EDA**

**1. Dlaczego rozkład cen jest prawoskośny?** Ceny nie mogą być ujemne, a droższe mieszkania rosną „procentowo" (proces multiplikatywny),
co daje długi prawy ogon (rozkład zbliżony do log-normalnego). Skośność sprzedaży 1,76 → po `ln` 0,07.

**2. Dlaczego mediana zamiast średniej do porównania miast?** Mediana jest odporna na wartości skrajne i prawoskośność; średnia jest „ciągnięta" w górę przez drogie oferty.

**3. Po co Pearson *i* Spearman?** Pearson mierzy liniowość i jest wrażliwy na outliery; Spearman (na rangach) – monotoniczność i jest odporny. Rozbieżność sygnalizuje nieliniowość/outliery (np. `buildYear`: 0,14 vs 0,23).

**4. Czemu nie usunięto outlierów?** Przy prawoskośnym rozkładzie IQR „flaguje" 5–8% drogich, ale prawdziwych ofert. Po `ln` outlierów jest ≤ 1%, a usunięcie luksusowych mieszkań pogorszyłoby model dla tej grupy.

**5. Co oznacza, że p-value testu normalności dla `ln(cena)` jest małe?** Przy dużym `n` test wykrywa nawet nieistotne praktycznie odstępstwa. Ważniejsza jest skośność (0,07 – praktycznie symetryczny rozkład).

**6. Co to jest rentowność brutto i dlaczego jest wyższa w tańszych miastach?** `12·czynsz/cena`. Czynsze rosną wolniej niż ceny zakupu przy przechodzeniu do droższych miast, więc stosunek maleje (Kraków 5,1%, Radom 7,6%). Nie uwzględnia kosztów, podatków i pustostanów.

**O metodologii ML**

**7. Dlaczego modelujemy `ln(cena)`?** Symetryzuje rozkład, zamienia błędy na względne (procentowe) i odpowiada multiplikatywnej naturze cen. Bez tego model skupiałby się na drogich mieszkaniach.

**8. Czy powrót z `ln` do PLN nie wprowadza obciążenia?** `exp(f̂)` estymuje medianę, a nie średnią; poprawka `exp(σ²/2)` to tylko 0,7% (sprzedaż) i 1,2% (najem), więc ją pomijamy.

**9. Co to jest wyciek danych i jak go uniknięto?** Informacja z testu „przecieka" do treningu. Tu: to samo ogłoszenie w kilku miesiącach. Rozwiązanie: podział grupowy wg `id` (train/test rozłączne) i `GroupKFold` w CV; transformacje uczone tylko na treningu (w pipeline).

**10. Dlaczego zbiór testowy jest użyty tylko raz?** Wielokrotne „zaglądanie" do testu i dostrajanie pod niego powoduje przeuczenie do testu (zawyżoną ocenę). Wybór modeli i hiperparametrów robimy na CV, test służy do jednej, końcowej oceny.

**11. Czym różni się walidacja krzyżowa od zbioru testowego?** CV służy do **wyboru** (hiperparametry, modele) na danych treningowych; test – do **końcowej, niezależnej oceny** wybranego modelu.

**12. Czy R² = 0,93 nie oznacza przeuczenia?** Nie: to R² na **niewidzianym** zbiorze testowym (grupowo odseparowanym), a CV daje zgodne wyniki. Przeuczenie objawiałoby się dużą różnicą „trening ≫ test". Zastrzeżenie: możliwy niewielki wyciek resztkowy (pkt 3 w rozdz. 11).

**13. Dlaczego różne metryki?** MAE/MAPE – intuicyjne; RMSE – karze duże błędy; R² – udział wyjaśnionej wariancji; MAPE – porównywalność rynków (sprzedaż vs najem mają różne skale).

**14. Co to jest bootstrap i po co?** Losowanie ze zwracaniem zbioru testowego B=300 razy, by oszacować rozrzut metryki (95% przedział) i ocenić, czy różnice między modelami są realne.

**15. Jak wybrano hiperparametry?** Random search (GB: 10 konfiguracji, RF: 6) z 5-krotną grupową CV; Ridge: pełna siatka 11 wartości `α`. Wybierano najmniejsze CV-RMSE na skali ln.

**16. Czemu Ridge, skoro jest słabszy?** To baseline liniowy: pokazuje, ile daje samo uwzględnienie liniowych zależności i ile zysku przynoszą nieliniowości i interakcje (R² 0,81 → 0,93).

**17. Czemu model naiwny?** Minimalny próg: miasto × metraż. Każdy sensowny model musi go pobić – pokazuje wartość dodaną ML (MAPE −54% / −43%).

**18. Jak model radzi sobie z brakami danych?** Ridge/RF: imputacja medianą + wskaźnik braku; GB: natywnie. Braki kategorii → osobna kategoria „missing".

**19. Dlaczego drzewa nie wymagają skalowania?** Podział zależy od *kolejności* wartości (próg), a nie od ich skali.

**O algorytmach**

**20. Czym różni się Random Forest od Gradient Boostingu?** RF: drzewa niezależne, uśredniane (redukcja wariancji). GB: drzewa kolejne, każde poprawia błędy poprzednich (redukcja obciążenia), z małym krokiem `ν`.

**21. Co robi `learning_rate` w boostingu?** Skaluje wkład każdego drzewa. Mały krok + wiele drzew = stabilniejszy, mniej przeuczony model (po k krokach nieskorygowany błąd ≈ (1−ν)^k).

**22. Co to jest early stopping?** Zatrzymanie treningu, gdy wynik na odłożonej walidacji (10%) przestaje się poprawiać przez 25 iteracji – ochrona przed przeuczeniem.

**23. Dlaczego Ridge ma karę `λ‖β‖²`?** Stabilizuje współczynniki przy współliniowości, zmniejszając wariancję kosztem niewielkiego obciążenia (kompromis obciążenie–wariancja).

**24. Dlaczego w RF `max_features = 0,3`?** Obniża korelację `ρ` między drzewami; z wzoru `Var = ρσ² + (1−ρ)σ²/B` wynika, że to właśnie `ρ` ogranicza zysk z uśredniania.

**25. Dlaczego RF dla najmu, skoro GB w CV jest minimalnie lepszy?** Różnica (0,1599 vs 0,1610) mieści się w odchyleniu z foldów; na teście RF był nieco lepszy. Założeniem projektu były dwie różne metody dla dwóch rynków – wybór jest uzasadniony, ale nie twierdzimy przewagi RF.

**O wynikach i interpretacji**

**26. Jak wytłumaczyć MAPE 8,7% i 11,6%?** Typowy błąd względny predykcji to ok. 9% (sprzedaż) i 12% (najem). Dla mieszkania za 700 tys. PLN to ok. ±60 tys.

**27. Dlaczego najem jest trudniejszy (MAPE wyższy)?** Mniejsza próba, wyższy współczynnik zmienności (0,62 vs 0,52), ceny zależą od czynników, których nie ma w danych (wyposażenie, negocjacje, krótkoterminowe stawki).

**28. Co jest najważniejsze dla ceny?** Powierzchnia i miasto (permutation importance ≈ 0,29/0,28 w sprzedaży, 0,26/0,14 w najmie), potem lokalizacja (długość/szerokość geogr.), rok budowy, odległość od centrum.

**29. Dlaczego liczba pokoi ma mały efekt w PDP, mimo wysokiej korelacji z ceną?** Przy **stałym metrażu** pokoje wnoszą mało dodatkowej informacji – korelacja wynikała głównie z tego, że więcej pokoi = większe mieszkanie.

**30. Co znaczy „elastyczność 0,74"?** Wzrost metrażu o 1% podnosi cenę przeciętnie o ok. 0,74% – cena za m² maleje wraz ze wzrostem powierzchni.

**31. Dlaczego błąd ma kształt U względem decyla ceny?** Skrajne mieszkania są rzadkie i nietypowe, a modele „ściągają" predykcje do średniej (regresja do średniej): tanie zawyżane, drogie zaniżane.

**32. Jak interpretować przedział 90% w aplikacji?** Na podstawie rozkładu błędów na teście: ok. 90% mieszkań ma cenę w tym przedziale. To przybliżenie – dla nietypowych mieszkań niepewność jest zwykle większa.

**33. Czy model można użyć do przewidywania cen w 2025 roku?** Nie bez ostrożności: dane obejmują 2023-08…2024-06; brak walidacji czasowej, a rynek dryfuje. Wymagałoby to dodatkowych danych i testu „stare → nowe".

**34. Jak sprawdzić, że aplikacja używa tych samych modeli co raport?** `export_models.py` drukuje metryki testowe po odtworzeniu modeli (MAPE 8,69% i 11,61%, R² 0,9278 i 0,8924) – identyczne z raportem; ten sam podział i ziarno (42).

**35. Co byś zrobił dalej?** Walidacja czasowa; szersze strojenie; cechy przestrzenne (klastry lokalizacji, odległości do metra/centrów handlowych); kalibracja przedziałów (np. regresja kwantylowa lub *conformal prediction*); więcej danych transakcyjnych; analiza błędów w małych miastach.

---

## 13. Ściągawka: kluczowe liczby

| Temat | Liczba |
|---|---|
| Rekordy | 266 415 (sprzedaż 195 568; najem 70 847) |
| Unikalne ogłoszenia | sprzedaż 92 967; najem 37 941 |
| Miasta | 15 |
| Okres | sprzedaż 2023-08…2024-06 (11 mies.); najem 2023-11…2024-06 (8 mies.) |
| Cechy wejściowe modelu | 30 (16 liczbowych + 4 zbudowane + 5 tak/nie + 5 kategorii) |
| Skośność ceny (surowa → ln) | sprzedaż 1,76 → 0,07; najem 2,55 → 0,60 |
| Outliery (IQR / `|z|>3` / `|z_log|>3`) | sprzedaż 5,53% / 1,84% / 0,14%; najem 7,75% / 2,64% / 0,96% |
| Najdroższe miasto (mediana PLN/m²) | Warszawa 16 900 (sprzedaż), 80,2 (najem) |
| Rentowność brutto | najwyższa Radom 7,6%, najniższa Kraków 5,1% |
| Podział | 80/20 grupowo po `id`, ziarno 42; CV: 5-fold GroupKFold |
| Sprzedaż – GB | R² 0,928; MAPE 8,69%; MAE 68 905 PLN; RMSE 110 812 PLN |
| Najem – RF | R² 0,892; MAPE 11,61%; MAE 459 PLN; RMSE 750 PLN |
| Baseline naiwny (MAPE) | 18,9% (sprzedaż); 20,4% (najem) |
| Ridge (MAPE) | 14,0% (sprzedaż); 16,1% (najem); `α = 0,0316` |
| Hiperparametry GB | `lr=0,05`, `max_leaf_nodes=255`, `min_samples_leaf=20`, `l2=0`, early stopping (10%, cierpliwość 25) |
| Hiperparametry RF | 200 drzew, `max_features=0,3`, `min_samples_leaf=1`, bootstrap 70% |
| Reszty ln | sprzedaż: średnia −0,0003, std 0,118; najem: +0,0028, std 0,156 |
| Elastyczność względem metrażu | ok. 0,74 (sprzedaż), ok. 0,60 (najem) |
| Rozmiary modeli | GB 13 MB; RF 130 MB |
| Czas pełnego przebiegu | EDA ≈ 0,5–1 min; trening ≈ 22–45 min; eksport ≈ 1 min |

---

## 14. Słownik pojęć

- **EDA** – eksploracyjna analiza danych, poznanie danych przed modelowaniem.
- **Regresja** – przewidywanie wartości liczbowej (tu: ceny).
- **Cecha (feature)** – zmienna wejściowa modelu (np. metraż).
- **Zmienna celu (target)** – to, co przewidujemy (cena; w modelu `ln(cena)`).
- **Skośność / kurtoza** – miary asymetrii i „ciężkości ogonów" rozkładu.
- **Log-normalny** – rozkład, którego logarytm jest normalny.
- **Pearson / Spearman** – korelacja liniowa / monotoniczna (na rangach).
- **IQR** – rozstęp ćwiartkowy `Q₃ − Q₁`; **Z-score** – odległość od średniej w odchyleniach standardowych.
- **Pipeline** – ciąg kroków (cechy → preprocessing → model) wykonywany spójnie na treningu i teście.
- **Imputacja** – uzupełnianie braków (tu: medianą + wskaźnik braku).
- **One-hot encoding** – zamiana kategorii na kolumny 0/1.
- **Wyciek danych (leakage)** – przedostanie się informacji z testu do treningu, zawyżające wyniki.
- **GroupShuffleSplit / GroupKFold** – podziały, w których całe grupy (ogłoszenia o tym samym `id`) trafiają do jednego zbioru.
- **Walidacja krzyżowa (CV)** – wielokrotny trening/ocena na różnych podziałach treningu, do wyboru modelu i hiperparametrów.
- **Hiperparametr** – ustawienie modelu wybierane przed treningiem.
- **Przeuczenie (overfitting)** – model dopasowany do szumu treningu, słaby na nowych danych.
- **Obciążenie i wariancja (bias–variance)** – dwa źródła błędu: zbyt prosty model (obciążenie) vs zbyt czuły na dane (wariancja).
- **Regularyzacja** – kara ograniczająca złożoność modelu (np. `λ‖β‖²` w Ridge).
- **Bagging / bootstrap** – uczenie na losowych próbach ze zwracaniem; **Random Forest** – bagging drzew + losowanie cech.
- **Boosting** – sekwencyjne dodawanie modeli poprawiających błędy poprzednich; **learning rate** – wielkość kroku.
- **Early stopping** – wczesne zatrzymanie treningu na podstawie walidacji.
- **MAE / RMSE / R² / MAPE** – metryki błędu (rozdz. 6.1).
- **Bootstrap percentylowy** – oszacowanie przedziału ufności przez wielokrotne losowanie zbioru testowego.
- **Reszta** – różnica `ln y − ln ŷ`; **homoskedastyczność** – stała wariancja reszt.
- **QQ-plot** – wykres porównujący kwantyle reszt z kwantylami rozkładu normalnego.
- **Permutation importance** – ważność cechy mierzona spadkiem jakości po przetasowaniu jej wartości.
- **PDP / ICE** – średni (PDP) i indywidualny (ICE) wpływ pojedynczej cechy na predykcję.
- **Ceteris paribus** – „przy pozostałych warunkach niezmienionych".
- **Regresja do średniej** – skrajne wartości są przewidywane bliżej średniej.
- **Elastyczność** – procentowa zmiana ceny na 1% zmiany cechy.
- **Rentowność brutto (yield)** – `12 × czynsz / cena zakupu`.
- **Streamlit** – biblioteka do budowy aplikacji webowych w Pythonie.
- **joblib** – format zapisu wytrenowanych modeli (`.joblib`).
