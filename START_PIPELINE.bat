@echo off
rem ============================================================
rem  Uruchamia CALY potok od poczatku (dwuklik):
rem    1) analiza danych EDA            (main.py)           ok. 1-2 min
rem    2) trening i ocena modeli ML     (ml_pipeline.py)    ok. 25-40 min
rem    3) zapis modeli dla aplikacji    (export_models.py)  ok. 1-2 min
rem  Nie zamykaj okna, dopoki nie pojawi sie napis "GOTOWE".
rem ============================================================
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8

echo.
echo ===== KROK 1/3: analiza danych (EDA) =====
python main.py
if errorlevel 1 goto blad

echo.
echo ===== KROK 2/3: trening i ocena modeli (to trwa dlugo - prosze czekac) =====
python ml_pipeline.py
if errorlevel 1 goto blad

echo.
echo ===== KROK 3/3: zapis modeli dla aplikacji =====
python export_models.py
if errorlevel 1 goto blad

echo.
echo ===== GOTOWE. Mozesz teraz uruchomic START_APLIKACJA.bat =====
pause
exit /b 0

:blad
echo.
echo [BLAD] Ktorys z krokow sie nie powiodl. Przeczytaj komunikaty powyzej
echo oraz sekcje "Rozwiazywanie problemow" w pliku INSTRUKCJA.md
pause
exit /b 1
