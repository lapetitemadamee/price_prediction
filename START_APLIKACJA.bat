@echo off
rem ============================================================
rem  Uruchamia aplikacje z predykcja cen mieszkan (dwuklik).
rem  Okno przegladarki otworzy sie samo. Aby zakonczyc:
rem  zamknij to czarne okno (albo nacisnij Ctrl+C).
rem ============================================================
chcp 65001 >nul
cd /d "%~dp0"

rem Streamlit przy pierwszym uruchomieniu pyta o e-mail - pomijamy to pytanie.
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
    if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit"
    > "%USERPROFILE%\.streamlit\credentials.toml" echo [general]
    >> "%USERPROFILE%\.streamlit\credentials.toml" echo email = ""
)

if not exist "models\meta.json" (
    echo.
    echo [BLAD] Brak wytrenowanych modeli w folderze "models".
    echo Uruchom najpierw plik START_PIPELINE.bat ^(albo: python export_models.py^).
    echo.
    pause
    exit /b 1
)

echo Uruchamiam aplikacje... pierwsze ladowanie moze potrwac kilkanascie sekund.
python -m streamlit run app.py
if errorlevel 1 (
    echo.
    echo [BLAD] Nie udalo sie uruchomic aplikacji. Zobacz sekcje "Rozwiazywanie problemow" w INSTRUKCJA.md
    pause
)
