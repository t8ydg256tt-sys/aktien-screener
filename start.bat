@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Erste Einrichtung, bitte kurz warten ...
  py -m venv .venv
)
if not exist .venv\Scripts\python.exe (
  echo Python fehlt. Bitte von python.org installieren und erneut starten.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -c "import yfinance, pandas, numpy" 2>nul
if errorlevel 1 (
  echo Pakete werden installiert ...
  .venv\Scripts\python.exe -m pip install -q --disable-pip-version-check -r requirements.txt
)
.venv\Scripts\python.exe screener.py
pause
