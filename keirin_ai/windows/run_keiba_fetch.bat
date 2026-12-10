@echo off
rem === Keiba: fetch last weekend's JRA results from netkeiba (personal use, 3s interval) ===
rem   Usage: double-click (= last Sat/Sun) or  run_keiba_fetch.bat 20261205 20261206
rem   Then new horses' pedigree/profile pages (only horses not yet fetched, up to 30 min each)
cd /d "%~dp0.."
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
if not exist logs mkdir logs
.venv\Scripts\python scripts\keiba_weekly_fetch.py %* >> logs\keiba_fetch.txt 2>&1
if errorlevel 1 (
  echo netkeiba refused the requests. Try again later. See logs\keiba_fetch.txt
  pause
  exit /b 1
)
.venv\Scripts\python scripts\keiba_horse_fetch.py 1800 ped >> logs\keiba_fetch.txt 2>&1
.venv\Scripts\python scripts\keiba_horse_fetch.py 1800 prof >> logs\keiba_fetch.txt 2>&1
echo Done. data\keiba.sqlite is updated. See logs\keiba_fetch.txt
pause
