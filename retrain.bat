@echo off
cd /d "%~dp0"
if not exist data\PhiUSIIL_Phishing_URL_Dataset.csv (
  echo Put PhiUSIIL_Phishing_URL_Dataset.csv in the data folder first. See README.md.
  pause
  exit /b 1
)
python -m pip install -q -r requirements.txt
set PYTHONPATH=src
python -m phishlens.audit
python -m phishlens.train
python -m pytest -q tests
pause
