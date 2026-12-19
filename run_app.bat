@echo off
cd /d "%~dp0"
echo Installing libraries (first run only)...
python -m pip install -q -r requirements.txt
echo.
echo PhishLens is starting. Open http://127.0.0.1:5000 in your browser.
echo Press Ctrl+C to stop.
python app\app.py
pause
