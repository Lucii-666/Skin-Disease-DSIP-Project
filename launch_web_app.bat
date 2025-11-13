@echo off
echo ====================================================================
echo    SKIN DISEASE CLASSIFICATION WEB APPLICATION LAUNCHER
echo ====================================================================
echo.

echo Activating virtual environment...
call .venv\Scripts\activate.bat

echo.
echo Installing Flask dependencies...
pip install -q Flask Werkzeug

echo.
echo Starting web application...
echo.
echo ====================================================================
echo    Open your browser and go to: http://localhost:5000
echo ====================================================================
echo.

python app.py

pause
