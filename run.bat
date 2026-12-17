@echo off
REM One-click setup and launch for Windows (needs Python 3.10 or newer)
cd /d "%~dp0"
if not exist venv (
  for %%V in (3.13 3.12 3.11 3.10) do (
    if not exist venv py -%%V -m venv venv 2>nul
  )
  if not exist venv python -m venv venv 2>nul
)
if not exist venv (
  echo.
  echo Python 3.10 or newer is needed. Install Python 3.12 from https://www.python.org/downloads/ and run this again.
  pause & exit /b 1
)
call venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt || (echo. & echo Installation failed. See the messages above. & pause & exit /b 1)
streamlit run app.py
