#!/usr/bin/env bash
# One-command setup and launch for macOS / Linux (needs Python 3.10 or newer)
set -e
cd "$(dirname "$0")"
if [ ! -d venv ]; then
  for v in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$v" >/dev/null; then "$v" -m venv venv; break; fi
  done
fi
[ -d venv ] || { echo "Python 3.10 or newer is needed."; exit 1; }
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
