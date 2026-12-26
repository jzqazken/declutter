#!/bin/bash
# Double-click to start Declutter (macOS). First run sets everything up, which takes a few minutes.
cd "$(dirname "$0")"
if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3 is not installed. Download it from https://www.python.org/downloads/ and double-click this file again."
  read -p "Press Enter to close."
  exit 1
fi
if [ ! -x .venv/bin/python ]; then
  echo "First run: installing what Declutter needs. This takes a few minutes and downloads a few GB."
  python3 -m venv .venv || { read -p "Setup failed. Press Enter to close."; exit 1; }
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt || { rm -rf .venv; read -p "Install failed. Press Enter to close."; exit 1; }
fi
.venv/bin/python app.py
