#!/usr/bin/env bash
# Starts the prediction-market page and opens it in your browser.
set -e

BACKEND="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/backend"
VENV="$BACKEND/.venv"

# The marker is written last, so an interrupted first run starts over.
if [ ! -f "$VENV/.ready" ]; then
    echo "First run: setting up..."
    python3 -m venv "$VENV"
    "$VENV/bin/pip" install --quiet -r "$BACKEND/requirements.txt"
    touch "$VENV/.ready"
fi

cd "$BACKEND"
exec "$VENV/bin/python" main.py
