#!/bin/bash
set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
BACKEND_DIR="$PROJECT_DIR/backend"
VENV_DIR="$PROJECT_DIR/.venv"

echo "==> Setting up Python environment..."
if [ ! -d "$VENV_DIR" ]; then
  /opt/homebrew/bin/python3.12 -m venv "$VENV_DIR"
fi

"$VENV_DIR/bin/pip" install -q -r "$BACKEND_DIR/requirements.txt"

echo "==> Starting backend on http://localhost:8000 ..."
cd "$BACKEND_DIR"
"$VENV_DIR/bin/uvicorn" main:app --host 0.0.0.0 --port 8000 --reload &
BACKEND_PID=$!

sleep 2

echo "==> Opening UI..."
open "$PROJECT_DIR/frontend/index.html"

echo ""
echo "  Backend running at: http://localhost:8000"
echo "  UI opened in browser"
echo "  Press Ctrl+C to stop"
echo ""

wait $BACKEND_PID
