#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="$ROOT_DIR/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="python3"
fi

if ! "$PYTHON" -c "import fastapi, ultralytics" 2>/dev/null; then
  "$PYTHON" -m pip install -r "$ROOT_DIR/backend/requirements.txt" -c "$ROOT_DIR/backend/constraints.txt"
fi

echo "系统地址: http://127.0.0.1:8000/ui/"
echo "API 文档: http://127.0.0.1:8000/docs"
cd "$ROOT_DIR/backend"
exec "$PYTHON" main.py
