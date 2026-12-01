#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"
if [ -d "venv" ]; then
  source venv/bin/activate
fi

export GEMINI_MODEL="${GEMINI_MODEL:-gemini-3.5-flash-lite}"
export CHROMA_PERSIST_DIR="${CHROMA_PERSIST_DIR:-./data/chroma_data}"

exec python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
