#!/usr/bin/env bash
set -e

echo "Checking Ollama..."
if ! command -v ollama &> /dev/null; then
    echo "Ollama not found. Install from https://ollama.com"
    exit 1
fi

if ! ollama list 2>/dev/null | grep -q "llama3"; then
    echo "llama3 not found locally."
    echo "Run: ollama pull llama3:8b"
    echo "Then re-run this script."
    exit 1
fi

echo "Llama 3 found"
echo "Starting backend on http://localhost:8000"
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
