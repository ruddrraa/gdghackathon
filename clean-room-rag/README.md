# SOURCELOCK

A privacy-first, fully offline RAG chat app. AI answers locked to your sources — running locally with a Next.js frontend and FastAPI backend.

## Prerequisites
- Node.js 18+
- Python 3.11+
- Ollama installed and running (`ollama serve`)
- Llama 3 pulled (`ollama pull llama3` or `ollama pull llama3:8b`)

## Step 1 - Start Backend
```bash
cd backend
pip install -r requirements.txt
chmod +x start.sh
./start.sh
# Backend runs on http://localhost:8000
```

## Step 2 - Start Frontend
```bash
cd frontend
npm install
npm run dev
# Frontend runs on http://localhost:3000
```

## Step 3 - Open App
Go to http://localhost:3000

## Verify Backend
```bash
curl http://localhost:8000/health
# Expected: {"ok":true,"ollama":"ok","model":"llama3","model_available":true}
```
