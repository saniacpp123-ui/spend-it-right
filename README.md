# Spend It Right — AI-Native Creator Campaign Planning Platform

AI-native creator campaign planning co-pilot combining real historical YouTube data (YouNiverse), offline-trained LightGBM + Conformalized Quantile Regression models, three LangGraph-orchestrated specialist agents (Trend Scout, Influencer Intel, Campaign Auditor), and Google OR-Tools MILP budget optimization.

---

## Run Locally

### 1. Backend (`http://localhost:8000`)
```bash
cd backend
cp .env.example .env   # omit/comment DATABASE_URL to use local SQLite fallback
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

#### (Optional) Rebuild Dataset & Retrain ML Models
```bash
cd backend
PYTHONPATH=. python app/ml/data_pipeline.py
PYTHONPATH=. python app/ml/train.py
PYTHONPATH=. python app/ml/evaluate.py
```

### 2. Frontend (`http://localhost:5173`)
```bash
cd frontend
cp .env.example .env
npm install
npm run dev
```

---

## Deployment

- **Backend (Render)**: Deploy using [render.yaml](render.yaml) (`rootDir: backend`, `dockerfilePath: ./Dockerfile`). Set `DATABASE_URL` (PostgreSQL), `CORS_ORIGINS` (your Vercel URL), and your free-tier LLM key (`GROQ_API_KEY`, `GEMINI_API_KEY`, or `OPENROUTER_API_KEY`).
- **Frontend (Vercel)**: Deploy `frontend/` with [frontend/vercel.json](frontend/vercel.json) (`npm run build` -> `dist`) and set `VITE_API_BASE_URL` to your Render API URL.
