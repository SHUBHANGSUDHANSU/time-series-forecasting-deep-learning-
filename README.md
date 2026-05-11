Time Series Forecasting Using Deep Learning

Live Demo
- Frontend: https://time-series-forecasting-deep-learning-e2z5ifcvm.vercel.app/
- Backend API: https://ts-forecast-api.onrender.com
- API Health: https://ts-forecast-api.onrender.com/health

Deploy (Free): React + FastAPI

Architecture
- Frontend: `web/` (React + Vite) -> deploy on Vercel (free).
- Backend: `api.py` (FastAPI) -> deploy on Render Web Service (free).

1) Backend deployment (Render)
- Push this project to GitHub.
- In Render: New -> Web Service -> connect your repo.
- Use:
  - Environment: `Python`
  - Build Command: `pip install -r requirements.txt`
  - Start Command: `uvicorn api:app --host 0.0.0.0 --port $PORT`
- Health check endpoint: `/health`
- After deploy, copy backend URL (example: `https://your-api.onrender.com`).

2) Frontend deployment (Vercel)
- Import `web/` project in Vercel.
- Framework preset: `Vite`
- Build command: `npm run build`
- Output directory: `dist`
- Add environment variable in Vercel:
  - `VITE_API_URL=https://your-api.onrender.com`
- Redeploy.

3) CORS
- `api.py` already allows all origins.
- For stricter production setup, replace `allow_origins=["*"]` with your Vercel domain.

4) Notes
- First API request may be slow on free tier (cold start).
- Heavy training on free servers can timeout; keep epochs low for web usage.

Local run
- Backend: `.venv/bin/python api.py`
- Frontend:
  - `cd web`
  - `npm install`
  - `npm run dev`
