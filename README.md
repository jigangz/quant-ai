# Quant AI

[![Live Demo](https://img.shields.io/badge/demo-live-brightgreen)](https://quant-ai-ui.vercel.app)
[![API Docs](https://img.shields.io/badge/API-OpenAPI%20docs-blue)](https://quant-ai-qzrg.onrender.com/docs)
[![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](#tech-stack)
[![React](https://img.shields.io/badge/react-19-61DAFB?logo=react&logoColor=black)](#tech-stack)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow)](LICENSE)

Production-grade **multi-task ML platform** for financial markets: direction baseline + volatility forecasting + meta-labeling signal quality + **cross-sectional stock ranking**. Full-stack (FastAPI + React), containerized, observable, deployable to Kubernetes.

**Live:** Frontend [quant-ai-ui.vercel.app](https://quant-ai-ui.vercel.app) · Backend [quant-ai-qzrg.onrender.com](https://quant-ai-qzrg.onrender.com) · [API docs](https://quant-ai-qzrg.onrender.com/docs)

> ⚠️ Research & education platform — **not investment advice**. Direction probabilities are deliberately treated as a baseline; the interesting ML is the volatility forecasting, the meta-labeling and the cross-sectional ranking on top.

**First visit?** The API runs on free tiers and may be asleep. The site then shows recorded answers of that same API, says which day they are from, and turns live by itself once the backend is up. A 4-step tour walks you through Screener → Dashboard → Portfolio → Leaderboard on first load.

---

## Screenshots

**Dashboard** — one screen per ticker: candles, 5-day direction forecast with its SHAP "why", volatility forecast, indicators, the models behind it and how they did on unseen data.
![Dashboard](docs/screenshots/dashboard.png)

**Portfolio** — your whole watchlist scored in one call: bullish/neutral/bearish split + per-ticker probability.
![Portfolio](docs/screenshots/portfolio.png)

**Leaderboard** — honest model scoreboard: active models per task with their score on unseen data + live hit-rate from the prediction log.
![Leaderboard](docs/screenshots/leaderboard.png)

---

## How you use it

**👀 Visitor — 2 minutes, zero setup**

1. Open the [live demo](https://quant-ai-ui.vercel.app) — a 4-step tour points the way
2. **Screener** — market overview, pick a ticker
3. **Dashboard** — one screen: price chart, 5-day direction probability, volatility forecast, SHAP "why", summary in words
4. **Portfolio** — your whole watchlist scored bullish / neutral / bearish in one call
5. **Paper Trading** — place a virtual order at the last close; an optional meta-label gate refuses low-quality signals and sizes the position (half-Kelly). Needs the live backend
6. **Leaderboard** — come back later: every prediction was logged, and gets scored against reality once its horizon passes

**🔬 Operator — the ML loop behind it**

1. **Seed data** — `python -m scripts.backfill_prices` (10 tickers × 2 years of daily OHLCV → Postgres)
2. **Train** — pick a target (direction / volatility / meta-label), one of 6 model types, feature groups; Optuna multi-objective search optional
3. **Promote** — the winner becomes the serving model (registry + artifact store)
4. **Serve & log** — the live server writes every forecast down once per close, before anybody can know its outcome
5. **Score honestly** — when its trading days are over, a forecast is scored by the label its model was trained on; ablation quantifies what each feature group really contributes
6. **Iterate** — the Leaderboard shows which models survive contact with live data

---

## What it does

- **Predicts** stock direction with 6 model types (logistic, random forest, XGBoost, LightGBM, CatBoost, ensemble voting/stacking) — kept as a baseline.
- **Forecasts realized volatility** for the next 5 days from HAR-style features (volatility of returns over a week, a month and a quarter). On ten large caps, trained 2008–2021 and scored on Feb 2024 – Dec 2026: **R² 0.28, QLIKE 0.140 against 0.173 for repeating the last 20 days**. With indicators in dollars (moving averages, ATR) the same model barely beat that naive forecast: [comparison](docs/benchmarks/relative_features.md).
- **Scores signal reliability** (López de Prado Ch.3) — primary signal (4 rule strategies OR the direction model) → triple-barrier with vol-scaled TP/SL → meta-classifier predicts "is this signal trade-worthy?". Purged K-Fold CV with embargo (Ch.7).
- **Ranks the cross-section** — recasts "predict up/down" as "rank relative strength": each day labels the S&P 500's top-30% forward return as the *strong* group, z-scores every factor **within that day's cross-section** (leakage-free, scaler-less — same transform at train and serve), and trains a learning-to-rank model on a Phase-B-selected factor set (28 candidates → IC + correlation de-dup → 12). Honest result on 527 names: **Rank IC ≈ 0.05 / precision@30% ≈ 0.37** — a real edge where single-stock direction has next to none (AUC 0.54). Survivorship-corrected point-in-time universe (reconstructed from S&P 500 change logs). `GET /predict/ranking` serves today's Top-N strength board.
- **Backtests the selection** — `GET /backtest/ranking` runs an **out-of-sample** Top-N portfolio backtest: every 5 days (= the label horizon, so returns are non-overlapping) score the cross-section, equal-weight the top decile, hold to the next rebalance, charge **turnover-based transaction costs**, and chain the realized returns into an equity curve vs an **equal-weight-universe benchmark** (isolates *selection* skill). On days the model had not seen (Feb – Dec 2026, 44 rebalances) the top decile returned 12.6% net of costs against 9.7% for the benchmark, but with a lower Sharpe ratio (0.59 against 0.81) and a deeper drawdown (21% against 6%), so the `/ranking` page calls it a "directional read, **not a robust Sharpe**". (OOS boundary = the persisted `test_start_date`, i.e. after fit *and* tuning — leak-free even for a hyperparameter-searched model.)
- **Gates Paper Trading orders** — opt-in meta-score threshold + half-Kelly sizing, enforced on the server before any order is placed.
- **Tracks live accuracy** — the live server writes the forecasts of its models down once per close, for the stocks they were trained on (`prediction_log`). When their trading days are over, `GET /models/{id}/accuracy` scores them against the stored prices, by the same label as in training: hit rate next to the base rate of always saying "up", realized R of the signals, mean error of the volatility. The record started on Dec 27, 2026.
- **Quantifies feature contribution** — `POST /api/ablation/run` trains 6 models (3 targets × 2 feature sets) with default params and returns a delta matrix. Frontend `/ablation` renders the heatmap (moving averages alone against momentum and realized volatility added); absent metrics render as `n/a`, never a fake `0.0`.
- **Optimizes** hyperparameters multi-objectively (NSGA-II via Optuna) and strategy parameters (TPE).
- **Backtests** both ML models and rule-based strategies with transaction costs and position sizing.
- **Explains** predictions via SHAP feature importance and vector search across historical cases.
- **Paper-trades** at the last daily close, with order list, portfolio tracking and a WebSocket stream of simulated ticks around that close.
- **Observable**: Prometheus metrics, Grafana dashboard, Kafka event stream for per-ticker real-time stats.
- **Handles time-series properly** — no look-ahead bias, deterministic train/val/test splits by date, Purged K-Fold for event-indexed meta-labels.

---

## Frontend (React 19 + shadcn/ui)

| Page | Route | What you can do |
|------|-------|-----------------|
| Screener | `/screener` | 10 large US stocks at their last daily close, 30-day sparkline, sort by change% or volume, click-through to Dashboard |
| Strength Ranking | `/ranking` | Cross-sectional Top-N strong stocks scored by the xs_strong model — rank, ticker, strength bar, score, percentile; "relative rank, not a price target" disclaimer; **out-of-sample backtest card** (equity curve vs equal-weight universe, net of costs, with an honest short-window caveat) |
| Dashboard | `/dashboard?ticker=AAPL` | Lightweight Charts K-line with ranges, 5-day direction forecast + SHAP, volatility forecast with its typical error, 7-day signal-quality sparkline, all models trained on the ticker, model selector dialog |
| Portfolio | `/portfolio` | Whole watchlist scored in one call via the portfolio agent — bullish/neutral/bearish distribution bar, per-ticker P(up), add/remove tickers, one-click into Dashboard |
| Signal Console | `/signal-console` | Watchlist × 3-strategy matrix of meta-models with AUC + E[R] cells; click a cell to preview latest reliability score, expected R, recommended action and half-Kelly sizing; one-click "Train meta" CTA fires `POST /api/meta-label/train` |
| Leaderboard | `/leaderboard` | 4 tabs (direction / volatility / meta-label / ranking): active models, best first, with their score on unseen data + live 30-day hit rate from `prediction_log` |
| Ablation | `/ablation` | Run 3 targets × 2 feature sets (moving averages vs + momentum + realized volatility) with default params, delta matrix heatmap, summary says which target gains most |
| Training | `/training` | Train any of 6 model types, Auto-Optimize (Optuna), 3-tab layout (Train / Runs / Models promote) |
| Strategy | `/strategy` | MA cross, RSI and Bollinger back-tests with schema-driven params (the sentiment strategy is listed, but needs data this deployment does not collect), **Meta-Label Coverage badge** showing per-strategy meta-model count + best AUC |
| Trading | `/trading` | Paper-trade with market/limit orders, portfolio P&L, order and trade lists, simulated ticks over WebSocket (Zustand store); **opt-in meta-label gate** (model dropdown + threshold slider + score preview) blocks low-quality signals and sizes orders by half-Kelly |
| Explain | `/explain` | What pushed the latest forecast up or down (SHAP), and what the model looks at overall |

Frontend stack: **React 19 + Vite + Tailwind v3 + shadcn/ui** (Radix primitives) **+ Lightweight Charts v4 + TanStack Query v5 + Zustand + react-hook-form + zod + Geist fonts + Vitest**. Page-level code splitting via `React.lazy()` keeps the first screen at about 150 KB of JS (gzipped).

**When the API is asleep** the site answers from `public/snapshot.json`: 337 real responses recorded by `scripts/build_demo_snapshot.py`. The front-end tests render every page from that file, so a field a page reads by the wrong name fails the build.

---

## Honest by design — what's real vs what's demo

| Piece | Status |
|-------|--------|
| Market prices | **Real** — Supabase price store, daily candles |
| Live accuracy | **Real** — forecasts are written down before their outcome is known and scored when their trading days are over; the record started on Dec 27, 2026 |
| Training & CV | **Real** — chronological splits (no look-ahead), Purged K-Fold + embargo for event-indexed meta-labels |
| Cross-sectional ranking | **Real** — Rank IC ~0.05 / precision@30% ~0.37 on 527 S&P names, survivorship-corrected point-in-time universe; an honest mid-tier edge, reported not inflated (sells the tool, not the signal) |
| News sentiment | **Not collected in this deployment** — the pipeline exists, the site shows nothing that depends on it |
| Paper trading | Virtual money at the last daily close; the streamed ticks are simulated around it |
| Hosting | Free tiers (Render + Vercel + Supabase) that sleep — the site then shows recorded API answers with their date instead of looking broken |

---

## Backend API surface (70 endpoints)

| Category | Representative endpoints |
|----------|-------------------------|
| **Health & Observability** | `/health`, `/health/ready`, `/metrics` (Prometheus) |
| **Market Data** | `/data/market`, `/data/sentiment`, `/data/news` |
| **ML Training** | `/train`, `/runs`, `/runs/{id}`, `/runs/{id}/reproduce` |
| **Models** | `/models?label_type=&ticker=`, `/models/{id}`, `/models/{id}/promote`, `/models/types` |
| **Prediction** | `/predict` (GET legacy + POST), **`POST /predict/volatility`**, **`GET /predict/ranking?top_n=`** (cross-sectional Top-N strength board) |
| **Meta-Labeling** | **`POST /api/meta-label/train`** (event-indexed labels via triple-barrier + Purged K-Fold), **`POST /api/signal-score`** (3-mode inference: explicit signal / auto-trigger / fallback), **`GET /api/meta-label/coverage?strategy=`** (per-strategy coverage + best AUC) |
| **Live Accuracy + Ablation** | **`GET /models/{id}/accuracy?window_days=30`** (scores the forecasts whose days are over, returns hit rate and base rate / realized R / vol MAE), **`POST /api/ablation/run`** (synchronous 3-target × N-feature-set trainer with delta matrix + summary) |
| **Backtest** | `/backtest`, `/backtest/report` |
| **Features** | `/features/groups`, `/features/groups/{name}` |
| **Strategies** | `/api/strategies`, `/api/strategies/{name}/signals`, `/api/strategies/{name}/backtest` |
| **Paper Trading** | `/api/trading/orders` (now accepts optional `meta_model_id` + `score_threshold` for opt-in meta gate), `/api/trading/portfolio`, `/api/trading/trades`, `/api/trading/ws/prices` |
| **Hyperparameter Optimization** | `/api/optimize/model`, `/api/optimize/strategy`, `/api/optimize/runs` |
| **Explainability** | `/explain`, `/search` |
| **News** | `/news/{ticker}`, `/news/{ticker}/sentiment-summary`, `/news/{ticker}/similar-days` |
| **RAG** | `/rag/answer`, `/rag/search`, `/rag/index` |
| **Agents** | `/agents/technical` (returns 8 model-metadata fields), `/agents/summary` |
| **Serverless Functions** | `/api/functions`, `/api/functions/{name}/invoke` |

Full OpenAPI docs: [https://quant-ai-qzrg.onrender.com/docs](https://quant-ai-qzrg.onrender.com/docs)

---

## Tech stack

| Layer | Technology |
|-------|-----------|
| Backend API | FastAPI (Python 3.11) |
| ML | scikit-learn, XGBoost, LightGBM, CatBoost, Optuna, SHAP |
| Database | PostgreSQL (Supabase) |
| Cache | Redis (fallback to in-memory) |
| Message broker | Kafka (aiokafka) / Redis / in-memory (pluggable) |
| Job queue | SQS / Redis / in-memory (pluggable) |
| Artifact storage | Local / Supabase / S3 (pluggable) |
| Observability | Prometheus metrics (`/metrics`) + Grafana dashboard |
| Frontend UI kit | shadcn/ui (built on Radix) + Lightweight Charts v4 |
| Frontend | React 19, Vite, Tailwind CSS v3, React Router v7 |
| Frontend state | TanStack Query v5 (server state) + Zustand (WebSocket live store) |
| Frontend forms | react-hook-form + zod |
| Frontend fonts | Geist + Geist Mono (@font-face woff2) |
| Frontend tests | Vitest + @testing-library/react (135 tests: pages, features, api hooks, and every page rendered from recorded API answers) |
| Container | Docker (multi-stage, separate api + consumer images) |
| Orchestration | Kubernetes (manifests in `k8s/`) + Horizontal Pod Autoscaler |
| CI | GitHub Actions (unit + contract + frontend test + docker build + post-deploy health check + keep-alive cron) |
| Deploy | Render (backend) + Vercel (frontend) + Supabase (prices + news + RLS) |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│     React 19 + shadcn/ui + Lightweight Charts (Vercel CDN)               │
│   Screener · Dashboard · Training · Strategy · Trading · Explain         │
│   lazy-loaded pages · TanStack Query cache · Zustand WS live store       │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ HTTPS / WebSocket
┌───────────────────────────────▼─────────────────────────────────────────┐
│                       FastAPI Backend (Render)                           │
│   REST + WebSocket + /metrics   │   rate-limit, CORS, request context    │
└───────────────────────────────┬─────────────────────────────────────────┘
           ┌────────────────────┼─────────────────────┬────────────────┐
           ▼                    ▼                     ▼                ▼
  ┌────────────────┐  ┌──────────────────┐  ┌──────────────────┐  ┌─────────┐
  │ Services       │  │ ModelFactory     │  │ Strategy Registry│  │ Agents  │
  │ · Training     │  │ 6 model types    │  │ 4 strategies     │  │ (LLM)   │
  │ · Predict      │  │ · logistic       │  │ · MA cross       │  └─────────┘
  │ · Backtest     │  │ · random forest  │  │ · RSI            │
  │ · Explain      │  │ · xgboost        │  │ · Bollinger      │
  │ · Optimization │  │ · lightgbm       │  │ · Sentiment      │
  │ · News         │  │ · catboost       │  └──────────────────┘
  │ · Search       │  │ · ensemble       │
  └────────┬───────┘  └──────────────────┘
           │
   ┌───────┼──────────┬──────────────┬──────────────┐
   ▼       ▼          ▼              ▼              ▼
┌──────┐┌───────┐┌──────────┐┌──────────────┐┌──────────────┐
│Redis ││ Kafka ││Postgres  ││ ArtifactStore││ Functions    │
│cache ││events ││(Supabase)││(local/S3)    ││ (serverless) │
└──────┘└───────┘└──────────┘└──────────────┘└──────────────┘

Distributed layer (k8s/ for local Minikube demo):
  · quant-ai-api (2 replicas + HPA 2-5)
  · quant-ai-consumer (subscribes prediction_events, exposes /stats/{ticker})
  · prometheus + grafana (pre-provisioned 6-panel dashboard)
```

---

## Quick start

### Docker Compose (full stack locally)

```bash
git clone https://github.com/jigangz/quant-ai.git
cd quant-ai
cp .env.example .env
# Edit .env with DATABASE_URL (Supabase or local Postgres)
docker-compose up --build
# API → http://localhost:8000
# Consumer → http://localhost:8001
# Prometheus → http://localhost:9090
# Grafana → http://localhost:3000 (admin/admin)
```

### Backend only

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
# Configure .env at minimum: DATABASE_URL
uvicorn app.main:app --reload
```

### Frontend only

```bash
cd quant-ai-ui
npm install
VITE_API_BASE=http://localhost:8000 npm run dev
# Opens at http://localhost:5173
```

### Kubernetes (Minikube, full distributed stack)

```bash
minikube start --cpus=4 --memory=6g
minikube addons enable metrics-server
eval $(minikube docker-env)
docker build -t quant-ai:latest --target production .
docker build -t quant-ai-consumer:latest -f Dockerfile.consumer .
cp k8s/secret.example.yaml k8s/secret.yaml  # fill in values
kubectl create configmap grafana-dashboards -n quant-ai \
    --from-file=observability/dashboards/quant-ai.json \
    --dry-run=client -o yaml | kubectl apply -f -
kubectl apply -f k8s/
minikube service -n quant-ai api      # open API
minikube service -n quant-ai grafana  # open dashboard
```

Full runbook: [`k8s/README.md`](k8s/README.md)

---

## Time-series data integrity

Time-series needs special handling — random shuffling leaks future data into training.

```python
# WRONG — future leaks into train
X_train, X_test = train_test_split(X, shuffle=True)

# RIGHT — chronological split
# 2020-01 → 2023-06 : train     (70%)
# 2023-07 → 2023-09 : validation (15%)
# 2023-10 → 2024-01 : test       (15%)
```

The `DatasetBuilder` enforces this via `SplitConfig` with `train_ratio`/`val_ratio`. Stacking ensembles use `KFold(shuffle=False)` to preserve ordering in OOF predictions.

---

## Data pipeline

The site runs on real market data; one idempotent script loads it and keeps it current:

| Component | Detail |
|-----------|--------|
| Source | yfinance (free, no API key needed) |
| Loader | `scripts/backfill_prices.py` — upserts, so it can run any time; a stock is loaded again as a whole when a dividend or split has changed its stored prices |
| Target | Supabase `prices` table, daily candles since April 2024 |
| Tickers | S&P 500 members since then, the ones that left the index included, plus the stocks the site compares with |
| RLS | `service_role` full access + public read via anon key |
| Schema | `scripts/create_prices_table.sql` (declarative, programmatic creation via SQLAlchemy) |

```bash
python -m scripts.backfill_prices                              # 10 tickers for a local start
python -m scripts.backfill_prices --universe live --days 10    # bring everything the site uses up to date
python -m scripts.seed_demo_models                             # retrain the site's models and swap them in
```

---

## Performance optimizations

| Fix | Technique | Impact |
|-----|-----------|--------|
| Cold start | `.github/workflows/keepalive.yml` pings the backend every 10 minutes; if it sleeps anyway, recorded answers after 2.5 s (`src/api/server.js`) | no spinner for a minute |
| Ranking 500 stocks | made by the job that loads the day's prices and stored (`app/services/daily_answers.py`); the API only reads it | 73 s on the free server → one query |
| First-screen JS | `React.lazy()` + `<Suspense>` per page | every page loads only its own code |
| Screener payload | 30 daily bars per ticker instead of the whole history | 500KB → about 35KB per screener load |

---

## Testing

```bash
# Backend — 600 tests (unit + integration + contract)
pytest tests/

# Frontend — 135 tests
cd quant-ai-ui && npx vitest run

# Ruff lint
ruff check app/ --ignore F401,F841,E501,F541,E402

# Frontend build check
cd quant-ai-ui && npm run build
```

CI runs all of the above plus Docker build + post-deploy health check on every push to `main`.

---

## Distributed systems features

Everything below actually runs — not just aspirational — with manifests, metrics, and a Grafana dashboard:

| Component | Role | Lives in |
|-----------|------|----------|
| K8s Deployments | API (2+ replicas) and consumer as separate pods | `k8s/deployment-*.yaml` |
| Horizontal Pod Autoscaler | Auto-scale api 2-5 pods on CPU > 70% | `k8s/hpa-api.yaml` |
| Liveness / readiness probes | Health-based pod restarts + traffic gating | `k8s/deployment-api.yaml` |
| Kafka prediction event stream | `/predict` fires events → consumer aggregates per-ticker stats | `app/services/prediction_event_publisher.py` + `app/workers/events_consumer.py` |
| Prometheus metrics | Auto HTTP metrics + 3 custom ML metrics (`PREDICT_TOTAL`, `PREDICT_CONFIDENCE`, `MODEL_INFERENCE_SECONDS`) | `app/core/metrics.py` |
| Grafana dashboard | 6 panels (RPS, p95 latency, predictions/min, confidence heatmap, inference time, pod count) | `observability/dashboards/quant-ai.json` |

CAP analysis and production scale-up plan in [`docs/architecture/distributed.md`](docs/architecture/distributed.md).

---

## Configuration

Key environment variables (see `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `ENV` | `dev` | Environment (dev/test/prod) |
| `DATABASE_URL` | — | PostgreSQL connection string |
| `REDIS_URL` | — | Redis URL (empty → in-memory) |
| `CACHE_BACKEND` | `memory` | `memory` or `redis` |
| `BROKER_BACKEND` | `redis` | `kafka`, `redis`, or `memory` |
| `QUEUE_BACKEND` | `redis` | `sqs`, `redis`, or `memory` |
| `STORAGE_BACKEND` | `local` | `local`, `supabase`, or `s3` |
| `KAFKA_BOOTSTRAP_SERVERS` | `localhost:9092` | Kafka brokers |
| `DEFAULT_MODEL_TYPE` | `logistic` | Default ML model |

---

## Project structure

```
quant-ai/
├── app/                      # FastAPI backend
│   ├── api/                  # REST route handlers
│   ├── services/             # Business logic
│   ├── ml/                   # Models, features, dataset
│   │   └── hyperparam/       # Optuna multi-objective + strategy optimizers
│   ├── strategies/           # Trading strategies (MA, RSI, Bollinger, Sentiment)
│   ├── workers/              # Kafka events consumer
│   ├── infra/                # Broker, queue, cache abstractions
│   ├── db/                   # Repos (prices, news, models, optimization runs)
│   └── core/                 # Settings, logging, metrics
├── quant-ai-ui/              # React frontend
├── k8s/                      # Kubernetes manifests (Minikube-ready)
├── observability/            # Prometheus + Grafana configs + dashboard
├── docs/                     # Architecture + specs + implementation plans
├── scripts/                  # Helper scripts
├── tests/                    # 600 backend tests (unit + integration + contract)
├── docker-compose.yml        # Full local stack
├── Dockerfile                # Multi-stage API image
├── Dockerfile.consumer       # Events consumer image
└── requirements.txt
```

---

## License

MIT
