# Contributing to Terra Rara (CopperMind)

Thank you for your interest in contributing to **Terra Rara · CopperMind**. This repository houses a full-stack COMEX copper futures (`HG=F`) forecasting platform with strict separation between snapshot-only HTTP serving, asynchronous workers, and zero-leakage scientific evaluation.

Before opening a pull request, please review our [Code of Conduct](CODE_OF_CONDUCT.md) and the project standards below.

---

## Ways to Contribute

- **Bug reports & fixes:** Use the [Bug Report](.github/ISSUE_TEMPLATE/bug_report.yml) form for reproducible backend, frontend, pipeline, or model issues.
- **Feature & research proposals:** Use the [Feature Request](.github/ISSUE_TEMPLATE/feature_request.yml) form to propose new capabilities, data integrations, or forecasting improvements.
- **Documentation & tests:** Clarifications, regression tests, and accessibility improvements are always welcome.

---

## Local Development Setup

### Prerequisites

- **Python 3.11+** (`py -3` on Windows; CI runs Python 3.11)
- **Node.js 20+** and `npm`
- **PostgreSQL** (local or Supabase URI) for database-backed runs

### 1. Fork & Clone

```bash
git clone https://github.com/<your-username>/terra-rara.git
cd terra-rara
git checkout -b feat/short-description
```

### 2. Backend (`backend/`)

```bash
cd backend
python -m venv venv
# Linux / macOS:
source venv/bin/activate
# Windows (PowerShell):
# .\venv\Scripts\Activate.ps1

pip install -r requirements.txt
cp ../env.example .env
uvicorn app.main:app --reload --port 8000
```

> [!NOTE]
> The HTTP API (`backend/app/main.py`) is strictly **snapshot-only**. Never run `yfinance` downloads, feature engineering, live model inference, or training inline inside an HTTP request handler; background work belongs in `backend/worker/runner.py` (`arq`) or scheduled workflows.

### 3. Frontend (`frontend/`)

```bash
cd frontend
npm install
npm run dev
```

Vite runs at `http://localhost:5173` and proxies `/api` requests to `http://localhost:8000`.

---

## Verification Requirements

Every pull request must pass the checks relevant to the areas it touches:

### Backend

Run the offline test suite from `backend/` (CI excludes `online` tests that call live external APIs):

```bash
pytest tests/ -v -m "not online"
```

### Frontend

Run unit tests, zero-warning lint, production build (including prerendering), and gzip bundle budgets from `frontend/`:

```bash
npm test
npm run lint
npm run build
npm run check:budgets
```

Bundle size budgets enforced in CI:
- Landing initial JS: `<= 250 KB` gzip
- Shared CSS: `<= 35 KB` gzip
- Dashboard JS: `<= 450 KB` gzip

See [docs/design/frontend-engineering-guide.md](docs/design/frontend-engineering-guide.md) for visual, motion, financial data integrity, and accessibility guardrails.

### Modeling, Features, Loss & Calibration Changes

Model architectures, feature families, loss functions, foundation priors, and calibration layers are all open to improvement, provided every change upholds our scientific invariants (see [GEMINI.md](GEMINI.md) and [docs/model-architecture.md](docs/model-architecture.md)):

1. **Return targets only:** Predict returns, never raw unnormalized price levels, and preserve horizon separation (`5D` tactical vs. `20D/60D/120D` structural vs. legacy read-only `T+1`).
2. **Strict temporal causality:** Strip weekend ghost bars (`dayofweek >= 5`), fit scalers/selectors/calibrators fold-causally on settled training origins (`<= train_end - H`), and enforce `cross_learning=False` for batched/foundation models.
3. **Mandatory zero-leakage replay (`anti-tiny-eval`):** Never justify a modeling change on aggregate summary scores alone. Include expanding-origin chronological replay results verified with [`anti-tiny-eval`](https://pypi.org/project/anti-tiny-eval/) (`non_monotonic_future_corruption_test` `max_diff == 0.0`, Four-Pillar protocol, `DV` capture decomposition, and multi-regime `vol_clipped` post-cost utility).
4. **Promotion isolation:** Never bypass `backend/app/quality_gate.py` or overwrite active serving metadata directly.

### Database Migrations

Any new table in the `public` schema must include a SQL migration enabling Row Level Security (`ENABLE ROW LEVEL SECURITY`) and revoking `anon`/`authenticated` privileges, matching `backend/migrations/006_supabase_security_hardening.sql`.

---

## Pull Request Process

1. Keep PRs focused on a single logical change with clear commit messages.
2. Fill out the [Pull Request template](.github/PULL_REQUEST_TEMPLATE.md) completely.
3. Never commit secrets, `.env` files, or API keys.
4. Ensure GitHub Actions CI (`tests.yml`) passes cleanly before requesting review.
