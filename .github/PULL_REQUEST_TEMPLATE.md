## Summary

<!-- Describe what this PR changes and why. -->

Closes #(issue)

## Area

- [ ] Backend API / Worker (`backend/`)
- [ ] Forecasting / Modeling / Calibration (`backend/deep_learning/`, `backend/long_term/`, `backend/deep_learning/calibration/`)
- [ ] Frontend (`frontend/`)
- [ ] Database / Migrations (`backend/migrations/`)
- [ ] CI/CD / Workflows / Documentation (`.github/`, `docs/`)

## Verification Checklist

### General
- [ ] No secrets, `.env` files, or API keys committed
- [ ] Documentation updated where behavior, endpoints, or configuration changed

### Backend (if applicable)
- [ ] `py -3 -m pytest tests/ -v -m "not online"` (or `pytest tests/ -v -m "not online"`) passes from `backend/`
- [ ] HTTP endpoints remain strictly snapshot-only (no inline `yfinance`, inference, or training)

### Frontend (if applicable)
- [ ] `npm test` passes from `frontend/`
- [ ] `npm run lint` passes with zero warnings
- [ ] `npm run build` and `npm run check:budgets` pass within gzip budgets (`250 / 35 / 450 KB`)
- [ ] Keyboard navigation, visible focus, and `prefers-reduced-motion` behavior preserved

### Modeling, Features, Loss or Calibration (if applicable)
- [ ] Expanding-origin zero-leakage replay passed (`anti-tiny-eval`: `non_monotonic_future_corruption_test` `max_diff == 0.0`, plus `cross_window_perturbation_test` if batched/foundation)
- [ ] Non-overlapping chronological slice table + Four-Pillar multi-regime summary (`CRPS`, `PI80`, `DV` shares, `vol_clipped` post-cost Sharpe) attached below
- [ ] Promotion & quality gate isolation (`backend/app/quality_gate.py`) preserved

### Database / Migrations (if applicable)
- [ ] New `public` tables enable Row Level Security (`ENABLE ROW LEVEL SECURITY`) and revoke `anon`/`authenticated` privileges

## Screenshots / Replay Evidence (if applicable)

<!-- Paste UI screenshots or zero-leakage evaluation tables here. -->
