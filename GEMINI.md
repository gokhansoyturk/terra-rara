# CopperMind Project Invariants

Live models, features, losses, and hyperparameters in code and `docs/model-architecture.md` are beatable baselines, free to replace when validated under the invariants below.

## Financial Metrics & Horizons
- **Targets & features:** Predict returns and use stationary causal features (ratios, returns, spreads, rolling z-scores)—never raw unnormalized price levels. Keep primary 5D weekly, structural 20D/60D/120D long-term, and legacy read-only `T+1` daily forecasts separated in API schemas and UI.
- **Annualization:**
  - `T+1` daily: `sqrt(252)`
  - 5D weekly: `sqrt(52)` (never `sqrt(252)`)
  - 20D / 60D / 120D long-term: non-overlapping block frequency (`12 / 4 / 2` per year)
  - Use `sharpe_ratio_hac` (Newey-West HAC) or multi-offset non-overlapping evaluation for overlapping `H`-day returns.
- **Weekend ghost bars:** Filter `dayofweek >= 5` futures bars across ingestion, price loading, feature builds, and DB cleanup.
- **Causality & quantiles:** Align `H`-step targets to `[t+1..t+H]` and train/fit scalers, selectors, and calibrators only on settled origins (`target_date <= train_end`, i.e., `<= train_end - H`). Enforce `cross_learning=False` for batched/foundation models (e.g., Chronos, TimesFM) and `quantile_crossing_rate == 0` (aggregate multi-step daily quantiles via RSS L2 half-width or direct horizon modeling).

## Model Evaluation (`anti-tiny-eval>=1.1.3`)
Before accepting or promoting any 5D or 20D/60D/120D modeling, feature, loss, weight, or calibration change, run a causal expanding-origin replay with production-path parity (`target_mode="unconditional"` calibrated `q50`/cones; `target_mode="actionable"` Hold-Zone/scenario layers separately) across bull, bear, and choppy regimes:
- **Leakage checks:** `non_monotonic_future_corruption_test` (`max_diff == 0.0`), plus `cross_window_perturbation_test` and `black_box_batch_hinge_test` for batched/foundation models.
- **Unconditional distribution:** Evaluate via `evaluate_four_pillar_protocol` (`CRPS`, `FZ0`, `PI80`, `Christoffersen CC`, `Mincer-Zarnowitz beta`, `Clark-West`, `BalancedDA`/`SignCollapse`). Do not add artificial magnitude floors (e.g., `RealHit40`) to unconditional means.
- **Actionable capture & utility:** Evaluate via `dv_decomposition_metrics` (`DV_cap/DV`, `AUC_cap`), `pointwise_decomposition`, `hurdle_two_pillar_score`, `multi_offset_strategy_metrics(sizing="vol_clipped")` at `4bp`/`8bp` costs (do not use scale-blind `sign` PnL as primary evidence), plus `deflated_sharpe_ratio`, `cscv_pbo` (homogeneous grids only), and `two_half_ic_consistency`.
- **Report format:** Include both a non-overlapping chronological slice table (entry/settlement dates, prices, realized `%`, `q50` `%`, `[q10, q90]`, `X_t`, `|pred|/|actual|`, `DV` class, `PI80`, `vol_clipped` 4bp/8bp net PnL) and the Four-Pillar multi-regime summary.

## Quality Gate, Promotion & Backtests
- **Quality gate (`backend/app/quality_gate.py`):** Keep `T+1` metrics as non-blocking diagnostic warnings on weekly-primary models; do not penalize calibrated unconditional means for low-SNR shrinkage.
- **Promotion isolation:** Never overwrite active serving rows or HF Hub artifacts before both `quality_gate.py` and HF Hub upload pass. Active serving endpoints and snapshot invalidation must filter `quality_gate_passed.is_(True)`. Live/backtest workers must call `sync_tft_artifacts_if_stale` (tracking `.hf_revision`) before inference.
- **Backtests:** Champion/Challenger runs short-circuit identical `content_hash` sets to `KEEP_CHAMPION` and evaluate real checkpoints (no moving-average stubs).
- **Fail-open enrichments:** `/api/explain/{symbol}` (`explain_json` is raw pre-calibration model focus, not causal attribution), LLM commentary, and optional foundation priors/external feeds must fail open without breaking serving or training.

## Database & Supabase
- **Driver normalization (`backend/app/db.py`):** Normalize bare `postgresql://` URIs to the installed driver (`postgresql+psycopg://` or `postgresql+psycopg2://`).
- **Prepared statements (`psycopg` v3):**
  - Transaction poolers (`:6543`, `pooler.supabase.com`, `pgbouncer`): set `connect_args={"prepare_threshold": None}`.
  - Direct/session connections (`:5432`, `db.<project>.supabase.co`): keep prepared statements enabled.
- **Security hygiene:** Every new `public` table requires a SQL migration enabling `ENABLE ROW LEVEL SECURITY` and revoking `anon`/`authenticated` privileges (see `backend/migrations/006_supabase_security_hardening.sql`).
