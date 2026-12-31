"""Wave C tests: promoted convex hybrid, smooth vol-stress risk budget, parity fixes, screener & Wave B follow-ups."""

from __future__ import annotations

import logging
import math
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.preprocessing import RobustScaler, StandardScaler

from app.quality_gate import evaluate_long_term_quality_gate, evaluate_quality_gate_v2
from deep_learning.calibration.hybrid import fit_linear_hybrid_blend
from deep_learning.calibration.tactical_5d import (
    BREAKOUT_FEATURE_NAMES,
    DEFAULT_BARRIER_KAPPA,
    DEFAULT_CLOSE_THRESH,
    DEFAULT_INVALIDATION_MULT,
    DIRECTION_FEATURE_NAMES,
    EXCURSION_FEATURE_NAMES,
    predict_tactical_5d,
)
from deep_learning.calibration.volatility_stress import (
    FEATURE_NAMES,
    V2_FEATURE_NAMES,
    predict_har_gjr_volatility_stress,
)
from deep_learning.inference.predictor import _compute_directional_corridor
from long_term import backtest as lt_backtest
from long_term.features import build_long_term_feature_panel
from long_term.model import (
    HORIZONS,
    CausalPreprocessor,
    LongTermModelParams,
    _display_z_scale_factor,
    _driver_items,
    build_horizon_frame,
    compute_theta_components,
    fit_ensemble,
    fit_regime_classifier,
    predict_ensemble,
    regime_classes,
    select_model_features,
)
from screener.contracts.universe import (
    FilterParameters,
    LibVersions,
    UniverseMeta,
    UniverseOutput,
    UniverseSummary,
    UniverseSymbol,
)
from screener.core.config import AnalysisConfig, ScreenerConfig
from screener.feature_screener.orchestrator import FeatureScreener
from tests.test_long_term_outlook import _make_synthetic_daily_panel
from tests.test_wave_b_anti_tiny_and_quality_gate import BASE_WEEKLY_METRICS


def test_hybrid_blend_defaults_to_convex_and_keeps_orthogonal():
    rng = np.random.default_rng(2027)
    n = 140
    y = rng.normal(0.003, 0.025, n)
    p_lin_good = 0.55 * (y - np.mean(y)) + rng.normal(0.0, 0.011, n)
    p_tft = 0.15 * (y - np.mean(y)) + 0.002 + rng.normal(0.0, 0.010, n)
    lin_params = {
        "enabled": True,
        "version": 1,
        "model_family": "causal_zero_intercept_ridge_v1",
        "features": ["HG=F_ret5", "macro_fair_value_zscore"],
        "scaler_mean": [0.0, 0.0],
        "scaler_scale": [1.0, 1.0],
        "coef": [0.01, -0.01],
        "alpha": 500.0,
        "n_train": 500,
    }

    default_res = fit_linear_hybrid_blend(y, p_tft, p_lin_good, linear_prior_params=lin_params)
    assert default_res["combine_mode"] == "convex"
    assert default_res["enabled"] is True
    assert default_res["w_tft"] + default_res["w_prior"] == pytest.approx(1.0, abs=1e-4)

    orth_res = fit_linear_hybrid_blend(
        y,
        p_tft,
        p_lin_good,
        linear_prior_params=lin_params,
        combine_mode="orthogonal_additive",
    )
    assert orth_res["combine_mode"] == "orthogonal_additive"
    assert orth_res["enabled"] is True


def _make_stress_df(rv20_vals: np.ndarray) -> pd.DataFrame:
    n = len(rv20_vals)
    idx = pd.bdate_range("2025-01-01", periods=n)
    return pd.DataFrame(
        {
            "target_close": np.full(n, 4.5),
            "observed_return_1d": np.zeros(n),
            "realized_vol_20d": rv20_vals,
        },
        index=idx,
    )


def test_volatility_stress_v2_smooth_cont_vol90_025_and_v1_discrete():
    d_v2 = len(V2_FEATURE_NAMES)
    hat_vol5 = 0.036
    # Construct stress ratios: 1.00, 1.11, 1.25, 1.60, 4.00
    ratios = np.array([1.00, 1.11, 1.25, 1.60, 4.00])
    rv20_vals = hat_vol5 / (math.sqrt(5.0) * ratios)
    df = _make_stress_df(rv20_vals)

    params_v2 = {
        "version": 2,
        "enabled": True,
        "horizon": 5,
        "feature_names": list(V2_FEATURE_NAMES),
        "scaler_mean": [0.0] * d_v2,
        "scaler_scale": [1.0] * d_v2,
        "vol_coef": [0.0] * d_v2,
        "vol_intercept": math.log(hat_vol5),
        "var_scale_ratio": 1.0,
        "ewma_blend": 0.0,
        "shock_enabled": False,
        "vol_surge_enabled": False,
        "shock_tau": 0.22,
        "shock_high_pct": 90.0,
        "vol5_ref_quantiles": np.linspace(0.05, 0.15, 101).tolist(),  # hat_vol5 below p0 -> vol_pct=0
    }
    out = predict_har_gjr_volatility_stress(df, params_v2)
    rb = out["risk_budget_mult"]
    assert rb[0] == pytest.approx(1.0, abs=1e-6)
    # Screenshot case: 1.11x normal is smoothly scaled (~0.943x), not cliffed at 1.00x
    assert rb[1] == pytest.approx(1.0 / (1.0 + 0.55 * 0.11), abs=1e-4)
    assert np.all(np.diff(rb) <= 0.0)
    assert rb[-1] == pytest.approx(0.50, abs=1e-6)

    # vol_tail_excess only activates above high_pct (90.0); sustained crisis (100.0) gives 0.80 <= 0.85
    df_1 = _make_stress_df(np.array([hat_vol5 / math.sqrt(5.0)]))
    params_p85 = {**params_v2, "vol5_ref_quantiles": np.concatenate([np.full(85, 0.01), np.full(16, 0.10)]).tolist()}
    params_p100 = {**params_v2, "vol5_ref_quantiles": np.linspace(0.005, 0.025, 101).tolist()}
    out_p85 = predict_har_gjr_volatility_stress(df_1, params_p85)
    out_p100 = predict_har_gjr_volatility_stress(df_1, params_p100)
    assert out_p85["risk_budget_mult"][0] == pytest.approx(1.0, abs=1e-6)
    assert out_p100["risk_budget_mult"][0] == pytest.approx(0.80, abs=1e-4)
    assert out_p100["risk_budget_mult"][0] <= 0.85

    # Shock excess strictly lowers risk budget multiplier above shock_tau
    params_shock = {
        **params_v2,
        "shock_enabled": True,
        "shock_coef": [0.0] * d_v2,
        "shock_intercept": math.log(0.60 / 0.40),  # p_shock = 0.60 > 0.22
    }
    out_shock = predict_har_gjr_volatility_stress(df_1, params_shock)
    expected_p_excess = (0.60 - 0.22) / (1.0 - 0.22)
    assert out_shock["risk_budget_mult"][0] == pytest.approx(
        1.0 / (1.0 + 0.45 * expected_p_excess), abs=1e-4
    )

    # Legacy V1 preserves exact discrete {1.00, 0.85, 0.70}
    d_v1 = len(FEATURE_NAMES)
    params_v1 = {
        "version": 1,
        "enabled": True,
        "horizon": 5,
        "feature_names": list(FEATURE_NAMES),
        "scaler_mean": [0.0] * d_v1,
        "scaler_scale": [1.0] * d_v1,
        "vol_coef": [0.0] * d_v1,
        "vol_intercept": math.log(hat_vol5),
        "vol_scale_ratio": 1.0,
        "shock_enabled": False,
    }
    out_v1 = predict_har_gjr_volatility_stress(df, params_v1)
    assert set(np.round(out_v1["risk_budget_mult"], 4).tolist()) == {1.0, 0.85, 0.7}


def test_tactical_5d_default_invalidation_mult_is_canonical():
    idx = pd.bdate_range("2026-01-01", periods=40)
    df = pd.DataFrame(
        {
            "target_close": np.linspace(4.0, 4.4, len(idx)),
            "observed_return_1d": np.full(len(idx), 0.002),
            "realized_vol_20d": np.full(len(idx), 0.015),
        },
        index=idx,
    )
    d_dir = len(DIRECTION_FEATURE_NAMES)
    d_brk = len(BREAKOUT_FEATURE_NAMES)
    d_exc = len(EXCURSION_FEATURE_NAMES)
    tac_params = {
        "version": 8,
        "enabled": True,
        "horizon": 5,
        "barrier_kappa": DEFAULT_BARRIER_KAPPA,
        "close_thresh": DEFAULT_CLOSE_THRESH,
        "dir_prob_threshold": 0.50,
        "min_dir_shift": 0.0,
        "prob_margin": 0.0,
        "min_breakout_prob": 0.0,
        "min_signal_z": 0.0,
        "dir_features": list(DIRECTION_FEATURE_NAMES),
        "dir_scaler_mean": [0.0] * d_dir,
        "dir_scaler_scale": [1.0] * d_dir,
        "dir_coef": [0.0] * d_dir,
        "dir_intercept": 2.5,  # strong BULLISH
        "dir_temperature": 1.0,
        "brk_features": list(BREAKOUT_FEATURE_NAMES),
        "brk_scaler_mean": [0.0] * d_brk,
        "brk_scaler_scale": [1.0] * d_brk,
        "brk_coef": [0.0] * d_brk,
        "brk_intercept": 2.0,
        "brk_temperature": 1.0,
        "exc_features": list(EXCURSION_FEATURE_NAMES),
        "exc_scaler_mean": [0.0] * d_exc,
        "exc_scaler_scale": [1.0] * d_exc,
        "mfe_coef": [0.0] * d_exc,
        "mfe_intercept": 1.0,
        "mae_coef": [0.0] * d_exc,
        "mae_intercept": 1.0,
        "cond_bull_coef": [0.0] * d_exc,
        "cond_bull_intercept": 1.0,
        "cond_bear_coef": [0.0] * d_exc,
        "cond_bear_intercept": 1.0,
        # intentionally omit invalidation_mult
    }
    assert "invalidation_mult" not in tac_params
    out = predict_tactical_5d(df, tac_params, positions=[len(df) - 1])
    assert out["stance"][0] == "BULLISH"
    assert bool(out["signal_active"][0]) is True
    assert abs(float(out["invalidation_return"][0])) == pytest.approx(
        DEFAULT_INVALIDATION_MULT * float(out["mae_5d"][0]), rel=1e-6
    )


def test_trainer_tactical_5d_parity_uses_stack_q50_and_canonical_defaults():
    trainer_src = (
        Path(__file__).resolve().parents[1] / "deep_learning" / "training" / "trainer.py"
    ).read_text(encoding="utf-8")
    assert "stack_q50=test_stack_q50" in trainer_src
    assert 'tactical_5d_params.get("barrier_kappa", DEFAULT_BARRIER_KAPPA)' in trainer_src
    assert 'tactical_5d_params.get("close_thresh", DEFAULT_CLOSE_THRESH)' in trainer_src
    assert 'tactical_5d_params.get("barrier_kappa", 1.15)' not in trainer_src
    assert 'tactical_5d_params.get("close_thresh", 0.55)' not in trainer_src


def test_directional_corridor_student_t_quartile_ratio():
    r_55 = float(stats.t.ppf(0.75, df=5.5) / stats.t.ppf(0.90, df=5.5))
    r_35 = float(stats.t.ppf(0.75, df=3.5) / stats.t.ppf(0.90, df=3.5))
    r_inf = float(stats.t.ppf(0.75, df=1000.0) / stats.t.ppf(0.90, df=1000.0))

    c_55 = _compute_directional_corridor(0.002, -0.038, None, None, 0.042, 5.0, {"stance": "BULLISH", "signal_active": True})
    c_35 = _compute_directional_corridor(0.002, -0.038, None, None, 0.042, 5.0, {"stance": "BULLISH", "signal_active": True}, student_t_df=3.5)
    c_inf = _compute_directional_corridor(0.002, -0.038, None, None, 0.042, 5.0, {"stance": "BULLISH", "signal_active": True}, student_t_df=1000.0)
    c_bad = _compute_directional_corridor(0.002, -0.038, None, None, 0.042, 5.0, {"stance": "BULLISH", "signal_active": True}, student_t_df=1.5)

    assert c_55 is not None and c_35 is not None and c_inf is not None and c_bad is not None
    assert c_55["zone_high_return"] == pytest.approx(0.002 + r_55 * 0.040, abs=1e-5)
    assert c_35["zone_high_return"] == pytest.approx(0.002 + r_35 * 0.040, abs=1e-5)
    assert c_inf["zone_high_return"] == pytest.approx(0.002 + r_inf * 0.040, abs=1e-5)
    assert c_35["zone_high_return"] < c_55["zone_high_return"] < c_inf["zone_high_return"]
    assert c_bad["zone_high_return"] == pytest.approx(c_55["zone_high_return"], abs=1e-6)


def test_long_term_dead_regime_skip_and_robust_sigma_display_scaling():
    daily = _make_synthetic_daily_panel(n_bdays=1100, seed=19)
    bundle = build_long_term_feature_panel(daily, target_symbol="HG=F", fred_frames=None)
    spec = HORIZONS["60D"]
    params = LongTermModelParams(
        tree_iterations=15,
        mlp_epochs=3,
        mlp_seeds=(42,),
        logit_weight=0.0,
    )
    feats = select_model_features(bundle.panel, params, horizon_weeks=spec.weeks)
    frame = build_horizon_frame(bundle.panel, spec, feats)
    valid = np.where(
        np.isfinite(frame.y) & np.isfinite(frame.sigma_h) & (frame.sigma_h > 0.0)
    )[0]
    train_pos = valid[:-20]
    test_pos = valid[-10:]

    theta = compute_theta_components(
        bundle.panel["target_log_price"].to_numpy(dtype=np.float64), lookback=64
    )
    fit = fit_ensemble(frame, train_pos, theta, params, compute_inner_conformal=False)
    assert fit.regime.clf is None

    # Compare against explicitly fitting LogisticRegression with logit_weight=0.0
    classes = regime_classes(frame.y[train_pos], frame.sigma_h[train_pos], params.regime_k)
    X_tr_f0 = frame.X[train_pos][:, fit.tabm_prep.selected_indices] if fit.tabm_prep and fit.tabm_prep.selected_indices else frame.X[train_pos]
    fitted_reg = fit_regime_classifier(X_tr_f0, classes, params)
    import copy

    fit_with_clf = copy.copy(fit)
    fit_with_clf.regime = fitted_reg

    pred_skip = predict_ensemble(fit, frame, test_pos, theta, params)
    pred_full = predict_ensemble(fit_with_clf, frame, test_pos, theta, params)
    assert float(np.max(np.abs(pred_skip.quantiles - pred_full.quantiles))) == 0.0
    assert float(np.max(np.abs(pred_skip.median - pred_full.median))) == 0.0
    assert float(np.max(np.abs(pred_skip.proba - pred_full.proba))) == 0.0

    # RobustScaler(15, 85) display z_score scaling check (unit-display only)
    expected_factor = float(stats.norm.ppf(0.85) - stats.norm.ppf(0.15))
    robust_prep = CausalPreprocessor(
        np.zeros(2), RobustScaler(quantile_range=(15.0, 85.0)).fit(np.array([[-1.0, -2.0], [1.0, 2.0]])), 5.0
    )
    std_prep = CausalPreprocessor(
        np.zeros(2), StandardScaler().fit(np.array([[-1.0, -2.0], [1.0, 2.0]])), 5.0
    )
    assert _display_z_scale_factor(robust_prep) == pytest.approx(expected_factor, rel=1e-6)
    assert _display_z_scale_factor(std_prep) == pytest.approx(1.0, abs=1e-12)

    raw_z = float(fit.ridge.standardize(frame.X[test_pos[0]][fit.tabm_prep.selected_indices] if fit.tabm_prep and fit.tabm_prep.selected_indices else frame.X[test_pos[0]])[0, 0])
    drivers = _driver_items(
        fit,
        frame.X[test_pos[0]],
        float(frame.sigma_h[test_pos[0]]),
        params,
        spec.weeks,
        top_k=len(fit.ridge.features),
        ridge_weight=1.0,
    )
    first_feat = fit.ridge.features[0]
    match = next(d for d in drivers if d.feature == first_feat)
    assert match.z_score == pytest.approx(raw_z * expected_factor, abs=1e-3)


def test_screener_accepts_etf_miners_pick():
    rng = np.random.default_rng(55)
    idx = pd.date_range("2021-01-01", periods=260, freq="W-FRI")
    target = pd.Series(rng.normal(0.0, 0.02, len(idx)), index=idx)
    pick = target * 0.72 + pd.Series(rng.normal(0.0, 0.012, len(idx)), index=idx)
    second_etf = target * 0.68 + pd.Series(rng.normal(0.0, 0.013, len(idx)), index=idx)
    # Orthogonalize second_etf slightly so it would only be blocked by category_limits=1
    second_etf = second_etf - 0.5 * (pick - target * 0.72)

    universe_rows = [
        UniverseSymbol(ticker="HG=F", canonical_ticker="HG=F", category="target", status="included"),
        UniverseSymbol(ticker="PICK", canonical_ticker="PICK", category="etf_miners", status="included"),
        UniverseSymbol(ticker="XME", canonical_ticker="XME", category="etf_miners", status="included"),
    ]
    universe = UniverseOutput(
        meta=UniverseMeta(
            run_id="univ-20261231-pick",
            generated_at="2026-12-31T00:00:00Z",
            config_hash="sha256:0123456789abcdef",
            lib_versions=LibVersions(python="3.12"),
        ),
        sources=[],
        filter_parameters=FilterParameters(min_history_days=365, min_coverage_pct=80.0, frequency="W-FRI"),
        summary=UniverseSummary(total_candidates=3, included=3, excluded=0),
        universe=universe_rows,
        content_fingerprint="sha256:0123456789abcdef",
        output_fingerprint="sha256:0123456789abcdef",
    )
    analysis = AnalysisConfig(
        window_mode="fixed",
        is_start=date(2021, 1, 1),
        is_end=date(2024, 10, 31),
        oos_start=date(2024, 11, 1),
        oos_end=date(2025, 12, 31),
        max_candidate_pairwise_corr=0.95,
        controls=[],
    )
    scr = FeatureScreener(ScreenerConfig(analysis=analysis), universe)
    scr.prices = {
        "HG=F": pd.DataFrame({"returns": target}),
        "PICK": pd.DataFrame({"returns": pick}),
        "XME": pd.DataFrame({"returns": second_etf}),
    }
    scr.run_evaluation()
    scr.build_output()
    selected = scr._generate_selected_symbols()
    etf_miners_selected = [s["ticker"] for s in selected["selected"] if s["category"] == "etf_miners"]
    assert len(etf_miners_selected) == 1
    assert etf_miners_selected[0] == "PICK"


def test_wave_b_followups_score_dcer_and_hinge_log(monkeypatch, caplog):
    # 1. evaluate_quality_gate_v2 quality_score prefers weekly_multi_offset_net_sharpe_4bp & cer
    rep_lo = evaluate_quality_gate_v2(
        {
            **BASE_WEEKLY_METRICS,
            "weekly_sharpe_ratio_hac": 0.90,
            "weekly_delta_cer_bps": 200.0,
            "weekly_multi_offset_net_sharpe_4bp": 0.05,
            "weekly_multi_offset_cer_bps_4bp": 0.0,
        }
    )
    rep_hi = evaluate_quality_gate_v2(
        {
            **BASE_WEEKLY_METRICS,
            "weekly_sharpe_ratio_hac": 0.90,
            "weekly_delta_cer_bps": 200.0,
            "weekly_multi_offset_net_sharpe_4bp": 0.85,
            "weekly_multi_offset_cer_bps_4bp": 180.0,
        }
    )
    assert rep_hi.quality_score > rep_lo.quality_score

    # 2. evaluate_long_term_quality_gate reports eff_cer in dCER=...
    rep_lt = evaluate_long_term_quality_gate(
        {
            "n_purged_oos_samples": 160,
            "directional_accuracy": 0.48,
            "mae_vs_naive_zero": 1.02,
            "pi80_coverage": 0.80,
            "sharpe_ratio": -0.20,
            "sized_sharpe_ratio": -0.20,
            "magnitude_ratio": 0.25,
            "quantile_crossing_rate": 0.0,
            "crps_skill": -0.02,
            "mz_beta": 0.5,
            "multi_offset_net_sharpe_4bp": -0.15,
            "multi_offset_cer_bps_4bp": -42.5,
            "delta_cer_bps": 99.9,
        },
        "60D",
    )
    assert any("dCER=-42.5" in r for r in rep_lt.blocking_reasons)
    assert all("dCER=99.9" not in r for r in rep_lt.blocking_reasons)

    # 3. long_term.backtest logs warning when black_box_batch_hinge_test raises
    def _boom(*args, **kwargs):
        raise RuntimeError("hinge boom")

    monkeypatch.setattr(lt_backtest, "black_box_batch_hinge_test", _boom)
    daily = _make_synthetic_daily_panel(n_bdays=1100, seed=23)
    bundle = build_long_term_feature_panel(daily, target_symbol="HG=F", fred_frames=None)
    spec = HORIZONS["20D"]
    params = LongTermModelParams(tree_iterations=15, mlp_epochs=3, mlp_seeds=(42,), logit_weight=0.0)
    feats = select_model_features(bundle.panel, params, horizon_weeks=spec.weeks)
    frame = build_horizon_frame(bundle.panel, spec, feats)
    from long_term.model import compute_theta_components

    theta = compute_theta_components(bundle.panel["target_log_price"].to_numpy(dtype=np.float64), lookback=64)
    with caplog.at_level(logging.WARNING, logger="long_term.backtest"):
        res = lt_backtest.run_horizon_walk_forward(frame, theta, params=params, n_folds=4)
    assert res is not None
    assert any("LT batch hinge test failed" in rec.message for rec in caplog.records)
