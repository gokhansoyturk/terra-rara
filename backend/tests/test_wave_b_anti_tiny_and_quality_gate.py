"""Wave B tests: anti-tiny-eval>=1.1.3 Four-Pillar protocol, quality gates, and API/CLI surfaces."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import stats

from app.eval_metrics import (
    ForecastBundle,
    certainty_equivalent_return_bps,
    christoffersen_cc_test,
    crps_from_quantiles,
    evaluate_four_pillar_protocol,
    multi_offset_strategy_metrics,
    pesaran_timmermann_test,
    two_half_ic_consistency,
    var_es_from_quantiles,
)
from app.quality_gate import (
    CANONICAL_PI80_HIGH,
    CANONICAL_PI80_LOW,
    LT_PI80_HIGH,
    LT_PI80_LOW,
    compute_weekly_pi80_bounds,
    evaluate_long_term_quality_gate,
    evaluate_quality_gate_v2,
)
from deep_learning.training.metrics import compute_weekly_metrics
from scripts.long_term_audit import format_markdown_summary


BASE_WEEKLY_METRICS = {
    "directional_accuracy": 0.54,
    "variance_ratio": 0.95,
    "quantile_crossing_rate": 0.0,
    "median_sort_gap_max": 0.0,
    "weekly_directional_accuracy": 0.55,
    "weekly_magnitude_ratio": 0.45,
    "weekly_tail_capture_rate": 0.45,
    "weekly_pi80_coverage": 0.80,
    "weekly_pi80_width_ratio": 1.0,
    "weekly_pi96_coverage": 0.96,
    "weekly_pi96_width_ratio": 1.0,
    "weekly_quantile_crossing_rate": 0.0,
    "weekly_sorted_quantile_crossing_rate": 0.0,
    "weekly_median_sort_gap_max": 0.0,
    "weekly_sample_count": 120,
    "weekly_pred_positive_rate": 0.54,
    "weekly_actual_positive_rate": 0.55,
    "weekly_sharpe_ratio": 0.40,
    "weekly_sharpe_ratio_hac": 0.38,
    "weekly_mae_vs_naive_zero": 0.98,
    "weekly_raw_magnitude_ratio": 0.50,
    "weekly_median_bound_applied_rate": 0.05,
}


def test_eval_metrics_defaults_trapezoidal_cct_and_multioffset():
    rng = np.random.default_rng(101)
    y = rng.normal(0.0, 0.03, size=150)
    q_mat = np.column_stack([y - 0.04, y - 0.02, y * 0.5, y + 0.02, y + 0.04])

    # Default quadrature is now "trapezoidal"
    assert crps_from_quantiles(y, q_mat) == pytest.approx(
        crps_from_quantiles(y, q_mat, quadrature="trapezoidal"), abs=1e-12
    )

    # Default christoffersen_cc_test combination is now "cct"
    hits = (rng.random(150) < 0.80).astype(int)
    assert christoffersen_cc_test(hits, alpha=0.20, step=5) == christoffersen_cc_test(
        hits, alpha=0.20, step=5, combination="cct"
    )

    # Multi-offset CCT Pesaran-Timmermann for overlapping 5D returns
    signal = 0.7 * y + rng.normal(0.0, 0.015, size=150)
    pt_stat_5, pt_p_5 = pesaran_timmermann_test(y, signal, step=5)
    assert pt_stat_5 > 1.5
    assert 0.0 <= pt_p_5 < 0.05

    # Short series returns safe neutral tuple
    assert pesaran_timmermann_test(y[:12], signal[:12], step=5) == (0.0, 1.0)

    # Multi-offset CER matches mean across non-overlapping offsets
    cer_5 = certainty_equivalent_return_bps(signal, annualisation=52.0, step=5)
    manual_offsets = [
        certainty_equivalent_return_bps(signal[k::5], annualisation=52.0, step=1)
        for k in range(5)
    ]
    assert cer_5 == pytest.approx(float(np.mean(manual_offsets)), abs=1e-9)


def test_var_es_student_t_lower_tail_extension():
    qs5 = (0.10, 0.25, 0.50, 0.75, 0.90)
    df = 5.5
    scale = 0.03
    z_q = stats.t.ppf(qs5, df=df)
    qm = np.tile(z_q * scale, (10, 1))

    # Case 1: alpha < q0 (alpha=0.05 < 0.10) uses exact Student-t tail ratio
    v05, e05 = var_es_from_quantiles(qm, qs5, alpha=0.05, student_t_df=df)
    z05 = float(stats.t.ppf(0.05, df=df))
    es05_std = -(float(stats.t.pdf(z05, df=df)) / 0.05) * ((df + z05 * z05) / (df - 1.0))
    assert v05[0] == pytest.approx(z05 * scale, rel=1e-5)
    assert e05[0] == pytest.approx(es05_std * scale, rel=1e-5)
    assert np.all(e05 < v05)

    # Case 2: alpha == q0 (alpha=0.10) extends [0, q0] with exact Student-t ES (not flat VaR)
    v10, e10 = var_es_from_quantiles(qm, qs5, alpha=0.10, student_t_df=df)
    z10 = float(stats.t.ppf(0.10, df=df))
    es10_std = -(float(stats.t.pdf(z10, df=df)) / 0.10) * ((df + z10 * z10) / (df - 1.0))
    assert v10[0] == pytest.approx(z10 * scale, rel=1e-5)
    assert e10[0] == pytest.approx(es10_std * scale, rel=1e-5)
    assert np.all(e10 < v10)


def test_unified_pi80_bounds_and_missing_t1_sharpe_warning_only():
    assert (CANONICAL_PI80_LOW, CANONICAL_PI80_HIGH) == (0.65, 0.93)
    assert (LT_PI80_LOW, LT_PI80_HIGH) == (0.65, 0.93)

    for n in (5, 50, 120, 300, 1000):
        lo, hi = compute_weekly_pi80_bounds(n)
        assert CANONICAL_PI80_LOW <= lo < hi <= CANONICAL_PI80_HIGH

    # Missing T+1 sharpe_ratio must NOT block weekly-primary Quality Gate v2
    metrics_no_t1 = dict(BASE_WEEKLY_METRICS)
    assert "sharpe_ratio" not in metrics_no_t1
    rep = evaluate_quality_gate_v2(metrics_no_t1)
    assert rep.passed is True
    assert any("Missing T+1 diagnostic sharpe_ratio" in w for w in rep.warnings)
    assert rep.diagnostics["pi80_low"] == compute_weekly_pi80_bounds(120)[0]
    assert rep.diagnostics["pi80_high"] == compute_weekly_pi80_bounds(120)[1]


def test_long_term_gate_unified_pi80_theorem1_and_multioffset_tier3():
    base_lt = {
        "n_purged_oos_samples": 160,
        "directional_accuracy": 0.56,
        "mae_vs_naive_zero": 0.98,
        "pi80_coverage": 0.80,
        "sharpe_ratio": 0.30,
        "sized_sharpe_ratio": 0.35,
        "magnitude_ratio": 0.25,
        "quantile_crossing_rate": 0.0,
        "crps_skill": 0.015,
        "mz_beta": 1.0,
    }

    # 0.94 exceeds canonical upper bound 0.93
    rep_hi = evaluate_long_term_quality_gate({**base_lt, "pi80_coverage": 0.94}, "60D")
    assert rep_hi.passed is False
    assert rep_hi.diagnostics["pi80_high"] == 0.93

    # OverDispersion > 0.35 blocks Tier 2
    rep_od = evaluate_long_term_quality_gate({**base_lt, "dv_overshoot_share": 0.42}, "60D")
    assert rep_od.passed is False
    assert any("OverDispersion" in r for r in rep_od.blocking_reasons)

    # Tier-3 prefers multi_offset_net_sharpe_4bp over raw/sized Sharpe
    rep_mo_fail = evaluate_long_term_quality_gate(
        {
            **base_lt,
            "sharpe_ratio": 0.40,
            "sized_sharpe_ratio": 0.45,
            "multi_offset_net_sharpe_4bp": -0.10,
            "multi_offset_min_sharpe_4bp": -0.35,
            "two_half_ic_consistent": False,
            "delta_cer_bps": -5.0,
            "crps_skill": 0.0,
        },
        "60D",
    )
    assert rep_mo_fail.passed is False
    assert rep_mo_fail.tier_status["econometric_utility"] == "FAIL"
    assert any("TwoHalfICSignBreak" in w for w in rep_mo_fail.warnings)
    assert any("MinOffsetSharpe4bp" in w for w in rep_mo_fail.warnings)


def test_compute_weekly_metrics_emits_numeric_anti_tiny_fields():
    rng = np.random.default_rng(7)
    n = 160
    y_path = rng.normal(0.0, 0.015, size=(n, 5))
    daily_med = 0.25 * y_path + rng.normal(0.0, 0.004, size=(n, 5))
    offsets = np.array([-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03])[None, None, :]
    q_path = daily_med[:, :, None] + offsets
    emp_weekly = rng.normal(0.0, 0.033, size=300)

    wm = compute_weekly_metrics(
        y_path,
        q_path,
        horizon=5,
        already_ordered=True,
        empirical_train_weekly=emp_weekly,
        n_trials=7,
    )
    assert all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in wm.values())
    for key in (
        "weekly_directional_accuracy_ci_low",
        "weekly_directional_accuracy_ci_high",
        "weekly_directional_accuracy_n",
        "weekly_multi_offset_net_sharpe_4bp",
        "weekly_multi_offset_min_sharpe_4bp",
        "weekly_multi_offset_net_sharpe_8bp",
        "weekly_multi_offset_min_sharpe_8bp",
        "weekly_multi_offset_cer_bps_4bp",
        "weekly_multi_offset_profit_factor_4bp",
        "weekly_multi_offset_max_drawdown_4bp",
        "weekly_two_half_h1_ic",
        "weekly_two_half_h2_ic",
        "weekly_two_half_ic_consistent",
        "weekly_dsr",
        "weekly_four_pillar_passed",
        "weekly_statistical_pillars_passed",
    ):
        assert key in wm, f"missing {key}"
    assert wm["weekly_directional_accuracy_n"] == pytest.approx(n / 5.0)
    assert 0.0 <= wm["weekly_dsr"] <= 1.0
    # Unaudited P1 leakage checks must NEVER silently report PASS (no fabricated 0.0)
    assert wm["weekly_p1_leakage_passed"] == 0.0
    assert wm["weekly_four_pillar_passed"] == 0.0

    wm_audited = compute_weekly_metrics(
        y_path,
        q_path,
        horizon=5,
        already_ordered=True,
        empirical_train_weekly=emp_weekly,
        n_trials=7,
        mutant_max_diff=0.0,
        batch_max_diff=0.0,
    )
    assert wm_audited["weekly_p1_leakage_passed"] == 1.0


def test_long_term_walk_forward_emits_four_pillar_and_multioffset_fields():
    from long_term.backtest import run_horizon_walk_forward
    from long_term.features import build_long_term_feature_panel
    from long_term.model import (
        HORIZONS,
        LongTermModelParams,
        build_horizon_frame,
        compute_theta_components,
        select_model_features,
    )
    from tests.test_long_term_outlook import _make_synthetic_daily_panel

    daily = _make_synthetic_daily_panel(n_bdays=1100, seed=11)
    bundle = build_long_term_feature_panel(daily, target_symbol="HG=F", fred_frames=None)
    panel = bundle.panel
    spec = HORIZONS["20D"]
    params = LongTermModelParams(tree_iterations=40, mlp_epochs=6, mlp_seeds=(42,), logit_weight=0.0)
    feats = select_model_features(panel, params, horizon_weeks=spec.weeks)
    frame = build_horizon_frame(panel, spec, feats)
    theta = compute_theta_components(panel["target_log_price"].to_numpy(dtype=np.float64), lookback=64)

    res = run_horizon_walk_forward(frame, theta, params=params, n_folds=4)
    assert res is not None
    summary = res.summary
    assert summary.multi_offset_net_sharpe_4bp is not None
    assert summary.multi_offset_min_sharpe_4bp is not None
    assert summary.multi_offset_net_sharpe_8bp is not None
    assert summary.two_half_ic_consistent in (True, False)
    assert summary.hurdle_total is not None
    assert summary.dsr is not None and 0.0 <= summary.dsr <= 1.0
    # Unaudited P1 leakage checks must honestly report False
    assert summary.four_pillar_p1_audited is False
    assert summary.four_pillar_pillars["P1_leakage"] is False
    assert summary.four_pillar_passed is False
    assert summary.statistical_pillars_passed in (True, False)
    assert set(summary.four_pillar_pillars.keys()) >= {
        "P1_leakage",
        "P2_proper",
        "P3_capture",
        "P4_utility",
    }
    assert summary.actionable_four_pillar_passed is False


def test_tft_summary_endpoint_and_lt_audit_markdown_columns(monkeypatch):
    import app.main as main_mod

    fake_row = SimpleNamespace(
        symbol="HG=F",
        trained_at=None,
        checkpoint_path="checkpoints/tft.ckpt",
        config_json=json.dumps({"horizon": 5}),
        metrics_json=json.dumps(
            {
                **BASE_WEEKLY_METRICS,
                "weekly_crps_skill": 0.02,
                "weekly_cc_p": 0.41,
                "weekly_multi_offset_net_sharpe_4bp": 0.55,
                "weekly_multi_offset_net_sharpe_8bp": 0.42,
                "weekly_two_half_ic_consistent": 1.0,
                "weekly_dsr": 0.63,
                "weekly_four_pillar_passed": 1.0,
            }
        ),
        importance_json="{}",
    )

    class _FakeQuery:
        def filter(self, *args, **kwargs):
            return self

        def order_by(self, *args, **kwargs):
            return self

        def first(self):
            return fake_row

    class _FakeDB:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def query(self, *args, **kwargs):
            return _FakeQuery()

        def close(self):
            pass

    from app.schemas import TFTModelSummaryResponse

    monkeypatch.setattr(main_mod, "SessionLocal", lambda: _FakeDB())
    payload = main_mod.get_tft_summary(symbol="HG=F")
    validated = TFTModelSummaryResponse.model_validate(payload)
    assert validated.quality_gate is not None
    qg = validated.quality_gate
    assert qg.passed is True
    assert set(qg.tier_status.keys()) == {"structural", "probabilistic", "econometric_utility"}
    assert qg.quality_score is not None and 0.0 <= qg.quality_score <= 100.0
    assert qg.pi80_low is not None and qg.pi80_high is not None
    assert CANONICAL_PI80_LOW <= qg.pi80_low < qg.pi80_high <= CANONICAL_PI80_HIGH
    assert isinstance(qg.diagnostics, dict) and qg.diagnostics
    assert qg.metrics["weekly_crps_skill"] == pytest.approx(0.02)
    assert qg.metrics["weekly_multi_offset_net_sharpe_4bp"] == pytest.approx(0.55)
    assert qg.metrics["weekly_dsr"] == pytest.approx(0.63)

    md = format_markdown_summary(
        {
            "symbol": "HG=F",
            "as_of_date": "2026-11-20",
            "horizons": {
                "60D": {
                    "forecast": {"stance": "BULLISH", "target_price_q50": 5.10, "expected_return": 0.03},
                    "validation": {
                        "directional_accuracy": 0.56,
                        "non_overlapping_da": 0.55,
                        "mae_vs_naive_zero": 0.98,
                        "crps_skill": 0.02,
                        "dv_capture_share": 0.35,
                        "mz_beta": 0.95,
                        "multi_offset_net_sharpe_4bp": 0.48,
                        "multi_offset_min_sharpe_4bp": 0.12,
                        "two_half_ic_consistent": True,
                        "four_pillar_passed": False,
                        "four_pillar_p1_audited": False,
                        "statistical_pillars_passed": True,
                        "pi80_coverage": 0.81,
                    },
                    "gate": {"passed": True, "quality_score": 78.4},
                }
            },
        }
    )
    for col in ("NetSR(4bp)", "MinOffSR", "2HalfIC", "4P", "3P:PASS"):
        assert col in md


def test_wave_b_adversarial_round1_regressions(tmp_path, monkeypatch, capsys):
    import importlib
    from pathlib import Path
    from app.eval_metrics import hurdle_two_pillar_score, multi_offset_strategy_metrics
    from scripts import tft_quality_gate, tft_realtime_benchmark_audit as audit_mod
    from long_term.backtest import run_horizon_walk_forward
    from long_term.features import build_long_term_feature_panel
    from long_term.model import (
        HORIZONS,
        LongTermModelParams,
        build_horizon_frame,
        compute_theta_components,
        select_model_features,
    )
    from tests.test_long_term_outlook import _make_synthetic_daily_panel

    # Finding #1: trainer.py uses real mfe_5d/mae_5d keys and zeroes RANGE_BOUND NaNs
    trainer_src = (
        Path(__file__).resolve().parents[1] / "deep_learning" / "training" / "trainer.py"
    ).read_text(encoding="utf-8")
    assert 'tac_out.get("mfe_5d")' in trainer_src
    assert 'tac_out.get("mae_5d")' in trainer_src
    assert 'tac_out.get("expected_mfe")' not in trainer_src
    assert 'tac_out.get("expected_mae")' not in trainer_src
    assert "scen_ret_eval = np.where(act_mask & np.isfinite(scen_ret_t), scen_ret_t, 0.0)" in trainer_src

    rng = np.random.default_rng(17)
    n_t = 60
    y_t = rng.normal(0.0, 0.025, size=n_t)
    sig_t = np.full(n_t, 0.025)
    act_t = np.arange(n_t) % 3 == 0
    scen_raw = np.where(act_t, 0.5 * y_t, np.nan)
    scen_eval = np.where(act_t & np.isfinite(scen_raw), scen_raw, 0.0)
    h_res = hurdle_two_pillar_score(y_t, np.full(n_t, 0.55), np.full(n_t, 0.02), np.full(n_t, -0.02), sig_t)
    mo_res = multi_offset_strategy_metrics(
        y_t, scen_eval, sig_t, horizon=5, cost_bps=4.0, annualisation_days=260.0, sizing="vol_clipped"
    )
    assert math.isfinite(float(h_res["hurdle_total"]))
    assert math.isfinite(float(mo_res["mean_net_sharpe"]))

    # Finding #2: aggregate_shards propagates NaN leakage diff and writes strict RFC-8259 JSON
    def _fold(seed: int) -> dict:
        r = np.random.default_rng(seed)
        nf = 250
        y_w = r.normal(0.0, 0.02, nf)
        q50 = 0.2 * y_w + r.normal(0.0, 0.005, nf)
        wq = np.column_stack([
            q50 - 0.06, q50 - 0.04, q50 - 0.02, q50, q50 + 0.02, q50 + 0.04, q50 + 0.06
        ])
        return {
            "report": {"fold": seed, "passed": True},
            "arrays": {
                "y_w": y_w.tolist(),
                "wq_post": wq.tolist(),
                "pure_med": q50.tolist(),
                "wide_med": q50.tolist(),
                "c2_med": q50.tolist(),
                "theta_pred": (0.1 * y_w).tolist(),
                "rv20": np.full(nf, 0.01).tolist(),
                "hat_vol_5d": np.full(nf, 0.025).tolist(),
                "risk_budget_mult": np.ones(nf).tolist(),
                "emp_q_vec": [-0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06],
                "non_neutral_mask": (np.abs(q50) > 0.003).tolist(),
            },
        }

    events = [
        {
            "idx": i,
            "category": "Calm" if i < 6 else "Stress",
            "cutoff": "2020-03-19" if i == 6 else f"2024-01-{i + 1:02d}",
            "non_neutral": i >= 6,
            "dir_hit": True,
            "q50": 0.004 if i >= 6 else 0.001,
            "hit80": True,
            "hit96": True,
            "regime": "CALM" if i < 6 else "HIGH_STRESS",
        }
        for i in range(18)
    ]
    shards = [
        {"kind": "rt", "max_leakage_diff": 0.0, "chronos2_mutant_diff": 0.0, "har_gjr_mutant_diff": 0.0, "events": events[:9]},
        {"kind": "rt", "max_leakage_diff": float("nan"), "chronos2_mutant_diff": 0.0, "har_gjr_mutant_diff": float("nan"), "events": events[9:]},
        {"kind": "fold", "folds": [_fold(i) for i in range(8)]},
    ]
    out_json = tmp_path / "audit_nan.json"
    audit_mod.aggregate_shards(shards, out_json)
    raw_text = out_json.read_text(encoding="utf-8")
    parsed = json.loads(raw_text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert parsed["suite2_realtime"]["summary"]["max_leakage_diff"] is None
    assert parsed["suite2_realtime"]["summary"]["har_gjr_mutant_diff"] is None
    fp_block = parsed["suite1_8fold"]["summary"].get("anti_tiny_four_pillar")
    if fp_block is not None:
        assert fp_block["p1_mutant_audited"] is False
        assert fp_block["p1_batch_audited"] is False

    # Finding #3: LT walk-forward rejects float("nan") as p1_audited and outputs strict JSON
    daily = _make_synthetic_daily_panel(n_bdays=1100, seed=13)
    bundle = build_long_term_feature_panel(daily, target_symbol="HG=F", fred_frames=None)
    spec = HORIZONS["20D"]
    params = LongTermModelParams(tree_iterations=30, mlp_epochs=5, mlp_seeds=(42,), logit_weight=0.0)
    feats = select_model_features(bundle.panel, params, horizon_weeks=spec.weeks)
    frame = build_horizon_frame(bundle.panel, spec, feats)
    theta = compute_theta_components(bundle.panel["target_log_price"].to_numpy(dtype=np.float64), lookback=64)
    res_nan = run_horizon_walk_forward(
        frame, theta, params=params, n_folds=4, mutant_max_diff=float("nan"), batch_max_diff=float("nan")
    )
    assert res_nan is not None
    assert res_nan.summary.four_pillar_p1_audited is False
    json.dumps(res_nan.summary.model_dump(), allow_nan=False)

    # Finding #4: LT Tier-3 blocks negative post-cost mo_net_sr_4bp even when legacy delta_cer_bps > 0
    lt_base = {
        "n_purged_oos_samples": 160,
        "directional_accuracy": 0.56,
        "mae_vs_naive_zero": 0.98,
        "pi80_coverage": 0.80,
        "sharpe_ratio": 0.40,
        "sized_sharpe_ratio": 0.45,
        "magnitude_ratio": 0.25,
        "quantile_crossing_rate": 0.0,
        "crps_skill": 0.0,
        "mz_beta": 1.0,
        "multi_offset_net_sharpe_4bp": -0.10,
        "delta_cer_bps": 85.0,  # legacy 10bp overlapping CER MUST NOT override negative mo_net_sr_4bp
    }
    rep_lt_blocked = evaluate_long_term_quality_gate(lt_base, "60D")
    assert rep_lt_blocked.passed is False
    assert rep_lt_blocked.tier_status["econometric_utility"] == "FAIL"
    rep_lt_blocked2 = evaluate_long_term_quality_gate({**lt_base, "multi_offset_cer_bps_4bp": -15.0}, "60D")
    assert rep_lt_blocked2.passed is False

    # TFT-ASRO Tier-3 prefers weekly_multi_offset_net_sharpe_4bp over scale-blind sign HAC Sharpe
    rep_tft_mo = evaluate_quality_gate_v2(
        {
            **BASE_WEEKLY_METRICS,
            "weekly_sharpe_ratio_hac": 0.55,
            "weekly_multi_offset_net_sharpe_4bp": -0.45,
        }
    )
    assert rep_tft_mo.passed is False
    assert rep_tft_mo.tier_status["econometric_utility"] == "FAIL"

    # Finding #5: TFT quality gate exposes P1 audit flags & CLI renders 3P:PASS (P1 unaudited)
    meta_file = tmp_path / "tft_meta_p1.json"
    meta_file.write_text(
        json.dumps(
            {
                "test_metrics": {
                    **BASE_WEEKLY_METRICS,
                    "weekly_four_pillar_passed": 0.0,
                    "weekly_four_pillar_p1_audited": 0.0,
                    "weekly_p1_leakage_passed": 0.0,
                    "weekly_statistical_pillars_passed": 1.0,
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("TFT_METADATA_PATH", str(meta_file))
    importlib.reload(tft_quality_gate)
    rc = tft_quality_gate.main()
    out_cli = capsys.readouterr().out
    assert rc == 0
    assert "4P=3P:PASS (P1 unaudited)" in out_cli

    # Non-blocking: 2-quantile grid lacking 0.50 does not collapse tail scale to 1e-5
    qm_2 = np.tile(np.array([-0.04, -0.02]), (5, 1))
    v2, e2 = var_es_from_quantiles(qm_2, (0.05, 0.10), alpha=0.02)
    assert np.all(e2 < v2)
    assert v2[0] < -0.04
