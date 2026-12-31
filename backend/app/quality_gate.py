"""Shared scientific Quality Gate v2 for CopperMind models.

Single source of truth for promotion & display gating used across:
  - TFT-ASRO primary 5-day API & CI (`backend/app/main.py`, `backend/scripts/tft_quality_gate.py`)
  - Long-Term 20D/60D/120D Structural Engine (`backend/long_term/model.py`, `backtest.py`)

Three-tier scientific architecture:
  1. Structural Invariants: Monotonicity, non-negative interval widths, collapse/explosion
     bounds, and balanced base rates (hard blockers).
  2. Proper Probabilistic Scoring & Calibration: Binomial + Christoffersen conditional
     coverage (`CC_p`), proper `CRPS` / Pinball skill, MAE vs. Naive Zero, and anti-benchmaxxing
     amplitude + Mincer-Zarnowitz checks.
  3. Econometric & Utility Edge: HAC Sharpe, Clark-West nested MSPE, Pesaran-Timmermann
     directional timing, Certainty Equivalent Return (`Delta CER`), and Deflated Sharpe / PBO.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

from app.eval_metrics import classify_shrinkage_regime

# Unified canonical 80% prediction interval coverage band aligned with anti-tiny-eval>=1.1.3.
CANONICAL_PI80_LOW = 0.65
CANONICAL_PI80_HIGH = 0.93
LT_PI80_LOW = CANONICAL_PI80_LOW
LT_PI80_HIGH = CANONICAL_PI80_HIGH


def compute_weekly_pi80_bounds(sample_count: Optional[int]) -> tuple[float, float]:
    """Sample-size aware PI80 bounds clamped strictly inside ``[0.65, 0.93]``."""
    n = int(sample_count or 0)
    n_eff = max(float(n or 100) / 5.0, 1.0)
    pi80_tol = max(0.08, min(0.15, 1.65 * math.sqrt(0.80 * 0.20 / max(n_eff, 10.0))))
    pi80_low = round(max(CANONICAL_PI80_LOW, 0.80 - pi80_tol), 4)
    pi80_high = round(min(CANONICAL_PI80_HIGH, 0.80 + pi80_tol), 4)
    return pi80_low, pi80_high


@dataclass(frozen=True)
class QualityGateReport:
    """Structured 3-tier outcome returned by Quality Gate v2 evaluators."""

    passed: bool
    horizon: str
    tier_status: dict[str, str]
    blocking_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    quality_score: float = 0.0


def _metric_float(
    metrics: Mapping[str, Any],
    name: str,
    default: Optional[float] = None,
) -> Optional[float]:
    """Return a finite numeric metric, treating malformed values as missing."""
    value = metrics.get(name, default)
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _compute_quality_score(
    *,
    crps_skill: Optional[float],
    winkler_skill: Optional[float],
    pi80_coverage: Optional[float],
    cc_p: Optional[float],
    sharpe_hac: Optional[float],
    delta_cer_bps: Optional[float],
    da: Optional[float],
    mag_ratio: Optional[float],
    n_blocking: int,
    ccc: Optional[float] = None,
    real_hit_40: Optional[float] = None,
) -> float:
    """Compute a bounded [0, 100] scientific quality summary score."""
    if n_blocking > 0:
        penalty = min(40.0, 15.0 * n_blocking)
    else:
        penalty = 0.0

    score = 50.0
    if crps_skill is not None:
        score += max(-20.0, min(20.0, crps_skill * 100.0))
    if winkler_skill is not None:
        score += max(-10.0, min(10.0, winkler_skill * 40.0))
    if pi80_coverage is not None:
        score += max(-12.0, 10.0 - abs(pi80_coverage - 0.80) * 60.0)
    if cc_p is not None and cc_p >= 0.05:
        score += 5.0
    if sharpe_hac is not None:
        score += max(-12.0, min(12.0, sharpe_hac * 10.0))
    if delta_cer_bps is not None:
        score += max(-8.0, min(8.0, delta_cer_bps / 50.0))
    if da is not None:
        score += max(-10.0, min(10.0, (da - 0.50) * 80.0))
    if mag_ratio is not None and mag_ratio > 2.2:
        score -= 8.0
    if ccc is not None and math.isfinite(ccc):
        score += max(-5.0, min(8.0, ccc * 30.0))
    _ = real_hit_40  # Diagnostic-only on unconditional means; never penalize low-SNR Bayes shrinkage.

    return round(max(0.0, min(100.0, score - penalty)), 2)


def evaluate_quality_gate(
    da: float,
    sharpe: float,
    vr: float,
    tail_capture: Optional[float] = None,
    quantile_crossing_rate: Optional[float] = None,
    median_sort_gap_max: Optional[float] = None,
    pi80_width: Optional[float] = None,
    pi96_width: Optional[float] = None,
    weekly_directional_accuracy: Optional[float] = None,
    weekly_magnitude_ratio: Optional[float] = None,
    weekly_tail_capture_rate: Optional[float] = None,
    weekly_pi80_coverage: Optional[float] = None,
    weekly_pi80_width: Optional[float] = None,
    weekly_pi80_width_ratio: Optional[float] = None,
    weekly_pi96_coverage: Optional[float] = None,
    weekly_pi96_width: Optional[float] = None,
    weekly_pi96_width_ratio: Optional[float] = None,
    weekly_quantile_crossing_rate: Optional[float] = None,
    weekly_sorted_quantile_crossing_rate: Optional[float] = None,
    weekly_ordered_quantile_crossing_rate: Optional[float] = None,
    weekly_median_sort_gap_max: Optional[float] = None,
    weekly_sample_count: Optional[int] = None,
    weekly_pred_positive_rate: Optional[float] = None,
    weekly_actual_positive_rate: Optional[float] = None,
    weekly_raw_magnitude_ratio: Optional[float] = None,
    weekly_median_bound_applied_rate: Optional[float] = None,
    weekly_sharpe_ratio: Optional[float] = None,
    weekly_sharpe_ratio_hac: Optional[float] = None,
    weekly_multi_offset_net_sharpe_4bp: Optional[float] = None,
    weekly_mae_vs_naive_zero: Optional[float] = None,
    weekly_pinball_skill_vs_empirical: Optional[float] = None,
    weekly_crps_skill: Optional[float] = None,
    weekly_cc_p: Optional[float] = None,
) -> Tuple[bool, List[str]]:
    """
    Evaluate TFT-ASRO metrics against deployment thresholds.

    Focuses hard promotion gates on structural invariants and primary 5-day
    weekly performance/calibration (sample-size aware PI80/PI96, proper-score
    CRPS/MAE/pinball guard, HAC Sharpe, and non-collapsed magnitude/direction).
    """
    _ = (da, sharpe, vr, tail_capture, weekly_tail_capture_rate)
    reasons: list[str] = []
    sample_count = int(weekly_sample_count or 0)
    n_eff = max(float(sample_count or 100) / 5.0, 1.0)
    if sample_count == 0 or sample_count >= 300:
        min_weekly_da = 0.49
    elif sample_count >= 150:
        min_weekly_da = 0.47
    else:
        min_weekly_da = 0.45

    if weekly_directional_accuracy is None:
        reasons.append("Missing weekly_directional_accuracy")
    elif weekly_directional_accuracy < min_weekly_da:
        reasons.append(f"WeeklyDA={weekly_directional_accuracy:.4f} < {min_weekly_da:.2f}")

    if weekly_magnitude_ratio is None:
        reasons.append("Missing weekly_magnitude_ratio")
    elif weekly_magnitude_ratio < 0.02:
        reasons.append(f"WeeklyMagnitudeCollapse={weekly_magnitude_ratio:.4f} < 0.02")
    elif weekly_magnitude_ratio > 2.50:
        reasons.append(f"WeeklyMagnitudeRatio={weekly_magnitude_ratio:.4f} > 2.50")
        if weekly_magnitude_ratio > 3.0:
            reasons.append(f"WeeklyMagnitudeExplosion={weekly_magnitude_ratio:.4f} > 3.0")

    if weekly_raw_magnitude_ratio is None:
        reasons.append("Missing weekly_raw_magnitude_ratio")
    elif weekly_raw_magnitude_ratio > 3.0:
        reasons.append(f"WeeklyRawMagnitudeExplosion={weekly_raw_magnitude_ratio:.4f} > 3.0")

    if weekly_median_bound_applied_rate is None:
        reasons.append("Missing weekly_median_bound_applied_rate")

    if weekly_mae_vs_naive_zero is None or not math.isfinite(weekly_mae_vs_naive_zero):
        reasons.append("Missing/invalid weekly_mae_vs_naive_zero")
    elif weekly_mae_vs_naive_zero > 1.12:
        reasons.append(f"WeeklyMAEvsNaiveZero={weekly_mae_vs_naive_zero:.4f} > 1.12")

    if weekly_pred_positive_rate is None:
        reasons.append("Missing weekly_pred_positive_rate")
    if weekly_actual_positive_rate is None:
        reasons.append("Missing weekly_actual_positive_rate")
    if weekly_pred_positive_rate is not None and weekly_actual_positive_rate is not None:
        positive_collapse = (
            weekly_pred_positive_rate > 0.92 and weekly_actual_positive_rate < 0.67
        )
        negative_collapse = (
            weekly_pred_positive_rate < 0.08 and weekly_actual_positive_rate > 0.33
        )
        if positive_collapse or negative_collapse:
            reasons.append(
                "WeeklySignCollapse="
                f"pred_positive_rate={weekly_pred_positive_rate:.4f}, "
                f"actual_positive_rate={weekly_actual_positive_rate:.4f}"
            )

    pi80_low, pi80_high = compute_weekly_pi80_bounds(sample_count)
    if weekly_pi80_coverage is None:
        reasons.append("Missing weekly_pi80_coverage")
    elif weekly_pi80_coverage < pi80_low or weekly_pi80_coverage > pi80_high:
        reasons.append(
            f"WeeklyPI80={weekly_pi80_coverage:.4f} outside [{pi80_low:.2f}, {pi80_high:.2f}]"
        )

    if weekly_pi80_width_ratio is None:
        reasons.append("Missing weekly_pi80_width_ratio")
    elif weekly_pi80_width_ratio > 2.2:
        reasons.append(f"WeeklyPI80WidthRatio={weekly_pi80_width_ratio:.4f} > 2.2")
    if weekly_pi80_width is not None and weekly_pi80_width < 0.0:
        reasons.append(f"WeeklyPI80Width={weekly_pi80_width:.4f} < 0.0")

    min_pi96_cov = 0.85 if n_eff < 25 else 0.88
    if weekly_pi96_coverage is None:
        reasons.append("Missing weekly_pi96_coverage")
    elif weekly_pi96_coverage < min_pi96_cov:
        reasons.append(f"WeeklyPI96={weekly_pi96_coverage:.4f} < {min_pi96_cov:.2f}")

    if weekly_pi96_width_ratio is None:
        reasons.append("Missing weekly_pi96_width_ratio")
    elif weekly_pi96_width_ratio > 3.2:
        reasons.append(f"WeeklyPI96WidthRatio={weekly_pi96_width_ratio:.4f} > 3.2")
    if weekly_pi96_width is not None and weekly_pi96_width < 0.0:
        reasons.append(f"WeeklyPI96Width={weekly_pi96_width:.4f} < 0.0")

    if weekly_quantile_crossing_rate is None:
        reasons.append("Missing weekly_quantile_crossing_rate")
    elif weekly_quantile_crossing_rate > 0.001:
        reasons.append(
            f"WeeklyPublicQuantileCrossing={weekly_quantile_crossing_rate:.4f} > 0.001"
        )

    if weekly_sorted_quantile_crossing_rate is None:
        reasons.append("Missing weekly_sorted_quantile_crossing_rate")
    elif weekly_sorted_quantile_crossing_rate > 0.001:
        reasons.append(
            f"WeeklyOrderedQuantileCrossing={weekly_sorted_quantile_crossing_rate:.4f} > 0.001"
        )

    if (
        weekly_ordered_quantile_crossing_rate is not None
        and weekly_ordered_quantile_crossing_rate > 0.001
    ):
        reasons.append(
            f"WeeklyPostCQRQuantileCrossing={weekly_ordered_quantile_crossing_rate:.4f} > 0.001"
        )

    if weekly_median_sort_gap_max is not None and weekly_median_sort_gap_max > 0.001:
        reasons.append(
            f"WeeklyOrderedMedianSortGapMax={weekly_median_sort_gap_max:.4f} > 0.001"
        )

    if weekly_multi_offset_net_sharpe_4bp is not None and math.isfinite(
        weekly_multi_offset_net_sharpe_4bp
    ):
        effective_weekly_sharpe = weekly_multi_offset_net_sharpe_4bp
    else:
        effective_weekly_sharpe = (
            weekly_sharpe_ratio_hac if weekly_sharpe_ratio_hac is not None else weekly_sharpe_ratio
        )
    if effective_weekly_sharpe is None:
        reasons.append("Missing weekly_sharpe_ratio")
    elif effective_weekly_sharpe < -0.35:
        reasons.append(f"WeeklySharpe={effective_weekly_sharpe:.4f} < -0.35")

    if quantile_crossing_rate is None:
        reasons.append("Missing quantile_crossing_rate")
    elif quantile_crossing_rate > 0.001:
        reasons.append(f"PublicQuantileCrossing={quantile_crossing_rate:.4f} > 0.001")
    if median_sort_gap_max is not None and median_sort_gap_max > 0.001:
        reasons.append(f"OrderedMedianSortGapMax={median_sort_gap_max:.4f} > 0.001")
    if pi80_width is not None and pi80_width < 0.0:
        reasons.append(f"PI80Width={pi80_width:.4f} < 0.0")
    if pi96_width is not None and pi96_width < 0.0:
        reasons.append(f"PI96Width={pi96_width:.4f} < 0.0")

    # Tier 2 proper-score & conditional-coverage fail-open blockers (skipped when metric absent)
    proper_skill = (
        weekly_crps_skill
        if weekly_crps_skill is not None and math.isfinite(weekly_crps_skill)
        else (
            weekly_pinball_skill_vs_empirical
            if weekly_pinball_skill_vs_empirical is not None
            and math.isfinite(weekly_pinball_skill_vs_empirical)
            else None
        )
    )
    if proper_skill is not None and proper_skill < -0.08:
        reasons.append(f"WeeklyCRPSSkill={proper_skill:.4f} < -0.08 - worse than naive density")

    if (
        weekly_cc_p is not None
        and math.isfinite(weekly_cc_p)
        and sample_count >= 80
        and weekly_cc_p < 0.001
        and weekly_pi80_coverage is not None
        and (
            weekly_pi80_coverage < CANONICAL_PI80_LOW
            or weekly_pi80_coverage > CANONICAL_PI80_HIGH
        )
    ):
        reasons.append(
            f"WeeklyChristoffersenCC_p={weekly_cc_p:.4f} < 0.001 - severe interval clustering/misspecification"
        )

    return len(reasons) == 0, reasons


def evaluate_quality_gate_v2(metrics: Mapping[str, Any]) -> QualityGateReport:
    """Evaluate TFT-ASRO serialized metrics across all 3 scientific quality tiers."""
    da = _metric_float(metrics, "directional_accuracy", 0.5)
    sharpe = _metric_float(metrics, "sharpe_ratio")
    vr = _metric_float(metrics, "variance_ratio", 1.0)
    weekly_crps_skill = _metric_float(metrics, "weekly_crps_skill")
    weekly_pinball_skill = _metric_float(metrics, "weekly_pinball_skill_vs_empirical")
    weekly_cc_p = _metric_float(metrics, "weekly_cc_p")
    weekly_sample = _metric_float(metrics, "weekly_sample_count")

    passed, reasons = evaluate_quality_gate(
        da=0.5 if da is None else da,
        sharpe=0.0 if sharpe is None else sharpe,
        vr=1.0 if vr is None else vr,
        tail_capture=_metric_float(metrics, "tail_capture_rate"),
        quantile_crossing_rate=_metric_float(metrics, "quantile_crossing_rate"),
        median_sort_gap_max=_metric_float(metrics, "median_sort_gap_max"),
        pi80_width=_metric_float(metrics, "pi80_width"),
        pi96_width=_metric_float(metrics, "pi96_width"),
        weekly_directional_accuracy=_metric_float(metrics, "weekly_directional_accuracy"),
        weekly_magnitude_ratio=_metric_float(metrics, "weekly_magnitude_ratio"),
        weekly_tail_capture_rate=_metric_float(metrics, "weekly_tail_capture_rate"),
        weekly_pi80_coverage=_metric_float(metrics, "weekly_pi80_coverage"),
        weekly_pi80_width=_metric_float(metrics, "weekly_pi80_width"),
        weekly_pi80_width_ratio=_metric_float(metrics, "weekly_pi80_width_ratio"),
        weekly_pi96_coverage=_metric_float(metrics, "weekly_pi96_coverage"),
        weekly_pi96_width=_metric_float(metrics, "weekly_pi96_width"),
        weekly_pi96_width_ratio=_metric_float(metrics, "weekly_pi96_width_ratio"),
        weekly_quantile_crossing_rate=_metric_float(metrics, "weekly_quantile_crossing_rate"),
        weekly_sorted_quantile_crossing_rate=_metric_float(
            metrics, "weekly_sorted_quantile_crossing_rate"
        ),
        weekly_ordered_quantile_crossing_rate=_metric_float(
            metrics, "weekly_ordered_quantile_crossing_rate"
        ),
        weekly_median_sort_gap_max=_metric_float(metrics, "weekly_median_sort_gap_max"),
        weekly_sample_count=int(weekly_sample) if weekly_sample is not None else None,
        weekly_pred_positive_rate=_metric_float(metrics, "weekly_pred_positive_rate"),
        weekly_actual_positive_rate=_metric_float(metrics, "weekly_actual_positive_rate"),
        weekly_raw_magnitude_ratio=_metric_float(metrics, "weekly_raw_magnitude_ratio"),
        weekly_median_bound_applied_rate=_metric_float(
            metrics, "weekly_median_bound_applied_rate"
        ),
        weekly_sharpe_ratio=_metric_float(metrics, "weekly_sharpe_ratio"),
        weekly_sharpe_ratio_hac=_metric_float(metrics, "weekly_sharpe_ratio_hac"),
        weekly_multi_offset_net_sharpe_4bp=_metric_float(
            metrics, "weekly_multi_offset_net_sharpe_4bp"
        ),
        weekly_mae_vs_naive_zero=_metric_float(metrics, "weekly_mae_vs_naive_zero"),
        weekly_pinball_skill_vs_empirical=weekly_pinball_skill,
        weekly_crps_skill=weekly_crps_skill,
        weekly_cc_p=weekly_cc_p,
    )
    warnings = evaluate_quality_gate_metric_warnings(metrics)
    if sharpe is None:
        warnings.append("Missing T+1 diagnostic sharpe_ratio")

    structural_failed = any(
        token in r
        for r in reasons
        for token in (
            "QuantileCrossing",
            "MedianSortGap",
            "Width",
            "Magnitude",
            "SignCollapse",
            "Missing",
        )
    )
    prob_failed = any(
        token in r
        for r in reasons
        for token in ("PI80", "PI96", "CRPSSkill", "Christoffersen", "MAEvsNaiveZero")
    )
    econ_failed = any(token in r for r in reasons for token in ("WeeklyDA", "WeeklySharpe"))

    tier_status = {
        "structural": "FAIL" if structural_failed else "PASS",
        "probabilistic": "FAIL" if prob_failed else "PASS",
        "econometric_utility": "FAIL" if econ_failed else "PASS",
    }

    weekly_sharpe_hac = _metric_float(metrics, "weekly_sharpe_ratio_hac")
    if weekly_sharpe_hac is None:
        weekly_sharpe_hac = _metric_float(metrics, "weekly_sharpe_ratio")

    weekly_mo_sr_4bp = _metric_float(metrics, "weekly_multi_offset_net_sharpe_4bp")
    score_sharpe = weekly_mo_sr_4bp if weekly_mo_sr_4bp is not None else weekly_sharpe_hac
    weekly_mo_cer_4bp = _metric_float(metrics, "weekly_multi_offset_cer_bps_4bp")
    score_cer = (
        weekly_mo_cer_4bp
        if weekly_mo_cer_4bp is not None
        else _metric_float(metrics, "weekly_delta_cer_bps")
    )
    proper_skill = weekly_crps_skill if weekly_crps_skill is not None else weekly_pinball_skill
    q_score = _compute_quality_score(
        crps_skill=proper_skill,
        winkler_skill=_metric_float(metrics, "weekly_winkler_skill"),
        pi80_coverage=_metric_float(metrics, "weekly_pi80_coverage"),
        cc_p=weekly_cc_p,
        sharpe_hac=score_sharpe,
        delta_cer_bps=score_cer,
        da=_metric_float(metrics, "weekly_directional_accuracy"),
        mag_ratio=_metric_float(metrics, "weekly_magnitude_ratio"),
        n_blocking=len(reasons),
    )

    weekly_sign_corr = _metric_float(metrics, "weekly_sign_correlation")
    weekly_disp = _metric_float(metrics, "weekly_dispersion_ratio")
    if weekly_disp is None:
        weekly_disp = _metric_float(metrics, "weekly_magnitude_ratio")
    weekly_mz_beta = _metric_float(metrics, "weekly_mz_beta")
    weekly_dv_over = _metric_float(metrics, "weekly_dv_overshoot_share") or 0.0
    weekly_shrinkage_regime: Optional[str] = None
    if weekly_sign_corr is not None and weekly_disp is not None and weekly_mz_beta is not None:
        weekly_shrinkage_regime = classify_shrinkage_regime(
            weekly_sign_corr, weekly_disp, weekly_mz_beta, weekly_dv_over
        )
        if weekly_shrinkage_regime == "EXCESS_SHRINKAGE":
            warnings.append(
                f"WeeklyExcessShrinkage corr={weekly_sign_corr:.3f}, disp={weekly_disp:.3f}, "
                f"MZBeta={weekly_mz_beta:.2f} - Type II pathological under-dispersion"
            )

    pi80_low, pi80_high = compute_weekly_pi80_bounds(
        int(weekly_sample) if weekly_sample is not None else None
    )
    def _opt_flag(key: str) -> Optional[bool]:
        raw = metrics.get(key)
        if raw is None:
            return None
        if isinstance(raw, bool):
            return raw
        parsed = _metric_float(metrics, key)
        return None if parsed is None else bool(parsed >= 0.5)

    two_half_consistent = _opt_flag("weekly_two_half_ic_consistent")
    four_pillar_passed = _opt_flag("weekly_four_pillar_passed")
    four_pillar_p1_audited = _opt_flag("weekly_four_pillar_p1_audited")
    p1_leakage_passed = _opt_flag("weekly_p1_leakage_passed")
    statistical_pillars_passed = _opt_flag("weekly_statistical_pillars_passed")
    diagnostics = {
        "weekly_crps_skill": proper_skill,
        "weekly_winkler_skill": _metric_float(metrics, "weekly_winkler_skill"),
        "weekly_cc_p": weekly_cc_p,
        "weekly_mz_beta": weekly_mz_beta,
        "weekly_pt_p": _metric_float(metrics, "weekly_pt_p"),
        "weekly_cw_p": _metric_float(metrics, "weekly_cw_p"),
        "weekly_delta_cer_bps": _metric_float(metrics, "weekly_delta_cer_bps"),
        "weekly_dsr": _metric_float(metrics, "weekly_dsr"),
        "cscv_pbo": _metric_float(metrics, "cscv_pbo"),
        "weekly_dv_capture_share": _metric_float(metrics, "weekly_dv_capture_share"),
        "weekly_dv_tiny_illusion_share": _metric_float(metrics, "weekly_dv_tiny_illusion_share"),
        "weekly_dv_overshoot_share": _metric_float(metrics, "weekly_dv_overshoot_share"),
        "weekly_auc_cap": _metric_float(metrics, "weekly_auc_cap"),
        "weekly_fz0_loss_05": _metric_float(metrics, "weekly_fz0_loss_05"),
        "weekly_shrinkage_regime": weekly_shrinkage_regime,
        "multi_offset_net_sharpe_4bp": _metric_float(metrics, "weekly_multi_offset_net_sharpe_4bp"),
        "multi_offset_net_sharpe_8bp": _metric_float(metrics, "weekly_multi_offset_net_sharpe_8bp"),
        "multi_offset_min_sharpe_4bp": _metric_float(metrics, "weekly_multi_offset_min_sharpe_4bp"),
        "two_half_ic_consistent": two_half_consistent,
        "four_pillar_passed": four_pillar_passed,
        "four_pillar_p1_audited": four_pillar_p1_audited,
        "p1_leakage_passed": p1_leakage_passed,
        "statistical_pillars_passed": statistical_pillars_passed,
        "batch_hinge_flagged": bool(_metric_float(metrics, "weekly_batch_hinge_flagged", 0.0) or 0.0)
        if _metric_float(metrics, "weekly_batch_hinge_flagged") is not None
        else None,
        "pi80_low": pi80_low,
        "pi80_high": pi80_high,
    }

    return QualityGateReport(
        passed=len(reasons) == 0 and passed,
        horizon="5D",
        tier_status=tier_status,
        blocking_reasons=reasons,
        warnings=warnings,
        diagnostics=diagnostics,
        quality_score=q_score,
    )


def evaluate_quality_gate_metrics(
    metrics: Mapping[str, Any],
) -> Tuple[bool, List[str]]:
    """Evaluate serialized TFT metrics with the canonical promotion contract."""
    report = evaluate_quality_gate_v2(metrics)
    return report.passed, report.blocking_reasons


def evaluate_quality_gate_warnings(
    vr: float,
    mae_vs_naive_zero: Optional[float] = None,
    weekly_mae_vs_naive_zero: Optional[float] = None,
    weekly_median_bound_applied_rate: Optional[float] = None,
    weekly_raw_magnitude_ratio: Optional[float] = None,
    weekly_sharpe_ratio: Optional[float] = None,
    sharpe_ratio: Optional[float] = None,
    tail_capture_rate: Optional[float] = None,
    weekly_tail_capture_rate: Optional[float] = None,
    weekly_magnitude_ratio: Optional[float] = None,
    weekly_crps_skill: Optional[float] = None,
    weekly_cc_p: Optional[float] = None,
    weekly_mz_beta: Optional[float] = None,
    weekly_pt_p: Optional[float] = None,
    weekly_cw_p: Optional[float] = None,
    weekly_balanced_da: Optional[float] = None,
    weekly_delta_cer_bps: Optional[float] = None,
    weekly_dsr: Optional[float] = None,
    cscv_pbo: Optional[float] = None,
    weekly_non_overlapping_sharpe: Optional[float] = None,
    weekly_non_overlapping_da: Optional[float] = None,
    weekly_non_overlapping_n: Optional[int] = None,
    weekly_pred_positive_rate: Optional[float] = None,
    weekly_actual_positive_rate: Optional[float] = None,
    weekly_two_half_ic_consistent: Optional[float] = None,
    weekly_multi_offset_min_sharpe_4bp: Optional[float] = None,
    weekly_batch_hinge_flagged: Optional[float] = None,
) -> List[str]:
    """Return stabilization & scientific diagnostic warnings that do not fail promotion."""
    warnings: list[str] = []
    if vr > 2.5:
        warnings.append(f"VR={vr:.4f} > 2.5 - model overdispersed")
    if vr < 0.25:
        warnings.append(f"VR={vr:.4f} < 0.25 - T+1 model underdispersed")
    if sharpe_ratio is not None and sharpe_ratio < -0.30:
        warnings.append(f"T1Sharpe={sharpe_ratio:.4f} < -0.30 - weak T+1 diagnostic Sharpe")
    if tail_capture_rate is not None and tail_capture_rate < 0.35:
        warnings.append(
            f"T1TailCapture={tail_capture_rate:.4f} < 0.35 - low T+1 diagnostic tail capture"
        )
    if weekly_tail_capture_rate is not None and weekly_tail_capture_rate < 0.30:
        warnings.append(
            f"WeeklyTailCapture={weekly_tail_capture_rate:.4f} < 0.30 - low extreme-week tail capture"
        )
    if weekly_magnitude_ratio is not None and weekly_magnitude_ratio < 0.05:
        warnings.append(
            f"WeeklyMagnitudeRatio={weekly_magnitude_ratio:.4f} < 0.05 - near-zero median scale"
        )
    if weekly_magnitude_ratio is not None and (
        weekly_magnitude_ratio < 0.15 or weekly_magnitude_ratio > 1.80
    ):
        warnings.append(
            f"WeeklyMagnitudeRatio={weekly_magnitude_ratio:.4f} outside typical band [0.15, 1.80]"
        )
    if mae_vs_naive_zero is not None and mae_vs_naive_zero > 1.25:
        warnings.append(
            f"MAEvsNaiveZero={mae_vs_naive_zero:.4f} > 1.25 - worse than warning baseline"
        )
    if weekly_mae_vs_naive_zero is not None and weekly_mae_vs_naive_zero > 1.05:
        warnings.append(
            f"WeeklyMAEvsNaiveZero={weekly_mae_vs_naive_zero:.4f} > 1.05 - slightly above zero-baseline MAE"
        )
    if weekly_median_bound_applied_rate is not None and weekly_median_bound_applied_rate > 0.30:
        warnings.append(
            f"WeeklyMedianBoundRate={weekly_median_bound_applied_rate:.2%} > 30% - significant prediction capping"
        )
    if weekly_raw_magnitude_ratio is not None and weekly_raw_magnitude_ratio > 1.8:
        warnings.append(
            f"WeeklyRawMagnitudeRatio={weekly_raw_magnitude_ratio:.2f} > 1.8 - raw model over-predicting scale"
        )
    if weekly_sharpe_ratio is not None and weekly_sharpe_ratio < 0.0:
        warnings.append(
            f"WeeklySharpe={weekly_sharpe_ratio:.4f} < 0.00 - negative sample weekly risk-adjusted return"
        )
    if weekly_crps_skill is not None and weekly_crps_skill < 0.0:
        warnings.append(
            f"WeeklyCRPSSkill={weekly_crps_skill:.4f} < 0.00 - probabilistic density lags naive empirical"
        )
    if weekly_cc_p is not None and weekly_cc_p < 0.05:
        warnings.append(
            f"WeeklyChristoffersenCC_p={weekly_cc_p:.4f} < 0.05 - conditional interval coverage drift"
        )
    if weekly_mz_beta is not None and (weekly_mz_beta < 0.0 or weekly_mz_beta > 3.5):
        warnings.append(
            f"WeeklyMZBeta={weekly_mz_beta:.3f} outside [0.0, 3.5] - amplitude/sign calibration distortion"
        )
    if weekly_pt_p is not None and weekly_pt_p > 0.25:
        warnings.append(
            f"WeeklyPT_p={weekly_pt_p:.4f} > 0.25 - Pesaran-Timmermann directional timing insignificant"
        )
    if weekly_balanced_da is not None and weekly_balanced_da < 0.48:
        warnings.append(
            f"WeeklyBalancedDA={weekly_balanced_da:.4f} < 0.48 - asymmetric regime recall"
        )
    if weekly_cw_p is not None and weekly_cw_p > 0.20:
        warnings.append(
            f"WeeklyCW_p={weekly_cw_p:.4f} > 0.20 - Clark-West nested MSPE test inconclusive"
        )
    if weekly_delta_cer_bps is not None and weekly_delta_cer_bps < 0.0:
        warnings.append(
            f"WeeklyDeltaCER={weekly_delta_cer_bps:.1f}bps < 0 - negative certainty-equivalent utility"
        )
    if weekly_dsr is not None and weekly_dsr < 0.25:
        warnings.append(
            f"WeeklyDSR={weekly_dsr:.4f} < 0.25 - low Deflated Sharpe multiple-testing confidence"
        )
    if cscv_pbo is not None and cscv_pbo > 0.50:
        warnings.append(
            f"CSCV_PBO={cscv_pbo:.4f} > 0.50 - elevated probability of backtest overfitting"
        )
    if weekly_non_overlapping_n is not None and weekly_non_overlapping_n >= 20:
        if weekly_non_overlapping_sharpe is not None and weekly_non_overlapping_sharpe < -0.75:
            warnings.append(
                f"WeeklyNonOverlapSharpe={weekly_non_overlapping_sharpe:.4f} < -0.75 "
                f"(n={weekly_non_overlapping_n}) - weak independent-week utility"
            )
        if weekly_non_overlapping_da is not None and weekly_non_overlapping_da < 0.45:
            warnings.append(
                f"WeeklyNonOverlapDA={weekly_non_overlapping_da:.4f} < 0.45 "
                f"(n={weekly_non_overlapping_n}) - weak independent-week direction"
            )
    if (
        weekly_pred_positive_rate is not None
        and weekly_actual_positive_rate is not None
        and abs(weekly_pred_positive_rate - weekly_actual_positive_rate) > 0.20
    ):
        warnings.append(
            f"WeeklySignBiasGap={weekly_pred_positive_rate - weekly_actual_positive_rate:+.4f} "
            f"(pred={weekly_pred_positive_rate:.2%}, actual={weekly_actual_positive_rate:.2%}) "
            "- directional drift bias"
        )
    if weekly_two_half_ic_consistent is not None and weekly_two_half_ic_consistent < 0.5:
        warnings.append(
            "WeeklyTwoHalfICSignBreak - chronological halves disagree in Spearman IC sign"
        )
    if weekly_multi_offset_min_sharpe_4bp is not None and weekly_multi_offset_min_sharpe_4bp <= -0.25:
        warnings.append(
            f"WeeklyMinOffsetSharpe4bp={weekly_multi_offset_min_sharpe_4bp:.3f} <= -0.25 "
            "- weak worst-offset post-cost utility"
        )
    if weekly_batch_hinge_flagged is not None and weekly_batch_hinge_flagged >= 0.5:
        warnings.append(
            "WeeklyBatchHingeLeakageScreen flagged - verify causal window independence"
        )
    return warnings


def evaluate_quality_gate_metric_warnings(
    metrics: Mapping[str, Any],
) -> List[str]:
    """Evaluate non-blocking diagnostics from serialized TFT metrics."""
    vr = _metric_float(metrics, "variance_ratio", 1.0)
    weekly_sharpe = _metric_float(metrics, "weekly_sharpe_ratio_hac")
    if weekly_sharpe is None:
        weekly_sharpe = _metric_float(metrics, "weekly_sharpe_ratio")
    crps_or_pinball = _metric_float(metrics, "weekly_crps_skill")
    if crps_or_pinball is None:
        crps_or_pinball = _metric_float(metrics, "weekly_pinball_skill_vs_empirical")
    weekly_non_overlap_sharpe = _metric_float(metrics, "weekly_non_overlapping_sharpe")
    if weekly_non_overlap_sharpe is None:
        weekly_non_overlap_sharpe = _metric_float(metrics, "weekly_sharpe_ratio_non_overlapping")
    weekly_non_overlap_n_f = _metric_float(metrics, "weekly_non_overlapping_n")
    return evaluate_quality_gate_warnings(
        vr=1.0 if vr is None else vr,
        mae_vs_naive_zero=_metric_float(metrics, "mae_vs_naive_zero"),
        weekly_mae_vs_naive_zero=_metric_float(metrics, "weekly_mae_vs_naive_zero"),
        weekly_median_bound_applied_rate=_metric_float(
            metrics, "weekly_median_bound_applied_rate"
        ),
        weekly_raw_magnitude_ratio=_metric_float(metrics, "weekly_raw_magnitude_ratio"),
        weekly_sharpe_ratio=weekly_sharpe,
        sharpe_ratio=_metric_float(metrics, "sharpe_ratio"),
        tail_capture_rate=_metric_float(metrics, "tail_capture_rate"),
        weekly_tail_capture_rate=_metric_float(metrics, "weekly_tail_capture_rate"),
        weekly_magnitude_ratio=_metric_float(metrics, "weekly_magnitude_ratio"),
        weekly_crps_skill=crps_or_pinball,
        weekly_cc_p=_metric_float(metrics, "weekly_cc_p"),
        weekly_mz_beta=_metric_float(metrics, "weekly_mz_beta"),
        weekly_pt_p=_metric_float(metrics, "weekly_pt_p"),
        weekly_cw_p=_metric_float(metrics, "weekly_cw_p"),
        weekly_balanced_da=_metric_float(metrics, "weekly_balanced_da"),
        weekly_delta_cer_bps=_metric_float(metrics, "weekly_delta_cer_bps"),
        weekly_dsr=_metric_float(metrics, "weekly_dsr"),
        cscv_pbo=_metric_float(metrics, "cscv_pbo"),
        weekly_non_overlapping_sharpe=weekly_non_overlap_sharpe,
        weekly_non_overlapping_da=_metric_float(metrics, "weekly_non_overlapping_da"),
        weekly_non_overlapping_n=(
            int(weekly_non_overlap_n_f) if weekly_non_overlap_n_f is not None else None
        ),
        weekly_pred_positive_rate=_metric_float(metrics, "weekly_pred_positive_rate"),
        weekly_actual_positive_rate=_metric_float(metrics, "weekly_actual_positive_rate"),
        weekly_two_half_ic_consistent=_metric_float(metrics, "weekly_two_half_ic_consistent"),
        weekly_multi_offset_min_sharpe_4bp=_metric_float(metrics, "weekly_multi_offset_min_sharpe_4bp"),
        weekly_batch_hinge_flagged=_metric_float(metrics, "weekly_batch_hinge_flagged"),
    )


def evaluate_long_term_quality_gate(
    validation: Mapping[str, Any],
    horizon_key: str,
) -> QualityGateReport:
    """Evaluate a 20D/60D/120D long-term horizon against 3-tier scientific standards.

    Controls numeric price-target promotion (``target_band`` vs. ``regime_only``):
      - Tier 1 (Structural): minimum OOS samples, quantile monotonicity, PI80 bounds.
      - Tier 2 (Probabilistic + Anti-Benchmaxxing): MAE <= 1.05, MagRatio in [0.08, 2.50],
        and CRPS Skill >= -0.04 when populated.
      - Tier 3 (Economic / Timing Edge): positive risk-adjusted utility
        (``sharpe_ratio >= 0.05`` or ``delta_cer_bps > 0``) OR combined proper-score &
        directional timing skill (``crps_skill >= 0.01`` and ``directional_accuracy >= 0.51``).
    """
    reasons: list[str] = []
    warnings: list[str] = []

    n_samples_val = _metric_float(validation, "n_samples")
    if n_samples_val is None:
        n_samples_val = _metric_float(validation, "n_purged_oos_samples")
    n_samples = int(n_samples_val or 0)
    da = _metric_float(validation, "directional_accuracy")
    mae_ratio = _metric_float(validation, "mae_vs_naive_zero")
    pi80_cov = _metric_float(validation, "pi80_coverage")
    sharpe = _metric_float(validation, "sharpe_ratio")
    sized_sharpe = _metric_float(validation, "sized_sharpe_ratio")
    mag_ratio = _metric_float(validation, "magnitude_ratio")
    q_cross = _metric_float(validation, "quantile_crossing_rate")
    crps_skill = _metric_float(validation, "crps_skill")
    winkler_skill = _metric_float(validation, "winkler_skill")
    cc_p = _metric_float(validation, "cc_p_value")
    mz_beta = _metric_float(validation, "mz_beta")
    pt_p = _metric_float(validation, "pt_p_value")
    cw_p = _metric_float(validation, "cw_p_value")
    delta_cer_bps = _metric_float(validation, "delta_cer_bps")
    dsr = _metric_float(validation, "dsr")
    ccc = _metric_float(validation, "ccc")
    high_conviction_da = _metric_float(validation, "high_conviction_da")
    real_hit_40 = _metric_float(validation, "real_hit_40")
    big_real_hit_40 = _metric_float(validation, "big_real_hit_40")
    tiny_false_hit_rate = _metric_float(validation, "tiny_false_hit_rate")
    r2_zero = _metric_float(validation, "r2_zero")
    scenario_rh40 = _metric_float(validation, "scenario_rh40")
    scenario_profit_factor = _metric_float(validation, "scenario_profit_factor")
    brier_score = _metric_float(validation, "brier_score")
    brier_prior = _metric_float(validation, "brier_score_prior_baseline")
    pearson_r = _metric_float(validation, "pearson_r")
    disp_ratio = _metric_float(validation, "dispersion_ratio")
    dv_cap_share = _metric_float(validation, "dv_capture_share")
    dv_tiny_share = _metric_float(validation, "dv_tiny_illusion_share")
    dv_over_share = _metric_float(validation, "dv_overshoot_share")
    auc_cap = _metric_float(validation, "auc_cap")
    fz0_loss_05 = _metric_float(validation, "fz0_loss_05")
    mo_net_sr_4bp = _metric_float(validation, "multi_offset_net_sharpe_4bp")
    mo_net_sr_8bp = _metric_float(validation, "multi_offset_net_sharpe_8bp")
    mo_min_sr_4bp = _metric_float(validation, "multi_offset_min_sharpe_4bp")
    mo_cer_bps_4bp = _metric_float(validation, "multi_offset_cer_bps_4bp")
    raw_two_half_lt = validation.get("two_half_ic_consistent")
    two_half_lt: Optional[bool] = raw_two_half_lt if isinstance(raw_two_half_lt, bool) else None
    raw_fp_lt = validation.get("four_pillar_passed")
    four_pillar_lt: Optional[bool] = raw_fp_lt if isinstance(raw_fp_lt, bool) else None
    raw_hinge_lt = validation.get("batch_hinge_flagged")
    batch_hinge_lt: Optional[bool] = raw_hinge_lt if isinstance(raw_hinge_lt, bool) else None
    raw_regime = validation.get("shrinkage_regime")
    resolved_regime: Optional[str] = (
        str(raw_regime) if isinstance(raw_regime, str) and raw_regime else None
    )
    if resolved_regime is None and pearson_r is not None and mz_beta is not None:
        eff_disp = disp_ratio if disp_ratio is not None else mag_ratio
        if eff_disp is not None:
            resolved_regime = classify_shrinkage_regime(
                pearson_r, eff_disp, mz_beta, dv_over_share or 0.0
            )

    # Tier 1: Structural Invariants (unified canonical PI80 [0.65, 0.93])
    structural_ok = True
    if n_samples < 20:
        reasons.append(f"LT[{horizon_key}] n_samples={n_samples} < 20")
        structural_ok = False
    if q_cross is not None and q_cross > 0.001:
        reasons.append(f"LT[{horizon_key}] QuantileCrossing={q_cross:.4f} > 0.001")
        structural_ok = False
    if pi80_cov is None or pi80_cov < LT_PI80_LOW or pi80_cov > LT_PI80_HIGH:
        reasons.append(
            f"LT[{horizon_key}] PI80={pi80_cov} outside [{LT_PI80_LOW:.2f}, {LT_PI80_HIGH:.2f}]"
        )
        structural_ok = False
    if da is None:
        reasons.append(f"LT[{horizon_key}] Missing directional_accuracy")
        structural_ok = False
    if mae_ratio is None:
        reasons.append(f"LT[{horizon_key}] Missing mae_vs_naive_zero")
        structural_ok = False
    if batch_hinge_lt is True:
        warnings.append(
            f"LT[{horizon_key}] BatchHingeLeakageScreen flagged - inspect batch independence"
        )

    # Tier 2: Probabilistic Calibration & Theorem-1 Excess-Shrinkage Guard
    prob_ok = True
    if mae_ratio is not None and mae_ratio > 1.05:
        reasons.append(f"LT[{horizon_key}] MAEvsNaiveZero={mae_ratio:.4f} > 1.05")
        prob_ok = False
    if mag_ratio is not None and mag_ratio < 0.02:
        reasons.append(
            f"LT[{horizon_key}] ZeroCollapse MagnitudeRatio={mag_ratio:.4f} < 0.02"
        )
        prob_ok = False
    elif mag_ratio is not None and mag_ratio > 2.50:
        reasons.append(f"LT[{horizon_key}] MagnitudeExplosion={mag_ratio:.4f} > 2.50")
        prob_ok = False
    if (
        resolved_regime == "EXCESS_SHRINKAGE"
        and ((mz_beta is not None and mz_beta > 3.5) or (mag_ratio is not None and mag_ratio < 0.08))
        and (dv_tiny_share is None or dv_tiny_share > 0.85)
    ):
        reasons.append(
            f"LT[{horizon_key}] TinyBenchmaxxing ExcessShrinkage "
            f"MZBeta={mz_beta}, MagRatio={mag_ratio}, DVTinyShare={dv_tiny_share}"
        )
        prob_ok = False
    elif resolved_regime == "RATIONAL_BAYES":
        warnings.append(
            f"LT[{horizon_key}] Theorem1RationalBayesShrinkage "
            f"TinyFalseHit={tiny_false_hit_rate}, RealHit40={real_hit_40}, "
            f"MZBeta={mz_beta}, r={pearson_r} - Bayes-optimal unconditional shrinkage"
        )
    if dv_over_share is not None and dv_over_share > 0.35:
        reasons.append(
            f"LT[{horizon_key}] OverDispersion DVOvershootShare={dv_over_share:.3f} > 0.35"
        )
        prob_ok = False
    if crps_skill is not None and crps_skill < -0.04:
        reasons.append(f"LT[{horizon_key}] CRPSSkill={crps_skill:.4f} < -0.04")
        prob_ok = False

    # Tier 3: Genuine Economic or Timing Edge (prefer post-cost multi-offset vol_clipped Sharpe/CER)
    if mo_net_sr_4bp is not None:
        eff_sharpe = mo_net_sr_4bp
        eff_cer = mo_cer_bps_4bp
    elif sized_sharpe is not None:
        eff_sharpe = sized_sharpe
        eff_cer = delta_cer_bps
    else:
        eff_sharpe = sharpe
        eff_cer = delta_cer_bps
    has_utility_edge = (
        (eff_sharpe is not None and eff_sharpe >= 0.05)
        or (mo_net_sr_4bp is None and sharpe is not None and sharpe >= 0.05)
        or (eff_cer is not None and eff_cer > 0.0)
    )
    has_prob_dir_edge = (
        crps_skill is not None and crps_skill >= 0.01 and da is not None and da >= 0.51
    )
    econ_ok = bool(has_utility_edge or has_prob_dir_edge)
    if not econ_ok:
        reasons.append(
            f"LT[{horizon_key}] Insufficient economic/probabilistic edge "
            f"(Sharpe={eff_sharpe}, NetSR4bp={mo_net_sr_4bp}, dCER={eff_cer}, "
            f"CRPS_Skill={crps_skill}, DA={da})"
        )
    if two_half_lt is False:
        warnings.append(
            f"LT[{horizon_key}] TwoHalfICSignBreak - chronological halves disagree in Spearman IC sign"
        )
    if mo_min_sr_4bp is not None and mo_min_sr_4bp <= -0.25:
        warnings.append(
            f"LT[{horizon_key}] MinOffsetSharpe4bp={mo_min_sr_4bp:.3f} <= -0.25"
        )

    # Non-blocking scientific diagnostics
    if cc_p is not None and cc_p < 0.05:
        warnings.append(f"LT[{horizon_key}] ChristoffersenCC_p={cc_p:.4f} < 0.05")
    if mz_beta is not None and (mz_beta < 0.0 or mz_beta > 3.5):
        warnings.append(f"LT[{horizon_key}] MZBeta={mz_beta:.3f} outside [0.0, 3.5]")
    if pt_p is not None and pt_p > 0.20:
        warnings.append(f"LT[{horizon_key}] PesaranTimmermann_p={pt_p:.4f} > 0.20")
    if cw_p is not None and cw_p > 0.20:
        warnings.append(f"LT[{horizon_key}] ClarkWest_p={cw_p:.4f} > 0.20")
    if dsr is not None and dsr < 0.20:
        warnings.append(f"LT[{horizon_key}] DSR={dsr:.4f} < 0.20")
    if mag_ratio is not None and 0.08 <= mag_ratio < 0.20:
        warnings.append(
            f"LT[{horizon_key}] MagnitudeRatio={mag_ratio:.3f} < 0.20 - shrinkage/benchmaxxing risk"
        )
    if ccc is not None and ccc <= 0.0:
        warnings.append(
            f"LT[{horizon_key}] CCC={ccc:.4f} <= 0 - weak joint direction-magnitude concordance"
        )
    if tiny_false_hit_rate is not None and tiny_false_hit_rate > 0.45:
        warnings.append(
            f"LT[{horizon_key}] TinyFalseHit={tiny_false_hit_rate:.2%} > 45% - attenuated point medians on big moves"
        )
    if real_hit_40 is not None and real_hit_40 < 0.15:
        warnings.append(
            f"LT[{horizon_key}] RealHit40={real_hit_40:.2%} < 15% - low point-median magnitude capture"
        )
    if brier_score is not None and brier_prior is not None and brier_score > brier_prior + 0.005:
        warnings.append(
            f"LT[{horizon_key}] Brier={brier_score:.4f} > Prior={brier_prior:.4f} "
            "- 3-class probabilities lag class prior"
        )

    q_score = _compute_quality_score(
        crps_skill=crps_skill,
        winkler_skill=winkler_skill,
        pi80_coverage=pi80_cov,
        cc_p=cc_p,
        sharpe_hac=eff_sharpe,
        delta_cer_bps=delta_cer_bps,
        da=da,
        mag_ratio=mag_ratio,
        n_blocking=len(reasons),
        ccc=ccc,
        real_hit_40=real_hit_40,
    )

    return QualityGateReport(
        passed=len(reasons) == 0,
        horizon=horizon_key,
        tier_status={
            "structural": "PASS" if structural_ok else "FAIL",
            "probabilistic": "PASS" if prob_ok else "FAIL",
            "econometric_utility": "PASS" if econ_ok else "FAIL",
        },
        blocking_reasons=reasons,
        warnings=warnings,
        diagnostics={
            "crps_skill": crps_skill,
            "winkler_skill": winkler_skill,
            "cc_p_value": cc_p,
            "mz_beta": mz_beta,
            "pt_p_value": pt_p,
            "cw_p_value": cw_p,
            "delta_cer_bps": delta_cer_bps,
            "dsr": dsr,
            "ccc": ccc,
            "high_conviction_da": high_conviction_da,
            "real_hit_40": real_hit_40,
            "big_real_hit_40": big_real_hit_40,
            "tiny_false_hit_rate": tiny_false_hit_rate,
            "r2_zero": r2_zero,
            "scenario_rh40": scenario_rh40,
            "scenario_profit_factor": scenario_profit_factor,
            "dv_capture_share": dv_cap_share,
            "dv_tiny_illusion_share": dv_tiny_share,
            "dv_overshoot_share": dv_over_share,
            "auc_cap": auc_cap,
            "fz0_loss_05": fz0_loss_05,
            "shrinkage_regime": resolved_regime,
            "multi_offset_net_sharpe_4bp": mo_net_sr_4bp,
            "multi_offset_net_sharpe_8bp": mo_net_sr_8bp,
            "multi_offset_min_sharpe_4bp": mo_min_sr_4bp,
            "two_half_ic_consistent": two_half_lt,
            "four_pillar_passed": four_pillar_lt,
            "batch_hinge_flagged": batch_hinge_lt,
            "pi80_low": LT_PI80_LOW,
            "pi80_high": LT_PI80_HIGH,
        },
        quality_score=q_score,
    )
