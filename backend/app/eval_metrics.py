"""Shared econometric, probabilistic, and anti-overfitting evaluation metrics.

Pure ``numpy`` + ``scipy.stats`` + ``anti-tiny-eval>=1.1.3`` hub shared across
TFT-ASRO weekly checks, Quality Gate v2/v3, and the Long-Term (20D/60D/120D)
Outlook backtester.
"""

from __future__ import annotations

import math
from typing import Iterable, Literal, Optional

import numpy as np
from anti_tiny_eval import (
    ForecastBundle,
    ProtocolConfig,
    ProtocolResult,
    balanced_directional_accuracy as _ate_balanced_directional_accuracy,
    binary_brier_and_logloss,
    black_box_batch_hinge_test,
    capture_profile_curve,
    certainty_equivalent_return_bps as _ate_certainty_equivalent_return_bps,
    christoffersen_cc_test as _ate_christoffersen_cc_test,
    clark_west_hac_test as _ate_clark_west_hac_test,
    cross_window_perturbation_test,
    crps_from_quantiles as _ate_crps_from_quantiles,
    crps_skill as _ate_crps_skill,
    cscv_pbo as _ate_cscv_pbo,
    deflated_sharpe_ratio as _ate_deflated_sharpe_ratio,
    dv_decomposition_hac_test,
    dv_decomposition_metrics as _ate_dv_decomposition_metrics,
    evaluate_four_pillar_protocol,
    fz0_loss as _ate_fz0_loss,
    hurdle_two_pillar_score,
    lins_concordance_correlation as _ate_lins_concordance_correlation,
    mincer_zarnowitz_diagnostics as _ate_mincer_zarnowitz_diagnostics,
    multi_offset_strategy_metrics,
    newey_west_variance as _ate_newey_west_variance,
    non_monotonic_future_corruption_test,
    pesaran_timmermann_test as _ate_pesaran_timmermann_test,
    pointwise_decomposition,
    two_half_ic_consistency,
    winkler_interval_score as _ate_winkler_interval_score,
    winkler_skill as _ate_winkler_skill,
)
from anti_tiny_eval.dv_decomposition import (
    _classify_shrinkage_regime as _ate_classify_shrinkage_regime,
)
from scipy import stats

__all__ = [
    "ForecastBundle",
    "ProtocolConfig",
    "ProtocolResult",
    "balanced_directional_accuracy",
    "binary_brier_and_logloss",
    "black_box_batch_hinge_test",
    "capture_profile_curve",
    "certainty_equivalent_return_bps",
    "christoffersen_cc_test",
    "clark_west_hac_test",
    "classify_shrinkage_regime",
    "cross_window_perturbation_test",
    "crps_from_quantiles",
    "crps_skill",
    "cscv_pbo",
    "deflated_sharpe_ratio",
    "dv_decomposition_hac_test",
    "dv_decomposition_metrics",
    "evaluate_four_pillar_protocol",
    "fz0_loss",
    "high_conviction_directional_accuracy",
    "hurdle_two_pillar_score",
    "lins_concordance_correlation",
    "magnitude_aware_hit_metrics",
    "mincer_zarnowitz_diagnostics",
    "multi_offset_strategy_metrics",
    "newey_west_variance",
    "non_monotonic_future_corruption_test",
    "pesaran_timmermann_test",
    "pointwise_decomposition",
    "scenario_active_metrics",
    "two_half_ic_consistency",
    "var_es_from_quantiles",
    "vol_sized_portfolio_returns",
    "winkler_interval_score",
    "winkler_skill",
]


def _cauchy_combination_p(p_values: Iterable[float]) -> float:
    """Liu & Xie (2020) Cauchy Combination Test for dependent p-values."""
    clean = [
        min(max(float(p), 1e-12), 1.0 - 1e-12)
        for p in p_values
        if math.isfinite(float(p))
    ]
    if not clean:
        return 1.0
    if len(clean) == 1:
        return float(clean[0])
    t_cct = float(np.mean([math.tan((0.5 - p) * math.pi) for p in clean]))
    return float(min(max(0.5 - math.atan(t_cct) / math.pi, 0.0), 1.0))


def newey_west_variance(x: np.ndarray, nlags: int = 1) -> float:
    """Bartlett-kernel HAC long-run variance estimator floored at 1e-12."""
    return float(_ate_newey_west_variance(x, nlags=nlags))


def crps_from_quantiles(
    y: np.ndarray,
    q_mat: np.ndarray,
    quantiles: Iterable[float] = (0.10, 0.25, 0.50, 0.75, 0.90),
    *,
    quadrature: Literal["equal", "trapezoidal"] = "trapezoidal",
) -> float:
    """Proper CRPS approximation via ``2 * weighted mean`` pinball loss across quantile levels."""
    return float(_ate_crps_from_quantiles(y, q_mat, quantiles=quantiles, quadrature=quadrature))


def crps_skill(
    y: np.ndarray,
    q_mat: np.ndarray,
    q_ref: np.ndarray,
    quantiles: Iterable[float] = (0.10, 0.25, 0.50, 0.75, 0.90),
    *,
    quadrature: Literal["equal", "trapezoidal"] = "trapezoidal",
) -> float:
    """CRPS skill score vs. reference density (``1 - CRPS / CRPS_ref``)."""
    return float(_ate_crps_skill(y, q_mat, q_ref, quantiles=quantiles, quadrature=quadrature))


def winkler_interval_score(
    y: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.20,
) -> float:
    """Proper central ``(1 - alpha)`` Winkler interval score (lower is sharper/better)."""
    return float(_ate_winkler_interval_score(y, lower, upper, alpha=alpha))


def winkler_skill(
    y: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    ref_lower: np.ndarray,
    ref_upper: np.ndarray,
    alpha: float = 0.20,
) -> float:
    """Winkler interval skill vs. reference envelope (``1 - Winkler / Winkler_ref``)."""
    return float(_ate_winkler_skill(y, lower, upper, ref_lower, ref_upper, alpha=alpha))


def christoffersen_cc_test(
    hits: np.ndarray,
    alpha: float = 0.20,
    *,
    step: int = 1,
    combination: Literal["cct", "bonferroni", "mean_lr"] = "cct",
) -> tuple[float, float]:
    """Christoffersen (1998) joint unconditional coverage & independence LR_cc test.

    Delegates to ``anti_tiny_eval.christoffersen_cc_test`` with ``combination="cct"``
    (Cauchy Combination Test) as default under overlapping multi-step horizons.
    """
    return _ate_christoffersen_cc_test(hits, alpha=alpha, step=step, combination=combination)


def clark_west_hac_test(
    y: np.ndarray,
    yhat_model: np.ndarray,
    yhat_bench: np.ndarray,
    nlags: int = 1,
) -> tuple[float, float]:
    """Clark-West (2007) HAC-adjusted MSPE test vs. nested benchmark."""
    return _ate_clark_west_hac_test(y, yhat_model, yhat_bench, nlags=nlags)


def pesaran_timmermann_test(
    y: np.ndarray,
    yhat: np.ndarray,
    *,
    step: int = 1,
) -> tuple[float, float]:
    """Pesaran-Timmermann (1992) directional timing test with multi-offset CCT for ``step > 1``."""
    h = max(1, int(step))
    if h <= 1:
        return _ate_pesaran_timmermann_test(y, yhat)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    yh_arr = np.asarray(yhat, dtype=np.float64).reshape(-1)
    stats_list: list[float] = []
    p_list: list[float] = []
    for offset in range(h):
        ys = y_arr[offset::h]
        ps = yh_arr[offset::h]
        finite = np.isfinite(ys) & np.isfinite(ps)
        if int(np.sum(finite)) < 10:
            continue
        st, pv = _ate_pesaran_timmermann_test(ys[finite], ps[finite])
        if math.isfinite(st) and math.isfinite(pv):
            stats_list.append(float(st))
            p_list.append(float(pv))
    if not p_list:
        return 0.0, 1.0
    return float(np.mean(stats_list)), _cauchy_combination_p(p_list)


def mincer_zarnowitz_diagnostics(y: np.ndarray, yhat: np.ndarray) -> tuple[float, float, float]:
    """OLS ``y = alpha + beta * yhat + eps`` returning ``(alpha, beta, r2)``."""
    res = _ate_mincer_zarnowitz_diagnostics(y, yhat)
    return float(res["alpha"]), float(res["beta"]), float(res["r2"])


def balanced_directional_accuracy(y: np.ndarray, yhat: np.ndarray) -> float:
    """Average of positive-regime recall and non-positive-regime recall."""
    return float(_ate_balanced_directional_accuracy(y, yhat))


def vol_sized_portfolio_returns(
    y: np.ndarray,
    yhat: np.ndarray,
    scale: np.ndarray,
    cost_bps: float = 10.0,
) -> np.ndarray:
    """Continuous vol-scaled strategy returns net of proportional turnover costs."""
    y_arr = np.asarray(y, dtype=np.float64)
    yh_arr = np.asarray(yhat, dtype=np.float64)
    sc_arr = np.maximum(np.asarray(scale, dtype=np.float64), 1e-4)
    if len(y_arr) == 0:
        return np.empty(0, dtype=np.float64)
    w = np.clip(yh_arr / sc_arr, -1.0, 1.0)
    dw = np.abs(np.diff(w, prepend=0.0))
    cost = (float(cost_bps) / 10000.0) * dw
    return w * y_arr - cost


def certainty_equivalent_return_bps(
    port_returns: np.ndarray,
    annualisation: float,
    nlags: int = 1,
    gamma: float = 3.0,
    *,
    step: int = 1,
) -> float:
    """Annualized Certainty Equivalent Return in bps (``E[r] - 0.5 * gamma * Var``).

    When ``step > 1``, evaluates across all non-overlapping schedules
    ``port_returns[offset::step]`` (having >= 2 finite observations) and returns
    their mean to match ``multi_offset_strategy_metrics`` without overlap bias.
    """
    _ = nlags
    pr = np.asarray(port_returns, dtype=np.float64).reshape(-1)
    h = max(1, int(step))
    if h > 1:
        offset_cers: list[float] = []
        for offset in range(h):
            sub = pr[offset::h]
            sub = sub[np.isfinite(sub)]
            if len(sub) >= 2:
                offset_cers.append(
                    float(
                        _ate_certainty_equivalent_return_bps(
                            sub, annualisation=float(annualisation), gamma=float(gamma)
                        )
                    )
                )
        if offset_cers:
            return float(np.mean(offset_cers))
    return float(
        _ate_certainty_equivalent_return_bps(
            pr, annualisation=float(annualisation), gamma=float(gamma)
        )
    )


def deflated_sharpe_ratio(
    sr_obs: float,
    returns: np.ndarray,
    n_trials: int,
    annualisation: float,
    effective_n: int,
) -> float:
    """Bailey & López de Prado (2014) Deflated Sharpe Ratio accounting for skew/kurtosis/trials."""
    return float(
        _ate_deflated_sharpe_ratio(
            sr_obs=sr_obs,
            returns=returns,
            n_trials=n_trials,
            annualisation=annualisation,
            effective_n=effective_n,
        )
    )


def cscv_pbo(returns_matrix: np.ndarray, n_blocks: int = 8) -> float:
    """Combinatorially Symmetric Cross-Validation Probability of Backtest Overfitting."""
    return float(_ate_cscv_pbo(returns_matrix, n_blocks=n_blocks))


def lins_concordance_correlation(y: np.ndarray, pred: np.ndarray) -> float:
    """Lin's Concordance Correlation Coefficient penalizing variance shrinkage & bias."""
    return float(_ate_lins_concordance_correlation(y, pred))


def high_conviction_directional_accuracy(
    y: np.ndarray,
    pred: np.ndarray,
    top_quantile: float = 0.40,
) -> float:
    """Directional accuracy over top ``top_quantile`` non-zero prediction magnitudes."""
    y_arr = np.asarray(y, dtype=np.float64)
    p_arr = np.asarray(pred, dtype=np.float64)
    mask = np.isfinite(y_arr) & np.isfinite(p_arr)
    if int(np.sum(mask)) < 3:
        return 0.5
    yf = y_arr[mask]
    pf = p_arr[mask]
    abs_p = np.abs(pf)
    q = float(np.clip(top_quantile, 0.05, 1.0))
    thr = float(np.quantile(abs_p, 1.0 - q))
    top_mask = abs_p >= max(thr, 1e-9)
    if int(np.sum(top_mask)) < 5:
        return float(np.mean(np.sign(yf) == np.sign(pf)))
    return float(np.mean(np.sign(yf[top_mask]) == np.sign(pf[top_mask])))


_HORIZON_MAGNITUDE_BOUNDS: dict[str, tuple[float, float]] = {
    "20D": (1.5, 4.0),
    "60D": (2.5, 7.0),
    "120D": (4.0, 10.0),
}


def magnitude_aware_hit_metrics(
    y_log: np.ndarray,
    pred_log: np.ndarray,
    horizon_key: str,
) -> dict[str, float]:
    """Compute magnitude-aware hit rates and tiny-prediction benchmaxxing rate in simple-% space."""
    y_arr = np.asarray(y_log, dtype=np.float64)
    p_arr = np.asarray(pred_log, dtype=np.float64)
    mask = np.isfinite(y_arr) & np.isfinite(p_arr)
    if int(np.sum(mask)) < 3:
        return {
            "real_hit_40": 0.0,
            "big_real_hit_40": 0.0,
            "tiny_false_hit_rate": 0.0,
            "r2_zero": 0.0,
        }

    y_pct = (np.exp(np.clip(y_arr[mask], -2.0, 2.0)) - 1.0) * 100.0
    p_pct = (np.exp(np.clip(p_arr[mask], -2.0, 2.0)) - 1.0) * 100.0
    abs_y = np.abs(y_pct)
    abs_p = np.abs(p_pct)
    same_sign = np.sign(y_pct) == np.sign(p_pct)
    min_floor, big_thr = _HORIZON_MAGNITUDE_BOUNDS.get(horizon_key, (2.5, 7.0))

    meaningful = abs_y >= min_floor
    if np.any(meaningful):
        rh40 = float(
            np.mean(
                same_sign[meaningful]
                & (abs_p[meaningful] >= 0.40 * abs_y[meaningful])
                & (abs_p[meaningful] <= 2.00 * abs_y[meaningful])
            )
        )
    else:
        rh40 = float(np.mean(np.abs(p_pct - y_pct) <= min_floor))

    big_mask = abs_y >= big_thr
    if np.any(big_mask):
        big_rh40 = float(
            np.mean(
                same_sign[big_mask]
                & (abs_p[big_mask] >= 0.40 * abs_y[big_mask])
                & (abs_p[big_mask] <= 2.00 * abs_y[big_mask])
            )
        )
        tiny_false = float(
            np.mean(same_sign[big_mask] & (abs_p[big_mask] < 0.25 * abs_y[big_mask]))
        )
    else:
        big_rh40 = rh40
        tiny_false = 0.0

    den = float(np.sum(y_pct ** 2))
    r2_zero = float(1.0 - np.sum((y_pct - p_pct) ** 2) / den) if den > 1e-12 else 0.0
    return {
        "real_hit_40": round(rh40, 4),
        "big_real_hit_40": round(big_rh40, 4),
        "tiny_false_hit_rate": round(tiny_false, 4),
        "r2_zero": round(r2_zero, 4),
    }


def scenario_active_metrics(
    y_log: np.ndarray,
    pred_log: np.ndarray,
    q25_log: np.ndarray,
    q75_log: np.ndarray,
    consensus: np.ndarray,
    horizon_key: str,
    min_consensus: float = 0.65,
) -> dict[str, float]:
    """Evaluate Option-2 active scenario targets (0.5*(p50 + Q75/Q25)) on high-consensus calls."""
    y_arr = np.asarray(y_log, dtype=np.float64)
    p_arr = np.asarray(pred_log, dtype=np.float64)
    q25_arr = np.asarray(q25_log, dtype=np.float64)
    q75_arr = np.asarray(q75_log, dtype=np.float64)
    cons_arr = np.asarray(consensus, dtype=np.float64)
    mask = (
        np.isfinite(y_arr)
        & np.isfinite(p_arr)
        & np.isfinite(q25_arr)
        & np.isfinite(q75_arr)
        & np.isfinite(cons_arr)
    )
    if int(np.sum(mask)) < 3:
        return {
            "active_da": 0.5,
            "active_coverage": 0.0,
            "scenario_mid_rh40": 0.0,
            "scenario_profit_factor": 1.0,
            "scenario_expectancy_pct": 0.0,
        }

    act = mask & (cons_arr >= float(min_consensus))
    cov = float(np.mean(cons_arr[mask] >= float(min_consensus)))
    if int(np.sum(act)) < 5:
        return {
            "active_da": 0.5,
            "active_coverage": round(cov, 4),
            "scenario_mid_rh40": 0.0,
            "scenario_profit_factor": 1.0,
            "scenario_expectancy_pct": 0.0,
        }

    y_pct = (np.exp(np.clip(y_arr[act], -2.0, 2.0)) - 1.0) * 100.0
    p_pct = (np.exp(np.clip(p_arr[act], -2.0, 2.0)) - 1.0) * 100.0
    q25_pct = (np.exp(np.clip(q25_arr[act], -2.0, 2.0)) - 1.0) * 100.0
    q75_pct = (np.exp(np.clip(q75_arr[act], -2.0, 2.0)) - 1.0) * 100.0

    sgn = np.where(p_pct >= 0.0, 1.0, -1.0)
    scen_tgt = np.where(sgn >= 0.0, q75_pct, q25_pct)
    mid_tgt = 0.5 * (p_pct + scen_tgt)
    dir_ok = np.sign(y_pct) == sgn

    min_floor, _ = _HORIZON_MAGNITUDE_BOUNDS.get(horizon_key, (2.5, 7.0))
    mm = np.abs(y_pct) >= min_floor
    if np.any(mm):
        scen_rh40 = float(
            np.mean(
                dir_ok[mm]
                & (np.abs(mid_tgt[mm]) >= 0.40 * np.abs(y_pct[mm]))
                & (np.abs(mid_tgt[mm]) <= 2.00 * np.abs(y_pct[mm]))
            )
        )
    else:
        scen_rh40 = float(np.mean(np.abs(mid_tgt - y_pct) <= min_floor))

    signed_ret = sgn * y_pct
    wins = float(np.sum(signed_ret[signed_ret > 0.0]))
    losses = float(np.abs(np.sum(signed_ret[signed_ret < 0.0])))
    pf = float(wins / losses) if losses > 1e-6 else (2.0 if wins > 0.0 else 1.0)

    return {
        "active_da": round(float(np.mean(dir_ok)), 4),
        "active_coverage": round(cov, 4),
        "scenario_mid_rh40": round(scen_rh40, 4),
        "scenario_profit_factor": round(pf, 4),
        "scenario_expectancy_pct": round(float(np.mean(signed_ret)), 4),
    }


def dv_decomposition_metrics(
    y: np.ndarray,
    yhat: np.ndarray,
    sigma: Optional[np.ndarray] = None,
    tau: float = 1.0,
) -> dict[str, float]:
    """Exact zero-parameter 3-way Blaskowitz-Herwartz DV decomposition and AUC_cap.

    Delegates pointwise mathematics to ``anti_tiny_eval.dv_decomposition_metrics``
    while preserving CopperMind's event-count fallback: when ``sigma`` is provided
    with matching length and ``tau > 0``, filters to ``|y| / max(sigma, 1e-6) >= tau``
    only if at least 5 events qualify, otherwise falls back to all valid non-zero rows.
    """
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    p_arr = np.asarray(yhat, dtype=np.float64).reshape(-1)
    mask = np.isfinite(y_arr) & np.isfinite(p_arr) & (np.abs(y_arr) > 1e-12)
    sc_arg: Optional[np.ndarray] = None
    eff_tau = 0.0
    if sigma is not None:
        sc = np.asarray(sigma, dtype=np.float64).reshape(-1)
        if len(sc) == len(y_arr):
            sc_valid = np.isfinite(sc) & (sc > 0.0)
            evt_mask = mask & sc_valid
            if int(np.sum(evt_mask)) >= 1:
                sc_arg = sc
                if tau > 0.0:
                    tau_mask = evt_mask & ((np.abs(y_arr) / np.maximum(sc, 1e-6)) >= float(tau))
                    if int(np.sum(tau_mask)) >= 5:
                        eff_tau = float(tau)
    res = _ate_dv_decomposition_metrics(y_arr, p_arr, sigma=sc_arg, tau=eff_tau)
    ev = res["event"]
    return {
        "dv_total": float(ev["dv_total"]),
        "dv_cap": float(ev["dv_cap"]),
        "dv_tiny": float(ev["dv_tiny"]),
        "dv_over": float(ev["dv_over"]),
        "dv_capture_share": float(ev["dv_capture_share"]),
        "dv_tiny_illusion_share": float(ev["dv_tiny_illusion_share"]),
        "dv_overshoot_share": float(ev["dv_overshoot_share"]),
        "auc_cap": float(ev["auc_cap"]),
        "cmdv": float(ev["cmdv"]),
        "n_events": float(ev["n_events"]),
    }


def classify_shrinkage_regime(
    corr: float,
    dispersion_ratio: float,
    mz_beta: float,
    dv_overshoot_share: float = 0.0,
) -> str:
    """Distinguish Type I rational Bayes shrinkage from Type II excess shrinkage."""
    return _ate_classify_shrinkage_regime(corr, dispersion_ratio, mz_beta, dv_overshoot_share)


def _student_t_lower_tail_es_z(q: float, df: float = 5.5) -> float:
    """Exact standardized Student-t expected shortfall E[T | T <= t_q] (negative)."""
    q_c = float(np.clip(q, 1e-6, 0.5))
    z_q = float(stats.t.ppf(q_c, df=df))
    return float(-(stats.t.pdf(z_q, df=df) / q_c) * ((df + z_q * z_q) / (df - 1.0)))


def var_es_from_quantiles(
    q_mat: np.ndarray,
    quantiles: Iterable[float],
    alpha: float = 0.05,
    *,
    student_t_df: float = 5.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive left-tail ``(VaR_alpha, ES_alpha)`` with Student-t ``[0, q_min]`` tail extension."""
    qm = np.asarray(q_mat, dtype=np.float64)
    qs = [float(q) for q in quantiles]
    if qm.ndim != 2 or qm.shape[1] != len(qs) or len(qs) < 2:
        n = qm.shape[0] if qm.ndim >= 1 else 0
        return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
    order = np.argsort(qs)
    qs_sorted = [qs[i] for i in order]
    q_ord = np.sort(qm[:, order], axis=1)
    a = float(np.clip(alpha, 1e-4, 0.5))
    df_t = max(float(student_t_df), 2.5)

    q0 = qs_sorted[0]
    if a < q0 - 1e-12:
        q10_idx = min(range(len(qs_sorted)), key=lambda i: abs(qs_sorted[i] - 0.10))
        q50_idx = min(range(len(qs_sorted)), key=lambda i: abs(qs_sorted[i] - 0.50))
        q_ref = qs_sorted[q10_idx]
        z_ref = float(stats.t.ppf(max(min(q_ref, 0.49), 1e-4), df=df_t))
        z_a = float(stats.t.ppf(a, df=df_t))
        es_std_a = _student_t_lower_tail_es_z(a, df=df_t)
        low_hw = np.maximum(q_ord[:, q50_idx] - q_ord[:, q10_idx], 1e-5)
        if q10_idx == q50_idx and len(qs_sorted) >= 2:
            z0 = float(stats.t.ppf(max(min(qs_sorted[0], 0.99), 1e-4), df=df_t))
            z1 = float(stats.t.ppf(max(min(qs_sorted[1], 0.999), qs_sorted[0] + 1e-4), df=df_t))
            tail_scale = np.maximum((q_ord[:, 1] - q_ord[:, 0]) / max(z1 - z0, 1e-6), 1e-5)
        else:
            tail_scale = low_hw / max(abs(z_ref), 1e-6)
        var_a = q_ord[:, q50_idx] + z_a * tail_scale
        es_a = np.minimum(q_ord[:, q50_idx] + es_std_a * tail_scale, var_a)
        return var_a, es_a

    idx_hi = int(np.searchsorted(qs_sorted, a))
    if idx_hi >= len(qs_sorted):
        var_a = q_ord[:, -1].copy()
    elif abs(qs_sorted[idx_hi] - a) <= 1e-12 or idx_hi == 0:
        var_a = q_ord[:, idx_hi].copy()
    else:
        q_lo, q_hi = qs_sorted[idx_hi - 1], qs_sorted[idx_hi]
        w = (a - q_lo) / max(q_hi - q_lo, 1e-12)
        var_a = (1.0 - w) * q_ord[:, idx_hi - 1] + w * q_ord[:, idx_hi]

    # Exact Student-t tail extension on [0, q0] matched to lowest observed quantile slope
    q1 = qs_sorted[1]
    z0 = float(stats.t.ppf(max(q0, 1e-4), df=df_t))
    z1 = float(stats.t.ppf(max(min(q1, 0.99), q0 + 1e-4), df=df_t))
    es_std_q0 = _student_t_lower_tail_es_z(q0, df=df_t)
    slope_scale = np.maximum((q_ord[:, 1] - q_ord[:, 0]) / max(z1 - z0, 1e-6), 0.0)
    es_tail_q0 = np.minimum(q_ord[:, 0] + slope_scale * (es_std_q0 - z0), q_ord[:, 0])

    below_idx = [i for i, q in enumerate(qs_sorted) if q < a - 1e-12]
    if not below_idx:
        es_a = es_tail_q0 if q0 > 0.0 else var_a.copy()
    else:
        g_q = np.array([qs_sorted[i] for i in below_idx] + [a], dtype=np.float64)
        g_v = np.column_stack([q_ord[:, i] for i in below_idx] + [var_a])
        dq = np.diff(g_q)
        trap_mass = np.sum(0.5 * (g_v[:, :-1] + g_v[:, 1:]) * dq[None, :], axis=1)
        es_a = (q0 * es_tail_q0 + trap_mass) / max(a, 1e-9)
    es_a = np.minimum(es_a, var_a)
    return var_a, es_a


def fz0_loss(
    y: np.ndarray,
    var_alpha: np.ndarray,
    es_alpha: np.ndarray,
    alpha: float = 0.05,
    min_es_abs: float = 1e-3,
) -> Optional[float]:
    """Patton-Ziegel-Chen (2019) strictly consistent joint ``(VaR, ES)`` FZ0 loss.

    Enforces strict left-tail domain ``es_alpha < -min_es_abs`` to avoid near-zero
    denominator explosions; returns ``None`` if fewer than 10 valid rows remain.
    """
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    v_arr = np.asarray(var_alpha, dtype=np.float64).reshape(-1)
    e_arr = np.asarray(es_alpha, dtype=np.float64).reshape(-1)
    if not (len(y_arr) == len(v_arr) == len(e_arr)):
        return None
    valid = (
        np.isfinite(y_arr)
        & np.isfinite(v_arr)
        & np.isfinite(e_arr)
        & (e_arr < -abs(float(min_es_abs)))
    )
    if int(np.sum(valid)) < 10:
        return None
    return float(_ate_fz0_loss(y_arr[valid], v_arr[valid], e_arr[valid], alpha=alpha))
