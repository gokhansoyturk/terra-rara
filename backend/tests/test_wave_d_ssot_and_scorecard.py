"""Wave D tests: 5D corridor stop SSOT, macro scorecard parity, balance band, invalidation_spec & takeaways SSOT."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.schemas import DirectionalCorridorBlock
from deep_learning.inference.predictor import _compute_directional_corridor
from long_term.features import _stance_from_score, compute_macro_scorecard
from long_term.model import (
    HORIZONS,
    LongTermModelParams,
    build_invalidation_spec,
    build_invalidation_trigger,
    build_structural_takeaways,
    compute_balance_band,
    compute_theta_components,
    forecast_horizon,
    select_model_features,
)
from long_term.schemas import LongTermDriverItem, LongTermOutlookResponse
from tests.test_long_term_outlook import _make_synthetic_daily_panel


def test_directional_corridor_single_canonical_tactical_stop_and_fallback():
    # Active tactical_5d stop takes precedence over Q25/Q75 fallback
    c_bull = _compute_directional_corridor(
        weekly_ret=0.004,
        weekly_q10=-0.04,
        weekly_q25=-0.02,
        weekly_q75=0.028,
        weekly_q90=0.052,
        reference_price=5.0,
        tactical_5d={
            "stance": "BULLISH",
            "signal_active": True,
            "invalidation_return": -0.015,
            "invalidation_price": 4.925,
        },
    )
    assert c_bull is not None
    assert c_bull["invalidation_source"] == "tactical_5d"
    assert c_bull["invalidation_return"] == pytest.approx(-0.015, abs=1e-6)
    assert c_bull["invalidation_price"] == pytest.approx(4.925, abs=1e-4)
    parsed = DirectionalCorridorBlock(**c_bull)
    assert parsed.invalidation_source == "tactical_5d"

    # Missing tactical stop falls back cleanly to quantile corridor Q25
    c_bull_fb = _compute_directional_corridor(
        weekly_ret=0.004,
        weekly_q10=-0.04,
        weekly_q25=-0.02,
        weekly_q75=0.028,
        weekly_q90=0.052,
        reference_price=5.0,
        tactical_5d={"stance": "BULLISH", "signal_active": True},
    )
    assert c_bull_fb is not None
    assert c_bull_fb["invalidation_source"] == "quantile_corridor"
    assert c_bull_fb["invalidation_return"] == pytest.approx(-0.02, abs=1e-6)

    # Wrong-sign tactical stop is ignored and safely falls back to quantile corridor
    c_bear_bad = _compute_directional_corridor(
        weekly_ret=-0.003,
        weekly_q10=-0.045,
        weekly_q25=-0.023,
        weekly_q75=0.021,
        weekly_q90=0.044,
        reference_price=6.0,
        tactical_5d={
            "stance": "BEARISH",
            "signal_active": True,
            "invalidation_return": -0.01,
            "invalidation_price": 5.94,
        },
    )
    assert c_bear_bad is not None
    assert c_bear_bad["invalidation_source"] == "quantile_corridor"
    assert c_bear_bad["invalidation_return"] == pytest.approx(0.021, abs=1e-6)

    # Hold-zone has no invalidation stop or source
    c_hold = _compute_directional_corridor(
        weekly_ret=0.001,
        weekly_q10=-0.04,
        weekly_q25=-0.02,
        weekly_q75=0.022,
        weekly_q90=0.042,
        reference_price=4.5,
        tactical_5d={"stance": "RANGE_BOUND", "signal_active": False},
    )
    assert c_hold is not None
    assert c_hold["invalidation_return"] is None
    assert c_hold["invalidation_price"] is None
    assert c_hold["invalidation_source"] is None


def test_macro_scorecard_row_signals_match_pillar_component_scores_exactly():
    idx = pd.date_range("2023-01-06", periods=60, freq="W-FRI")
    df = pd.DataFrame(
        {
            "hg_sma40w_ratio": np.linspace(-0.05, 0.08, 60),
            "hg_sma10w_ratio": np.linspace(-0.03, 0.05, 60),
            "hg_dd52": np.linspace(-0.15, -0.02, 60),
            "hg_vol26": np.full(60, 0.35),  # constant elevated absolute vol -> not extreme vs 156W self-history
            "dxy_ret26": np.linspace(-0.03, 0.04, 60),
            "real_yield_chg12": np.linspace(-0.2, 0.3, 60),
            "real_yield_10y": np.full(60, 2.00),  # tanh(-(2.0 - 1.5)/1.0) = -0.462 -> BEARISH
            "hyg_ret12": np.linspace(-0.02, 0.03, 60),
            "nfci_chg26w": np.linspace(-0.3, 0.1, 60),
            "fxa_ret26": np.linspace(-0.04, 0.04, 60),
            "gxc_ret12": np.linspace(-0.05, 0.05, 60),
            "usdcnh_ret12": np.linspace(-0.02, 0.02, 60),
            "smh_vs_hg_12w": np.linspace(-0.08, 0.08, 60),
            "ewy_vs_hg_12w": np.linspace(-0.06, 0.06, 60),
            "oecd_cn_cli_chg12w": np.linspace(-0.3, 0.4, 60),
            "miners_vs_hg_12w": np.linspace(-0.06, 0.05, 60),
            "copx_vs_hg_12w": np.linspace(-0.05, 0.05, 60),
            "xme_vs_hg_12w": np.linspace(-0.04, 0.04, 60),
            "hg_gc_ret12": np.linspace(-0.05, 0.05, 60),
            "lme_stock_chg12w": np.linspace(-0.1, 0.12, 60),
            "lme_stock_pctl_3y": np.full(60, 0.25),
            "lme_cash_3m_spread_pct": np.full(60, 0.004),
            "comex_lme_arb_chg4w": np.full(60, 0.01),
            "comex_lme_arb_z52": np.full(60, 0.5),
            "cot_mm_net_pct_oi": np.full(60, 0.12),
            "cot_mm_crowding_z156": np.full(60, 1.85),  # previously split: >=1.8 in pillar vs >=2.0 in table
            "cot_spec_vs_prod_div": np.full(60, 0.08),
        },
        index=idx,
    )
    card = compute_macro_scorecard(df)
    usd = {m.name: m for m in card.pillars["usd_macro"].metrics}
    phys = {m.name: m for m in card.pillars["physical_positioning"].metrics}
    trend = {m.name: m for m in card.pillars["trend_structure"].metrics}

    # Both pillar math and table row signal agree at real_yield_10y = 2.00%
    assert usd["10Y US Real Yield"].signal == "BEARISH"
    # Unified 1.8 sigma contrarian threshold clears 0.15 stance band cleanly
    assert phys["CFTC Funds Net (% OI)"].signal == "BEARISH"
    # Adaptive 156W vol tail does not falsely mark constant 0.35 vol as extreme BEARISH
    assert trend["26W Annualized Vol"].signal == "NEUTRAL"
    assert trend["26W Annualized Vol"].signal == _stance_from_score(0.0)
    # Genuine vol spike relative to trailing history flips 26W Annualized Vol to BEARISH
    df_spike = df.copy()
    df_spike["hg_vol26"] = np.linspace(0.16, 0.22, 60)
    df_spike.iloc[-1, df_spike.columns.get_loc("hg_vol26")] = 0.34
    trend_spike = {m.name: m for m in compute_macro_scorecard(df_spike).pillars["trend_structure"].metrics}
    assert trend_spike["26W Annualized Vol"].signal == "BEARISH"


def test_long_term_balance_band_invalidation_spec_and_takeaways_ssot():
    # Balance band bounds respect [q25, q75] and stance separation
    lo_b, hi_b = compute_balance_band(5.0, 4.70, 5.30, 5.40, 0.5, 0.10, "BULLISH")
    assert 4.70 <= lo_b <= 5.0 <= hi_b <= 5.15

    lo_n, hi_n = compute_balance_band(5.0, 4.70, 5.08, 5.40, 0.5, 0.08, "NEUTRAL")
    assert 4.70 <= lo_n <= 5.0 <= 5.08 <= hi_n <= 5.40

    drv = LongTermDriverItem(
        feature="dxy_ret26",
        label="US Dollar 26W Trend",
        pillar="usd_macro",
        z_score=1.2,
        contribution_return=-0.015,
        direction="BEARISH",
    )
    spec_n = build_invalidation_spec("NEUTRAL", 4.70, 5.40, -0.06, 0.08, [drv])
    assert spec_n.mode == "breakout_watch"
    assert spec_n.price_low == pytest.approx(4.70)
    assert spec_n.price_high == pytest.approx(5.40)
    assert spec_n.driver_feature == "dxy_ret26"

    # Legacy string helper stays strictly consistent with NEUTRAL breakout_watch even if valuation_regime is OVERVALUED
    txt_n = build_invalidation_trigger("NEUTRAL", "OVERVALUED", 4.70, 5.40, -0.06, 0.08, [drv])
    assert "Wait for breakout outside" in txt_n

    # Vol-scaled takeaway threshold prevents tiny 0.3% leg returns from firing fake high-vol consensus
    tw, hw = build_structural_takeaways(
        [drv],
        None,
        stance="NEUTRAL",
        signal_active=False,
        conviction_label="LOW",
        sigma_h=0.14,  # sig_thr = max(0.002, 0.05*0.14) = 0.007
        active_leg_returns=[0.003, 0.004],
    )
    assert not any(item.kind == "committee_consensus" for item in tw)
    assert any(item.kind == "committee_split" for item in hw)
    assert any(item.kind == "hold_zone" for item in hw)

    # Full forecast_horizon integration populates all new fields cleanly
    daily = _make_synthetic_daily_panel(n_bdays=1100, seed=31)
    from long_term.features import build_long_term_feature_panel

    bundle = build_long_term_feature_panel(daily, target_symbol="HG=F", fred_frames=None)
    spec = HORIZONS["60D"]
    params = LongTermModelParams(tree_iterations=15, mlp_epochs=3, mlp_seeds=(42,), logit_weight=0.0)
    feats = select_model_features(bundle.panel, params, horizon_weeks=spec.weeks)
    theta = compute_theta_components(
        bundle.panel["target_log_price"].to_numpy(dtype=np.float64), lookback=64
    )
    fc = forecast_horizon(bundle.panel, spec, feats, theta, bundle.as_of_date, params)
    assert fc is not None
    assert fc.balance_band_low is not None and fc.balance_band_high is not None
    assert fc.price_q25 <= fc.balance_band_low <= fc.balance_band_high <= fc.price_q75
    assert fc.invalidation_spec is not None
    assert fc.invalidation_spec.mode in ("bull_invalidation", "bear_invalidation", "breakout_watch")

    # Legacy snapshots lacking Wave D fields still validate cleanly
    legacy = {
        "status": "ok",
        "symbol": "HG=F",
        "source": "snapshot",
        "horizons": {
            "60D": fc.model_dump(
                exclude={
                    "balance_band_low",
                    "balance_band_high",
                    "invalidation_spec",
                    "structural_tailwinds",
                    "structural_headwinds",
                }
            )
        },
    }
    validated = LongTermOutlookResponse.model_validate(legacy)
    assert validated.horizons["60D"].invalidation_spec is None
