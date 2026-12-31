"""Comprehensive non-tautological regression tests for Wave A causality & math fixes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from anti_tiny_eval import non_monotonic_future_corruption_test


NY = ZoneInfo("America/New_York")


def _synthetic_daily_panel(n_bdays: int = 900, seed: int = 123, *, end_date: str = "2026-06-05") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=end_date, periods=n_bdays)
    rets = rng.normal(0.0002, 0.015, size=n_bdays)
    hg = 4.0 * np.exp(np.cumsum(rets))
    return pd.DataFrame(
        {
            "HG=F": hg,
            "DX-Y.NYB": 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.004, size=n_bdays))),
            "GC=F": 2000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.009, size=n_bdays))),
            "COPX": 40.0 * np.exp(np.cumsum(rng.normal(0.0, 0.018, size=n_bdays))),
            "GXC": 70.0 * np.exp(np.cumsum(rng.normal(0.0, 0.014, size=n_bdays))),
            "^VIX": np.clip(18.0 + np.cumsum(rng.normal(0.0, 0.4, size=n_bdays)), 10.0, 60.0),
        },
        index=idx,
    )


def test_long_term_indpro_lag_and_midweek_partial_week_isolation():
    from long_term.features import FRED_SERIES_LAG_DAYS, build_long_term_feature_panel

    assert FRED_SERIES_LAG_DAYS["INDPRO"] >= 45

    # End on Wednesday 2026-06-03 (partial final W-FRI bin for 2026-06-05)
    daily = _synthetic_daily_panel(n_bdays=900, end_date="2026-06-03")
    # Inject a Saturday ghost bar that must be stripped
    sat_bar = daily.iloc[[-1]].copy()
    sat_bar.index = pd.DatetimeIndex([pd.Timestamp("2026-06-06")])
    sat_bar["HG=F"] = 999.0
    daily_with_sat = pd.concat([daily, sat_bar]).sort_index()

    bundle = build_long_term_feature_panel(daily_with_sat, target_symbol="HG=F")
    assert bundle.as_of_date == "2026-06-03"
    assert float(bundle.panel["target_price"].iloc[-1]) < 50.0  # Sat ghost bar ignored

    # Targets settling on the incomplete mid-week final bar must be NaN
    n_rows = len(bundle.panel)
    for h_w, col in ((4, "target_log_ret_4w"), (12, "target_log_ret_12w"), (26, "target_log_ret_26w")):
        assert pd.isna(bundle.panel[col].iloc[n_rows - 1 - h_w]), f"{col} settled on partial week"
    # sigma_w on partial final week must equal previous complete week's sigma_w
    assert bundle.panel["sigma_w"].iloc[-1] == pytest.approx(bundle.panel["sigma_w"].iloc[-2])

    # already_weekly=True must also strip weekend rows
    weekly_raw = bundle.panel[["target_price"]].rename(columns={"target_price": "HG=F"}).copy()
    sun_row = pd.DataFrame({"HG=F": [888.0]}, index=pd.DatetimeIndex([pd.Timestamp("2026-06-07")]))
    weekly_with_sun = pd.concat([weekly_raw, sun_row]).sort_index()
    bundle_w = build_long_term_feature_panel(weekly_with_sun, target_symbol="HG=F", already_weekly=True)
    assert float(bundle_w.panel["target_price"].iloc[-1]) < 50.0


def test_long_term_120d_target_date_matches_26_weeks():
    from long_term.model import HORIZONS, _target_date

    as_of = "2026-01-02"
    spec120 = HORIZONS["120D"]
    actual_td = _target_date(as_of, spec120.weeks * 5)
    expected_td = (pd.Timestamp(as_of) + pd.tseries.offsets.BDay(130)).strftime("%Y-%m-%d")
    assert spec120.weeks * 5 == 130
    assert actual_td == expected_td


def test_long_term_promotion_isolation_blocks_unhealthy_overwrite(monkeypatch):
    from long_term import service as lt_service
    from long_term.schemas import LongTermOutlookResponse, LongTermValidationSummary
    from app.long_term_routes import _row_passes_quality_gate
    from app.long_term_models import LongTermOutlookSnapshot

    def _mk_val(passed: bool, reasons: list[str]) -> LongTermValidationSummary:
        return LongTermValidationSummary(
            horizon_key="20D",
            horizon_weeks=4,
            purge_gap_weeks=4,
            annualisation=12.0,
            n_folds=4,
            n_purged_oos_samples=100,
            n_non_overlapping_samples=25,
            directional_accuracy=0.54 if passed else 0.45,
            non_overlapping_da=0.54 if passed else 0.45,
            mae_vs_naive_zero=0.98 if passed else 1.15,
            mae_vs_theta=0.97 if passed else 1.10,
            theta_directional_accuracy=0.50,
            sharpe_ratio=0.35 if passed else -0.4,
            non_overlapping_sharpe=0.30 if passed else -0.4,
            pi80_coverage=0.80,
            pi50_coverage=0.50,
            pinball_loss_mean=0.02,
            pinball_skill_vs_empirical=0.01 if passed else -0.05,
            brier_score=0.60,
            regime_accuracy=0.40,
            quantile_crossing_rate=0.0,
            quality_gate_passed=passed,
            quality_gate_reasons=reasons,
        )

    bad_val = {"20D": _mk_val(False, ["mae_fail"])}
    good_val = {"20D": _mk_val(True, [])}
    mixed_60_bad = {
        "20D": _mk_val(True, []),
        "60D": _mk_val(False, ["mae_fail"]).model_copy(update={"horizon_key": "60D", "horizon_weeks": 12}),
    }
    assert not lt_service.is_long_term_validation_promotable({}, allow_legacy_ungated=False)
    assert not lt_service.is_long_term_validation_promotable({"60D": {"quality_gate_passed": "false"}}, allow_legacy_ungated=False)
    assert not lt_service.is_long_term_validation_promotable({k: v.model_dump() for k, v in mixed_60_bad.items()}, allow_legacy_ungated=False)
    assert not lt_service.is_long_term_validation_promotable({k: v.model_dump() for k, v in bad_val.items()})
    assert lt_service.is_long_term_validation_promotable({k: v.model_dump() for k, v in good_val.items()})

    fake_resp = LongTermOutlookResponse(
        status="ok",
        symbol="HG=F",
        source="snapshot",
        as_of_date="2026-06-05",
        model_version="lt_committee_v5",
        horizons={},
        validation=bad_val,
    )
    monkeypatch.setattr(lt_service, "generate_long_term_outlook_report", lambda *a, **kw: fake_resp)
    session = MagicMock()
    res = lt_service.run_long_term_outlook_stage(session, symbol="HG=F", commit=True)
    assert res["ok"] is False
    assert res["reason"] == "quality_gate_failed"
    session.add.assert_not_called()

    bad_row = LongTermOutlookSnapshot(
        symbol="HG=F",
        as_of_date="2026-06-05",
        payload_json={"quality_gate_passed": False},
        validation_json={k: v.model_dump() for k, v in bad_val.items()},
    )
    good_row = LongTermOutlookSnapshot(
        symbol="HG=F",
        as_of_date="2026-05-29",
        payload_json={"quality_gate_passed": True},
        validation_json={k: v.model_dump() for k, v in good_val.items()},
    )
    assert _row_passes_quality_gate(bad_row) is False
    assert _row_passes_quality_gate(good_row) is True


def test_regime_ohlc_tactical_and_conformal_zero_future_leakage():
    from deep_learning.calibration.conformal import _blend_studentt_prior_quantiles
    from deep_learning.calibration.tactical_5d import build_tactical_5d_features
    from deep_learning.calibration.volatility_stress import _daily_ohlc_components
    from deep_learning.data.regime_features import build_regime_event_features

    rng = np.random.default_rng(7)
    n = 160
    idx = pd.bdate_range("2025-01-02", periods=n)
    base_rets = rng.normal(0.0, 0.015, size=n)
    base_prices = 4.5 * np.exp(np.cumsum(base_rets))
    cutoff = 90

    # 1) regime_features: LME appearing ONLY after cutoff must not change history <= cutoff
    def _regime_pipe(prices: np.ndarray) -> np.ndarray:
        r1 = np.diff(np.log(np.maximum(prices, 1e-12)), prepend=np.log(prices[0]))
        df = pd.DataFrame(
            {
                "observed_return_1d": r1,
                "lme_stock_change_5d": np.where(np.arange(n) > cutoff, -1000.0, 0.0),
                "lme_cancelled_ratio": np.where(np.arange(n) > cutoff, 0.35, 0.0),
                "futures_curve_slope": np.linspace(-0.02, 0.02, n),
                "proxy_vol_spike": np.zeros(n),
            },
            index=idx,
        )
        out = build_regime_event_features(df)
        return out["regime_inventory_tightness"].to_numpy(dtype=np.float64)

    audit_reg = non_monotonic_future_corruption_test(_regime_pipe, base_prices, cutoff_idx=cutoff, atol=1e-12)
    assert audit_reg["passed"] and audit_reg["max_abs_diff"] == 0.0

    # 2) volatility_stress OHLC presence check must be strictly causal
    def _ohlc_pipe(prices: np.ndarray) -> np.ndarray:
        r1 = pd.Series(np.diff(np.log(np.maximum(prices, 1e-12)), prepend=np.log(prices[0])), index=idx)
        rv20 = r1.rolling(20, min_periods=5).std().fillna(0.012)
        c = pd.Series(prices, index=idx)
        hi = c.where(np.arange(n) <= cutoff, c * 1.03)
        lo = c.where(np.arange(n) <= cutoff, c * 0.97)
        df = pd.DataFrame({"target_close": c, "target_open": c, "target_high": hi, "target_low": lo}, index=idx)
        comp = _daily_ohlc_components(df, r1, rv20)
        return comp["daily_var_yz"].to_numpy(dtype=np.float64)

    audit_ohlc = non_monotonic_future_corruption_test(_ohlc_pipe, base_prices, cutoff_idx=cutoff, atol=1e-12)
    assert audit_ohlc["passed"] and audit_ohlc["max_abs_diff"] == 0.0

    # 3) tactical_5d intraday_hl_5d must not depend on future OHLC availability
    def _tac_pipe(prices: np.ndarray) -> np.ndarray:
        c = pd.Series(prices, index=idx)
        r1 = np.log(c).diff().fillna(0.0)
        hi = c.where(np.arange(n) <= cutoff, c * 1.04)
        lo = c.where(np.arange(n) <= cutoff, c * 0.96)
        df = pd.DataFrame(
            {
                "target_close": c,
                "target_open": c,
                "target_high": hi,
                "target_low": lo,
                "observed_return_1d": r1,
                "HG=F_ret1": r1,
            },
            index=idx,
        )
        X, names, _ = build_tactical_5d_features(df)
        j = names.index("intraday_hl_5d")
        return X[:, j].astype(np.float64)

    audit_tac = non_monotonic_future_corruption_test(_tac_pipe, base_prices, cutoff_idx=cutoff, atol=1e-12)
    assert audit_tac["passed"] and audit_tac["max_abs_diff"] == 0.0

    # 4) conformal _blend_studentt_prior_quantiles must use causal expanding fill, not future median
    q_base = np.tile(np.array([-0.04, -0.02, -0.01, 0.0, 0.01, 0.02, 0.04]), (n, 1))
    qs = [0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98]

    def _conf_pipe(vol_in: np.ndarray) -> np.ndarray:
        v = np.abs(vol_in).copy()
        v[cutoff - 5] = np.nan
        out = _blend_studentt_prior_quantiles(q_base, qs, v, lam=0.65, student_t_df=5.5, horizon=5)
        return out[:, 1]

    vols = np.full(n, 0.012)
    vols[cutoff + 1 :] = 0.09
    v_mut = vols.copy()
    v_mut[cutoff + 1 :] = 0.50
    orig_out = _conf_pipe(vols)
    mut_out = _conf_pipe(v_mut)
    assert float(np.max(np.abs(orig_out[: cutoff + 1] - mut_out[: cutoff + 1]))) == 0.0


def test_foundation_prior_cross_learning_fail_closed(monkeypatch):
    import torch
    from deep_learning.calibration import foundation_prior as fp

    batch_sizes_seen: list[int] = []

    class NoCrossLearningPipe:
        def predict_quantiles(self, *, inputs, prediction_length, quantile_levels):
            batch_sizes_seen.append(len(inputs))
            arr = [torch.full((1, prediction_length, len(quantile_levels)), 100.0) for _ in inputs]
            return arr, None

    closes = 100.0 * np.exp(np.cumsum(np.zeros(300)))
    origins = np.arange(250, 260)
    res = fp.predict_chronos2_weekly_log_quantiles(
        closes, origins, horizon=5, context_len=64, batch_size=32, pipeline=NoCrossLearningPipe(), allow_runtime=True
    )
    assert res is not None and res.shape == (10, 7)
    assert all(bs == 1 for bs in batch_sizes_seen), f"Expected fail-closed batch_size=1, got {batch_sizes_seen}"

    # **kwargs wrapper that silently ignores cross_learning MUST still fail closed to batch_size=1
    batch_sizes_silent_kw: list[int] = []

    class SilentKwargsPipe:
        def predict_quantiles(self, **kwargs):
            batch_sizes_silent_kw.append(len(kwargs["inputs"]))
            arr = [
                torch.full((1, kwargs["prediction_length"], len(kwargs["quantile_levels"])), 100.0)
                for _ in kwargs["inputs"]
            ]
            return arr, None

    res_silent = fp.predict_chronos2_weekly_log_quantiles(
        closes, origins, horizon=5, context_len=64, batch_size=32, pipeline=SilentKwargsPipe(), allow_runtime=True
    )
    assert res_silent is not None and res_silent.shape == (10, 7)
    assert all(bs == 1 for bs in batch_sizes_silent_kw), f"Silent **kwargs wrapper must batch at 1, got {batch_sizes_silent_kw}"

    # Unrelated TypeError inside **kwargs wrapper must NOT be swallowed
    class UnrelatedTypeErrorPipe:
        def predict_quantiles(self, **kwargs):
            raise TypeError("unrelated internal bug")

    res_err = fp.predict_chronos2_weekly_log_quantiles(
        closes, origins, horizon=5, context_len=64, batch_size=32, pipeline=UnrelatedTypeErrorPipe(), allow_runtime=True
    )
    assert res_err is None

    # Also verify **kwargs wrapper that rejects cross_learning falls back to batch_size=1
    batch_sizes_kw: list[int] = []

    class RejectKwargsPipe:
        def predict_quantiles(self, **kwargs):
            if "cross_learning" in kwargs:
                raise TypeError("unexpected keyword argument 'cross_learning'")
            batch_sizes_kw.append(len(kwargs["inputs"]))
            arr = [
                torch.full((1, kwargs["prediction_length"], len(kwargs["quantile_levels"])), 100.0)
                for _ in kwargs["inputs"]
            ]
            return arr, None

    res2 = fp.predict_chronos2_weekly_log_quantiles(
        closes, origins, horizon=5, context_len=64, batch_size=32, pipeline=RejectKwargsPipe(), allow_runtime=True
    )
    assert res2 is not None and res2.shape == (10, 7)
    assert all(bs == 1 for bs in batch_sizes_kw), f"Expected fallback batch_size=1, got {batch_sizes_kw}"


def test_compute_final_score_v2_signed_cancellation_no_inflation():
    from app.ai_engine import compute_final_score_v2
    from pipelines.market_calendar import CUTOFF_VERSION

    assert CUTOFF_VERSION == "comex_1300_et_v2"

    # Negatively-worded bearish headlines (FinBERT tone < 0) MUST NEVER flip bullish!
    for ev_type in ("supply_expansion", "inventory_build", "macro_usd_up"):
        res_neg = compute_final_score_v2(
            impact_score_llm=-0.01,
            confidence_llm=0.70,
            relevance_score=0.90,
            event_type=ev_type,
            prob_positive=0.05,
            prob_negative=0.90,
        )
        assert res_neg["final_score"] < -0.35, f"{ev_type} flipped bullish: {res_neg}"

    # Positively-worded bullish supply_disruption / inventory_draw MUST stay positive
    for ev_type in ("supply_disruption", "inventory_draw"):
        res_pos = compute_final_score_v2(
            impact_score_llm=0.40,
            confidence_llm=0.80,
            relevance_score=0.90,
            event_type=ev_type,
            prob_positive=0.85,
            prob_negative=0.05,
        )
        assert res_pos["final_score"] > 0.35, f"{ev_type} turned negative: {res_pos}"

    # Neutral +0.01 LLM with strongly bearish FinBERT and bearish rule must stay negative
    res = compute_final_score_v2(
        impact_score_llm=0.01,
        confidence_llm=0.70,
        relevance_score=0.90,
        event_type="supply_expansion",
        prob_positive=0.92,
        prob_negative=0.02,
    )
    assert res["final_score"] < -0.30

    # Non-copper must always be 0.0
    nc = compute_final_score_v2(
        impact_score_llm=0.80,
        confidence_llm=0.90,
        relevance_score=0.10,
        event_type="non_copper",
        prob_positive=0.95,
        prob_negative=0.01,
    )
    assert nc["final_score"] == 0.0


def test_market_calendar_comex_1300_et_cutoff():
    from pipelines.market_calendar import assign_market_date, market_close_utc

    before = datetime(2026, 5, 1, 12, 59, tzinfo=NY)  # Fri 12:59 ET
    after = datetime(2026, 5, 1, 13, 1, tzinfo=NY)    # Fri 13:01 ET (post-COMEX settlement)
    assert assign_market_date(before).isoformat() == "2026-05-01"
    assert assign_market_date(after).isoformat() == "2026-05-04"
    mc = market_close_utc(datetime(2026, 5, 1).date())
    assert mc.astimezone(NY).hour == 13 and mc.astimezone(NY).minute == 0


def test_aggregate_daily_sentiment_v2_immutable_under_late_backfill():
    import uuid
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app.ai_engine import aggregate_daily_sentiment_v2
    from app.models import DailySentimentV2, NewsProcessed, NewsRaw, NewsSentimentV2

    engine = create_engine("sqlite:///:memory:")
    for tbl in (NewsRaw.__table__, NewsProcessed.__table__, NewsSentimentV2.__table__, DailySentimentV2.__table__):
        tbl.create(bind=engine, checkfirst=True)
    Session = sessionmaker(bind=engine)
    db_session = Session()
    try:
        run_id = uuid.uuid4()
        base_pub = datetime(2026, 5, 4, 10, 0, tzinfo=NY).astimezone(timezone.utc)
        r1 = NewsRaw(url="https://ex.com/a1", url_hash="1" * 64, title="Strike 1", publisher="S1", published_at=base_pub, fetched_at=base_pub, run_id=run_id)
        r2 = NewsRaw(url="https://ex.com/a2", url_hash="2" * 64, title="Strike 2", publisher="S2", published_at=base_pub + timedelta(hours=2), fetched_at=base_pub + timedelta(hours=2), run_id=run_id)
        db_session.add_all([r1, r2])
        db_session.flush()
        p1 = NewsProcessed(raw_id=r1.id, canonical_title="strike 1", canonical_title_hash="a" * 64, cleaned_text="t", dedup_key="d" + "1" * 63, dedup_version="v3", run_id=run_id)
        p2 = NewsProcessed(raw_id=r2.id, canonical_title="strike 2", canonical_title_hash="b" * 64, cleaned_text="t", dedup_key="d" + "2" * 63, dedup_version="v3", run_id=run_id)
        db_session.add_all([p1, p2])
        db_session.flush()
        s1 = NewsSentimentV2(news_processed_id=p1.id, horizon_days=5, label="BULLISH", impact_score_llm=0.8, confidence_llm=0.9, confidence_calibrated=0.9, relevance_score=0.9, event_type="supply_disruption", rule_sign=1, finbert_pos=0.1, finbert_neg=0.8, finbert_neu=0.1, final_score=0.8, reasoning_json="{}")
        s2 = NewsSentimentV2(news_processed_id=p2.id, horizon_days=5, label="BEARISH", impact_score_llm=-0.4, confidence_llm=0.9, confidence_calibrated=0.9, relevance_score=0.9, event_type="demand_decrease", rule_sign=-1, finbert_pos=0.1, finbert_neg=0.8, finbert_neu=0.1, final_score=-0.4, reasoning_json="{}")
        db_session.add_all([s1, s2])
        db_session.commit()

        aggregate_daily_sentiment_v2(db_session)
        day_target = datetime(2026, 5, 4).date()
        before_row = [r for r in db_session.query(DailySentimentV2).all() if r.date.date() == day_target][0]
        before_idx = float(before_row.sentiment_index)

        # Late-backfilled article fetched 5 days later lands on its availability date (not 2026-05-04)
        # and MUST NOT mutate 2026-05-04's historical sentiment_index.
        r3 = NewsRaw(
            url="https://ex.com/a3",
            url_hash="3" * 64,
            title="Late article",
            publisher="S3",
            published_at=base_pub + timedelta(hours=1),
            fetched_at=base_pub + timedelta(days=5),
            run_id=run_id,
        )
        db_session.add(r3)
        db_session.flush()
        p3 = NewsProcessed(raw_id=r3.id, canonical_title="late article", canonical_title_hash="c" * 64, cleaned_text="t", dedup_key="d" + "3" * 63, dedup_version="v3", run_id=run_id)
        db_session.add(p3)
        db_session.flush()
        s3 = NewsSentimentV2(news_processed_id=p3.id, horizon_days=5, label="BULLISH", impact_score_llm=0.9, confidence_llm=0.9, confidence_calibrated=0.9, relevance_score=0.9, event_type="supply_disruption", rule_sign=1, finbert_pos=0.1, finbert_neg=0.8, finbert_neu=0.1, final_score=0.9, reasoning_json="{}")
        db_session.add(s3)
        db_session.commit()

        aggregate_daily_sentiment_v2(db_session)
        after_row = [r for r in db_session.query(DailySentimentV2).all() if r.date.date() == day_target][0]
        assert float(after_row.sentiment_index) == pytest.approx(before_idx, abs=1e-12)
    finally:
        db_session.close()
        engine.dispose()


def test_fz0_score_is_strictly_proper():
    from scipy import stats
    from scripts.tft_realtime_benchmark_audit import _fz0_score

    rng = np.random.default_rng(42)
    alpha = 0.10
    sigma = 0.03
    y = rng.normal(0.0, sigma, size=20000)
    z_a = stats.norm.ppf(alpha)
    true_var = sigma * z_a
    true_es = -sigma * stats.norm.pdf(z_a) / alpha

    loss_true = _fz0_score(y, np.full_like(y, true_var), np.full_like(y, true_es), alpha=alpha)
    loss_under = _fz0_score(y, np.full_like(y, true_var * 0.5), np.full_like(y, true_es * 0.5), alpha=alpha)
    loss_over = _fz0_score(y, np.full_like(y, true_var * 2.0), np.full_like(y, true_es * 2.0), alpha=alpha)
    assert loss_true is not None and loss_under is not None and loss_over is not None
    assert loss_true < loss_under
    assert loss_true < loss_over
    # Boundary: non-negative ES must return None (never silently clamped to -1e-4)
    assert _fz0_score(y[:20], np.zeros(20), np.full(20, 0.01), alpha=alpha) is None


def test_heatmap_and_price_utils_filter_weekend_ghost_bars():
    from app.heatmap import _history_quotes, _history_sparklines
    from app.price_utils import filter_weekday_index

    idx = pd.DatetimeIndex(["2026-05-01", "2026-05-03", "2026-05-04"])  # Fri, Sun, Mon
    ser = pd.Series([4.50, 99.00, 4.55], index=idx)
    wd = filter_weekday_index(ser, "HG=F")
    assert len(wd) == 2 and float(wd.max()) < 10.0

    frame = pd.DataFrame({"Close": [4.50, 99.00, 4.55]}, index=idx)
    quotes = _history_quotes(frame, ["HG=F"])
    assert quotes["HG=F"]["price"] == pytest.approx(4.55)
    assert quotes["HG=F"]["changePercent"] == pytest.approx(((4.55 / 4.50) - 1.0) * 100.0)
    sparks = _history_sparklines(frame, ["HG=F"], points=5)
    assert len(sparks["HG=F"]) == 2


def test_news_processing_dedup_is_strictly_backward_causal():
    import uuid
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app.models import NewsProcessed, NewsRaw
    from pipelines.processing.news import process_raw_to_processed, process_single_raw

    engine = create_engine("sqlite:///:memory:")
    for tbl in (NewsRaw.__table__, NewsProcessed.__table__):
        tbl.create(bind=engine, checkfirst=True)
    Session = sessionmaker(bind=engine)
    db = Session()
    try:
        run_id = uuid.uuid4()
        title = "Escondida copper mine strike expands across northern Chile operations"
        t0 = datetime(2026, 5, 4, 12, 0, tzinfo=timezone.utc)
        t_later = t0 + timedelta(hours=24)  # next UTC day -> tests cross-day backward-only 48h window
        t_after = t0 + timedelta(hours=36)  # +36h after t0 -> within 48h backward window

        # Single-row path: seed later canonical first, then process earlier raw -> must NOT dedup onto future article.
        r_later = NewsRaw(url="https://ex.com/later", url_hash="a" * 64, title=title, publisher="PubA", published_at=t_later, fetched_at=t_later, run_id=run_id)
        db.add(r_later)
        db.flush()
        id_later = process_single_raw(db, r_later, run_id)
        assert id_later is not None

        r_earlier = NewsRaw(url="https://ex.com/earlier", url_hash="b" * 64, title=title, publisher="PubB", published_at=t0, fetched_at=t0, run_id=run_id)
        db.add(r_earlier)
        db.flush()
        id_earlier = process_single_raw(db, r_earlier, run_id)
        assert id_earlier is not None
        p_earlier = db.query(NewsProcessed).filter(NewsProcessed.raw_id == r_earlier.id).one()
        assert p_earlier.duplicate_of_id is None

        # A newer article arriving after t0 MUST be marked duplicate of an earlier canonical.
        r_after = NewsRaw(url="https://ex.com/after", url_hash="c" * 64, title=title, publisher="PubC", published_at=t_after, fetched_at=t_after, run_id=run_id)
        db.add(r_after)
        db.commit()
        stats = process_raw_to_processed(db, run_id)
        assert stats["duplicates"] == 1
        p_after = db.query(NewsProcessed).filter(NewsProcessed.raw_id == r_after.id).one()
        assert p_after.duplicate_of_id is not None

        # Batch path: later row inserted first, earlier row inserted second (unprocessed together) -> earlier must NOT dedup onto later.
        title2 = "Major Peruvian copper smelter announces unscheduled maintenance outage"
        r2_later = NewsRaw(url="https://ex.com/b-later", url_hash="d" * 64, title=title2, publisher="PubX", published_at=t_later, fetched_at=t_later, run_id=run_id)
        r2_earlier = NewsRaw(url="https://ex.com/b-earlier", url_hash="e" * 64, title=title2, publisher="PubY", published_at=t0, fetched_at=t0, run_id=run_id)
        db.add_all([r2_later, r2_earlier])
        db.commit()
        process_raw_to_processed(db, run_id)
        p2_earlier = db.query(NewsProcessed).filter(NewsProcessed.raw_id == r2_earlier.id).one()
        assert p2_earlier.duplicate_of_id is None
    finally:
        db.close()
        engine.dispose()


def test_feature_store_preserves_nan_on_unsettled_5d_targets_and_material_move(monkeypatch):
    from deep_learning.data.feature_store import build_tft_dataframe
    from deep_learning.data.validation import validate_weekly_target_contract
    from tests.deep_learning.test_feature_store_bridge import _minimal_tft_cfg, _patch_feature_store_sources

    dates = pd.date_range("2026-04-01", periods=15, freq="B")
    closes = np.linspace(4.50, 5.20, 15)
    price_df = pd.DataFrame({"close": closes}, index=dates)
    _patch_feature_store_sources(monkeypatch, price_df)

    master, *_ = build_tft_dataframe(object(), _minimal_tft_cfg())
    assert master["target_5d_log_return"].iloc[-5:].isna().all()
    assert master["material_move_5d"].iloc[-5:].isna().all()
    assert master["target_5d_log_return"].iloc[:-5].notna().all()
    validate_weekly_target_contract(master, mode="train", horizon=5)

    corrupt = master.copy()
    corrupt.iloc[0, corrupt.columns.get_loc("target_5d_log_return")] = np.nan
    with pytest.raises(ValueError, match="target_5d_log_return"):
        validate_weekly_target_contract(corrupt, mode="train", horizon=5)


def test_get_history_excludes_weekend_ghost_bars(monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app import main
    from app.models import Base, PriceBar

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    try:
        with Session() as s:
            now_utc = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
            # Find the most recent Saturday strictly before today
            days_back = (now_utc.weekday() - 5) % 7 or 7
            sat = now_utc - timedelta(days=days_back)
            fri = sat - timedelta(days=1)
            sun = sat + timedelta(days=1)
            mon = sat + timedelta(days=2)
            rows = [(fri, 4.50), (sat, 999.0), (sun, 888.0)]
            if mon <= now_utc:
                rows.append((mon, 4.60))
            for dt, px in rows:
                s.add(PriceBar(symbol="HG=F", date=dt, open=px, high=px, low=px, close=px, volume=100.0))
            s.commit()

        monkeypatch.setattr(main, "SessionLocal", Session)
        monkeypatch.setattr(main, "get_settings", lambda: SimpleNamespace(scoring_source="news_articles", sentiment_horizon_days=5))
        hist = main.get_history(symbol="HG=F", days=30)
        returned_dates = {pt.date for pt in hist.data}
        assert fri.strftime("%Y-%m-%d") in returned_dates
        assert sat.strftime("%Y-%m-%d") not in returned_dates
        assert sun.strftime("%Y-%m-%d") not in returned_dates
        assert max(pt.price for pt in hist.data) < 50.0
    finally:
        engine.dispose()


def test_lme_features_enforces_t_plus_1_publication_lag():
    from deep_learning.data.lme_warehouse import compute_lme_features

    dates = pd.bdate_range("2025-01-01", periods=30)
    stock = 150000.0 + np.arange(30, dtype=np.float64) * 500.0
    lme_df = pd.DataFrame({"total_stock_tonnes": stock}, index=dates)
    feats = compute_lme_features(lme_df)
    assert pd.isna(feats.iloc[0]["lme_stock_total"])
    assert feats.iloc[1]["lme_stock_total"] == pytest.approx(lme_df.iloc[0]["total_stock_tonnes"])
    assert feats.iloc[-1]["lme_stock_total"] == pytest.approx(lme_df.iloc[-2]["total_stock_tonnes"])

    # Unsorted + weekend-bearing + London BST Monday / Saturday CEST inputs
    sun_row = pd.DataFrame({"total_stock_tonnes": [999999.0]}, index=pd.DatetimeIndex(["2025-01-05"]))
    shuffled = pd.concat([lme_df, sun_row]).sample(frac=1.0, random_state=11)
    feats_shuffled = compute_lme_features(shuffled)
    pd.testing.assert_frame_equal(feats, feats_shuffled, check_freq=False)

    bst_df = pd.DataFrame(
        {"total_stock_tonnes": [100000.0, 999999.0, 102000.0, 104000.0]},
        index=pd.Index(
            [
                pd.Timestamp("2026-05-01T15:30:00+02:00"),  # Fri -> 2026-05-01
                pd.Timestamp("2026-05-02T01:00:00+02:00"),  # Sat CEST -> MUST drop (not Fri!)
                pd.Timestamp("2026-05-04T00:00:00+01:00"),  # Mon BST midnight -> MUST keep as 2026-05-04
                pd.Timestamp("2026-05-05T09:00:00+00:00"),  # Tue -> 2026-05-05
            ],
            dtype=object,
        ),
    )
    bst_feats = compute_lme_features(bst_df)
    assert [ts.strftime("%Y-%m-%d") for ts in bst_feats.index] == [
        "2026-05-01",
        "2026-05-04",
        "2026-05-05",
    ]
    assert bst_feats.loc[pd.Timestamp("2026-05-04"), "lme_stock_total"] == pytest.approx(100000.0)
    assert bst_feats.loc[pd.Timestamp("2026-05-05"), "lme_stock_total"] == pytest.approx(102000.0)

    with pytest.raises(ValueError, match="non-negative"):
        compute_lme_features(lme_df, lag_days=-1)


def test_sunday_evening_utc_bars_stripped_before_tz_normalization():
    from long_term.features import resample_daily_to_weekly_friday
    from screener.feature_screener.fetcher import PriceFetcher
    from screener.core.config import ScreenerConfig

    # Mon 2026-05-04 02:00 UTC is Sunday 2026-05-03 22:00 EDT in America/New_York!
    idx = pd.DatetimeIndex(
        [
            "2026-05-01T17:00:00Z",  # Fri 13:00 EDT
            "2026-05-04T02:00:00Z",  # Sun 22:00 EDT (ghost bar!)
            "2026-05-04T17:00:00Z",  # Mon 13:00 EDT
        ]
    )
    daily = pd.DataFrame({"HG=F": [4.50, 999.0, 4.55]}, index=idx)
    weekly, as_of = resample_daily_to_weekly_friday(daily, target_symbol="HG=F")
    assert as_of == "2026-05-04"
    assert float(weekly["HG=F"].iloc[-1]) == pytest.approx(4.55)

    # Screener fetcher must also filter Sunday-evening UTC bars for US futures without mutating input
    idx_s = pd.date_range("2026-01-02T17:00:00Z", periods=80, freq="B")
    sun_ghost = pd.DatetimeIndex(["2026-02-09T02:00:00Z"])  # Sun 21:00 EST
    s_df = pd.concat(
        [
            pd.DataFrame({"Close": np.linspace(4.0, 4.5, len(idx_s))}, index=idx_s),
            pd.DataFrame({"Close": [999.0]}, index=sun_ghost),
        ]
    )
    orig_tz = s_df.index.tz
    fetcher = PriceFetcher(ScreenerConfig().fetcher)
    wk = fetcher._process_to_weekly(s_df, "W-FRI", symbol="HG=F")
    assert s_df.index.tz == orig_tz  # input not mutated
    assert wk is not None and float(wk["close"].max()) < 50.0


def test_same_utc_day_reversed_order_dedup_does_not_shift_across_cutoff():
    import hashlib
    import uuid
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app.models import NewsProcessed, NewsRaw
    from pipelines.market_calendar import assign_market_date
    from pipelines.processing.news import compute_content_dedup_key, process_single_raw

    engine = create_engine("sqlite:///:memory:")
    for tbl in (NewsRaw.__table__, NewsProcessed.__table__):
        tbl.create(bind=engine, checkfirst=True)
    Session = sessionmaker(bind=engine)
    db = Session()
    try:
        run_id = uuid.uuid4()
        # 1) Cutoff boundary check: 18:00 UTC (14:00 EDT) vs 14:00 UTC (10:00 EDT) sit on distinct market_dates
        t_after_et = datetime(2026, 5, 4, 18, 0, tzinfo=timezone.utc)
        t_before_et = datetime(2026, 5, 4, 14, 0, tzinfo=timezone.utc)
        assert assign_market_date(t_after_et) != assign_market_date(t_before_et)

        # 2) True same-market_date (2026-05-04) reversed order for specific title -> hits salted canonical|... branch
        spec_title = "Chile copper smelter output drops sharply following regional outage"
        t_late = datetime(2026, 5, 4, 16, 0, tzinfo=timezone.utc)    # 12:00 EDT
        t_early = datetime(2026, 5, 4, 14, 0, tzinfo=timezone.utc)   # 10:00 EDT
        t_mid = datetime(2026, 5, 4, 15, 0, tzinfo=timezone.utc)     # 11:00 EDT
        t_newest = datetime(2026, 5, 4, 16, 5, tzinfo=timezone.utc)  # 12:05 EDT

        r_late = NewsRaw(url="https://ex.com/s-late", url_hash="f" * 64, title=spec_title, publisher="Pub1", published_at=t_late, fetched_at=t_late, run_id=run_id)
        db.add(r_late)
        db.flush()
        process_single_raw(db, r_late, run_id)

        r_early = NewsRaw(url="https://ex.com/s-early", url_hash="0" * 64, title=spec_title, publisher="Pub2", published_at=t_early, fetched_at=t_early, run_id=run_id)
        db.add(r_early)
        db.flush()
        process_single_raw(db, r_early, run_id)

        expected_dedup = compute_content_dedup_key(spec_title, "Pub2", t_early)
        expected_salted = hashlib.sha256(f"canonical|{r_early.id}|{expected_dedup}".encode("utf-8")).hexdigest()
        p_early = db.query(NewsProcessed).filter(NewsProcessed.raw_id == r_early.id).one()
        assert p_early.duplicate_of_id is None
        assert p_early.dedup_key == expected_salted

        # 3) Short/generic title arriving out of order across runs on the same market_date (L -> E -> M -> N)
        #    MUST collapse both M (15:00) and N (16:05) onto E (14:00), never creating a 3rd canonical!
        gen_title = "Market Update"
        g_l = NewsRaw(url="https://ex.com/g-l", url_hash="1" * 64, title=gen_title, publisher="Reuters", published_at=t_late, fetched_at=t_late, run_id=run_id)
        g_e = NewsRaw(url="https://ex.com/g-e", url_hash="2" * 64, title=gen_title, publisher="Reuters", published_at=t_early, fetched_at=t_early, run_id=run_id)
        g_m = NewsRaw(url="https://ex.com/g-m", url_hash="3" * 64, title=gen_title, publisher="Reuters", published_at=t_mid, fetched_at=t_mid, run_id=run_id)
        g_n = NewsRaw(url="https://ex.com/g-n", url_hash="4" * 64, title=gen_title, publisher="Reuters", published_at=t_newest, fetched_at=t_newest, run_id=run_id)
        for row_raw in (g_l, g_e, g_m, g_n):
            db.add(row_raw)
            db.flush()
            process_single_raw(db, row_raw, run_id)

        pg_l = db.query(NewsProcessed).filter(NewsProcessed.raw_id == g_l.id).one()
        pg_e = db.query(NewsProcessed).filter(NewsProcessed.raw_id == g_e.id).one()
        pg_m = db.query(NewsProcessed).filter(NewsProcessed.raw_id == g_m.id).one()
        pg_n = db.query(NewsProcessed).filter(NewsProcessed.raw_id == g_n.id).one()
        gen_dedup = compute_content_dedup_key(gen_title, "Reuters", t_early)
        assert pg_e.duplicate_of_id is None
        assert pg_e.dedup_key == hashlib.sha256(f"canonical|{g_e.id}|{gen_dedup}".encode("utf-8")).hexdigest()
        assert pg_l.duplicate_of_id is None
        assert pg_m.duplicate_of_id == pg_e.id
        assert pg_n.duplicate_of_id == pg_e.id
    finally:
        db.close()
        engine.dispose()


def test_validate_weekly_target_contract_rejects_fake_zero_and_checks_flat_day():
    from deep_learning.data.validation import validate_weekly_target_contract

    # Fake zero trailing 5D target must fail mode="train"
    df_fake = pd.DataFrame(
        {
            "target": [0.01] * 8,
            "target_1d_log_return": [0.01] * 7 + [np.nan],
            "target_5d_log_return": [0.05] * 3 + [0.0] * 5,
            "realized_vol_20d": [0.01] * 8,
            "material_move_5d": [1.0] * 3 + [np.nan] * 5,
            "time_idx": list(range(8)),
            "group_id": ["copper"] * 8,
        }
    )
    with pytest.raises(ValueError, match="Unsettled trailing target_5d_log_return"):
        validate_weekly_target_contract(df_fake, mode="train", horizon=5)

    # Inference mode must catch misaligned legitimate flat 0.0-return day
    df_flat_bad = pd.DataFrame(
        {
            "target": [0.01, 0.05, 0.02],
            "target_1d_log_return": [0.0, 0.02, np.nan],
            "target_5d_log_return": [np.nan, np.nan, np.nan],
            "realized_vol_20d": [0.01] * 3,
            "material_move_5d": [np.nan] * 3,
            "time_idx": [0, 1, 2],
            "group_id": ["copper"] * 3,
        }
    )
    with pytest.raises(ValueError, match="Causal alignment broken"):
        validate_weekly_target_contract(df_flat_bad, mode="inference", horizon=5)


def test_long_term_route_paginates_past_25_unhealthy_rows(monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app import long_term_routes
    from app.long_term_models import LongTermOutlookSnapshot
    from long_term.features import build_long_term_feature_panel
    from long_term.model import LongTermModelParams, fit_and_predict_long_term_outlook

    engine = create_engine("sqlite:///:memory:")
    LongTermOutlookSnapshot.__table__.create(bind=engine)
    Session = sessionmaker(bind=engine)
    daily = _synthetic_daily_panel(n_bdays=600, seed=9)
    bundle = build_long_term_feature_panel(daily, target_symbol="HG=F")
    resp = fit_and_predict_long_term_outlook(bundle, validation={}, params=LongTermModelParams(enable_committee=False))
    healthy_payload = resp.model_dump(mode="json")
    healthy_payload["as_of_date"] = "2026-01-01"
    healthy_payload["quality_gate_passed"] = True

    try:
        with Session() as s:
            base_dt = datetime(2026, 1, 1, tzinfo=timezone.utc)
            s.add(LongTermOutlookSnapshot(symbol="HG=F", as_of_date="2026-01-01", payload_json=healthy_payload, validation_json={}, generated_at=base_dt))
            for i in range(1, 28):
                bad_payload = dict(healthy_payload)
                bad_payload["as_of_date"] = f"2026-01-{min(i+1,28):02d}"
                bad_payload["quality_gate_passed"] = False
                s.add(LongTermOutlookSnapshot(symbol="HG=F", as_of_date=f"2026-01-{min(i+1,28):02d}", payload_json=bad_payload, validation_json={}, generated_at=base_dt + timedelta(days=i)))
            s.commit()
        monkeypatch.setattr(long_term_routes, "SessionLocal", Session)
        out = long_term_routes.get_long_term_outlook("HG=F")
        assert out.status == "ok"
        assert out.as_of_date == "2026-01-01"
    finally:
        engine.dispose()


def test_sentiment_summary_daily_window_end_no_next_day_leak(monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app import main
    from app.models import Base, DailySentimentV2, NewsProcessed, NewsRaw, NewsSentimentV2
    from pipelines.market_calendar import assign_market_date

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    try:
        now = datetime.now(timezone.utc)
        today_md = assign_market_date(now)
        tomorrow_md = today_md + timedelta(days=1)
        with Session() as s:
            s.add(DailySentimentV2(date=datetime(today_md.year, today_md.month, today_md.day, tzinfo=timezone.utc), market_date=today_md, sentiment_index=0.25, news_count=3))
            s.add(DailySentimentV2(date=datetime(tomorrow_md.year, tomorrow_md.month, tomorrow_md.day, tzinfo=timezone.utc), market_date=tomorrow_md, sentiment_index=-0.99, news_count=1))
            s.commit()
        monkeypatch.setattr(main, "SessionLocal", Session)
        monkeypatch.setattr(main, "get_settings", lambda: SimpleNamespace(sentiment_horizon_days=5))
        res = main.get_sentiment_summary(days=7, recent_limit=6)
        assert res["index"] == pytest.approx(0.25, abs=1e-4)
    finally:
        engine.dispose()


def test_sentiment_and_news_endpoints_enforce_now_and_as_of_bounds(monkeypatch):
    import uuid
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app import main
    from app.models import Base, DailySentiment, NewsProcessed, NewsRaw, NewsSentimentV2

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    try:
        now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
        run_id = uuid.uuid4()
        with Session() as s:
            # 1) Legacy DailySentiment fallback must ignore future rows (before V2 rows exist)
            s.add(DailySentiment(date=now - timedelta(days=1), sentiment_index=0.33, news_count=4))
            s.add(DailySentiment(date=now + timedelta(days=1), sentiment_index=-0.88, news_count=2))
            s.commit()

        main._news_list_cache.clear()
        main._news_stats_cache.clear()
        monkeypatch.setattr(main, "SessionLocal", Session)
        monkeypatch.setattr(main, "get_settings", lambda: SimpleNamespace(sentiment_horizon_days=5))

        summary = main.get_sentiment_summary(days=7, recent_limit=6)
        assert summary["source"] == "legacy_v1"
        assert summary["index"] == pytest.approx(0.33, abs=1e-4)

        with Session() as s:
            # 2) NewsRaw/Processed/SentimentV2: one valid past row, one future-published row (fetched in past)
            r_ok = NewsRaw(
                url="https://ex.com/n-ok",
                url_hash="1" * 64,
                title="Past copper headline",
                publisher="Reuters",
                source="google_news",
                published_at=now - timedelta(hours=1),
                fetched_at=now - timedelta(minutes=30),
                run_id=run_id,
            )
            r_fut = NewsRaw(
                url="https://ex.com/n-fut",
                url_hash="2" * 64,
                title="Future-dated copper headline",
                publisher="Reuters",
                source="google_news",
                published_at=now + timedelta(hours=2),
                fetched_at=now - timedelta(minutes=30),
                run_id=run_id,
            )
            s.add_all([r_ok, r_fut])
            s.flush()
            p_ok = NewsProcessed(raw_id=r_ok.id, canonical_title="past copper headline", canonical_title_hash="a" * 64, cleaned_text="t", dedup_key="k" + "1" * 63, dedup_version="v3", run_id=run_id)
            p_fut = NewsProcessed(raw_id=r_fut.id, canonical_title="future dated copper headline", canonical_title_hash="b" * 64, cleaned_text="t", dedup_key="k" + "2" * 63, dedup_version="v3", run_id=run_id)
            s.add_all([p_ok, p_fut])
            s.flush()
            s.add(NewsSentimentV2(news_processed_id=p_ok.id, horizon_days=5, label="BULLISH", impact_score_llm=0.5, confidence_llm=0.8, confidence_calibrated=0.8, relevance_score=0.9, event_type="supply_disruption", rule_sign=1, finbert_pos=0.6, finbert_neg=0.1, finbert_neu=0.3, final_score=0.5, reasoning_json="{}"))
            s.add(NewsSentimentV2(news_processed_id=p_fut.id, horizon_days=5, label="BEARISH", impact_score_llm=-0.8, confidence_llm=0.9, confidence_calibrated=0.9, relevance_score=0.9, event_type="demand_decrease", rule_sign=-1, finbert_pos=0.1, finbert_neg=0.8, finbert_neu=0.1, final_score=-0.8, reasoning_json="{}"))
            s.commit()

        stats = main.get_news_stats(
            since_hours=24,
            label="all",
            event_type="all",
            min_relevance=0.0,
            channel="all",
            publisher=None,
            search=None,
        )
        assert stats["total_articles"] == 1
        assert stats["label_distribution"]["BULLISH"] == 1
        assert stats["label_distribution"]["BEARISH"] == 0

        feed = main.get_news_feed(
            limit=20,
            offset=0,
            since_hours=24,
            label="all",
            event_type="all",
            min_relevance=0.0,
            channel="all",
            publisher=None,
            search=None,
            as_of=now,
        )
        assert feed["total"] == 1
        assert feed["items"][0]["title"] == "Past copper headline"
    finally:
        main._news_list_cache.clear()
        main._news_stats_cache.clear()
        engine.dispose()


def test_comex_lme_arb_prober_sunday_and_inference_non_us_suffix():
    from app.inference import _extract_yfinance_live_price
    from deep_learning.data.physical_feeds import LBS_PER_METRIC_TONNE
    from long_term.features import build_long_term_feature_panel
    from screener.universe_builder.prober import _evaluate_history_df

    # 1) comex_lme_arb aligns HG=F to LME's T+1 publication lag (Thursday close vs Fri LME)
    daily = _synthetic_daily_panel(n_bdays=400, seed=17, end_date="2026-06-05")
    lme_dates = daily.index
    lme_frame = pd.DataFrame(
        {"date": lme_dates, "lme_3m_usd_t": np.full(len(lme_dates), 9000.0)}
    )
    b_base = build_long_term_feature_panel(daily, target_symbol="HG=F", lme_frame=lme_frame)
    daily_mut = daily.copy()
    daily_mut.iloc[-1, daily_mut.columns.get_loc("HG=F")] = 9.99  # mutate final Friday close (t)
    b_mut = build_long_term_feature_panel(daily_mut, target_symbol="HG=F", lme_frame=lme_frame)
    thu_hg = float(daily["HG=F"].iloc[-2])
    expected_arb = (thu_hg * LBS_PER_METRIC_TONNE - 9000.0) / 9000.0
    assert float(b_base.panel["comex_lme_arb"].iloc[-1]) == pytest.approx(expected_arb, abs=1e-6)
    assert float(b_mut.panel["comex_lme_arb"].iloc[-1]) == pytest.approx(expected_arb, abs=1e-6)

    # 2) prober._evaluate_history_df drops tz-aware Sunday-evening UTC futures bar
    idx_p = pd.date_range("2023-05-01T17:00:00Z", periods=780, freq="B")
    sun_bar = pd.DatetimeIndex(["2026-05-04T02:00:00Z"])  # Sun 2026-05-03 22:00 EDT
    df_probe = pd.concat(
        [
            pd.DataFrame({"Close": np.linspace(4.0, 5.0, len(idx_p))}, index=idx_p),
            pd.DataFrame({"Close": [999.0]}, index=sun_bar),
        ]
    ).sort_index()
    probe_res = _evaluate_history_df("HG=F", "HG=F", df_probe, min_history_days=500)
    assert probe_res.valid is True
    assert probe_res.last_date != "2026-05-04"

    # 3) _extract_yfinance_live_price threads symbol for non-US exchange timezone filtering
    # 2026-05-01T17:00:00Z is Friday 13:00 EDT in NY, but Saturday 2026-05-02 01:00 HKT in Hong Kong!
    hk_hist = pd.DataFrame(
        {"Close": [50.0, 999.0]},
        index=pd.DatetimeIndex(["2026-05-01T08:00:00Z", "2026-05-01T17:00:00Z"]),
    )

    class _FakeHKTicker:
        info: dict = {}
        fast_info = None

        def history(self, period: str = "5d"):
            return hk_hist

    assert _extract_yfinance_live_price(_FakeHKTicker(), symbol="0358.HK") == pytest.approx(50.0)


def test_foundation_prior_chronos2_wrapper_forwards_to_predict_cross_learning():
    import torch
    from deep_learning.calibration import foundation_prior as fp

    seen_calls: list[tuple[int, bool]] = []

    class _RealShapedChronos2Pipe:
        def predict(
            self,
            inputs,
            prediction_length=None,
            batch_size=256,
            context_length=None,
            cross_learning=False,
            limit_prediction_length=False,
            **kwargs,
        ):
            seen_calls.append((len(inputs), cross_learning))
            return [torch.full((1, prediction_length, 9), 100.0) for _ in inputs]

        def predict_quantiles(
            self,
            inputs,
            prediction_length=None,
            quantile_levels=None,
            **predict_kwargs,
        ):
            preds = self.predict(inputs, prediction_length=prediction_length, **predict_kwargs)
            return preds, None

    closes = np.full(300, 100.0, dtype=np.float64)
    origins = np.arange(250, 260)
    res = fp.predict_chronos2_weekly_log_quantiles(
        closes,
        origins,
        horizon=5,
        context_len=64,
        batch_size=32,
        pipeline=_RealShapedChronos2Pipe(),
        allow_runtime=True,
    )
    assert res is not None and res.shape == (10, 7)
    assert seen_calls == [(10, False)]


def test_validation_short_frame_expect_unsettled_tail():
    from deep_learning.data.validation import validate_weekly_target_contract

    short_df = pd.DataFrame(
        {
            "target": [0.01, -0.01, 0.02],
            "target_1d_log_return": [-0.01, 0.02, 0.01],
            "target_5d_log_return": [0.03, 0.02, 0.01],
            "realized_vol_20d": [0.01, 0.01, 0.01],
            "material_move_5d": [1.0, 0.0, 0.0],
            "time_idx": [0, 1, 2],
            "group_id": ["copper"] * 3,
        }
    )
    # Default short closed frame passes
    validate_weekly_target_contract(short_df, mode="train", horizon=5)
    # Explicitly expecting an unsettled trailing tail rejects finite trailing targets even when len(df) <= horizon
    with pytest.raises(ValueError, match="Unsettled trailing"):
        validate_weekly_target_contract(short_df, mode="train", horizon=5, expect_unsettled_tail=True)


def test_score_unscored_processed_articles_sets_causal_market_date_and_cutoff_version(monkeypatch):
    import uuid
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app import ai_engine
    from app.models import Base, NewsProcessed, NewsRaw, NewsSentimentV2
    from pipelines.market_calendar import CUTOFF_VERSION, assign_market_date

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    pub_at = datetime(2026, 5, 4, 10, 0, tzinfo=NY).astimezone(timezone.utc)
    fetched_at = datetime(2026, 5, 7, 10, 0, tzinfo=NY).astimezone(timezone.utc)
    try:
        with Session() as s:
            run_id = uuid.uuid4()
            raw = NewsRaw(
                url="https://ex.com/late-score",
                url_hash="9" * 64,
                title="Chilean copper mine outage cuts monthly concentrate output",
                description="Major outage disrupted copper concentrate shipments from Chile.",
                publisher="Reuters",
                published_at=pub_at,
                fetched_at=fetched_at,
                run_id=run_id,
            )
            s.add(raw)
            s.flush()
            proc = NewsProcessed(
                raw_id=raw.id,
                canonical_title="chilean copper mine outage cuts monthly concentrate output",
                canonical_title_hash="8" * 64,
                cleaned_text="Chilean copper mine outage cuts monthly concentrate output. Major outage disrupted shipments.",
                dedup_key="7" * 64,
                dedup_version="content_v3",
                language="en",
                run_id=run_id,
            )
            s.add(proc)
            s.commit()

            fake_settings = SimpleNamespace(
                sentiment_chunk_size=6,
                sentiment_horizon_days=5,
                sentiment_relevance_min=0.35,
                max_llm_articles_per_run=0,
                resolved_scoring_fast_model="fast-test",
                resolved_scoring_reliable_model="reliable-test",
            )
            monkeypatch.setattr(ai_engine, "get_settings", lambda: fake_settings)
            monkeypatch.setattr(ai_engine, "get_configured_api_keys", lambda _s: [])
            monkeypatch.setattr(
                ai_engine,
                "score_batch_with_finbert_v2",
                lambda items: {
                    int(item["id"]): {
                        "prob_positive": 0.1,
                        "prob_neutral": 0.2,
                        "prob_negative": 0.7,
                        "tone": -0.6,
                        "available": True,
                    }
                    for item in items
                },
            )
            res = ai_engine.score_unscored_processed_articles(s)
            assert res["scored_count"] == 1
            row = s.query(NewsSentimentV2).one()
            assert row.market_date == assign_market_date(fetched_at)
            assert row.market_date != assign_market_date(pub_at)
            assert row.cutoff_version == CUTOFF_VERSION
    finally:
        engine.dispose()


def test_news_batch_earlier_article_after_later_same_market_date_canonical():
    import hashlib
    import uuid
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app.models import NewsProcessed, NewsRaw
    from pipelines.processing.news import compute_content_dedup_key, process_raw_to_processed

    engine = create_engine("sqlite:///:memory:")
    for tbl in (NewsRaw.__table__, NewsProcessed.__table__):
        tbl.create(bind=engine, checkfirst=True)
    Session = sessionmaker(bind=engine)
    db = Session()
    try:
        run_id = uuid.uuid4()
        # True same-market_date (2026-05-04 before 13:00 ET) reversed-order batches
        title = "Escondida copper concentrate exports slow after port maintenance delay"
        t_late = datetime(2026, 5, 4, 16, 0, tzinfo=timezone.utc)    # 12:00 EDT
        t_early = datetime(2026, 5, 4, 14, 0, tzinfo=timezone.utc)   # 10:00 EDT
        t_mid = datetime(2026, 5, 4, 15, 0, tzinfo=timezone.utc)     # 11:00 EDT
        t_newest = datetime(2026, 5, 4, 16, 5, tzinfo=timezone.utc)  # 12:05 EDT

        r_late = NewsRaw(url="https://ex.com/blate", url_hash="1" * 64, title=title, publisher="Pub1", published_at=t_late, fetched_at=t_late, run_id=run_id)
        db.add(r_late)
        db.commit()
        stats1 = process_raw_to_processed(db, run_id)
        assert stats1["inserted"] == 1

        # Earlier same-market_date article arrives in batch 2 -> hits salted canonical|... collision branch
        r_early = NewsRaw(url="https://ex.com/bearly", url_hash="2" * 64, title=title, publisher="Pub2", published_at=t_early, fetched_at=t_early, run_id=run_id)
        db.add(r_early)
        db.commit()
        stats2 = process_raw_to_processed(db, run_id)
        assert stats2["inserted"] == 1
        assert stats2["duplicates"] == 0

        p_late = db.query(NewsProcessed).filter(NewsProcessed.raw_id == r_late.id).one()
        p_early = db.query(NewsProcessed).filter(NewsProcessed.raw_id == r_early.id).one()
        expected_dedup = compute_content_dedup_key(title, "Pub2", t_early)
        expected_salted = hashlib.sha256(f"canonical|{r_early.id}|{expected_dedup}".encode("utf-8")).hexdigest()
        assert p_early.duplicate_of_id is None
        assert p_late.duplicate_of_id is None
        assert p_early.dedup_key == expected_salted

        # Short/generic title across separate batch runs (L -> E -> M -> N) on same market_date
        gen_title = "Market Update"
        for tag, uh, ts in (
            ("gl", "3" * 64, t_late),
            ("ge", "4" * 64, t_early),
            ("gm", "5" * 64, t_mid),
            ("gn", "6" * 64, t_newest),
        ):
            db.add(NewsRaw(url=f"https://ex.com/{tag}", url_hash=uh, title=gen_title, publisher="Reuters", published_at=ts, fetched_at=ts, run_id=run_id))
            db.commit()
            process_raw_to_processed(db, run_id)

        by_url = {
            r.url.rsplit("/", 1)[-1]: p
            for p, r in db.query(NewsProcessed, NewsRaw).join(NewsRaw, NewsRaw.id == NewsProcessed.raw_id).all()
        }
        assert by_url["ge"].duplicate_of_id is None
        assert by_url["gl"].duplicate_of_id is None
        assert by_url["gm"].duplicate_of_id == by_url["ge"].id
        assert by_url["gn"].duplicate_of_id == by_url["ge"].id
    finally:
        db.close()
        engine.dispose()


def test_backtest_runner_propagates_contamination_metadata_when_strict_lt_15(tmp_path, monkeypatch):
    import json
    import torch
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app import db as app_db
    from app.models import BacktestReport
    from backtest.runner import (
        BacktestConfig,
        BacktestMetrics,
        SymbolSet,
        TFTBacktestRunner,
        _persist_tft_report_to_db,
    )
    from deep_learning.config import get_tft_config
    from deep_learning.contract import FORECAST_CONTRACT_VERSION, RETURN_SPACE, TARGET_RETURN_TYPE

    dates = pd.bdate_range("2025-11-03", periods=40)
    closes = 4.5 * np.exp(np.linspace(0.0, 0.08, len(dates)))
    eval_df = pd.DataFrame(
        {
            "target": np.concatenate([[0.0], np.diff(np.log(closes))]),
            "HG_F_ret1": np.full(len(dates), 0.001),
            "realized_vol_20d": np.full(len(dates), 0.02),
            "target_close": closes,
            "day_of_week": (dates.dayofweek.astype(float) / 4.0),
            "time_idx": np.arange(len(dates), dtype=int),
            "group_id": "copper",
        },
        index=dates,
    )
    q_levels = list(get_tft_config().model.quantiles)
    ckpt = tmp_path / "best_tft_asro.ckpt"
    ckpt.write_text("dummy")
    # test_start_date leaves <15 strict OOS rows while causing overlap contamination.
    test_start = dates[-6].date().isoformat()
    val_end = dates[-12].date().isoformat()
    meta = {
        "forecast_contract_version": FORECAST_CONTRACT_VERSION,
        "target_return_type": TARGET_RETURN_TYPE,
        "primary_horizon_days": 5,
        "return_space": RETURN_SPACE,
        "config": {"monotonic_quantile_transform": True},
        "direction_calibration": {"direction_sign_multiplier": 1, "weekly_sign_threshold": 0.0, "weekly_magnitude_scale": 1.0},
        "magnitude_calibration": {"scale": 1.0},
        "interval_calibration": {"weekly_interval_scale": 1.0},
        "hybrid_blend": {"enabled": False, "w_theta": 0.0},
        "foundation_prior": {"enabled": False},
        "split_dates": {"val_end_date": val_end, "test_start_date": test_start},
        "ensemble_checkpoints": [ckpt.name],
        "test_metrics": {"ensemble_size": 1},
    }
    (tmp_path / "tft_metadata.json").write_text(json.dumps(meta))
    (tmp_path / "conformal_calibration.json").write_text(json.dumps({"cqr_enabled": False, "global_adjustment": 0.0}))

    ordered_row = np.array([-0.02, -0.01, -0.005, 0.002, 0.007, 0.014, 0.022], dtype=np.float32)

    class _FakeModel:
        class loss:
            quantiles = q_levels
            emits_ordered_quantiles = True

        def predict(self, dl, mode="quantiles", return_y=False, **_kw):
            n_items = len(dl.dataset)
            preds = torch.tensor(ordered_row).view(1, 1, -1).repeat(n_items, 5, 1)
            if return_y:
                ys = torch.cat([b[1][0] for b in dl])
                return SimpleNamespace(output=preds, y=(ys,))
            return preds

    ds_params = {
        "time_idx": "time_idx",
        "target": "target",
        "group_ids": ["group_id"],
        "max_encoder_length": 10,
        "max_prediction_length": 5,
        "time_varying_unknown_reals": ["HG_F_ret1"],
        "time_varying_known_reals": ["day_of_week"],
        "static_categoricals": ["group_id"],
        "allow_missing_timesteps": True,
    }
    monkeypatch.setattr("deep_learning.models.tft_copper.load_tft_model", lambda _p: _FakeModel())
    monkeypatch.setattr("deep_learning.inference.predictor._checkpoint_dataset_parameters", lambda _m: ds_params)
    monkeypatch.setattr("deep_learning.inference.predictor._checkpoint_feature_contract", lambda _p: (["HG_F_ret1"], ["day_of_week"]))

    runner = TFTBacktestRunner(
        BacktestConfig(oos_start=dates[12].date().isoformat(), oos_end=dates[-1].date().isoformat())
    )
    monkeypatch.setattr(runner, "_ensure_tft_artifacts", lambda _cfg: ckpt)
    monkeypatch.setattr(runner, "_build_eval_dataframe", lambda _cfg, _feats: eval_df.copy())
    monkeypatch.setattr(runner, "_resolve_target_close_series", lambda _cfg, _df, last_known_price=float("nan"): pd.Series(closes, index=dates))

    dummy_xgb = BacktestMetrics(
        mae=0.01,
        rmse=0.012,
        n_predictions=20,
        mean_actual=0.001,
        mean_predicted=0.001,
        directional_accuracy=0.52,
        mae_vs_naive_zero=0.99,
        sharpe_ratio=0.1,
    )
    sym_set = SymbolSet(
        name="test",
        symbols=["DX-Y.NYB"],
        version="1.0",
        source_path="test.json",
        content_hash="abc123",
    )
    comp = runner.compare_with_xgboost(sym_set, xgb_metrics=dummy_xgb)
    assert comp["in_sample_contaminated"] is True
    assert comp["in_sample_overlap_windows"] > 0
    assert comp["tft_walkforward_summary"]["in_sample_contaminated"] is True
    assert comp["tft_walkforward_summary"]["oos_boundary_basis"] == "test_start_date"
    assert comp["strict_oos"]["oos_boundary_basis"] == "test_start_date"
    assert comp["strict_oos"]["n_predictions"] < 15

    engine = create_engine("sqlite:///:memory:")
    BacktestReport.__table__.create(bind=engine)
    Session = sessionmaker(bind=engine)
    monkeypatch.setattr(app_db, "SessionLocal", Session)
    try:
        _persist_tft_report_to_db(comp)
        with Session() as s:
            row = s.query(BacktestReport).one()
            assert row.summary_json["in_sample_contaminated"] is True
            assert row.summary_json["in_sample_overlap_windows"] == comp["in_sample_overlap_windows"]
            assert row.summary_json["tft_walkforward"]["oos_boundary_basis"] == "test_start_date"
    finally:
        engine.dispose()


def test_lme_upsert_and_persist_filter_weekends_and_normalize_utc(monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app import db as app_db
    from app.models import LMEWarehouseData
    from deep_learning.data.lme_warehouse import (
        load_lme_from_db,
        persist_lme_data,
        upsert_lme_warehouse_data,
    )

    df = pd.DataFrame(
        {
            "total_stock_tonnes": [150000.0, 777777.0, 999999.0, 888888.0, 152000.0, 153000.0],
            "cancelled_warrants_tonnes": [10000.0, 0.0, 0.0, 0.0, 11000.0, 12000.0],
            "on_warrant_tonnes": [140000.0, 0.0, 0.0, 0.0, 141000.0, 141000.0],
            "cancelled_ratio": [0.06, 0.0, 0.0, 0.0, 0.07, 0.08],
        },
        index=pd.Index(
            [
                pd.Timestamp("2026-05-01T15:30:00+02:00"),  # Fri -> keep as 2026-05-01
                pd.Timestamp("2026-05-02T01:00:00+02:00"),  # Sat CEST -> drop (not Fri 23:00 UTC!)
                pd.Timestamp("2026-05-02T12:00:00+00:00"),  # Sat -> drop
                pd.Timestamp("2026-05-03T12:00:00+00:00"),  # Sun -> drop
                pd.Timestamp("2026-05-04T00:00:00+01:00"),  # Mon BST midnight -> keep as 2026-05-04
                pd.Timestamp("2026-05-05T09:00:00+00:00"),  # Tue -> keep as 2026-05-05
            ],
            dtype=object,
        ),
    )
    # Also verify UTC-equivalent London BST midnight (2026-05-03T23:00:00Z -> Monday 2026-05-04) dedups properly
    df_utc_bst = pd.DataFrame(
        {"total_stock_tonnes": [155000.0]},
        index=pd.DatetimeIndex(["2026-05-03T23:00:00Z"]),
    )

    # 1) upsert_lme_warehouse_data + load_lme_from_db
    engine1 = create_engine("sqlite:///:memory:")
    LMEWarehouseData.__table__.create(bind=engine1)
    S1 = sessionmaker(bind=engine1)
    try:
        with S1() as s:
            added = upsert_lme_warehouse_data(s, df)
            dup_added = upsert_lme_warehouse_data(s, df_utc_bst)
            s.commit()
            rows = s.query(LMEWarehouseData).order_by(LMEWarehouseData.date.asc()).all()
            assert added == 3
            assert dup_added == 0
            assert [r.date.strftime("%Y-%m-%d %H:%M") for r in rows] == [
                "2026-05-01 00:00",
                "2026-05-04 00:00",
                "2026-05-05 00:00",
            ]
            loaded = load_lme_from_db(s)
            assert [ts.strftime("%Y-%m-%d") for ts in loaded.index] == [
                "2026-05-01",
                "2026-05-04",
                "2026-05-05",
            ]
    finally:
        engine1.dispose()

    # 2) persist_lme_data
    engine2 = create_engine("sqlite:///:memory:")
    LMEWarehouseData.__table__.create(bind=engine2)
    S2 = sessionmaker(bind=engine2)
    monkeypatch.setattr(app_db, "SessionLocal", S2)
    try:
        count = persist_lme_data(df)
        assert count == 3
        with S2() as s:
            rows = s.query(LMEWarehouseData).order_by(LMEWarehouseData.date.asc()).all()
            assert [r.date.strftime("%Y-%m-%d %H:%M") for r in rows] == [
                "2026-05-01 00:00",
                "2026-05-04 00:00",
                "2026-05-05 00:00",
            ]
    finally:
        engine2.dispose()


def test_validation_inference_2row_and_lt_route_string_false_flag():
    from app.long_term_models import LongTermOutlookSnapshot
    from app.long_term_routes import _row_passes_quality_gate
    from deep_learning.data.validation import validate_weekly_target_contract

    # 1) mode="inference" must check the (0 -> 1) realized transition even on a 2-row frame
    df_2row_bad = pd.DataFrame(
        {
            "target": [0.01, 0.05],
            "target_1d_log_return": [0.02, np.nan],
            "target_5d_log_return": [np.nan, np.nan],
            "realized_vol_20d": [0.01, 0.01],
            "material_move_5d": [np.nan, np.nan],
            "time_idx": [0, 1],
            "group_id": ["copper", "copper"],
        }
    )
    with pytest.raises(ValueError, match="Causal alignment broken"):
        validate_weekly_target_contract(df_2row_bad, mode="inference", horizon=5)

    # 2) _row_passes_quality_gate must reject string "false" even with empty validation_json
    bad_str_row = LongTermOutlookSnapshot(
        symbol="HG=F",
        as_of_date="2026-05-04",
        payload_json={"quality_gate_passed": "false"},
        validation_json={},
    )
    assert _row_passes_quality_gate(bad_str_row) is False


def test_trainer_emp_cutoff_and_rss_future_timestamp_clamping():
    import ast
    from pathlib import Path
    from unittest.mock import MagicMock, patch
    from app.rss_ingest import fetch_rss_feed

    # 1) Verify trainer.py computes emp_cutoff = max(0, val_end_pos - horizon) with NO +1 overshoot
    trainer_path = Path(__file__).resolve().parents[1] / "deep_learning" / "training" / "trainer.py"
    tree = ast.parse(trainer_path.read_text(encoding="utf-8"))
    found_emp_cutoff = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "emp_cutoff" for t in node.targets
        ):
            src = ast.unparse(node.value)
            assert src == "max(0, val_end_pos - int(cfg.forecast.primary_horizon_days))", src
            found_emp_cutoff = True
    assert found_emp_cutoff is True
    # Boundary semantics: last included origin `emp_cutoff - 1` settles at `val_end_pos - 1` (< val_end_pos).
    val_end_pos, horizon = 100, 5
    emp_cutoff = max(0, val_end_pos - horizon)
    assert (emp_cutoff - 1) + horizon == val_end_pos - 1

    # 2) fetch_rss_feed clamps far-future RSS timestamps (> now + 5m) to now_utc
    rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>Future Copper Article - Reuters</title>
        <link>https://news.google.com/rss/articles/fut</link>
        <pubDate>Fri, 01 Jan 2099 12:00:00 GMT</pubDate>
      </item>
    </channel></rss>"""
    mock_resp = MagicMock()
    mock_resp.content = rss_xml
    mock_resp.url = "https://news.google.com/rss/search?q=copper"
    mock_resp.headers = {"Content-Type": "application/rss+xml"}
    mock_resp.raise_for_status = MagicMock()
    before = datetime.now(timezone.utc)
    with patch("app.rss_ingest.requests.get", return_value=mock_resp):
        articles = fetch_rss_feed("https://news.google.com/rss/search?q=copper")
    after = datetime.now(timezone.utc)
    assert len(articles) == 1
    assert before - timedelta(seconds=5) <= articles[0]["published_at"] <= after + timedelta(seconds=5)
