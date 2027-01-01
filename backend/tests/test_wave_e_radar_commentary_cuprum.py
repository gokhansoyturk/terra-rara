"""Wave E regression tests: Catalyst Radar, IFM, XAI deltas, Commentary, Cuprum Memory & Companion."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app import commentary as commentary_module
from app import cuprum_memory as cm
from app import ifm_client
from app import main as main_module
from app.catalyst_radar import build_catalyst_radar
from app.companion import _parse_commentary_sections_fallback, build_companion_state
from app.db import Base
from app.models import (
    AICommentary,
    CuprumDateNote,
    NewsProcessed,
    NewsRaw,
    NewsSentimentV2,
    PriceBar,
    TFTModelMetadata,
    TFTPredictionSnapshot,
)
from app.sentiment import compute_sentiment_context
from app.settings import Settings
from app.tft_explain import _recent_kind


def _make_memory_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    return engine, sessionmaker(bind=engine)


def _insert_article(
    session,
    *,
    idx: int,
    published_at: datetime,
    publisher: str,
    event_type: str,
    impact: float,
    final_score: float | None = None,
    relevance: float = 0.90,
    confidence: float = 0.85,
    title: str | None = None,
):
    raw = NewsRaw(
        url=f"https://example.com/we-{idx}",
        url_hash=f"we-uh-{idx:057d}",
        title=title or f"Copper wire {idx}: {event_type}",
        source="newsapi",
        publisher=publisher,
        published_at=published_at,
    )
    session.add(raw)
    session.flush()
    proc = NewsProcessed(
        raw_id=raw.id,
        canonical_title=raw.title,
        canonical_title_hash=f"we-th-{idx:057d}",
        dedup_key=f"we-dk-{idx:057d}",
        language="en",
    )
    session.add(proc)
    session.flush()
    eff_final = impact * 0.9 if final_score is None else final_score
    session.add(
        NewsSentimentV2(
            news_processed_id=proc.id,
            horizon_days=5,
            label="BULLISH" if impact > 0.15 else ("BEARISH" if impact < -0.15 else "NEUTRAL"),
            impact_score_llm=impact,
            confidence_llm=confidence,
            confidence_calibrated=confidence,
            relevance_score=relevance,
            event_type=event_type,
            rule_sign=1 if impact > 0 else (-1 if impact < 0 else 0),
            final_score=eff_final,
            finbert_pos=0.7 if impact > 0 else 0.1,
            finbert_neu=0.2,
            finbert_neg=0.1 if impact > 0 else 0.7,
        )
    )
    session.flush()


def test_sentiment_context_ssot():
    ctx = compute_sentiment_context(0.35, [0.10, 0.15, 0.20, 0.25, 0.30, 0.05])
    # Uses trailing 5 prior values: mean(0.15, 0.20, 0.25, 0.30, 0.05) = 0.19 -> 0.35 - 0.19 = 0.16
    assert ctx["sentiment_momentum_5d"] == pytest.approx(0.16, abs=1e-4)
    assert ctx["crowding_regime"] == "CROWDED_BULLISH"
    assert ctx["contrarian_caution"] is True

    bal = compute_sentiment_context(0.05, [float("nan"), None])
    assert bal["sentiment_momentum_5d"] == 0.0
    assert bal["crowding_regime"] == "BALANCED"
    assert bal["contrarian_caution"] is False


def test_catalyst_radar_serializes_distinct_sources_24h_and_neutral_band():
    engine, Session = _make_memory_session()
    now = datetime(2026, 11, 27, 15, 0, tzinfo=timezone.utc)  # Fri 10:00 ET
    try:
        with Session() as session:
            # 2 sources in last 24h + 2 older sources (24..72h) -> distinct_sources=4, distinct_sources_24h=2
            _insert_article(session, idx=1, published_at=now - timedelta(hours=2), publisher="Reuters", event_type="supply_disruption", impact=0.80)
            _insert_article(session, idx=2, published_at=now - timedelta(hours=4), publisher="Bloomberg", event_type="supply_disruption", impact=0.75)
            _insert_article(session, idx=3, published_at=now - timedelta(hours=36), publisher="FT", event_type="supply_disruption", impact=0.70)
            _insert_article(session, idx=4, published_at=now - timedelta(hours=40), publisher="WSJ", event_type="supply_disruption", impact=0.72)

            # Opposing balanced cluster: avg_imp ~ 0.0 -> must be NEUTRAL (not BULLISH)
            _insert_article(session, idx=5, published_at=now - timedelta(hours=3), publisher="PubA", event_type="policy_support", impact=0.65, final_score=0.65)
            _insert_article(session, idx=6, published_at=now - timedelta(hours=4), publisher="PubB", event_type="policy_support", impact=-0.65, final_score=-0.65)
            session.commit()

            radar = build_catalyst_radar(session, now=now, horizon_days=5)
            by_type = {c["event_type"]: c for c in radar["active_clusters"]}
            sup = by_type["supply_disruption"]
            assert sup["distinct_sources"] == 4
            assert sup["distinct_sources_24h"] == 2
            assert sup["corroborated"] is True
            assert by_type["policy_support"]["direction"] == "NEUTRAL"
    finally:
        engine.dispose()


def test_catalyst_radar_ny_baseline_no_early_morning_suppression():
    engine, Session = _make_memory_session()
    # Thu 06:00 ET (11:00 UTC) — early incomplete session with only 1 wire so far,
    # after a completed Wed with 6 wires vs baseline 2 wires/day.
    now = datetime(2026, 11, 26, 11, 0, tzinfo=timezone.utc)
    try:
        with Session() as session:
            idx = 100
            cursor = datetime(2026, 11, 22, 16, 0, tzinfo=timezone.utc)
            seeded = 0
            while seeded < 10:
                if cursor.weekday() < 5:
                    for p in range(2):
                        _insert_article(
                            session,
                            idx=idx,
                            published_at=cursor - timedelta(minutes=p * 15),
                            publisher=f"BasePub{p}",
                            event_type="demand_increase",
                            impact=0.25,
                        )
                        idx += 1
                    seeded += 1
                cursor -= timedelta(days=1)
            # Completed Wednesday inside active 72h window: 6 distinct publishers
            for p in range(6):
                _insert_article(
                    session,
                    idx=idx + p,
                    published_at=datetime(2026, 11, 25, 16, 0, tzinfo=timezone.utc) - timedelta(minutes=p * 10),
                    publisher=f"WedPub{p}",
                    event_type="demand_increase",
                    impact=0.30,
                )
            # Partial Thursday early morning: 1 publisher (must NOT drag burst_z down)
            _insert_article(
                session,
                idx=idx + 20,
                published_at=now - timedelta(minutes=30),
                publisher="EarlyPub",
                event_type="demand_increase",
                impact=0.30,
            )
            session.commit()

            radar = build_catalyst_radar(session, now=now, horizon_days=5)
            assert radar["publisher_burst_z"] is not None
            assert radar["publisher_burst_z"] > 2.0
    finally:
        engine.dispose()


def test_ifm_client_rejects_reasoning_only_empty_content(monkeypatch):
    class FakeResp:
        status_code = 200
        text = "{}"

        def json(self):
            return {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {
                            "content": "",
                            "reasoning": '{"draft": "internal chain of thought"}',
                        },
                    }
                ]
            }

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            return FakeResp()

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
    cfg = Settings(ifm_api_key="test-key", ifm_model="IFM/K2-Horizon-375B-A23B")
    with pytest.raises(ifm_client.IFMError) as exc_info:
        asyncio.run(ifm_client.create_ifm_chat_completion([{"role": "user", "content": "hi"}], settings=cfg))
    assert exc_info.value.category == "empty_response"


def test_tft_explain_stationary_features_use_abs_kind():
    assert _recent_kind("HG=F_ema_fast_slow_spread", "Trend") == "abs"
    assert _recent_kind("DX_Y_NYB_price_sma_ratio", "Macro") == "abs"
    assert _recent_kind("close_sma_20_ratio", "Trend") == "abs"
    assert _recent_kind("signed_vol_ratio", "Volatility") == "abs"
    assert _recent_kind("HG=F_close", "Price") == "pct"


def test_commentary_validator_and_prompt_honesty():
    # Simple return label in prompt (not cumulative log return)
    block = commentary_module._build_tft_xai_prompt_block(
        {"primary_forecast_return": 0.012, "direction": "BULLISH", "risk_level": "MEDIUM"},
        {"horizon_label": "5-day cumulative log return (primary)"},
    )
    assert "(5-day simple return)" in block

    # Pure 5D fallback avoids single dollar target
    fb_en = commentary_module._build_commentary_template_fallback(
        current_price=5.0,
        baseline_price=4.95,
        predicted_price=5.12,
        predicted_return=0.034,
        sentiment_index=0.0,
        sentiment_label="Neutral",
        top_influencers=[],
        news_count=20,
        tft_explain={
            "variable_selection": {
                "encoder": [
                    {"feature": "DX_Y_NYB_ret1", "weight": 0.35, "label": "US Dollar 1D"},
                ]
            }
        },
        tft_summary={"primary_forecast_return": 0.034, "primary_forecast_q10": -0.02, "primary_forecast_q90": 0.06, "direction": "BULLISH", "risk_level": "MEDIUM"},
    )
    assert "5-day target price:" not in fb_en
    assert "calibrated 80% swing range" in fb_en

    fb_tr = commentary_module._build_turkish_fallback_translation(
        current_price=5.0,
        baseline_price=4.95,
        predicted_price=5.12,
        predicted_return=0.034,
        sentiment_index=0.0,
        sentiment_label="Neutral",
        news_count=20,
        tft_summary={"primary_forecast_return": 0.034},
    )
    assert "model hedefi" not in " ".join(fb_tr["opportunities"]).lower()
    assert "%80 salınım bandı" in " ".join(fb_tr["opportunities"])

    # Directional routing: bullish supply disruption -> opportunities; bearish LT & catalyst -> risks;
    # news_count=171 must NOT be framed as a sample-size limitation.
    fb_routed = commentary_module._build_turkish_fallback_translation(
        current_price=5.98,
        baseline_price=5.49,
        predicted_price=5.55,
        predicted_return=0.011,
        sentiment_index=0.42,
        sentiment_label="Bullish",
        news_count=171,
        tft_summary={"primary_forecast_return": 0.011},
        long_term_summary={
            "horizons": {
                "20D": {"stance": "BEARISH"},
                "60D": {"stance": "NEUTRAL"},
                "120D": {"stance": "BEARISH"},
            }
        },
        catalyst_summary={
            "status": "ACTIVE",
            "dominant_cluster": {
                "event_type": "supply_disruption",
                "label": "Arz Kesintisi",
                "direction": "BULLISH",
            },
        },
    )
    opp_text = " ".join(fb_routed["opportunities"])
    risk_text = " ".join(fb_routed["risks"])
    assert "boğa yönlü Arz Kesintisi" in opp_text
    assert "Arz Kesintisi" not in risk_text
    assert "20D, 120D vadeleri ayı" in risk_text
    assert "20D" not in opp_text and "120D" not in opp_text
    assert "171 haber" not in risk_text

    # Bearish catalyst routes to risks, and small sample (<20) triggers narrow-sample caution
    fb_bear_cat = commentary_module._build_turkish_fallback_translation(
        current_price=5.0,
        baseline_price=5.0,
        predicted_price=4.9,
        predicted_return=-0.02,
        sentiment_index=-0.35,
        sentiment_label="Bearish",
        news_count=12,
        catalyst_summary={
            "status": "ACTIVE",
            "dominant_cluster": {
                "event_type": "demand_shock",
                "label": "Talep Daralması",
                "direction": "BEARISH",
            },
        },
    )
    assert "ayı yönlü Talep Daralması" in " ".join(fb_bear_cat["risks"])
    assert "Talep Daralması" not in " ".join(fb_bear_cat["opportunities"])
    assert "12 haber" in " ".join(fb_bear_cat["risks"])

    # Verify LLM prompt text enforces strict RISKS vs OPPORTUNITIES separation
    captured_prompts = []

    async def fake_ifm_chat(messages, **_kwargs):
        captured_prompts.append(messages[-1]["content"])
        raise RuntimeError("abort_after_capture")

    import asyncio

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(commentary_module, "get_configured_ifm_key", lambda _s: "fake-key")
        mp.setattr("app.ifm_client.create_ifm_chat_completion", fake_ifm_chat)
        mp.setattr(commentary_module, "get_configured_gemini_key", lambda _s: None)
        mp.setattr(commentary_module, "get_configured_api_keys", lambda _s: [])
        asyncio.run(
            commentary_module._generate_commentary_and_stance(
                current_price=5.98,
                baseline_price=5.49,
                predicted_price=5.55,
                predicted_return=0.011,
                sentiment_index=0.42,
                sentiment_label="Bullish",
                top_influencers=[],
                news_count=171,
            )
        )
    assert len(captured_prompts) == 1
    p = captured_prompts[0]
    assert "Strict separation & zero duplication" in p
    assert "ONLY cite news count as a reliability limitation when news_count < 20" in p
    assert "NEVER cite raw neutral encoder attention/focus weights" in p

    # Validator rejects raw field leaks and out-of-band dollar hallucination
    with pytest.raises(ValueError, match="leaked internal field"):
        commentary_module._validate_commentary_output(
            "SYNTHESIS: return_1d_pct spiked sharply.", None, current_price=5.0
        )
    with pytest.raises(ValueError, match="dollar hallucination"):
        commentary_module._validate_commentary_output(
            "SYNTHESIS: Copper surged toward $99.00 on speculation.", None, current_price=5.0
        )

    # Validator drops sign-inverted & $-containing memory_notes while preserving valid note
    cuprum = {
        "mood": "tempered_neutral",
        "memory_notes": {
            "2026-12-01": "Copper rallied sharply on supply news.",
            "2026-12-02": "Copper touched $5.10 on tight stocks.",
            "2026-12-03": "A modest pullback unfolded inside the 5-day advance.",
        },
    }
    raw = f"SYNTHESIS: Balanced market.\n\nCUPRUM DIALOGUE:\n{json.dumps(cuprum)}"
    cleaned, cleaned_daily = commentary_module._validate_commentary_output(
        raw,
        cuprum,
        current_price=5.0,
        memory_anchor_context={
            "2026-12-01": {"return_1d_pct": -1.4},
            "2026-12-02": {"return_1d_pct": 0.8},
            "2026-12-03": {"return_1d_pct": -0.9},
        },
    )
    assert list(cleaned_daily["memory_notes"].keys()) == ["2026-12-03"]
    assert "2026-12-01" not in cleaned


def test_cuprum_memory_en_precomputed_validation_refund_and_quality_gate(monkeypatch):
    cm.reset_rate_limit_state()
    engine, Session = _make_memory_session()
    try:
        with Session() as session:
            target_dt = (datetime.now(timezone.utc) - timedelta(days=4)).date()
            while target_dt.weekday() >= 5:
                target_dt -= timedelta(days=1)
            target = target_dt.isoformat()
            prev_dt = target_dt - timedelta(days=1)
            while prev_dt.weekday() >= 5:
                prev_dt -= timedelta(days=1)

            for d_obj, px in [(prev_dt, 5.0), (target_dt, 4.90)]:  # -2.0% down day
                session.add(
                    PriceBar(
                        symbol="HG=F",
                        date=datetime(d_obj.year, d_obj.month, d_obj.day, 16, 0, tzinfo=timezone.utc),
                        open=px,
                        high=px * 1.01,
                        low=px * 0.99,
                        close=px,
                        volume=1000.0,
                    )
                )

            # Seed one non_copper and one copper headline
            _insert_article(
                session,
                idx=201,
                published_at=datetime(target_dt.year, target_dt.month, target_dt.day, 12, 0, tzinfo=timezone.utc),
                publisher="SpamWire",
                event_type="non_copper",
                impact=0.0,
                title="Non-copper smartphone launch",
            )
            _insert_article(
                session,
                idx=202,
                published_at=datetime(target_dt.year, target_dt.month, target_dt.day, 12, 30, tzinfo=timezone.utc),
                publisher="Reuters",
                event_type="demand_decrease",
                impact=-0.6,
                title="Copper demand softens on weak factory orders",
            )

            # Seed one healthy snapshot aligned to promoted model + one newer unhealthy snapshot
            meta = TFTModelMetadata(
                symbol="HG=F",
                checkpoint_path="models/tft.ckpt",
                trained_at=datetime.now(timezone.utc) - timedelta(hours=3),
                quality_gate_passed=True,
            )
            session.add(meta)
            session.flush()
            session.add(
                TFTPredictionSnapshot(
                    symbol="HG=F",
                    reference_price_date=target,
                    generated_at=datetime.now(timezone.utc) - timedelta(hours=2),
                    payload_json={"is_forecast_healthy": True},
                    explain_json={"attention": {"series": [{"date": target, "weight": 0.123}]}},
                )
            )
            session.add(
                TFTPredictionSnapshot(
                    symbol="HG=F",
                    reference_price_date=target,
                    generated_at=datetime.now(timezone.utc),
                    payload_json={"is_forecast_healthy": False, "quality_gate_passed": False},
                    explain_json={"attention": {"series": [{"date": target, "weight": 0.999}]}},
                )
            )
            session.commit()

            ctx = cm.build_single_date_context(session, "HG=F", target)
            assert ctx["headlines"] == ["Copper demand softens on weak factory orders"]
            assert ctx["attention_weight_pct"] == pytest.approx(12.3, abs=0.1)

            # Reject sign-inverted LLM note and refund quota (never poison CuprumDateNote)
            async def bad_llm(*args, **kwargs):
                return json.dumps({"note": "Copper surged higher on optimism."}), {}

            monkeypatch.setattr(cm, "get_configured_gemini_key", lambda settings=None: "k")
            monkeypatch.setattr(cm, "get_configured_api_keys", lambda settings=None: [])
            monkeypatch.setattr(cm, "create_gemini_json_completion", bad_llm)
            cfg = Settings(gemini_api_key="k")
            res = asyncio.run(
                cm.explain_cuprum_date(session, symbol="HG=F", target_date_str=target, locale="en", client_ip="8.8.8.8", settings=cfg)
            )
            assert res["source"] == "deterministic_fallback"
            assert session.query(CuprumDateNote).count() == 0
            assert cm._daily_bucket["count"] == 0

            # EN Tier-1 precomputed hit via stored CUPRUM DIALOGUE JSON (zero LLM calls)
            session.add(
                AICommentary(
                    symbol="HG=F",
                    commentary=(
                        "SYNTHESIS: Steady.\nThis is NOT financial advice.\n\n"
                        f'CUPRUM DIALOGUE:\n{{"memory_notes": {{"{target}": "Precomputed EN memory note."}}}}'
                    ),
                    ai_stance="NEUTRAL",
                    generation_mode="ifm_k2",
                )
            )
            session.commit()
            hit = asyncio.run(
                cm.explain_cuprum_date(session, symbol="HG=F", target_date_str=target, locale="en", client_ip="8.8.8.8", settings=cfg)
            )
            assert hit["source"] == "precomputed"
            assert hit["cached"] is True
            assert hit["note"] == "Precomputed EN memory note."
    finally:
        engine.dispose()


def test_companion_fallback_cuprum_and_commentary_endpoint_enrichment(monkeypatch):
    parsed = _parse_commentary_sections_fallback(
        'SYNTHESIS: Balanced.\nCUPRUM DIALOGUE:\n{"headline": "Flat week", "mood": "tempered_neutral"}',
        None,
    )
    assert parsed["cuprum_daily"] == {"headline": "Flat week", "mood": "tempered_neutral"}

    state = build_companion_state(
        symbol="HG=F",
        commentary_record=None,
        tft_payload={
            "direction": "BULLISH",
            "risk_level": "LOW",
            "tactical_5d": {"enabled": True, "signal_active": False, "stance": "RANGE_BOUND"},
            "volatility_stress": {"enabled": True, "regime": "HIGH_STRESS"},
        },
    )
    assert state["stance"] == "NEUTRAL"
    assert state["energy"] == "volatile"

    engine, Session = _make_memory_session()
    try:
        with Session() as session:
            session.add(
                AICommentary(
                    symbol="HG=F",
                    commentary="SYNTHESIS: Stale brief.\nThis is NOT financial advice.",
                    ai_stance="BULLISH",
                    generation_mode="ifm_k2",
                    generated_at=datetime.now(timezone.utc) - timedelta(hours=36),
                )
            )
            session.commit()
        monkeypatch.setattr(main_module, "SessionLocal", Session)
        client = TestClient(main_module.app)
        resp = client.get("/api/commentary?symbol=HG=F")
        assert resp.status_code == 200
        body = resp.json()
        assert body["stance_basis"] == "news_sentiment"
        assert body["is_stale"] is True
        assert body["commentary_age_hours"] >= 35.0
        assert "model_stance" in body
    finally:
        engine.dispose()


def test_wave_e_round2_audit_regressions():
    from app.sentiment import _finite
    from pipelines.market_calendar import assign_market_date, market_close_utc

    # NB8: bool rejected by _finite
    assert _finite(True) is None
    assert _finite(False) is None

    # Blocking #3: return-space consistency across all prompt blocks
    block = commentary_module._build_tft_xai_prompt_block(
        {"primary_forecast_return": 0.01, "direction": "BULLISH", "risk_level": "MEDIUM"},
        None,
    )
    assert "simple-return outlook (converted from the internal cumulative log-return target)" in block
    assert "5-day simple return" in block
    assert "simple returns converted" in commentary_module._TFT_FRAMEWORK_INSTRUCTIONS

    # NB7: empty cuprum_daily shell stripped when all non-mood slots leak $
    bad_daily = {"mood": "tempered_neutral", "greeting": "Target $99.00", "drivers_reply": "vol_ratio spiked"}
    raw = f"SYNTHESIS: Balanced market.\n\nCUPRUM DIALOGUE:\n{json.dumps(bad_daily)}"
    cleaned, cleaned_daily = commentary_module._validate_commentary_output(raw, bad_daily, current_price=5.0)
    assert cleaned_daily is None
    assert "CUPRUM DIALOGUE:" not in cleaned

    # Blocking #4: decaying 72h start-boundary spike does NOT pin publisher_burst_z high over calm full_active days
    engine, Session = _make_memory_session()
    # Thu 12:00 ET (17:00 UTC) -> window_start is Mon 12:00 ET (17:00 UTC)
    now = datetime(2026, 12, 31, 17, 0, tzinfo=timezone.utc)
    try:
        with Session() as session:
            idx = 500
            # Baseline: 10 NY weekdays prior to Mon 2026-12-28 with 2 publishers/day
            cursor = datetime(2026, 12, 25, 17, 0, tzinfo=timezone.utc)
            seeded = 0
            while seeded < 10:
                if cursor.weekday() < 5:
                    for p in range(2):
                        _insert_article(
                            session,
                            idx=idx,
                            published_at=cursor - timedelta(minutes=p * 10),
                            publisher=f"Base{p}",
                            event_type="demand_increase",
                            impact=0.25,
                        )
                        idx += 1
                    seeded += 1
                cursor -= timedelta(days=1)
            # Decaying Mon tail (window_start_ny_date = 2026-12-28): 12 publishers at 13:00 ET (18:00 UTC)
            for p in range(12):
                _insert_article(
                    session,
                    idx=idx + p,
                    published_at=datetime(2026, 12, 28, 18, 0, tzinfo=timezone.utc) - timedelta(minutes=p * 2),
                    publisher=f"MonBurst{p}",
                    event_type="demand_increase",
                    impact=0.25,
                )
            # Calm full_active days Tue 12/29 & Wed 12/30: 2 publishers each
            for d_day in (29, 30):
                for p in range(2):
                    _insert_article(
                        session,
                        idx=idx + 50 + d_day * 10 + p,
                        published_at=datetime(2026, 12, d_day, 17, 0, tzinfo=timezone.utc) - timedelta(minutes=p * 10),
                        publisher=f"Calm{p}",
                        event_type="demand_increase",
                        impact=0.25,
                    )
            # Calm Thu 12/31 intraday: 1 publisher
            _insert_article(
                session,
                idx=idx + 999,
                published_at=datetime(2026, 12, 31, 16, 0, tzinfo=timezone.utc),
                publisher="ThuOne",
                event_type="demand_increase",
                impact=0.25,
            )
            session.commit()
            radar = build_catalyst_radar(session, now=now, horizon_days=5)
            # Mean of full_active [2, 2] = 2.0 == baseline mu 2.0 -> z-score must be ~0.0, NOT +6.0!
            assert radar["publisher_burst_z"] is not None
            assert radar["publisher_burst_z"] < 0.5

            # Blocking #5 contract sanity: upper bound excludes future-dated DailySentimentV2 rows
            today_md = assign_market_date(now)
            assert market_close_utc(today_md) >= now
    finally:
        engine.dispose()

