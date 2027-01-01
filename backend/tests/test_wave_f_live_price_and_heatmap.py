"""Wave F regression tests: honest quote contract, 12-metal fallback, heatmap metadata & legacy isolation."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app import db, heatmap, inference, main
from app.instruments import SPOT_COPPER_SYMBOLS
from app.models import AnalysisSnapshot, PriceBar, TFTPredictionSnapshot


@pytest.fixture
def wave_f_session_factory(monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    for table in (PriceBar.__table__, AnalysisSnapshot.__table__, TFTPredictionSnapshot.__table__):
        table.create(bind=engine)
    Session = sessionmaker(bind=engine)
    monkeypatch.setattr(main, "SessionLocal", Session)
    monkeypatch.setattr(db, "SessionLocal", Session)
    main._LIVE_PRICE_CACHE.clear()
    main._market_prices_cache["payload"] = None
    main._market_prices_cache["ts"] = 0.0
    main._market_prices_failure_cache["payload"] = None
    main._market_prices_failure_cache["ts"] = 0.0
    inference._YFINANCE_INFO_BLOCKED_UNTIL = 0.0
    try:
        yield Session
    finally:
        main._LIVE_PRICE_CACHE.clear()
        inference._YFINANCE_INFO_BLOCKED_UNTIL = 0.0
        engine.dispose()


def _seed_weekday_bars(Session, symbol: str = "HG=F", closes: list[tuple[str, float]] = ()):
    with Session() as session:
        for iso_day, price in closes:
            session.add(
                PriceBar(
                    symbol=symbol,
                    date=datetime.fromisoformat(f"{iso_day}T16:00:00+00:00"),
                    close=price,
                )
            )
        session.commit()


def test_get_current_quote_info_statuses_and_honest_previous_close(monkeypatch, wave_f_session_factory):
    now_ts = int(datetime.now(timezone.utc).timestamp())

    # 1) LIVE (delay=0, REGULAR)
    class _LiveTicker:
        info = {
            "regularMarketPrice": 4.82,
            "regularMarketPreviousClose": 4.70,
            "regularMarketChange": 0.12,
            "regularMarketChangePercent": 2.5532,
            "regularMarketTime": now_ts - 30,
            "marketState": "REGULAR",
            "exchangeDataDelayedBy": 0,
        }

    # 2) DELAYED (delay=15, REGULAR)
    class _DelayedTicker:
        info = {
            "regularMarketPrice": 4.80,
            "regularMarketPreviousClose": 4.75,
            "regularMarketTime": now_ts - 900,
            "marketState": "REGULAR",
            "exchangeDataDelayedBy": 15,
        }

    # 3) SETTLED (CLOSED)
    class _SettledTicker:
        info = {
            "regularMarketPrice": 4.76,
            "regularMarketPreviousClose": 4.72,
            "regularMarketTime": now_ts - 3600,
            "marketState": "CLOSED",
            "exchangeDataDelayedBy": 15,
        }

    # 4) STALE (> 96h old)
    class _StaleTicker:
        info = {
            "regularMarketPrice": 4.65,
            "regularMarketPreviousClose": 4.60,
            "regularMarketTime": now_ts - 120 * 3600,
            "marketState": "REGULAR",
            "exchangeDataDelayedBy": 0,
        }

    fake_yf = SimpleNamespace(Ticker=lambda _s: _LiveTicker())
    monkeypatch.setitem(sys.modules, "yfinance", fake_yf)
    with wave_f_session_factory() as session:
        q = inference.get_current_quote(session, "HG=F")
        assert q["quote_status"] == "LIVE"
        assert q["source"] == "yfinance_info"
        assert q["previous_close"] == pytest.approx(4.70)
        assert q["change"] == pytest.approx(0.12)
        assert q["change_pct"] == pytest.approx(2.5532)
        assert q["delay_minutes"] == 0
        assert q["unit"] == "USD/lb"

        fake_yf.Ticker = lambda _s: _DelayedTicker()
        q_del = inference.get_current_quote(session, "HG=F")
        assert q_del["quote_status"] == "DELAYED"
        assert q_del["delay_minutes"] == 15
        assert q_del["change"] == pytest.approx(0.05)

        fake_yf.Ticker = lambda _s: _SettledTicker()
        q_set = inference.get_current_quote(session, "HG=F")
        assert q_set["quote_status"] == "SETTLED"

        fake_yf.Ticker = lambda _s: _StaleTicker()
        q_stale = inference.get_current_quote(session, "HG=F")
        assert q_stale["quote_status"] == "STALE"


def test_get_current_quote_fast_info_previous_close_never_marked_live(monkeypatch, wave_f_session_factory):
    _seed_weekday_bars(
        wave_f_session_factory,
        "HG=F",
        [("2026-12-29", 4.50), ("2026-12-30", 4.60)],
    )

    class _FastInfoPrevOnly:
        info = {}
        fast_info = {"previous_close": 4.60}

        def history(self, period="5d"):
            return pd.DataFrame()

    class _FastInfoIntraday:
        info = {}
        fast_info = {"last_price": 4.69, "previous_close": 4.60}

    fake_yf = SimpleNamespace(Ticker=lambda _s: _FastInfoPrevOnly())
    monkeypatch.setitem(sys.modules, "yfinance", fake_yf)
    with wave_f_session_factory() as session:
        q_prev = inference.get_current_quote(session, "HG=F")
        assert q_prev["quote_status"] == "SETTLED"
        assert q_prev["source"] == "yfinance_previous_close"
        assert q_prev["price"] == pytest.approx(4.60)
        # Must pick distinct prior bar 4.50, never self-subtract 4.60 - 4.60.
        assert q_prev["previous_close"] == pytest.approx(4.50)
        assert q_prev["change"] == pytest.approx(0.10)

        fake_yf.Ticker = lambda _s: _FastInfoIntraday()
        q_intra = inference.get_current_quote(session, "HG=F")
        assert q_intra["quote_status"] == "DELAYED"
        assert q_intra["source"] == "yfinance_fast_info"
        assert q_intra["previous_close"] == pytest.approx(4.60)
        assert q_intra["change"] == pytest.approx(0.09)

        # Weekend/pre-open fast_info returning Friday's close as last_price with previous_close=None
        # must skip Friday's identical bar and compare against Thursday (4.50), never self-subtract.
        class _FastInfoWeekendMatch:
            info = {}
            fast_info = {"last_price": 4.60}

        fake_yf.Ticker = lambda _s: _FastInfoWeekendMatch()
        q_wknd = inference.get_current_quote(session, "HG=F")
        assert q_wknd["source"] == "yfinance_fast_info"
        assert q_wknd["previous_close"] == pytest.approx(4.50)
        assert q_wknd["change"] == pytest.approx(0.10)


def test_get_current_quote_history_and_db_fallbacks_filter_weekends_and_mark_stale(
    monkeypatch,
    wave_f_session_factory,
):
    now_date = datetime.now(timezone.utc).date()
    # Pick two recent weekdays and a weekend bar after them
    d = now_date
    weekdays = []
    while len(weekdays) < 2:
        if d.weekday() < 5:
            weekdays.append(d)
        d -= timedelta(days=1)
    latest_wd, prior_wd = weekdays[0], weekdays[1]
    weekend_dt = pd.Timestamp("2026-12-27T18:00:00Z")  # Sunday

    class _HistoryTicker:
        info = {}
        fast_info = None

        def history(self, period="5d"):
            return pd.DataFrame(
                {"Close": [4.40, 4.51, 9.99]},
                index=pd.DatetimeIndex(
                    [
                        pd.Timestamp(f"{prior_wd.isoformat()}T16:00:00Z"),
                        pd.Timestamp(f"{latest_wd.isoformat()}T16:00:00Z"),
                        weekend_dt,
                    ]
                ),
            )

    fake_yf = SimpleNamespace(Ticker=lambda _s: _HistoryTicker())
    monkeypatch.setitem(sys.modules, "yfinance", fake_yf)
    with wave_f_session_factory() as session:
        q_hist = inference.get_current_quote(session, "HG=F")
        assert q_hist["source"] == "yfinance_history"
        assert q_hist["quote_status"] == "SETTLED"
        assert q_hist["price"] == pytest.approx(4.51)
        assert q_hist["previous_close"] == pytest.approx(4.40)

    # DB fallback with old bars -> STALE
    old_wd_1 = (now_date - timedelta(days=10)).isoformat()
    old_wd_2 = (now_date - timedelta(days=11)).isoformat()
    # Ensure weekdays
    for offset in range(10, 20):
        c1 = now_date - timedelta(days=offset)
        c2 = now_date - timedelta(days=offset + 1)
        if c1.weekday() < 5 and c2.weekday() < 5:
            old_wd_1, old_wd_2 = c1.isoformat(), c2.isoformat()
            break
    _seed_weekday_bars(
        wave_f_session_factory,
        "HG=F",
        [(old_wd_2, 4.10), (old_wd_1, 4.20)],
    )

    class _EmptyTicker:
        info = {}
        fast_info = None

        def history(self, period="5d"):
            return pd.DataFrame()

    fake_yf.Ticker = lambda _s: _EmptyTicker()
    with wave_f_session_factory() as session:
        q_db = inference.get_current_quote(session, "HG=F")
        assert q_db["source"] == "db_close"
        assert q_db["quote_status"] == "STALE"
        assert q_db["price"] == pytest.approx(4.20)
        assert q_db["previous_close"] == pytest.approx(4.10)
        assert q_db["as_of"] == old_wd_1

    # SPOT_COPPER_SYMBOLS SSOT path uses Twelve Data
    called = []
    monkeypatch.setattr(inference, "_fetch_twelvedata_price", lambda sym, _s: called.append(sym) or 9850.0)
    with wave_f_session_factory() as session:
        spot_sym = next(iter(SPOT_COPPER_SYMBOLS))
        q_spot = inference.get_current_quote(session, spot_sym)
        assert q_spot["source"] == "twelvedata"
        assert q_spot["quote_status"] == "LIVE"
        assert q_spot["unit"] is None
        assert called == ["XCU/USD"]


def test_live_price_http_and_ws_enriched_contract(monkeypatch, wave_f_session_factory):
    calls = []

    def _fake_quote(_session, symbol):
        calls.append(symbol)
        return {
            "symbol": symbol,
            "price": 4.91234,
            "previous_close": 4.80123,
            "change": 0.11111,
            "change_pct": 2.31421,
            "as_of": "2026-12-31T15:00:00+00:00",
            "source": "yfinance_info",
            "quote_status": "DELAYED",
            "delay_minutes": 15,
            "unit": "USD/lb",
        }

    monkeypatch.setattr(inference, "get_current_quote", _fake_quote)
    client = TestClient(main.app)

    r1 = client.get("/api/live-price?symbol=HG=F")
    r2 = client.get("/api/live-price?symbol=HG=F")
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert len(calls) == 1  # cached hit
    body = r1.json()
    assert body["price"] == 4.9123
    assert body["previous_close"] == 4.8012
    assert body["change"] == 0.1111
    assert body["change_pct"] == 2.3142
    assert body["quote_status"] == "DELAYED"
    assert body["delay_minutes"] == 15
    assert body["unit"] == "USD/lb"
    assert body["as_of"] == "2026-12-31T15:00:00+00:00"
    assert body["error"] is None

    # WebSocket initial snapshot + live tick frame enrichment
    class _FakeYahooWs:
        def __init__(self):
            self._sent = False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def send(self, _msg):
            return None

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._sent:
                raise StopAsyncIteration
            self._sent = True
            return json.dumps({"message": "encoded-tick"})

    class _FakeDecoder:
        def __init__(self, verbose=False):
            pass

        def _decode_message(self, _encoded):
            return {
                "id": "HG=F",
                "price": 4.95,
                "change": 0.15,
                "change_percent": 3.125,
                "time": 1798730000000,
                "market_hours": "REGULAR",
            }

    import websockets
    fake_yf = SimpleNamespace(AsyncWebSocket=_FakeDecoder)
    monkeypatch.setitem(sys.modules, "yfinance", fake_yf)
    monkeypatch.setattr(websockets, "connect", lambda *a, **kw: _FakeYahooWs())

    with client.websocket_connect("/ws/live-price?symbol=HG=F") as ws:
        snap = ws.receive_json()
        assert snap["quote_status"] == "DELAYED"
        assert snap["previous_close"] == 4.8012
        assert snap["change_pct"] == 2.3142
        assert snap["change_percent"] == 2.3142
        assert snap["unit"] == "USD/lb"
        sub = ws.receive_json()
        assert sub["status"] == "subscribed"
        tick = ws.receive_json()
        assert tick["quote_status"] == "LIVE"
        assert tick["previous_close"] == pytest.approx(4.8)
        assert tick["change_pct"] == pytest.approx(3.125)
        assert tick["change_percent"] == pytest.approx(3.125)
        assert tick["as_of"] is not None
        assert tick["delay_minutes"] == 0


def test_market_prices_covers_all_12_ticker_symbols_and_preserves_none_change(monkeypatch, wave_f_session_factory):
    now_ts = int(datetime.now(timezone.utc).timestamp())

    class _TickerStub:
        def __init__(self, sym):
            self.info = {
                "regularMarketPrice": 100.0 if sym != "PA=F" else 950.0,
                "regularMarketChangePercent": None if sym == "PA=F" else 1.25,
                "regularMarketTime": now_ts,
            }

    fake_yf = SimpleNamespace(
        Tickers=lambda joined: SimpleNamespace(
            tickers={s: _TickerStub(s) for s in joined.split()}
        )
    )
    monkeypatch.setitem(sys.modules, "yfinance", fake_yf)
    monkeypatch.setattr(heatmap, "_download_history_batch", lambda *_a, **_kw: (pd.DataFrame(), []))

    payload, ok = main._fetch_market_prices()
    assert ok is True
    symbols = payload["symbols"]
    for req in main._MARKET_TICKER_SYMBOLS:
        assert req in symbols
        assert symbols[req]["price"] is not None
        assert symbols[req]["date"] is not None
    # Never fabricate 0 when change_pct is missing from both info and history.
    assert symbols["PA=F"]["change"] is None

    # Single-bar history fallback must return changePercent=None and never leak 0.0 into /api/market-prices.
    one_bar = pd.DataFrame(
        {"Close": [950.0]},
        index=pd.DatetimeIndex([pd.Timestamp("2026-12-30T16:00:00Z")]),
    )
    assert heatmap._history_quotes(one_bar, ["PA=F"])["PA=F"]["changePercent"] is None
    monkeypatch.setattr(heatmap, "_download_history_batch", lambda *_a, **_kw: (one_bar, []))
    monkeypatch.setattr(heatmap, "_history_quotes", lambda _df, _syms: {"PA=F": {"price": 950.0, "changePercent": None, "asOf": "2026-12-30T16:00:00+00:00"}})
    payload_1b, ok_1b = main._fetch_market_prices()
    assert ok_1b is True
    assert payload_1b["symbols"]["PA=F"]["change"] is None


def test_broad_universe_csv_integrity_and_heatmap_metadata(monkeypatch):
    rows = heatmap._load_universe()
    tickers = [r["ticker"] for r in rows]
    assert "HG=F" in tickers
    assert tickers.count("EWZ") == 1
    assert tickers.count("EWW") == 1
    row_map = {r["ticker"]: r["category"] for r in rows}
    assert row_map["EWZ"] == "em_brazil"
    assert row_map["EWW"] == "em_mexico"
    assert "miner_gold" in heatmap.HEATMAP_GROUP_MAP
    assert "em_asia" in heatmap.HEATMAP_GROUP_MAP
    unmapped = {r["category"] for r in rows if r["category"] not in heatmap.HEATMAP_GROUP_MAP}
    assert unmapped == set()

    assert heatmap._infer_currency_and_unit("^TNX", "rates_proxy") == (None, "yield_pct")
    assert heatmap._infer_currency_and_unit("DX-Y.NYB", "macro_currency") == (None, "index_pts")
    assert heatmap._infer_currency_and_unit("AUDUSD=X", "macro_currency") == (None, "fx_rate")
    assert heatmap._infer_currency_and_unit("GLEN.L", "miner_major") == ("GBp", "currency")
    assert heatmap._infer_currency_and_unit("LUN.TO", "miner_mid") == ("CAD", "currency")
    assert heatmap._infer_currency_and_unit("2899.HK", "miner_mid") == ("HKD", "currency")
    assert heatmap._infer_currency_and_unit("S32.AX", "miner_diversified") == ("AUD", "currency")
    assert heatmap._infer_currency_and_unit("KGH.WA", "miner_major") == ("PLN", "currency")
    assert heatmap._infer_currency_and_unit("BOL.ST", "miner_mid") == ("SEK", "currency")
    assert heatmap._infer_currency_and_unit("HG=F", "commodity_base") == ("USD", "currency")

    idx = pd.date_range("2026-09-01", periods=30, freq="B")
    frame = pd.DataFrame({"Close": [100.0 * (1.01 ** i) for i in range(30)]}, index=idx)
    hq = heatmap._history_quotes(frame, ["FCX"])["FCX"]
    assert hq["dailyVolPct"] == 0.15  # constant 1% returns -> std 0 -> clamped floor 0.15
    assert hq["change3mPct"] == pytest.approx(((1.01 ** 29) - 1.0) * 100.0, abs=0.05)

    # Benchmark weight assignment when >= 5 weighted peers exist
    from app.models import HeatmapCache
    now = datetime.now(timezone.utc)
    cache = HeatmapCache(payload_json={}, cached_at=now, expires_at=now)

    class _MemQuery:
        def first(self):
            return cache

    class _MemSession:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def query(self, _m):
            return _MemQuery()

        def add(self, obj):
            pass

        def commit(self):
            pass

        def rollback(self):
            pass

    universe = [
        {"ticker": f"EQ{i}", "category": "miner_major", "source_tag": "t"}
        for i in range(5)
    ] + [{"ticker": "HG=F", "category": "commodity_base", "source_tag": "t"}]
    cols = pd.MultiIndex.from_product([[u["ticker"] for u in universe], ["Close"]])
    hist = pd.DataFrame([[10.0] * len(universe), [10.5] * len(universe)], index=pd.date_range("2026-12-28", periods=2, freq="B"), columns=cols)

    fake_yf = SimpleNamespace(
        set_tz_cache_location=lambda _p: None,
        cache=SimpleNamespace(
            get_tz_cache=lambda: SimpleNamespace(initialise=lambda: None),
            get_cookie_cache=lambda: SimpleNamespace(initialise=lambda: None),
        ),
        download=lambda **_kw: hist,
        Tickers=lambda syms: SimpleNamespace(
            tickers={
                s: SimpleNamespace(info={"marketCap": 1_000.0} if s.startswith("EQ") else {})
                for s in syms.split()
            }
        ),
    )
    monkeypatch.setattr(db, "SessionLocal", lambda: _MemSession())
    monkeypatch.setattr(db, "get_db_type", lambda: "sqlite")
    monkeypatch.setattr(heatmap, "_load_universe", lambda: universe)
    monkeypatch.setitem(sys.modules, "yfinance", fake_yf)

    heatmap.refresh_market_heatmap()
    leaves = {leaf["name"]: leaf for leaf in heatmap.flatten_heatmap_leaves(cache.payload_json)}
    assert leaves["HG=F"]["weightLabel"] == "Benchmark Weight"
    assert leaves["HG=F"]["weight"] == pytest.approx(250.0)

    # Second pass: shift peer marketCaps to 2000.0 and add 2 more futures;
    # synthetic Benchmark Weight items from Run 1 must NOT freeze or pull median_w down.
    universe_r2 = universe + [
        {"ticker": "GC=F", "category": "commodity_precious", "source_tag": "t"},
        {"ticker": "SI=F", "category": "commodity_precious", "source_tag": "t"},
    ]
    cols_r2 = pd.MultiIndex.from_product([[u["ticker"] for u in universe_r2], ["Close"]])
    hist_r2 = pd.DataFrame(
        [[10.0] * len(universe_r2), [10.5] * len(universe_r2)],
        index=pd.date_range("2026-12-28", periods=2, freq="B"),
        columns=cols_r2,
    )
    caps_r2 = {"EQ0": 1000.0, "EQ1": 1000.0, "EQ2": 2000.0, "EQ3": 2000.0, "EQ4": 2000.0}
    fake_yf_r2 = SimpleNamespace(
        set_tz_cache_location=lambda _p: None,
        cache=SimpleNamespace(
            get_tz_cache=lambda: SimpleNamespace(initialise=lambda: None),
            get_cookie_cache=lambda: SimpleNamespace(initialise=lambda: None),
        ),
        download=lambda **_kw: hist_r2,
        Tickers=lambda syms: SimpleNamespace(
            tickers={
                s: SimpleNamespace(info={"marketCap": caps_r2[s]} if s in caps_r2 else {})
                for s in syms.split()
            }
        ),
    )
    # Age cached metadata past the 24h TTL so Run 2 actually re-fetches peer marketCaps.
    stale_ts = now - timedelta(hours=25)
    cache.cached_at = stale_ts
    for leaf_node in heatmap.flatten_heatmap_leaves(cache.payload_json):
        leaf_node["metadataAsOf"] = stale_ts.isoformat()

    monkeypatch.setattr(heatmap, "_load_universe", lambda: universe_r2)
    monkeypatch.setitem(sys.modules, "yfinance", fake_yf_r2)

    heatmap.refresh_market_heatmap()
    leaves_r2 = {leaf["name"]: leaf for leaf in heatmap.flatten_heatmap_leaves(cache.payload_json)}
    # Median of [1000, 1000, 2000, 2000, 2000] = 2000 -> 0.25 * 2000 = 500 (not dragged down by Run 1's 250).
    for fut in ("HG=F", "GC=F", "SI=F"):
        assert leaves_r2[fut]["weightLabel"] == "Benchmark Weight"
        assert leaves_r2[fut]["weight"] == pytest.approx(500.0)


def test_predictor_risk_level_is_5d_first(monkeypatch):
    from deep_learning.inference import predictor as pred_mod

    class _FakePredictor:
        cfg = SimpleNamespace(
            forecast=SimpleNamespace(
                neutral_return_threshold=0.003,
                strong_signal_threshold=0.0085,
                t1_direction_threshold=0.002,
            )
        )

        def get_model_metadata(self, _session):
            return {"metrics": {}}

        def predict(self, _session, _symbol, include_explain=False):
            return self._payload

    fake_pred = _FakePredictor()
    monkeypatch.setattr(pred_mod, "get_tft_predictor", lambda: fake_pred)

    # Case 1: volatility_stress HIGH_STRESS overrides low T+1 volatility_estimate (0.005)
    fake_pred._payload = {
        "weekly_return": 0.01,
        "predicted_return_median": 0.001,
        "volatility_estimate": 0.005,
        "weekly_return_q10_calibrated": -0.02,
        "weekly_return_q90_calibrated": 0.04,
        "volatility_stress": {"enabled": True, "regime": "HIGH_STRESS"},
    }
    res1 = pred_mod.generate_tft_analysis(None, "HG=F")
    assert res1["risk_level"] == "HIGH"

    # Case 2: 5D cone width overrides T+1 vol when stress disabled
    fake_pred._payload = {
        "weekly_return": 0.001,
        "predicted_return_median": 0.001,
        "volatility_estimate": 0.005,  # would be LOW under legacy T+1
        "weekly_return_q10_calibrated": -0.07,
        "weekly_return_q90_calibrated": 0.08,  # width 0.15 / 2.912 = 0.0515 > 0.045 -> HIGH
        "volatility_stress": {"enabled": False, "regime": "CALM"},
    }
    res2 = pred_mod.generate_tft_analysis(None, "HG=F")
    assert res2["risk_level"] == "HIGH"
    assert res2["weekly_forecast"]["regime"] == "high_vol_range"


def test_legacy_analysis_and_consensus_headers_and_deprecation(wave_f_session_factory):
    client = TestClient(main.app)

    r_analysis = client.get("/api/analysis?symbol=HG=F")
    assert r_analysis.status_code == 200
    assert r_analysis.headers["x-coppermind-legacy-contract"] == "t+1-diagnostic"

    r_cons = client.get("/api/analysis/consensus?symbol=HG=F")
    assert r_cons.status_code == 200
    assert r_cons.headers["x-coppermind-legacy-contract"] == "t+1-5d-legacy-consensus"

    openapi = main.app.openapi()
    assert openapi["paths"]["/api/analysis"]["get"]["deprecated"] is True
    assert openapi["paths"]["/api/analysis/consensus"]["get"]["deprecated"] is True
    assert not hasattr(main, "_tft_cache")
