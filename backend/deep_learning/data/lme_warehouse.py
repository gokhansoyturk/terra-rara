"""
LME Warehouse Stock Data Pipeline.

Fetches London Metal Exchange copper warehouse inventory data and computes
physical-market features that capture supply/demand dynamics invisible to
pure price-based indicators:

- Total stock levels and change velocity
- Cancelled warrant ratio (leading indicator of physical demand)
- Inventory depletion rate

Data sources (in priority order):
    1. Nasdaq Data Link (formerly Quandl) - LME/PR_CU dataset
    2. Fallback: synthetic features derived from price-volume patterns
"""

from __future__ import annotations

import logging
import os
from datetime import date, datetime, timedelta, timezone
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from deep_learning.config import LMEConfig, get_tft_config

logger = logging.getLogger(__name__)

NON_STATIONARY_LME_FEATURES: frozenset[str] = frozenset(
    {
        "lme_stock_total",
        "lme_stock_change_1d",
        "lme_stock_change_5d",
        "lme_stock_change_10d",
        "lme_stock_change_20d",
        "lme_depletion_rate",
    }
)
PROXY_LME_FEATURES: tuple[str, ...] = (
    "proxy_vol_zscore",
    "proxy_vol_spike",
    "proxy_vol_price_interaction",
    "proxy_momentum_spread",
)


def _lme_local_date(ts) -> Optional[date]:
    """Resolve LME exchange-local trading date (Europe/London) without UTC-midnight drift."""
    from app.price_utils import exchange_local_date

    return exchange_local_date(ts, "LME.L")


def load_lme_from_db(
    session,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """Load persisted LME warehouse records from ``lme_warehouse_data`` if present."""
    if session is None or not hasattr(session, "query"):
        return pd.DataFrame()
    try:
        from app.models import LMEWarehouseData

        query = session.query(
            LMEWarehouseData.date,
            LMEWarehouseData.total_stock_tonnes,
            LMEWarehouseData.cancelled_warrants_tonnes,
            LMEWarehouseData.on_warrant_tonnes,
            LMEWarehouseData.cancelled_ratio,
        )
        if start_date is not None:
            start_ts = pd.Timestamp(start_date)
            if start_ts.tzinfo is None:
                start_ts = start_ts.tz_localize("UTC")
            query = query.filter(LMEWarehouseData.date >= start_ts.to_pydatetime())
        if end_date is not None:
            end_ts = pd.Timestamp(end_date)
            if end_ts.tzinfo is None:
                end_ts = end_ts.tz_localize("UTC")
            query = query.filter(LMEWarehouseData.date <= end_ts.to_pydatetime())

        rows = query.order_by(LMEWarehouseData.date.asc()).all()
        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(
            rows,
            columns=[
                "date",
                "total_stock_tonnes",
                "cancelled_warrants_tonnes",
                "on_warrant_tonnes",
                "cancelled_ratio",
            ],
        )
        df["date"] = [_lme_local_date(ts) for ts in df["date"]]
        df = df.dropna(subset=["date"])
        df = df.loc[df["date"].map(lambda d: d.weekday() < 5)]
        df["date"] = pd.DatetimeIndex([pd.Timestamp(d) for d in df["date"]])
        df = df.drop_duplicates(subset=["date"], keep="last")
        df = df.set_index("date").sort_index()
        numeric_cols = [
            "total_stock_tonnes",
            "cancelled_warrants_tonnes",
            "on_warrant_tonnes",
            "cancelled_ratio",
        ]
        df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
        if "cancelled_ratio" in df.columns and df["cancelled_ratio"].isna().all():
            stock = df["total_stock_tonnes"].replace(0, np.nan)
            df["cancelled_ratio"] = df["cancelled_warrants_tonnes"] / stock
        return df
    except Exception as exc:
        logger.debug("LME DB lookup skipped: %s", exc)
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Data fetching
# ---------------------------------------------------------------------------


def fetch_lme_from_westmetall(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """Fetch public free daily LME copper stock & cash/3M history from Westmetall."""
    from deep_learning.data.physical_feeds import fetch_westmetall_lme_copper

    start_year = 2011
    end_year = None
    if start_date:
        try:
            start_year = max(2008, pd.Timestamp(start_date).year)
        except Exception:
            pass
    if end_date:
        try:
            end_year = pd.Timestamp(end_date).year
        except Exception:
            pass

    raw = fetch_westmetall_lme_copper(start_year=start_year, end_year=end_year)
    if raw.empty or "lme_stock_tonnes" not in raw.columns:
        return pd.DataFrame()

    df = pd.DataFrame(index=raw.index)
    df["total_stock_tonnes"] = pd.to_numeric(raw["lme_stock_tonnes"], errors="coerce")
    df["cancelled_warrants_tonnes"] = np.nan
    df["on_warrant_tonnes"] = np.nan
    df["cancelled_ratio"] = np.nan
    if "lme_cash_3m_spread_pct" in raw.columns:
        df["lme_cash_3m_spread_pct"] = pd.to_numeric(raw["lme_cash_3m_spread_pct"], errors="coerce")
    df = df.dropna(subset=["total_stock_tonnes"])
    if start_date:
        df = df.loc[df.index >= pd.Timestamp(start_date).tz_localize(None).normalize()]
    if end_date:
        df = df.loc[df.index <= pd.Timestamp(end_date).tz_localize(None).normalize()]
    return df


def upsert_lme_warehouse_data(session, lme_df: pd.DataFrame) -> int:
    """Persist LME warehouse stock rows into ``lme_warehouse_data`` without duplicates."""
    if session is None or lme_df is None or lme_df.empty or "total_stock_tonnes" not in lme_df.columns:
        return 0
    try:
        from app.models import LMEWarehouseData

        existing = {
            d
            for row in session.query(LMEWarehouseData.date).all()
            if row[0] is not None
            for d in (_lme_local_date(row[0]),)
            if d is not None
        }
        added = 0
        for dt_idx, row in lme_df.iterrows():
            d = _lme_local_date(dt_idx)
            if d is None or d.weekday() >= 5 or d in existing:
                continue
            stock = pd.to_numeric(row.get("total_stock_tonnes"), errors="coerce")
            if pd.isna(stock) or float(stock) <= 0.0:
                continue
            cw = pd.to_numeric(row.get("cancelled_warrants_tonnes"), errors="coerce")
            ow = pd.to_numeric(row.get("on_warrant_tonnes"), errors="coerce")
            cr = pd.to_numeric(row.get("cancelled_ratio"), errors="coerce")
            session.add(
                LMEWarehouseData(
                    date=datetime(d.year, d.month, d.day, tzinfo=timezone.utc),
                    total_stock_tonnes=float(stock),
                    cancelled_warrants_tonnes=float(cw) if pd.notna(cw) else None,
                    on_warrant_tonnes=float(ow) if pd.notna(ow) else None,
                    cancelled_ratio=float(cr) if pd.notna(cr) else None,
                )
            )
            existing.add(d)
            added += 1
        if added:
            session.flush()
        return added
    except Exception as exc:
        logger.debug("LME warehouse DB upsert skipped: %s", exc)
        return 0


def fetch_lme_data(
    cfg: Optional[LMEConfig] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    session=None,
    *,
    allow_public_web: bool = False,
) -> pd.DataFrame:
    """
    Unified LME data loader with automatic source selection.

    Checks ``lme_warehouse_data`` in DB first, and optionally the public
    Westmetall LME daily table when ``allow_public_web=True``. Returns an
    empty DataFrame otherwise.
    """
    if cfg is None:
        cfg = get_tft_config().lme

    db_df = load_lme_from_db(session, start_date=start_date, end_date=end_date)
    if not db_df.empty:
        logger.info("Loaded %d LME records from lme_warehouse_data DB table", len(db_df))
        return db_df

    if allow_public_web:
        df = fetch_lme_from_westmetall(start_date=start_date, end_date=end_date)
        if not df.empty:
            logger.info("Loaded %d LME records from public Westmetall feed", len(df))
            return df

    logger.info("LME physical data unavailable (0 DB rows, no API feed)")
    return pd.DataFrame()


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def compute_lme_features(
    lme_data: pd.DataFrame,
    windows: Sequence[int] = (1, 5, 10, 20),
    depletion_window: int = 20,
    lag_days: int = 1,
) -> pd.DataFrame:
    """
    Derive strictly causal physical-market features from raw LME warehouse data.

    Resolves Europe/London exchange-local dates normalized to midnight, deduplicates, drops weekend
    ghost bars (dayofweek >= 5), sorts ascending, and applies a non-negative
    ``lag_days`` publication-lag shift (default 1 business day, matching LME T+1
    London release schedule).
    """
    if lag_days < 0:
        raise ValueError(f"lag_days must be non-negative (got {lag_days})")
    if lme_data is None or lme_data.empty:
        return pd.DataFrame(index=getattr(lme_data, "index", None))

    clean = lme_data.copy()
    local_dates = [_lme_local_date(ts) for ts in clean.index]
    valid_pos = [
        i for i, d in enumerate(local_dates) if d is not None and d.weekday() < 5
    ]
    if not valid_pos:
        return pd.DataFrame(index=pd.DatetimeIndex([]))
    clean = clean.iloc[valid_pos]
    clean.index = pd.DatetimeIndex([pd.Timestamp(local_dates[i]) for i in valid_pos])
    clean = clean[~clean.index.duplicated(keep="last")].sort_index()
    if clean.empty:
        return pd.DataFrame(index=clean.index)

    features = pd.DataFrame(index=clean.index)

    stock = clean.get("total_stock_tonnes")
    if stock is None:
        return features

    stock_mean = stock.rolling(60, min_periods=10).mean()
    stock_std = stock.rolling(60, min_periods=10).std().replace(0, np.nan)

    features["lme_stock_total"] = stock
    features["lme_stock_zscore"] = (stock - stock_mean) / stock_std

    for w in windows:
        change = stock.diff(w)
        features[f"lme_stock_change_{w}d"] = change
        pct = stock.pct_change(w, fill_method=None)
        features[f"lme_stock_pct_change_{w}d"] = pct

    features["lme_depletion_rate"] = stock.diff(depletion_window) / depletion_window

    cancelled = clean.get("cancelled_ratio")
    if cancelled is not None:
        features["lme_cancelled_ratio"] = cancelled
        features["lme_cancelled_ratio_ma5"] = cancelled.rolling(5, min_periods=1).mean()
        cr_mean = cancelled.rolling(30, min_periods=5).mean()
        cr_std = cancelled.rolling(30, min_periods=5).std().replace(0, np.nan)
        features["lme_cancelled_ratio_zscore"] = (cancelled - cr_mean) / cr_std

    if lag_days > 0:
        features = features.shift(int(lag_days))

    return features


def compute_proxy_lme_features(
    price_df: pd.DataFrame,
    volume_col: str = "volume",
    close_col: str = "close",
) -> pd.DataFrame:
    """
    When real LME data is unavailable, derive proxy physical-market signals
    from price and volume patterns.

    Rationale: sharp volume spikes with price increases often correlate with
    physical demand surges / inventory draws.
    """
    features = pd.DataFrame(index=price_df.index)

    vol = price_df.get(volume_col)
    close = price_df.get(close_col)

    if vol is None or close is None:
        return features

    vol = vol.fillna(0).astype(float)
    close = close.astype(float)

    vol_ma20 = vol.rolling(20, min_periods=1).mean()
    vol_std20 = vol.rolling(20, min_periods=1).std().replace(0, np.nan)

    features["proxy_vol_zscore"] = (vol - vol_ma20) / vol_std20
    features["proxy_vol_spike"] = (features["proxy_vol_zscore"] > 2.0).astype(np.float32)
    features["proxy_vol_price_interaction"] = features["proxy_vol_zscore"] * close.pct_change(fill_method=None)

    spread_5_20 = close.rolling(5).mean() - close.rolling(20).mean()
    features["proxy_momentum_spread"] = spread_5_20 / close.rolling(20).std().replace(0, np.nan)

    return features


# ---------------------------------------------------------------------------
# DB persistence
# ---------------------------------------------------------------------------

def persist_lme_data(lme_df: pd.DataFrame) -> int:
    """
    Upsert LME warehouse data into the database.
    """
    from app.db import SessionLocal
    from app.models import LMEWarehouseData

    if lme_df.empty:
        return 0

    count = 0
    with SessionLocal() as session:
        for date_idx, row in lme_df.iterrows():
            d = _lme_local_date(date_idx)
            if d is None or d.weekday() >= 5:
                continue
            date_val = datetime(d.year, d.month, d.day, tzinfo=timezone.utc)

            existing = session.query(LMEWarehouseData).filter(
                LMEWarehouseData.date == date_val
            ).first()

            total = float(row.get("total_stock_tonnes", 0))

            if existing:
                existing.total_stock_tonnes = total
                existing.cancelled_warrants_tonnes = row.get("cancelled_warrants_tonnes")
                existing.on_warrant_tonnes = row.get("on_warrant_tonnes")
                existing.cancelled_ratio = row.get("cancelled_ratio")
            else:
                session.add(LMEWarehouseData(
                    date=date_val,
                    total_stock_tonnes=total,
                    cancelled_warrants_tonnes=row.get("cancelled_warrants_tonnes"),
                    on_warrant_tonnes=row.get("on_warrant_tonnes"),
                    cancelled_ratio=row.get("cancelled_ratio"),
                ))

            count += 1

        session.commit()

    logger.info("Persisted %d LME warehouse records", count)
    return count
