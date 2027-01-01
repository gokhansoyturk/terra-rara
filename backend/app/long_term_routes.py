"""Snapshot-only FastAPI router for Long-Term Copper Outlook (20D / 60D / 120D)."""

from __future__ import annotations

import logging
import sys
from datetime import timezone
from typing import Any, Optional

from fastapi import APIRouter

from app import db as app_db
from app.instruments import canonicalize_instrument_symbol
from app.long_term_models import LongTermOutlookSnapshot
from long_term.schemas import LongTermOutlookResponse
from long_term.service import is_long_term_validation_promotable

logger = logging.getLogger(__name__)

# Patchable alias for unit tests mirroring app.main.SessionLocal overrides.
SessionLocal = app_db.SessionLocal
_ORIGINAL_SESSION_LOCAL = SessionLocal

long_term_router = APIRouter(tags=["Long-Term Outlook"])


def _open_session():
    if SessionLocal is not _ORIGINAL_SESSION_LOCAL:
        return SessionLocal()
    if app_db.SessionLocal is not _ORIGINAL_SESSION_LOCAL:
        return app_db.SessionLocal()
    main_mod = sys.modules.get("app.main")
    if main_mod is not None:
        main_session = getattr(main_mod, "SessionLocal", _ORIGINAL_SESSION_LOCAL)
        if main_session is not _ORIGINAL_SESSION_LOCAL:
            return main_session()
    return app_db.SessionLocal()


def _unavailable_response(
    symbol: str,
    message: str = "No long-term outlook snapshot available yet. Run the pipeline worker to generate 20D/60D forecasts.",
) -> LongTermOutlookResponse:
    return LongTermOutlookResponse(
        status="unavailable",
        symbol=symbol,
        source="unavailable",
        available_horizons=["20D", "60D", "120D"],
        default_horizon="60D",
        horizons={},
        validation={},
        message=message,
    )


def _as_iso_utc(dt: Any) -> Optional[str]:
    if dt is None:
        return None
    if getattr(dt, "tzinfo", None) is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.isoformat()


def _extract_previous_horizon_state(
    horizon_key: str,
    current_horizon: dict[str, Any],
    latest_as_of: Optional[str],
    prior_rows: list[LongTermOutlookSnapshot],
) -> Optional[dict[str, Any]]:
    """Find the most informative prior snapshot anchor (preferring last stance transition)."""
    curr_stance = str(current_horizon.get("stance") or "").upper()
    curr_ref = current_horizon.get("reference_price")
    fallback_candidate: Optional[dict[str, Any]] = None

    for row in prior_rows:
        if not isinstance(row.payload_json, dict):
            continue
        horizons_map = row.payload_json.get("horizons")
        if not isinstance(horizons_map, dict):
            continue
        prev_h = horizons_map.get(horizon_key)
        if not isinstance(prev_h, dict):
            continue

        prev_ref = prev_h.get("reference_price")
        prev_stance = str(prev_h.get("stance") or "").upper()
        if not isinstance(prev_ref, (int, float)) or prev_ref <= 0:
            continue
        if prev_stance not in {"BULLISH", "NEUTRAL", "BEARISH"}:
            continue

        prev_as_of = row.as_of_date or row.payload_json.get("as_of_date")
        price_moved = isinstance(curr_ref, (int, float)) and abs(float(prev_ref) - float(curr_ref)) >= 0.01
        date_changed = bool(prev_as_of and latest_as_of and prev_as_of != latest_as_of)
        stance_changed = bool(curr_stance and prev_stance != curr_stance)
        if not (date_changed or price_moved or stance_changed):
            continue

        prev_q50 = prev_h.get("target_price_q50")
        prev_q25 = prev_h.get("price_q25")
        prev_q75 = prev_h.get("price_q75")
        candidate = {
            "as_of_date": prev_as_of,
            "reference_price": float(prev_ref),
            "target_price_q50": float(prev_q50) if isinstance(prev_q50, (int, float)) and prev_q50 > 0 else None,
            "price_q25": float(prev_q25) if isinstance(prev_q25, (int, float)) and prev_q25 > 0 else None,
            "price_q75": float(prev_q75) if isinstance(prev_q75, (int, float)) and prev_q75 > 0 else None,
            "stance": prev_stance,
            "institutional_rating": prev_h.get("institutional_rating"),
            "signal_active": prev_h.get("signal_active"),
        }
        if stance_changed:
            return candidate
        if fallback_candidate is None:
            fallback_candidate = candidate

    return fallback_candidate


def _attach_previous_horizon_states(
    payload: dict[str, Any],
    latest_as_of: Optional[str],
    prior_rows: list[LongTermOutlookSnapshot],
) -> None:
    """Shallow-copy horizons and attach fail-open `previous` transition metadata."""
    raw_horizons = payload.get("horizons")
    if not isinstance(raw_horizons, dict) or not prior_rows:
        return
    enriched: dict[str, Any] = {}
    for h_key, h_val in raw_horizons.items():
        if not isinstance(h_val, dict):
            enriched[h_key] = h_val
            continue
        h_copy = dict(h_val)
        if h_copy.get("previous") is None:
            try:
                prev_state = _extract_previous_horizon_state(h_key, h_copy, latest_as_of, prior_rows)
                if prev_state is not None:
                    h_copy["previous"] = prev_state
            except (ValueError, TypeError, KeyError) as exc:
                logger.debug("Skipping previous transition state for %s: %s", h_key, exc)
        enriched[h_key] = h_copy
    payload["horizons"] = enriched


def _row_passes_quality_gate(row: LongTermOutlookSnapshot) -> bool:
    """Enforce promotion isolation when selecting persisted serving snapshots."""
    payload = row.payload_json if isinstance(row.payload_json, dict) else {}
    if "quality_gate_passed" in payload and payload["quality_gate_passed"] is not True:
        return False
    validation = row.validation_json if isinstance(row.validation_json, dict) and row.validation_json else payload.get("validation")
    return is_long_term_validation_promotable(
        validation if isinstance(validation, dict) else None,
        allow_legacy_ungated=True,
    )


@long_term_router.get(
    "/api/outlook/long-term/{symbol}",
    response_model=LongTermOutlookResponse,
    summary="Get snapshot-only Long-Term Copper Outlook (20D / 60D / 120D)",
    description=(
        "Serves the latest persisted 1-Month (20D), 1-Quarter (60D), and 6-Month (120D) "
        "structural outlook snapshot from the database. Snapshot-only: never triggers inline "
        "training or network downloads in an HTTP handler."
    ),
)
def get_long_term_outlook(symbol: str = "HG=F") -> LongTermOutlookResponse:
    """Return the latest persisted long-term outlook snapshot or a clean unavailable payload."""
    canonical_symbol = canonicalize_instrument_symbol(symbol)
    try:
        with _open_session() as session:
            # Paginate until we collect enough healthy rows so >25 consecutive failed
            # snapshots can never mask an older healthy serving snapshot.
            healthy_rows: list[LongTermOutlookSnapshot] = []
            offset = 0
            page_size = 25
            while len(healthy_rows) < 25:
                batch = (
                    session.query(LongTermOutlookSnapshot)
                    .filter(LongTermOutlookSnapshot.symbol == canonical_symbol)
                    .order_by(
                        LongTermOutlookSnapshot.generated_at.desc(),
                        LongTermOutlookSnapshot.id.desc(),
                    )
                    .offset(offset)
                    .limit(page_size)
                    .all()
                )
                if not batch:
                    break
                for row in batch:
                    if isinstance(row.payload_json, dict) and _row_passes_quality_gate(row):
                        healthy_rows.append(row)
                        if len(healthy_rows) >= 25:
                            break
                if len(batch) < page_size:
                    break
                offset += page_size
            latest = healthy_rows[0] if healthy_rows else None
            if latest is None or not isinstance(latest.payload_json, dict):
                return _unavailable_response(canonical_symbol)

            payload = dict(latest.payload_json)
            payload["status"] = "ok"
            payload["symbol"] = canonical_symbol
            payload["source"] = "snapshot"
            payload.setdefault("as_of_date", latest.as_of_date)
            payload.setdefault("model_version", latest.model_version)
            payload.setdefault("generated_at", _as_iso_utc(latest.generated_at))
            _attach_previous_horizon_states(payload, latest.as_of_date, healthy_rows[1:])
            if isinstance(latest.validation_json, dict) and latest.validation_json:
                payload["validation"] = latest.validation_json
            elif "validation" not in payload or not isinstance(payload.get("validation"), dict):
                payload["validation"] = {}

            return LongTermOutlookResponse.model_validate(payload)
    except Exception as exc:
        logger.warning(
            "Long-term outlook snapshot lookup failed for %s: %s",
            canonical_symbol,
            exc,
        )
        return _unavailable_response(
            canonical_symbol,
            message="Long-term outlook snapshot is temporarily unavailable.",
        )
