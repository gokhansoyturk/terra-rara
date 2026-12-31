"""
Process news_raw -> news_processed with deterministic dedup.

Faz 2: Reproducible news pipeline - second stage.
Applies canonicalization, language detection, and deterministic dedup.
"""

import hashlib
import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import case, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from app.models import NewsRaw, NewsProcessed
from app.utils import canonical_title, canonical_title_batch, clean_text, strip_publisher_suffix
from app.data_manager import detect_language
from app.db import get_db_type
from pipelines.market_calendar import assign_market_date

logger = logging.getLogger(__name__)

DEDUP_VERSION = "content_v3"
CROSS_DAY_DEDUP_WINDOW_HOURS = 48
SAME_MARKET_DATE_LOOKBACK_HOURS = 120


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _pub_key(value: Optional[str]) -> str:
    return (normalize_publisher(value) or "unknown").casefold()


def _is_specific_canonical_title(canon: str) -> bool:
    """Return True when a canonical title is specific enough for cross-publisher dedup."""
    return len(canon) >= 15 and len(canon.split()) >= 3


def compute_canonical_title_hash(title: str, *, canonical_title_str: Optional[str] = None) -> str:
    """
    Compute hash of canonical title.
    
    Args:
        title: Raw title string
        canonical_title_str: Optional precomputed canonical title string
        
    Returns:
        sha256 hex64 of canonical title
    """
    canon = canonical_title_str if canonical_title_str is not None else canonical_title(title)
    return hashlib.sha256(canon.encode()).hexdigest()


def compute_dedup_key(
    url_hash: Optional[str],
    source: str,
    canonical_title_hash: str,
) -> str:
    """
    Compute deterministic dedup key.
    
    Priority:
        1. url_hash if not None (URL is the best identifier)
        2. sha256(source + "|" + canonical_title_hash) as fallback
    
    Args:
        url_hash: Hash of normalized URL (may be None)
        source: Source name (e.g., "google_news")
        canonical_title_hash: Hash of canonical title
        
    Returns:
        sha256 hex64 dedup key
    """
    if url_hash:
        return url_hash
    
    # Fallback: combine source + title hash
    fallback_input = f"{source}|{canonical_title_hash}"
    return hashlib.sha256(fallback_input.encode()).hexdigest()


def normalize_publisher(value: Optional[str]) -> Optional[str]:
    """Normalize whitespace while retaining a user-facing publisher name."""
    normalized = " ".join(str(value or "").split()).strip()
    return normalized[:300] or None


def compute_content_dedup_key(
    title: str,
    publisher: Optional[str],
    published_at: datetime,
    *,
    canonical_title_str: Optional[str] = None,
) -> str:
    """Content identity stable across Google wrapper URLs and syndicated publishers.

    For specific headlines (>= 15 chars and >= 3 words after stripping any
    trailing publisher attribution such as ' - marketscreener.com'), the
    identity is keyed on (canonical_title, COMEX market_date via assign_market_date)
    so identical wire stories republished by multiple outlets collapse to one
    canonical row. Short/generic titles fall back to including publisher to avoid
    false collisions.
    """
    publication_date = assign_market_date(_ensure_utc(published_at)).isoformat()
    if canonical_title_str is not None:
        c_title = canonical_title_str
    else:
        c_title = canonical_title(strip_publisher_suffix(title, publisher))
    if _is_specific_canonical_title(c_title):
        identity = f"{c_title}|{publication_date}"
    else:
        identity = "|".join(
            (
                c_title,
                (normalize_publisher(publisher) or "unknown").casefold(),
                publication_date,
            )
        )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def process_single_raw(
    session: Session,
    raw: NewsRaw,
    run_id: uuid.UUID,
    *,
    canonical_cache: Optional[dict[str, tuple[int, datetime]]] = None,
    _is_duplicate_out: Optional[list[bool]] = None,
) -> Optional[int]:
    """
    Process a single NewsRaw into NewsProcessed.
    
    Args:
        session: Database session
        raw: NewsRaw object to process
        run_id: Pipeline run UUID
        
    Returns:
        processed_id if inserted, None if duplicate
    """
    publisher = normalize_publisher(raw.publisher)
    stripped_title = strip_publisher_suffix(raw.title, publisher)

    # Canonicalize once (after stripping trailing publisher attribution)
    canon = canonical_title(stripped_title)
    canon_hash = compute_canonical_title_hash(stripped_title, canonical_title_str=canon)
    
    # Clean text (title + description)
    cleaned = clean_text(raw.title)
    if raw.description:
        cleaned += " " + clean_text(raw.description)
    cleaned = cleaned[:5000]  # Reasonable limit
    
    dedup = compute_content_dedup_key(stripped_title, publisher, raw.published_at, canonical_title_str=canon)
    
    language = detect_language(cleaned)
    language_confidence = None
    
    try:
        # Isolate a bad/contended article without rolling back the other rows
        # already processed in this batch.
        with session.begin_nested():
            raw.publisher = publisher
            pub_utc = _ensure_utc(raw.published_at)
            pub_market_date = assign_market_date(pub_utc)
            pub_norm_key = _pub_key(publisher)
            is_specific = _is_specific_canonical_title(canon)

            best_candidate: Optional[tuple[datetime, int]] = None
            if canonical_cache is not None and dedup in canonical_cache:
                cached_id, cached_pub = canonical_cache[dedup]
                if cached_pub <= pub_utc:
                    best_candidate = (cached_pub, cached_id)
            else:
                canonical = (
                    session.query(NewsProcessed.id, NewsRaw.published_at)
                    .join(NewsRaw, NewsRaw.id == NewsProcessed.raw_id)
                    .filter(
                        NewsProcessed.dedup_key == dedup,
                        NewsProcessed.duplicate_of_id.is_(None),
                        NewsRaw.published_at <= pub_utc,
                    )
                    .order_by(NewsRaw.published_at.asc(), NewsProcessed.id.asc())
                    .first()
                )
                if canonical is not None:
                    best_candidate = (_ensure_utc(canonical[1]), canonical[0])

            lookback_h = (
                CROSS_DAY_DEDUP_WINDOW_HOURS
                if is_specific
                else SAME_MARKET_DATE_LOOKBACK_HOURS
            )
            window = timedelta(hours=lookback_h)
            nearby_rows = (
                session.query(NewsProcessed.id, NewsRaw.published_at, NewsRaw.publisher)
                .join(NewsRaw, NewsRaw.id == NewsProcessed.raw_id)
                .filter(
                    NewsProcessed.canonical_title_hash == canon_hash,
                    NewsProcessed.duplicate_of_id.is_(None),
                    NewsRaw.published_at >= pub_utc - window,
                    NewsRaw.published_at <= pub_utc,
                )
                .order_by(NewsRaw.published_at.asc(), NewsProcessed.id.asc())
                .all()
            )
            for n_id, n_pub, n_publisher in nearby_rows:
                n_pub_utc = _ensure_utc(n_pub)
                if not is_specific:
                    if (
                        _pub_key(n_publisher) != pub_norm_key
                        or assign_market_date(n_pub_utc) != pub_market_date
                    ):
                        continue
                cand = (n_pub_utc, n_id)
                if best_candidate is None or cand < best_candidate:
                    best_candidate = cand
                break

            duplicate_of_id: Optional[int] = best_candidate[1] if best_candidate is not None else None
            if canonical_cache is not None and best_candidate is not None:
                canonical_pub_utc, canonical_id = best_candidate
                if dedup not in canonical_cache or canonical_pub_utc < canonical_cache[dedup][1]:
                    canonical_cache[dedup] = (canonical_id, canonical_pub_utc)

            if duplicate_of_id is not None:
                row_key = hashlib.sha256(f"duplicate|{raw.id}|{dedup}".encode("utf-8")).hexdigest()
            else:
                colliding = (
                    session.query(NewsProcessed.id)
                    .filter(NewsProcessed.dedup_key == dedup)
                    .first()
                )
                row_key = (
                    hashlib.sha256(f"canonical|{raw.id}|{dedup}".encode("utf-8")).hexdigest()
                    if colliding is not None
                    else dedup
                )
            processed = NewsProcessed(
                raw_id=raw.id,
                canonical_title=canon[:500],
                canonical_title_hash=canon_hash,
                cleaned_text=cleaned,
                dedup_key=row_key,
                dedup_version=DEDUP_VERSION,
                duplicate_of_id=duplicate_of_id,
                language=language,
                language_confidence=language_confidence,
                run_id=run_id,
            )
            session.add(processed)
            session.flush()
            processed_id = processed.id
            if canonical_cache is not None and duplicate_of_id is None and processed_id is not None:
                canonical_cache[dedup] = (processed_id, pub_utc)
            if _is_duplicate_out is not None:
                _is_duplicate_out.append(duplicate_of_id is not None)
        return processed_id
            
    except Exception as e:
        logger.debug(f"Process raw article failed: {e}")
        return None


def process_raw_to_processed(
    session: Session,
    run_id: uuid.UUID,
    batch_size: int = 100,
) -> dict:
    """
    Process unprocessed raw articles.
    
    Finds news_raw records that don't have corresponding news_processed,
    canonicalizes them, and inserts to news_processed with dedup.
    
    Args:
        session: Database session
        run_id: Pipeline run UUID
        batch_size: Number of records to process per batch
        
    Returns:
        dict with stats:
            - processed: Total items attempted
            - inserted: New items in news_processed
            - duplicates: Skipped due to dedup_key conflict
    """
    stats = {
        "processed": 0,
        "inserted": 0,
        "duplicates": 0,
    }
    
    # Find unprocessed raw articles
    # LEFT JOIN to find raw records without processed counterparts
    unprocessed_query = (
        session.query(NewsRaw)
        .outerjoin(NewsProcessed, NewsRaw.id == NewsProcessed.raw_id)
        .filter(NewsProcessed.id.is_(None))
        .order_by(NewsRaw.published_at.asc(), NewsRaw.id.asc())
    )
    
    total = unprocessed_query.count()
    logger.info(f"[run_id={run_id}] Found {total} unprocessed raw articles")
    
    if total == 0:
        return stats
    
    canonical_cache: dict[str, tuple[int, datetime]] = {}
    failed_raw_ids: set[int] = set()
    previous_batch_ids: Optional[list[int]] = None

    # The query shrinks after every commit. Always consume its first page;
    # offset pagination here used to skip every second batch.
    while True:
        query = unprocessed_query
        if failed_raw_ids:
            query = query.filter(~NewsRaw.id.in_(failed_raw_ids))
        batch = query.limit(batch_size).all()
        
        if not batch:
            break

        batch_ids = [r.id for r in batch]
        if previous_batch_ids is not None and batch_ids == previous_batch_ids:
            logger.error("No progress made processing raw articles batch; terminating loop to avoid hang.")
            break
        previous_batch_ids = batch_ids

        batch_publishers = [normalize_publisher(r.publisher) for r in batch]
        batch_stripped_titles = [
            strip_publisher_suffix(r.title, pub)
            for r, pub in zip(batch, batch_publishers)
        ]
        # Batch-canonicalize titles using fast Rayon-parallel Rust kernel
        batch_canons = canonical_title_batch(batch_stripped_titles)
        batch_canon_hashes = [
            compute_canonical_title_hash(stripped, canonical_title_str=c)
            for stripped, c in zip(batch_stripped_titles, batch_canons)
        ]
        batch_dedup_keys = [
            compute_content_dedup_key(
                stripped,
                pub,
                raw.published_at,
                canonical_title_str=canon,
            )
            for raw, stripped, pub, canon in zip(
                batch, batch_stripped_titles, batch_publishers, batch_canons
            )
        ]

        # Pre-populate canonical_cache, occupied dedup_keys, and recent title canonicals.
        existing_dedup_keys_in_db: set[str] = set()
        recent_title_canonicals: dict[str, list[tuple[int, datetime, str]]] = {}
        if isinstance(session, Session):
            unique_batch_keys = list(set(batch_dedup_keys))
            if unique_batch_keys:
                occupied_rows = (
                    session.query(NewsProcessed.dedup_key)
                    .filter(NewsProcessed.dedup_key.in_(unique_batch_keys))
                    .all()
                )
                existing_dedup_keys_in_db = {r[0] for r in occupied_rows}

            missing_keys = [k for k in unique_batch_keys if k not in canonical_cache]
            if missing_keys:
                existing_canonicals = (
                    session.query(NewsProcessed.dedup_key, NewsProcessed.id, NewsRaw.published_at)
                    .join(NewsRaw, NewsRaw.id == NewsProcessed.raw_id)
                    .filter(
                        NewsProcessed.dedup_key.in_(missing_keys),
                        NewsProcessed.duplicate_of_id.is_(None),
                    )
                    .order_by(NewsRaw.published_at.asc(), NewsProcessed.id.asc())
                    .all()
                )
                for d_key, p_id, p_at in existing_canonicals:
                    canonical_cache.setdefault(d_key, (p_id, _ensure_utc(p_at)))

            all_batch_hashes = list(set(batch_canon_hashes))
            if all_batch_hashes:
                pub_times = [_ensure_utc(r.published_at) for r in batch]
                window = timedelta(hours=SAME_MARKET_DATE_LOOKBACK_HOURS)
                nearby_rows = (
                    session.query(
                        NewsProcessed.canonical_title_hash,
                        NewsProcessed.id,
                        NewsRaw.published_at,
                        NewsRaw.publisher,
                    )
                    .join(NewsRaw, NewsRaw.id == NewsProcessed.raw_id)
                    .filter(
                        NewsProcessed.canonical_title_hash.in_(all_batch_hashes),
                        NewsProcessed.duplicate_of_id.is_(None),
                        NewsRaw.published_at >= min(pub_times) - window,
                        NewsRaw.published_at <= max(pub_times),
                    )
                    .order_by(NewsRaw.published_at.asc(), NewsProcessed.id.asc())
                    .all()
                )
                for ch, p_id, p_at, p_pub in nearby_rows:
                    recent_title_canonicals.setdefault(ch, []).append(
                        (p_id, _ensure_utc(p_at), _pub_key(p_pub))
                    )
        
        # Batch accumulation: avoid per-row session.begin_nested() and flush()
        new_canonicals: list[tuple[NewsRaw, NewsProcessed, str]] = []
        known_duplicates: list[NewsProcessed] = []
        intra_batch_duplicates: list[tuple[NewsRaw, str, str, str, str, str, Optional[str], Optional[float]]] = []
        batch_canonical_keys: dict[str, tuple[NewsProcessed, datetime]] = {}
        batch_specific_titles: dict[str, list[tuple[str, datetime]]] = {}
        batch_claimed_keys: set[str] = set(existing_dedup_keys_in_db)
        window_seconds = CROSS_DAY_DEDUP_WINDOW_HOURS * 3600

        for raw, publisher, canon, canon_hash, dedup in zip(
            batch, batch_publishers, batch_canons, batch_canon_hashes, batch_dedup_keys
        ):
            stats["processed"] += 1
            raw.publisher = publisher
            pub_utc = _ensure_utc(raw.published_at)
            pub_market_date = assign_market_date(pub_utc)
            pub_norm_key = _pub_key(publisher)
            is_specific = _is_specific_canonical_title(canon)

            cleaned = clean_text(raw.title)
            if raw.description:
                cleaned += " " + clean_text(raw.description)
            cleaned = cleaned[:5000]

            language = detect_language(cleaned)
            language_confidence = None

            best_db_cand: Optional[tuple[datetime, int]] = None
            cached_entry = canonical_cache.get(dedup)
            if cached_entry is not None and cached_entry[1] <= pub_utc:
                best_db_cand = (cached_entry[1], cached_entry[0])
            for cid, c_pub, c_pub_key in recent_title_canonicals.get(canon_hash, ()):
                if c_pub > pub_utc:
                    break
                if is_specific:
                    dt_sec = (pub_utc - c_pub).total_seconds()
                    if not (0.0 <= dt_sec <= window_seconds):
                        continue
                else:
                    if c_pub_key != pub_norm_key or assign_market_date(c_pub) != pub_market_date:
                        continue
                cand = (c_pub, cid)
                if best_db_cand is None or cand < best_db_cand:
                    best_db_cand = cand
                break

            best_intra_cand: Optional[tuple[datetime, str]] = None
            prev_same = batch_canonical_keys.get(dedup)
            if prev_same is not None and prev_same[1] <= pub_utc:
                best_intra_cand = (prev_same[1], dedup)
            if is_specific:
                for prev_dedup, prev_pub in batch_specific_titles.get(canon_hash, ()):
                    dt_sec = (pub_utc - prev_pub).total_seconds()
                    if 0.0 <= dt_sec <= window_seconds:
                        icand = (prev_pub, prev_dedup)
                        if best_intra_cand is None or icand < best_intra_cand:
                            best_intra_cand = icand
                        break

            intra_target_dedup: Optional[str] = None
            duplicate_of_id: Optional[int] = None
            if best_intra_cand is not None and (
                best_db_cand is None or best_intra_cand[0] < best_db_cand[0]
            ):
                intra_target_dedup = best_intra_cand[1]
            elif best_db_cand is not None:
                duplicate_of_id = best_db_cand[1]

            if duplicate_of_id is not None:
                row_key = hashlib.sha256(f"duplicate|{raw.id}|{dedup}".encode("utf-8")).hexdigest()
                proc = NewsProcessed(
                    raw_id=raw.id,
                    canonical_title=canon[:500],
                    canonical_title_hash=canon_hash,
                    cleaned_text=cleaned,
                    dedup_key=row_key,
                    dedup_version=DEDUP_VERSION,
                    duplicate_of_id=duplicate_of_id,
                    language=language,
                    language_confidence=language_confidence,
                    run_id=run_id,
                )
                known_duplicates.append(proc)
                stats["duplicates"] += 1
            elif intra_target_dedup is not None:
                intra_batch_duplicates.append(
                    (raw, canon, canon_hash, cleaned, dedup, intra_target_dedup, language, language_confidence)
                )
                stats["duplicates"] += 1
            else:
                row_key = (
                    hashlib.sha256(f"canonical|{raw.id}|{dedup}".encode("utf-8")).hexdigest()
                    if dedup in batch_claimed_keys
                    else dedup
                )
                batch_claimed_keys.add(row_key)
                proc = NewsProcessed(
                    raw_id=raw.id,
                    canonical_title=canon[:500],
                    canonical_title_hash=canon_hash,
                    cleaned_text=cleaned,
                    dedup_key=row_key,
                    dedup_version=DEDUP_VERSION,
                    duplicate_of_id=None,
                    language=language,
                    language_confidence=language_confidence,
                    run_id=run_id,
                )
                new_canonicals.append((raw, proc, dedup))
                batch_canonical_keys[dedup] = (proc, pub_utc)
                if is_specific:
                    batch_specific_titles.setdefault(canon_hash, []).append((dedup, pub_utc))
                stats["inserted"] += 1

        cache_snapshot = dict(canonical_cache)
        try:
            for _, proc, _ in new_canonicals:
                session.add(proc)
            for proc in known_duplicates:
                session.add(proc)

            session.flush()

            for raw_item, proc, dedup in new_canonicals:
                raw_pub = _ensure_utc(raw_item.published_at)
                if dedup not in canonical_cache or raw_pub < canonical_cache[dedup][1]:
                    canonical_cache[dedup] = (proc.id, raw_pub)

            if intra_batch_duplicates:
                for raw, canon, canon_hash, cleaned, dedup, target_dedup, lang, conf in intra_batch_duplicates:
                    target_entry = canonical_cache.get(target_dedup)
                    canonical_id = target_entry[0] if target_entry is not None else None
                    row_key = hashlib.sha256(f"duplicate|{raw.id}|{dedup}".encode("utf-8")).hexdigest()
                    proc = NewsProcessed(
                        raw_id=raw.id,
                        canonical_title=canon[:500],
                        canonical_title_hash=canon_hash,
                        cleaned_text=cleaned,
                        dedup_key=row_key,
                        dedup_version=DEDUP_VERSION,
                        duplicate_of_id=canonical_id,
                        language=lang,
                        language_confidence=conf,
                        run_id=run_id,
                    )
                    session.add(proc)
                session.flush()

            session.commit()
        except Exception as e:
            logger.warning(f"Batch processing flush failed, falling back to per-row: {e}")
            session.rollback()
            canonical_cache.clear()
            canonical_cache.update(cache_snapshot)
            # Rollback stats increment for this batch and run row-by-row fallback
            stats["processed"] -= len(batch)
            stats["inserted"] -= len(new_canonicals)
            stats["duplicates"] -= (len(known_duplicates) + len(intra_batch_duplicates))
            for raw in batch:
                stats["processed"] += 1
                dup_flag = []
                result = process_single_raw(
                    session,
                    raw,
                    run_id,
                    canonical_cache=canonical_cache if isinstance(session, Session) else None,
                    _is_duplicate_out=dup_flag,
                )
                if result is not None:
                    if dup_flag and dup_flag[0]:
                        stats["duplicates"] += 1
                    else:
                        stats["inserted"] += 1
                else:
                    failed_raw_ids.add(raw.id)
                    stats["duplicates"] += 1
            session.commit()
    
    logger.info(
        f"[run_id={run_id}] Processing complete: "
        f"{stats['processed']} processed, {stats['inserted']} inserted, "
        f"{stats['duplicates']} duplicates"
    )
    
    return stats


def backfill_content_dedup(session: Session, *, dry_run: bool = True) -> dict:
    """Idempotently mark historical duplicates without deleting audit rows."""
    rows = (
        session.query(NewsProcessed, NewsRaw)
        .join(NewsRaw, NewsRaw.id == NewsProcessed.raw_id)
        .order_by(NewsRaw.published_at.asc(), NewsProcessed.id.asc())
        .all()
    )
    canonical_by_key: dict[str, int] = {}
    canonical_by_title_hash: dict[str, tuple[int, datetime]] = {}
    window_seconds = CROSS_DAY_DEDUP_WINDOW_HOURS * 3600
    duplicate_relationship_updates = 0
    version_updates = 0
    publisher_updates = 0
    duplicate_processed_updates: list[dict] = []
    canonical_processed_updates: list[dict] = []
    raw_updates: list[dict] = []
    for processed, raw in rows:
        publisher = normalize_publisher(raw.publisher)
        if publisher is None and isinstance(raw.raw_payload, dict):
            source = raw.raw_payload.get("source")
            publisher = normalize_publisher(source.get("name") if isinstance(source, dict) else source)
        pub_utc = _ensure_utc(raw.published_at)
        stripped_title = strip_publisher_suffix(raw.title, publisher)
        canon = canonical_title(stripped_title)
        canon_hash = compute_canonical_title_hash(stripped_title, canonical_title_str=canon)
        key = compute_content_dedup_key(
            stripped_title,
            publisher,
            raw.published_at,
            canonical_title_str=canon,
        )

        canonical_id = canonical_by_key.get(key)
        if canonical_id is None and _is_specific_canonical_title(canon):
            prev = canonical_by_title_hash.get(canon_hash)
            if prev is not None and (pub_utc - prev[1]).total_seconds() <= window_seconds:
                canonical_id = prev[0]
        if canonical_id is None:
            canonical_id = processed.id
            canonical_by_key[key] = processed.id
            if _is_specific_canonical_title(canon):
                canonical_by_title_hash[canon_hash] = (processed.id, pub_utc)

        desired_duplicate = None if canonical_id == processed.id else canonical_id
        desired_dedup_key = (
            key
            if desired_duplicate is None
            else hashlib.sha256(f"duplicate|{raw.id}|{key}".encode("utf-8")).hexdigest()
        )
        desired_canon = canon[:500]
        duplicate_changed = processed.duplicate_of_id != desired_duplicate
        version_changed = processed.dedup_version != DEDUP_VERSION
        key_or_canon_changed = (
            processed.dedup_key != desired_dedup_key
            or processed.canonical_title != desired_canon
            or processed.canonical_title_hash != canon_hash
        )
        if duplicate_changed:
            duplicate_relationship_updates += 1
        if version_changed:
            version_updates += 1
        if not dry_run and (duplicate_changed or version_changed or key_or_canon_changed):
            payload = {
                "id": processed.id,
                "duplicate_of_id": desired_duplicate,
                "dedup_key": desired_dedup_key,
                "canonical_title": desired_canon,
                "canonical_title_hash": canon_hash,
                "dedup_version": DEDUP_VERSION,
            }
            if desired_duplicate is not None:
                duplicate_processed_updates.append(payload)
            else:
                canonical_processed_updates.append(payload)
        if raw.publisher != publisher:
            publisher_updates += 1
            if not dry_run:
                raw_updates.append({"id": raw.id, "publisher": publisher})
    if not dry_run:
        # UPDATE executemany is still serialized by several PostgreSQL drivers.
        # CASE-based chunks keep the same transaction semantics while reducing
        # a historical backfill from tens of thousands of round trips to a few
        # bounded statements. Update duplicate rows first so unique dedup_key
        # values are freed before canonical rows claim them.
        chunk_size = 500
        for start in range(0, len(raw_updates), chunk_size):
            chunk = raw_updates[start:start + chunk_size]
            ids = [item["id"] for item in chunk]
            publisher_by_id = {item["id"]: item["publisher"] for item in chunk}
            session.execute(
                update(NewsRaw)
                .where(NewsRaw.id.in_(ids))
                .values(publisher=case(publisher_by_id, value=NewsRaw.id))
            )
        for is_duplicate_batch, batch_updates in (
            (True, duplicate_processed_updates),
            (False, canonical_processed_updates),
        ):
            for start in range(0, len(batch_updates), chunk_size):
                chunk = batch_updates[start:start + chunk_size]
                ids = [item["id"] for item in chunk]
                dedup_key_by_id = {item["id"]: item["dedup_key"] for item in chunk}
                canon_by_id = {item["id"]: item["canonical_title"] for item in chunk}
                canon_hash_by_id = {item["id"]: item["canonical_title_hash"] for item in chunk}
                if is_duplicate_batch:
                    duplicate_by_id = {item["id"]: item["duplicate_of_id"] for item in chunk}
                    duplicate_expr = case(duplicate_by_id, value=NewsProcessed.id)
                else:
                    # PostgreSQL infers all-NULL CASE expressions as text; pass NULL directly.
                    duplicate_expr = None
                session.execute(
                    update(NewsProcessed)
                    .where(NewsProcessed.id.in_(ids))
                    .values(
                        duplicate_of_id=duplicate_expr,
                        dedup_key=case(dedup_key_by_id, value=NewsProcessed.id),
                        canonical_title=case(canon_by_id, value=NewsProcessed.id),
                        canonical_title_hash=case(canon_hash_by_id, value=NewsProcessed.id),
                        dedup_version=DEDUP_VERSION,
                    )
                )
        session.commit()
    return {
        "rows_scanned": len(rows),
        "duplicate_updates": duplicate_relationship_updates,
        "dedup_version_updates": version_updates,
        "publisher_updates": publisher_updates,
        "dry_run": dry_run,
    }
