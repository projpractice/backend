from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from math import ceil, floor
from typing import Dict, Iterator, List, Optional, Tuple
from uuid import uuid4

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    create_engine,
    func,
    select,
)
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    pass


class InferenceRequest(Base):
    __tablename__ = "inference_requests"

    id = Column(String(36), primary_key=True)
    created_at = Column(DateTime(timezone=True), nullable=False, index=True)
    source_type = Column(String(32), nullable=False, index=True)
    filename = Column(String(255), nullable=True)
    content_hash = Column(String(64), nullable=True)
    conf_threshold = Column(Float, nullable=False)
    image_width = Column(Integer, nullable=True)
    image_height = Column(Integer, nullable=True)

    dogs_total = Column(Integer, nullable=False, default=0)
    dogs_nomuzzle = Column(Integer, nullable=False, default=0)
    dogs_muzzle = Column(Integer, nullable=True)
    nomuzzle_rate = Column(Float, nullable=False, default=0.0)
    conf_mean_nomuzzle = Column(Float, nullable=True)
    conf_median_nomuzzle = Column(Float, nullable=True)
    low_conf_nomuzzle_count = Column(Integer, nullable=False, default=0)
    bbox_area_median_dog = Column(Float, nullable=True)
    small_dog_count = Column(Integer, nullable=False, default=0)

    inference_time_ms = Column(Float, nullable=True)
    status = Column(String(32), nullable=False, index=True, default="success")
    error_message = Column(Text, nullable=True)

    raw_result_json = Column(Text, nullable=True)

    __table_args__ = (
        # Index("ix_inference_requests_status", "status"),
        # Index("ix_inference_requests_source_type", "source_type"),
    )


_engine = None
SessionLocal: Optional[sessionmaker[Session]] = None


def init_db(database_url: str) -> None:
    """Initialise the engine and create tables if needed."""
    global _engine, SessionLocal
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    _engine = create_engine(database_url, future=True, connect_args=connect_args)
    SessionLocal = sessionmaker(_engine, expire_on_commit=False, class_=Session)
    Base.metadata.create_all(_engine)


@contextmanager
def session_scope() -> Iterator[Session]:
    """Provide a transactional scope around a series of operations."""
    if SessionLocal is None:
        raise RuntimeError("Database has not been initialised. Call init_db() first.")

    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


@dataclass
class HistoryFilters:
    date_from: Optional[datetime] = None
    date_to: Optional[datetime] = None
    status: Optional[str] = None
    source_type: Optional[str] = None


def _apply_filters(stmt, filters: HistoryFilters):
    if filters.date_from:
        stmt = stmt.where(InferenceRequest.created_at >= filters.date_from)
    if filters.date_to:
        stmt = stmt.where(InferenceRequest.created_at <= filters.date_to)
    if filters.status:
        stmt = stmt.where(InferenceRequest.status == filters.status)
    if filters.source_type:
        stmt = stmt.where(InferenceRequest.source_type == filters.source_type)
    return stmt


def save_inference_request(
    *,
    request_id: Optional[str] = None,
    source_type: str,
    filename: Optional[str],
    content_hash: Optional[str],
    conf_threshold: float,
    image_width: Optional[int],
    image_height: Optional[int],
    stats: Dict[str, Optional[float]],
    inference_time_ms: Optional[float],
    status: str,
    error_message: Optional[str],
    raw_result_json: Optional[str],
) -> str:
    """Persist inference metadata and stats returning the generated request ID."""
    record_id = request_id or str(uuid4())
    now = datetime.now(timezone.utc)
    data = InferenceRequest(
        id=record_id,
        created_at=now,
        source_type=source_type,
        filename=filename,
        content_hash=content_hash,
        conf_threshold=conf_threshold,
        image_width=image_width,
        image_height=image_height,
        inference_time_ms=inference_time_ms,
        status=status,
        error_message=error_message,
        raw_result_json=raw_result_json,
        dogs_total=int(stats.get("dogs_total") or 0),
        dogs_nomuzzle=int(stats.get("dogs_nomuzzle") or 0),
        dogs_muzzle=int(stats.get("dogs_muzzle") or 0),
        nomuzzle_rate=float(stats.get("nomuzzle_rate") or 0.0),
        conf_mean_nomuzzle=stats.get("conf_mean_nomuzzle"),
        conf_median_nomuzzle=stats.get("conf_median_nomuzzle"),
        low_conf_nomuzzle_count=int(stats.get("low_conf_nomuzzle_count") or 0),
        bbox_area_median_dog=stats.get("bbox_area_median_dog"),
        small_dog_count=int(stats.get("small_dog_count") or 0),
    )
    with session_scope() as session:
        session.add(data)
    return record_id


def list_history(
    filters: HistoryFilters, limit: int, offset: int
) -> Tuple[int, List[InferenceRequest]]:
    """Return filtered history entries ordered by newest first."""
    with session_scope() as session:
        base_stmt = _apply_filters(select(InferenceRequest), filters)
        total_stmt = select(func.count()).select_from(base_stmt.subquery())
        total = session.execute(total_stmt).scalar_one()
        items_stmt = (
            base_stmt.order_by(InferenceRequest.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        items = session.execute(items_stmt).scalars().all()
    return total, items


def get_request(request_id: str) -> Optional[InferenceRequest]:
    with session_scope() as session:
        return session.get(InferenceRequest, request_id)


def _percentile(values: List[float], percentile: float) -> Optional[float]:
    if not values:
        return None
    values_sorted = sorted(values)
    k = (len(values_sorted) - 1) * percentile
    lower = floor(k)
    upper = ceil(k)
    if lower == upper:
        return values_sorted[int(k)]
    lower_value = values_sorted[lower]
    upper_value = values_sorted[upper]
    return lower_value + (upper_value - lower_value) * (k - lower)


def get_summary(filters: HistoryFilters) -> Dict[str, Optional[float]]:
    """Return aggregated statistics for the provided filters."""
    with session_scope() as session:
        stmt = _apply_filters(select(InferenceRequest), filters)
        items = session.execute(stmt).scalars().all()

    total_requests = len(items)
    success = sum(1 for item in items if item.status == "success")
    error = total_requests - success

    dogs_total = sum(item.dogs_total for item in items)
    dogs_nomuzzle = sum(item.dogs_nomuzzle for item in items)
    dogs_muzzle = sum((item.dogs_muzzle or 0) for item in items)
    nomuzzle_rate = (dogs_nomuzzle / dogs_total) if dogs_total else 0.0

    times = [item.inference_time_ms for item in items if item.inference_time_ms is not None]
    inference_time_avg = (
        sum(times) / len(times) if times else None
    )
    inference_time_p95 = _percentile(times, 0.95) if times else None

    return {
        "period": {
            "from": filters.date_from,
            "to": filters.date_to,
        },
        "requests": {"total": total_requests, "success": success, "error": error},
        "dogs": {
            "total": dogs_total,
            "nomuzzle": dogs_nomuzzle,
            "muzzle": dogs_muzzle,
            "nomuzzle_rate": nomuzzle_rate,
        },
        "performance": {
            "inference_time_ms_avg": inference_time_avg,
            "inference_time_ms_p95": inference_time_p95,
        },
    }
