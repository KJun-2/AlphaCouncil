"""Corporate actions (stock splits) loading and point-in-time close normalization."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from math import isclose, isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from src.alphacouncil.contracts import Source
from src.alphacouncil.session import Session, is_available

if TYPE_CHECKING:
    from src.alphacouncil.providers.prices import DailyBar

_KEY_RE = re.compile(r"^[a-z][a-z0-9_-]{0,47}$")
_SENSITIVE_PARAM_TOKENS = (
    "key",
    "secret",
    "token",
    "password",
    "passwd",
    "auth",
    "credential",
    "sig",
)


def _raise_data_error(message: str) -> Any:
    from src.alphacouncil.providers.prices import PriceProviderError

    raise PriceProviderError(message, code="DATA_ERROR")


def _sanitize_ref(ref: str) -> str:
    """Strip credentials and sensitive query parameters from a provenance reference."""
    if not isinstance(ref, str) or not ref.strip():
        _raise_data_error("Source ref must be a non-empty string")
    cleaned = ref.strip()
    if "://" not in cleaned:
        return cleaned
    parts = urlsplit(cleaned)
    hostname = parts.hostname or ""
    netloc = f"{hostname}:{parts.port}" if parts.port is not None else hostname
    safe_query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not any(tok in k.lower() for tok in _SENSITIVE_PARAM_TOKENS)
    ]
    return urlunsplit((parts.scheme, netloc, parts.path, urlencode(safe_query), ""))


def _parse_iso_datetime(value: Any, field_name: str) -> datetime:
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str) and value.strip():
        raw = value.strip()
        if raw.endswith(("Z", "z")):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError as exc:
            _raise_data_error(f"Invalid ISO datetime for {field_name}: {value!r}")
            raise exc  # unreachable
    else:
        _raise_data_error(f"Missing or invalid datetime for {field_name}")
        raise AssertionError  # unreachable

    if dt.tzinfo is None or dt.utcoffset() is None:
        _raise_data_error(f"Datetime for {field_name} must be timezone-aware")
    return dt.astimezone(timezone.utc)


def _parse_iso_date(value: Any, field_name: str) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, str) and value.strip():
        try:
            return date.fromisoformat(value.strip())
        except ValueError as exc:
            _raise_data_error(f"Invalid ISO date for {field_name}: {value!r}")
            raise exc  # unreachable
    _raise_data_error(f"Missing or invalid date for {field_name}")
    raise AssertionError  # unreachable


def _is_valid_positive_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and isfinite(value)
        and value > 0
    )


@dataclass(frozen=True)
class SplitEvent:
    """Verified stock split event with point-in-time provenance.

    A 2-for-1 split has ``numerator=2.0`` and ``denominator=1.0`` (factor ``2.0``),
    meaning pre-split closes (``bar.session_date < ex_date``) are divided by ``2.0``
    to express them on the post-split basis as of ``session.session_date``.
    """

    ex_date: date
    numerator: float
    denominator: float
    source: Source
    source_id: str | None = None

    @property
    def available_at(self) -> datetime:
        return self.source.available_at

    @property
    def collected_at(self) -> datetime:
        return self.source.collected_at

    @property
    def factor(self) -> float:
        return self.numerator / self.denominator

    def resolved_source_id(self) -> str:
        if self.source_id is not None:
            if not _KEY_RE.match(self.source_id):
                _raise_data_error(f"Invalid split source_id: {self.source_id!r}")
            return self.source_id
        return f"split_{self.ex_date.strftime('%Y%m%d')}"


def _validate_split_event(split: SplitEvent) -> float:
    if not isinstance(split.ex_date, date) or isinstance(split.ex_date, datetime):
        _raise_data_error(f"Invalid split ex_date: {split.ex_date!r}")
    if not _is_valid_positive_number(split.numerator) or not _is_valid_positive_number(
        split.denominator
    ):
        _raise_data_error(
            f"Split ratio on {split.ex_date.isoformat()} must have finite positive "
            f"numerator and denominator (got {split.numerator!r}/{split.denominator!r})"
        )
    factor = float(split.numerator) / float(split.denominator)
    if not isfinite(factor) or factor <= 0:
        _raise_data_error(
            f"Split factor on {split.ex_date.isoformat()} is not finite and positive: {factor!r}"
        )
    # Validate source_id syntax early
    split.resolved_source_id()
    return factor


def normalize_closes_for_splits(
    bars: Sequence[DailyBar],
    splits: Sequence[SplitEvent],
    session: Session,
) -> tuple[list[float], list[str]]:
    """Normalize oldest-first daily closes for splits effective and available by ``session``.

    Only splits with ``ex_date <= session.session_date`` and
    ``is_available(split.available_at, split.collected_at, session)`` are considered.
    Future splits (``ex_date > session.session_date``) are strictly ignored.
    Returns ``(adjusted_closes, applied_split_source_ids)``.
    """
    eligible_by_date: dict[date, tuple[SplitEvent, float]] = {}

    for split in splits:
        if split.ex_date > session.session_date:
            continue
        if not is_available(split.available_at, split.collected_at, session):
            continue
        factor = _validate_split_event(split)
        existing = eligible_by_date.get(split.ex_date)
        if existing is not None:
            _, prev_factor = existing
            if not isclose(prev_factor, factor, rel_tol=1e-9, abs_tol=1e-12):
                _raise_data_error(
                    f"Conflicting split ratios on {split.ex_date.isoformat()}: "
                    f"{prev_factor} vs {factor}"
                )
            continue
        eligible_by_date[split.ex_date] = (split, factor)

    if not bars:
        return [], []

    ordered_splits = [
        eligible_by_date[ex_day] for ex_day in sorted(eligible_by_date.keys())
    ]

    adjusted_closes: list[float] = []
    applied_ids: list[str] = []
    applied_seen: set[str] = set()

    for bar in bars:
        if not _is_valid_positive_number(bar.close):
            _raise_data_error(
                f"Bar close on {bar.session_date.isoformat()} must be finite and positive"
            )
        adjusted = float(bar.close)
        for split, factor in ordered_splits:
            if bar.session_date < split.ex_date:
                adjusted /= factor
                sid = split.resolved_source_id()
                if sid not in applied_seen:
                    applied_seen.add(sid)
                    applied_ids.append(sid)
        if not isfinite(adjusted) or adjusted <= 0:
            _raise_data_error(
                f"Adjusted close on {bar.session_date.isoformat()} is not finite and positive"
            )
        adjusted_closes.append(adjusted)

    return adjusted_closes, applied_ids


def load_splits_file(
    path: str | Path,
    *,
    collected_at: datetime | None = None,
) -> list[SplitEvent]:
    """Load verified split events from a local JSON file."""
    file_path = Path(path)
    try:
        raw_text = file_path.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        _raise_data_error(f"Failed to read splits file {file_path.name}: {exc}")
        raise AssertionError  # unreachable

    default_provider = "local-splits"
    default_ref = f"file://{file_path.name}"
    default_collected = collected_at

    if isinstance(payload, dict):
        items = payload.get("splits")
        if not isinstance(items, list):
            _raise_data_error("Splits JSON object must contain a 'splits' list")
        if isinstance(payload.get("provider"), str) and payload["provider"].strip():
            default_provider = payload["provider"].strip()
        if isinstance(payload.get("ref"), str) and payload["ref"].strip():
            default_ref = payload["ref"].strip()
        if default_collected is None and "collected_at" in payload:
            default_collected = _parse_iso_datetime(
                payload["collected_at"], "collected_at"
            )
    elif isinstance(payload, list):
        items = payload
    else:
        _raise_data_error("Splits JSON must be a list or an object with a 'splits' list")
        raise AssertionError  # unreachable

    events: list[SplitEvent] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            _raise_data_error(f"Split entry at index {idx} must be a JSON object")
        ex_date = _parse_iso_date(item.get("ex_date"), f"splits[{idx}].ex_date")
        numerator = item.get("numerator")
        denominator = item.get("denominator")
        if not _is_valid_positive_number(numerator) or not _is_valid_positive_number(
            denominator
        ):
            _raise_data_error(
                f"Split entry at index {idx} has invalid numerator/denominator"
            )

        source_obj = item.get("source")
        if isinstance(source_obj, dict):
            provider = str(source_obj.get("provider", default_provider)).strip()
            ref = _sanitize_ref(str(source_obj.get("ref", default_ref)))
            avail_dt = _parse_iso_datetime(
                source_obj.get("available_at"), f"splits[{idx}].source.available_at"
            )
            coll_raw = source_obj.get("collected_at", default_collected)
            coll_dt = _parse_iso_datetime(coll_raw, f"splits[{idx}].source.collected_at")
        else:
            provider = str(item.get("provider", default_provider)).strip()
            ref = _sanitize_ref(str(item.get("ref", default_ref)))
            avail_dt = _parse_iso_datetime(
                item.get("available_at"), f"splits[{idx}].available_at"
            )
            coll_raw = item.get("collected_at", default_collected)
            coll_dt = _parse_iso_datetime(coll_raw, f"splits[{idx}].collected_at")

        if not provider:
            _raise_data_error(f"Split entry at index {idx} has empty provider")

        source = Source(
            provider=provider,
            ref=ref,
            available_at=avail_dt,
            collected_at=coll_dt,
        )
        source_id = item.get("source_id")
        if source_id is not None and not isinstance(source_id, str):
            _raise_data_error(f"Split entry at index {idx} source_id must be a string")

        event = SplitEvent(
            ex_date=ex_date,
            numerator=float(numerator),
            denominator=float(denominator),
            source=source,
            source_id=source_id,
        )
        _validate_split_event(event)
        events.append(event)

    return events


def parse_split_page(payload: dict, ticker: str, session: Session, collected_at: datetime,
                     ref: str, observations: dict[str, datetime]) -> list[SplitEvent]:
    """Require evidence for every effective split. Process dates are not publication times."""
    groups = payload.get("corporate_actions")
    if not isinstance(groups, dict):
        _raise_data_error("Missing corporate_actions")
    if any(rows for key, rows in groups.items() if key not in {"forward_splits", "reverse_splits"}):
        _raise_data_error("Unexpected action type")
    events = []
    for kind in ("forward_splits", "reverse_splits"):
        rows = groups.get(kind, [])
        if not isinstance(rows, list):
            _raise_data_error("Invalid split group")
        for row in rows:
            if not isinstance(row, dict) or row.get("symbol") != ticker:
                _raise_data_error("Split ticker mismatch")
            day = _parse_iso_date(row.get("ex_date"), "split.ex_date")
            if day > session.session_date:
                continue
            event_id = row.get("id")
            if not isinstance(event_id, str) or not event_id:
                _raise_data_error("Missing corporate action ID")
            stamp = row.get("available_at") or observations.get(event_id) or collected_at
            available = _parse_iso_datetime(stamp, "split.available_at")
            if not is_available(available, collected_at, session):
                _raise_data_error("Split not verified by cutoff")
            event = SplitEvent(day, row.get("new_rate"), row.get("old_rate"), Source(
                provider="alpaca_actions", ref=_sanitize_ref(ref + "&" + urlencode({"id": event_id})),
                available_at=available, collected_at=collected_at))
            factor = _validate_split_event(event)
            if (kind == "forward_splits" and factor <= 1) or (kind == "reverse_splits" and factor >= 1):
                _raise_data_error("Inconsistent split direction")
            events.append(event)
    return events
