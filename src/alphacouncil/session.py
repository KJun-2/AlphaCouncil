"""Trading session resolution and point-in-time availability checks."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Protocol, runtime_checkable
from zoneinfo import ZoneInfo

NEW_YORK_TZ = ZoneInfo("America/New_York")
REGULAR_CLOSE_ET = time(16, 0)
EARLY_CLOSE_ET = time(13, 0)


class SessionError(ValueError):
    """Raised when a requested date cannot be resolved to a completed session."""

    def __init__(self, message: str, code: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Session:
    """Resolved market session and UTC cutoff for a point-in-time request."""

    as_of: date
    session_date: date
    cutoff: datetime
    calendar_version: str


@runtime_checkable
class TradingCalendar(Protocol):
    """Exchange trading schedule providing completed session dates and UTC closes."""

    version: str

    def previous_or_same(self, day: date) -> date: ...

    def close_utc(self, day: date) -> datetime: ...


def _is_aware(value: datetime) -> bool:
    return value.tzinfo is not None and value.utcoffset() is not None


class StaticTradingCalendar:
    """Fixed-range exchange calendar supporting holidays, early closes, and DST."""

    def __init__(
        self,
        *,
        version: str,
        start_date: date,
        end_date: date,
        holidays: Collection[date] = (),
        early_closes: Mapping[date, time] | Collection[date] = (),
        tz: ZoneInfo = NEW_YORK_TZ,
        regular_close: time = REGULAR_CLOSE_ET,
        early_close_time: time = EARLY_CLOSE_ET,
    ) -> None:
        if start_date > end_date:
            raise ValueError("start_date must be on or before end_date")
        self.version = version
        self.start_date = start_date
        self.end_date = end_date
        self._holidays: frozenset[date] = frozenset(holidays)
        if isinstance(early_closes, Mapping):
            self._early_closes: dict[date, time] = dict(early_closes)
        else:
            self._early_closes = {day: early_close_time for day in early_closes}
        self._tz = tz
        self._regular_close = regular_close

    def _ensure_in_range(self, day: date) -> None:
        if day < self.start_date or day > self.end_date:
            raise SessionError(
                f"Calendar {self.version!r} does not cover {day.isoformat()}",
                code="CALENDAR_UNAVAILABLE",
            )

    def _is_trading_day(self, day: date) -> bool:
        return day.weekday() < 5 and day not in self._holidays

    def previous_or_same(self, day: date) -> date:
        self._ensure_in_range(day)
        current = day
        while current >= self.start_date:
            if self._is_trading_day(current):
                return current
            current -= timedelta(days=1)
        raise SessionError(
            f"No trading day found on or before {day.isoformat()} in calendar {self.version!r}",
            code="CALENDAR_UNAVAILABLE",
        )

    def close_utc(self, day: date) -> datetime:
        self._ensure_in_range(day)
        if not self._is_trading_day(day):
            raise SessionError(
                f"{day.isoformat()} is not a trading day in calendar {self.version!r}",
                code="CALENDAR_UNAVAILABLE",
            )
        close_local_time = self._early_closes.get(day, self._regular_close)
        close_local = datetime.combine(day, close_local_time, tzinfo=self._tz)
        return close_local.astimezone(timezone.utc)


def default_us_calendar() -> StaticTradingCalendar:
    """Return the default US equity (Nasdaq/NYSE) calendar for 2025-2029."""
    holidays = {
        # 2025
        date(2025, 1, 1),   # New Year's Day
        date(2025, 1, 9),   # National Day of Mourning (Jimmy Carter)
        date(2025, 1, 20),  # Martin Luther King Jr. Day
        date(2025, 2, 17),  # Presidents' Day
        date(2025, 4, 18),  # Good Friday
        date(2025, 5, 26),  # Memorial Day
        date(2025, 6, 19),  # Juneteenth
        date(2025, 7, 4),   # Independence Day
        date(2025, 9, 1),   # Labor Day
        date(2025, 11, 27), # Thanksgiving Day
        date(2025, 12, 25), # Christmas Day
        # 2026
        date(2026, 1, 1),   # New Year's Day
        date(2026, 1, 19),  # Martin Luther King Jr. Day
        date(2026, 2, 16),  # Presidents' Day
        date(2026, 4, 3),   # Good Friday
        date(2026, 5, 25),  # Memorial Day
        date(2026, 6, 19),  # Juneteenth
        date(2026, 7, 3),   # Independence Day (observed)
        date(2026, 9, 7),   # Labor Day
        date(2026, 11, 26), # Thanksgiving Day
        date(2026, 12, 25), # Christmas Day
        # NYSE Group 2027–2029 holiday and early closing calendar
        date(2027, 1, 1), date(2027, 1, 18), date(2027, 2, 15), date(2027, 3, 26),
        date(2027, 5, 31), date(2027, 6, 18), date(2027, 7, 5), date(2027, 9, 6),
        date(2027, 11, 25), date(2027, 12, 24),
        date(2028, 1, 17), date(2028, 2, 21), date(2028, 4, 14), date(2028, 5, 29),
        date(2028, 6, 19), date(2028, 7, 4), date(2028, 9, 4), date(2028, 11, 23),
        date(2028, 12, 25),
        date(2029, 1, 1), date(2029, 1, 15), date(2029, 2, 19), date(2029, 3, 30),
        date(2029, 5, 28), date(2029, 6, 19), date(2029, 7, 4), date(2029, 9, 3),
        date(2029, 11, 22), date(2029, 12, 25),
    }
    early_closes = {
        # 2025 (13:00 ET)
        date(2025, 7, 3): EARLY_CLOSE_ET,
        date(2025, 11, 28): EARLY_CLOSE_ET,
        date(2025, 12, 24): EARLY_CLOSE_ET,
        # 2026 (13:00 ET)
        date(2026, 11, 27): EARLY_CLOSE_ET,
        date(2026, 12, 24): EARLY_CLOSE_ET,
        date(2027, 11, 26): EARLY_CLOSE_ET,
        date(2028, 7, 3): EARLY_CLOSE_ET,
        date(2028, 11, 24): EARLY_CLOSE_ET,
        date(2029, 7, 3): EARLY_CLOSE_ET,
        date(2029, 11, 23): EARLY_CLOSE_ET,
        date(2029, 12, 24): EARLY_CLOSE_ET,
    }
    return StaticTradingCalendar(
        version="us-nasdaq-2025-2029-v2",
        start_date=date(2025, 1, 1),
        end_date=date(2029, 12, 31),
        holidays=holidays,
        early_closes=early_closes,
        tz=NEW_YORK_TZ,
        regular_close=REGULAR_CLOSE_ET,
        early_close_time=EARLY_CLOSE_ET,
    )


def resolve_session(
    as_of: date,
    now_utc: datetime,
    calendar: TradingCalendar,
) -> Session:
    """Resolve a requested America/New_York calendar date to a completed session."""
    if not isinstance(now_utc, datetime) or not _is_aware(now_utc):
        raise SessionError(
            "now_utc must be a timezone-aware datetime",
            code="INVALID_DATETIME",
        )

    now = now_utc.astimezone(timezone.utc)
    now_et = now.astimezone(NEW_YORK_TZ)
    if as_of > now_et.date():
        raise SessionError(
            f"Requested date {as_of.isoformat()} is in the future (ET date is {now_et.date().isoformat()})",
            code="FUTURE_DATE",
        )

    session_date = calendar.previous_or_same(as_of)
    raw_cutoff = calendar.close_utc(session_date)
    if not isinstance(raw_cutoff, datetime) or not _is_aware(raw_cutoff):
        raise SessionError(
            "calendar.close_utc must return a timezone-aware datetime",
            code="INVALID_DATETIME",
        )
    cutoff = raw_cutoff.astimezone(timezone.utc)

    if now < cutoff:
        raise SessionError(
            f"Session {session_date.isoformat()} has not closed yet (cutoff {cutoff.isoformat()})",
            code="SESSION_OPEN",
        )

    return Session(
        as_of=as_of,
        session_date=session_date,
        cutoff=cutoff,
        calendar_version=calendar.version,
    )


def is_available(
    available_at: datetime | None,
    collected_at: datetime,
    session: Session,
) -> bool:
    """Return True only when a record was publicly available by both cutoff and collection time."""
    if available_at is None:
        return False
    if (
        not _is_aware(available_at)
        or not _is_aware(collected_at)
        or not _is_aware(session.cutoff)
    ):
        return False
    return available_at <= session.cutoff and available_at <= collected_at
