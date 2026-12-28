"""Offline unit tests for AC-01 session resolution and availability checks."""

import unittest
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from src.alphacouncil.session import (
    Session,
    SessionError,
    StaticTradingCalendar,
    default_us_calendar,
    is_available,
    resolve_session,
)

UTC = timezone.utc
NY_TZ = ZoneInfo("America/New_York")


class _NaiveCutoffCalendar:
    version = "broken-naive-v1"

    def previous_or_same(self, day: date) -> date:
        return day

    def close_utc(self, day: date) -> datetime:
        return datetime(day.year, day.month, day.day, 21, 0, 0)


class ResolveSessionTests(unittest.TestCase):
    def setUp(self):
        self.calendar = default_us_calendar()

    def test_early_close_day_after_close(self):
        # 2026-11-27 is the day after Thanksgiving (early close at 13:00 EST -> 18:00 UTC).
        session = resolve_session(
            as_of=date(2026, 11, 27),
            now_utc=datetime(2026, 11, 27, 18, 0, 0, tzinfo=UTC),
            calendar=self.calendar,
        )
        self.assertEqual(
            session,
            Session(
                as_of=date(2026, 11, 27),
                session_date=date(2026, 11, 27),
                cutoff=datetime(2026, 11, 27, 18, 0, 0, tzinfo=UTC),
                calendar_version=self.calendar.version,
            ),
        )

    def test_weekend_keeps_as_of_and_resolves_previous_session(self):
        # Saturday 2026-11-28 resolves to Friday 2026-11-27 early close (18:00 UTC).
        session = resolve_session(
            as_of=date(2026, 11, 28),
            now_utc=datetime(2026, 11, 28, 15, 0, 0, tzinfo=UTC),
            calendar=self.calendar,
        )
        self.assertEqual(session.as_of, date(2026, 11, 28))
        self.assertEqual(session.session_date, date(2026, 11, 27))
        self.assertEqual(session.cutoff, datetime(2026, 11, 27, 18, 0, 0, tzinfo=UTC))

    def test_holiday_resolves_previous_trading_day(self):
        # Thanksgiving 2026-11-26 resolves to Wednesday 2026-11-25 (21:00 UTC).
        session = resolve_session(
            as_of=date(2026, 11, 26),
            now_utc=datetime(2026, 11, 26, 15, 0, 0, tzinfo=UTC),
            calendar=self.calendar,
        )
        self.assertEqual(session.as_of, date(2026, 11, 26))
        self.assertEqual(session.session_date, date(2026, 11, 25))
        self.assertEqual(session.cutoff, datetime(2026, 11, 25, 21, 0, 0, tzinfo=UTC))

    def test_session_still_open_raises_session_open(self):
        with self.assertRaises(SessionError) as ctx:
            resolve_session(
                as_of=date(2026, 11, 27),
                now_utc=datetime(2026, 11, 27, 17, 59, 59, tzinfo=UTC),
                calendar=self.calendar,
            )
        self.assertEqual(ctx.exception.code, "SESSION_OPEN")

    def test_future_date_raises_future_date(self):
        with self.assertRaises(SessionError) as ctx:
            resolve_session(
                as_of=date(2026, 11, 28),
                now_utc=datetime(2026, 11, 27, 22, 0, 0, tzinfo=UTC),
                calendar=self.calendar,
            )
        self.assertEqual(ctx.exception.code, "FUTURE_DATE")

    def test_future_date_uses_new_york_date_not_utc_date(self):
        # 2026-11-28T02:00:00Z is still 2026-11-27 21:00 EST in New York.
        with self.assertRaises(SessionError) as ctx:
            resolve_session(
                as_of=date(2026, 11, 28),
                now_utc=datetime(2026, 11, 28, 2, 0, 0, tzinfo=UTC),
                calendar=self.calendar,
            )
        self.assertEqual(ctx.exception.code, "FUTURE_DATE")

    def test_dst_summer_edt_vs_winter_est_cutoffs(self):
        # Summer EDT (UTC-4): 16:00 EDT == 20:00 UTC.
        summer = resolve_session(
            as_of=date(2026, 7, 15),
            now_utc=datetime(2026, 7, 15, 20, 0, 0, tzinfo=UTC),
            calendar=self.calendar,
        )
        self.assertEqual(summer.cutoff, datetime(2026, 7, 15, 20, 0, 0, tzinfo=UTC))

        # Winter EST (UTC-5): 16:00 EST == 21:00 UTC.
        winter = resolve_session(
            as_of=date(2026, 1, 15),
            now_utc=datetime(2026, 1, 15, 21, 0, 0, tzinfo=UTC),
            calendar=self.calendar,
        )
        self.assertEqual(winter.cutoff, datetime(2026, 1, 15, 21, 0, 0, tzinfo=UTC))
        self.assertNotEqual(summer.cutoff.time(), winter.cutoff.time())

    def test_naive_now_utc_raises_invalid_datetime(self):
        with self.assertRaises(SessionError) as ctx:
            resolve_session(
                as_of=date(2026, 11, 27),
                now_utc=datetime(2026, 11, 27, 19, 0, 0),
                calendar=self.calendar,
            )
        self.assertEqual(ctx.exception.code, "INVALID_DATETIME")

    def test_naive_calendar_cutoff_raises_invalid_datetime(self):
        with self.assertRaises(SessionError) as ctx:
            resolve_session(
                as_of=date(2026, 11, 27),
                now_utc=datetime(2026, 11, 27, 22, 0, 0, tzinfo=UTC),
                calendar=_NaiveCutoffCalendar(),
            )
        self.assertEqual(ctx.exception.code, "INVALID_DATETIME")

    def test_2027_through_2029_holidays_and_early_closes(self):
        calendar = default_us_calendar()
        self.assertEqual(calendar.close_utc(date(2027, 1, 4)).hour, 21)
        self.assertEqual(calendar.close_utc(date(2027, 11, 26)).hour, 18)
        self.assertEqual(calendar.previous_or_same(date(2028, 7, 4)), date(2028, 7, 3))
        self.assertEqual(calendar.close_utc(date(2028, 7, 3)).hour, 17)
        self.assertEqual(calendar.close_utc(date(2029, 12, 24)).hour, 18)

    def test_out_of_range_calendar_date_raises_calendar_unavailable(self):
        for out_of_range in (date(2024, 12, 31), date(2030, 1, 4)):
            with self.subTest(as_of=out_of_range), self.assertRaises(SessionError) as ctx:
                resolve_session(
                    as_of=out_of_range,
                    now_utc=datetime(2030, 1, 5, 0, 0, 0, tzinfo=UTC),
                    calendar=self.calendar,
                )
            self.assertEqual(ctx.exception.code, "CALENDAR_UNAVAILABLE")

    def test_calendar_without_prior_trading_day_raises_calendar_unavailable(self):
        weekend_only = StaticTradingCalendar(
            version="weekend-only-v1",
            start_date=date(2026, 11, 28),
            end_date=date(2026, 11, 29),
        )
        with self.assertRaises(SessionError) as ctx:
            resolve_session(
                as_of=date(2026, 11, 29),
                now_utc=datetime(2026, 11, 29, 18, 0, 0, tzinfo=UTC),
                calendar=weekend_only,
            )
        self.assertEqual(ctx.exception.code, "CALENDAR_UNAVAILABLE")


class IsAvailableTests(unittest.TestCase):
    def setUp(self):
        self.session = Session(
            as_of=date(2026, 11, 27),
            session_date=date(2026, 11, 27),
            cutoff=datetime(2026, 11, 27, 18, 0, 0, tzinfo=UTC),
            calendar_version="us-nasdaq-2025-2026-v1",
        )
        self.collected_after = datetime(2026, 11, 27, 19, 0, 0, tzinfo=UTC)

    def test_exact_cutoff_boundary(self):
        at_cutoff = datetime(2026, 11, 27, 18, 0, 0, tzinfo=UTC)
        after_cutoff = datetime(2026, 11, 27, 18, 0, 1, tzinfo=UTC)
        self.assertTrue(is_available(at_cutoff, self.collected_after, self.session))
        self.assertFalse(is_available(after_cutoff, self.collected_after, self.session))

    def test_non_utc_aware_timezone_is_compared_by_instant(self):
        at_cutoff_et = datetime(2026, 11, 27, 13, 0, 0, tzinfo=NY_TZ)
        after_cutoff_et = datetime(2026, 11, 27, 13, 0, 1, tzinfo=NY_TZ)
        self.assertTrue(is_available(at_cutoff_et, self.collected_after, self.session))
        self.assertFalse(is_available(after_cutoff_et, self.collected_after, self.session))

    def test_unknown_or_naive_datetimes_return_false(self):
        aware_ok = datetime(2026, 11, 27, 17, 0, 0, tzinfo=UTC)
        naive_ok = datetime(2026, 11, 27, 17, 0, 0)
        self.assertFalse(is_available(None, self.collected_after, self.session))
        self.assertFalse(is_available(naive_ok, self.collected_after, self.session))
        self.assertFalse(is_available(aware_ok, naive_ok, self.session))

    def test_available_after_collected_returns_false(self):
        collected = datetime(2026, 11, 27, 17, 0, 0, tzinfo=UTC)
        available_later = collected + timedelta(seconds=1)
        self.assertFalse(is_available(available_later, collected, self.session))
        self.assertTrue(is_available(collected, collected, self.session))


if __name__ == "__main__":
    unittest.main()
