"""Offline unit tests for AC-03 US daily bars, split normalization, and Alpaca client."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx

from src.alphacouncil.contracts import Source
from src.alphacouncil.metrics import price_metrics
from src.alphacouncil.providers.actions import (
    SplitEvent,
    load_splits_file,
    normalize_closes_for_splits,
)
from src.alphacouncil.providers.prices import (
    ALPACA_BARS_URL,
    AlpacaPriceClient,
    DailyBar,
    PriceProviderError,
    build_price_series,
    expected_trading_sessions,
    load_bars_file,
)
from src.alphacouncil.session import Session, default_us_calendar, resolve_session

UTC = timezone.utc


def _make_session(as_of: date = date(2026, 11, 27)) -> Session:
    calendar = default_us_calendar()
    return resolve_session(
        as_of=as_of,
        now_utc=datetime(as_of.year, as_of.month, as_of.day, 23, 0, 0, tzinfo=UTC),
        calendar=calendar,
    )


def _make_bars(
    dates: list[date],
    closes: list[float],
    *,
    calendar,
    collected_at: datetime,
    feed: str = "iex",
) -> list[DailyBar]:
    return [
        DailyBar(
            session_date=d,
            close=c,
            available_at=calendar.close_utc(d),
            collected_at=collected_at,
            feed=feed,
        )
        for d, c in zip(dates, closes)
    ]


class SplitNormalizationTests(unittest.TestCase):
    def setUp(self):
        self.calendar = default_us_calendar()
        self.session = _make_session(date(2026, 11, 27))
        self.collected_at = datetime(2026, 11, 27, 22, 0, 0, tzinfo=UTC)
        self.dates = expected_trading_sessions(
            self.session.session_date, self.calendar, max_sessions=64
        )

    def test_two_for_one_split_eliminates_fake_drawdown(self):
        split_ex_date = self.dates[32]
        raw_closes = [100.0 if d < split_ex_date else 50.0 for d in self.dates]
        bars = _make_bars(
            self.dates, raw_closes, calendar=self.calendar, collected_at=self.collected_at
        )
        split = SplitEvent(
            ex_date=split_ex_date,
            numerator=2.0,
            denominator=1.0,
            source=Source(
                provider="verified-actions",
                ref="file://nvda_splits.json",
                available_at=self.calendar.close_utc(split_ex_date),
                collected_at=self.collected_at,
            ),
            source_id="split_2for1",
        )

        series = build_price_series(
            ticker="NVDA",
            bars=bars,
            session=self.session,
            calendar=self.calendar,
            feed="iex",
            provider="alpaca",
            ref=ALPACA_BARS_URL,
            collected_at=self.collected_at,
            splits=[split],
        )

        self.assertEqual(series.raw_close, 50.0)
        self.assertEqual(len(series.adjusted_closes), 64)
        self.assertTrue(all(c == 50.0 for c in series.adjusted_closes))
        self.assertIn("split_2for1", series.sources)
        self.assertIn("prices_iex", series.sources)

        metrics = price_metrics(series.adjusted_closes)
        self.assertEqual(metrics["mdd63"], 0.0)
        self.assertEqual(metrics["return63"], 0.0)
        self.assertEqual(metrics["sma20"], 50.0)
        self.assertEqual(metrics["sma60"], 50.0)

    def test_future_split_after_session_date_is_ignored(self):
        raw_closes = [100.0 for _ in self.dates]
        bars = _make_bars(
            self.dates, raw_closes, calendar=self.calendar, collected_at=self.collected_at
        )
        future_split = SplitEvent(
            ex_date=self.session.session_date + timedelta(days=3),
            numerator=4.0,
            denominator=1.0,
            source=Source(
                provider="verified-actions",
                ref="file://future_split.json",
                available_at=self.session.cutoff - timedelta(hours=1),
                collected_at=self.collected_at,
            ),
            source_id="split_future",
        )

        adjusted, applied_ids = normalize_closes_for_splits(bars, [future_split], self.session)
        self.assertEqual(adjusted, raw_closes)
        self.assertEqual(applied_ids, [])

    def test_unavailable_split_after_cutoff_is_ignored(self):
        split_ex_date = self.dates[32]
        raw_closes = [100.0 for _ in self.dates]
        bars = _make_bars(
            self.dates, raw_closes, calendar=self.calendar, collected_at=self.collected_at
        )
        late_split = SplitEvent(
            ex_date=split_ex_date,
            numerator=2.0,
            denominator=1.0,
            source=Source(
                provider="verified-actions",
                ref="file://late_split.json",
                available_at=self.session.cutoff + timedelta(seconds=1),
                collected_at=self.collected_at,
            ),
        )

        adjusted, applied_ids = normalize_closes_for_splits(bars, [late_split], self.session)
        self.assertEqual(adjusted, raw_closes)
        self.assertEqual(applied_ids, [])

    def test_invalid_or_conflicting_split_raises_data_error(self):
        bars = _make_bars(
            self.dates[-5:], [100.0] * 5, calendar=self.calendar, collected_at=self.collected_at
        )
        bad_split = SplitEvent(
            ex_date=self.dates[-2],
            numerator=0.0,
            denominator=1.0,
            source=Source(
                provider="verified-actions",
                ref="file://bad_split.json",
                available_at=self.calendar.close_utc(self.dates[-2]),
                collected_at=self.collected_at,
            ),
        )
        with self.assertRaises(PriceProviderError) as ctx:
            normalize_closes_for_splits(bars, [bad_split], self.session)
        self.assertEqual(ctx.exception.code, "DATA_ERROR")

        conflict_a = SplitEvent(
            ex_date=self.dates[-2],
            numerator=2.0,
            denominator=1.0,
            source=Source(
                provider="verified-actions",
                ref="file://split_a.json",
                available_at=self.calendar.close_utc(self.dates[-2]),
                collected_at=self.collected_at,
            ),
        )
        conflict_b = SplitEvent(
            ex_date=self.dates[-2],
            numerator=3.0,
            denominator=1.0,
            source=Source(
                provider="verified-actions",
                ref="file://split_b.json",
                available_at=self.calendar.close_utc(self.dates[-2]),
                collected_at=self.collected_at,
            ),
        )
        with self.assertRaises(PriceProviderError) as ctx:
            normalize_closes_for_splits(bars, [conflict_a, conflict_b], self.session)
        self.assertEqual(ctx.exception.code, "DATA_ERROR")

    def test_load_splits_file_and_sanitize_ref(self):
        payload = {
            "provider": "local-splits",
            "collected_at": "2026-11-27T22:00:00Z",
            "splits": [
                {
                    "ex_date": "2026-10-01",
                    "numerator": 2,
                    "denominator": 1,
                    "source_id": "split_20261001",
                    "ref": "https://example.com/splits?symbol=NVDA&api_key=SUPERSECRET",
                    "available_at": "2026-10-01T20:00:00Z",
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "splits.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            events = load_splits_file(path)

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].ex_date, date(2026, 10, 1))
        self.assertEqual(events[0].factor, 2.0)
        self.assertNotIn("SUPERSECRET", events[0].source.ref)
        self.assertNotIn("api_key", events[0].source.ref)


class ContiguityAndValidationTests(unittest.TestCase):
    def setUp(self):
        self.calendar = default_us_calendar()
        self.session = _make_session(date(2026, 11, 27))
        self.collected_at = datetime(2026, 11, 27, 22, 0, 0, tzinfo=UTC)
        self.dates = expected_trading_sessions(
            self.session.session_date, self.calendar, max_sessions=64
        )

    def test_missing_trading_day_truncates_to_contiguous_63_bars(self):
        # Drop the oldest of the 64 expected dates (leaving 63 contiguous bars ending at session_date)
        # Also include an even older bar before the gap to prove we do NOT skip across gaps.
        older_dates = expected_trading_sessions(
            self.session.session_date, self.calendar, max_sessions=70
        )
        gap_day = self.dates[0]
        present_dates = [d for d in older_dates if d != gap_day]
        closes = [100.0 + idx * 0.5 for idx in range(len(present_dates))]
        bars = _make_bars(
            present_dates, closes, calendar=self.calendar, collected_at=self.collected_at
        )

        series = build_price_series(
            ticker="NVDA",
            bars=bars,
            session=self.session,
            calendar=self.calendar,
            feed="iex",
            provider="alpaca",
            ref=ALPACA_BARS_URL,
            collected_at=self.collected_at,
        )

        self.assertEqual(len(series.adjusted_closes), 63)
        self.assertEqual(series.session_dates, self.dates[1:])
        self.assertIsNotNone(series.missing_reason)
        self.assertIn(gap_day.isoformat(), series.missing_reason)

        metrics = price_metrics(series.adjusted_closes)
        self.assertIsNotNone(metrics["sma20"])
        self.assertIsNotNone(metrics["sma60"])
        self.assertIsNotNone(metrics["rsi14"])
        self.assertIsNone(metrics["return63"])
        self.assertIsNone(metrics["vol63"])
        self.assertIsNone(metrics["mdd63"])

    def test_missing_session_date_bar_does_not_fallback_to_previous_day(self):
        # All 63 earlier trading days exist, but session_date itself is missing.
        bars = _make_bars(
            self.dates[:-1],
            [110.0] * 63,
            calendar=self.calendar,
            collected_at=self.collected_at,
        )

        series = build_price_series(
            ticker="NVDA",
            bars=bars,
            session=self.session,
            calendar=self.calendar,
            feed="iex",
            provider="alpaca",
            ref=ALPACA_BARS_URL,
            collected_at=self.collected_at,
        )

        self.assertIsNone(series.raw_close)
        self.assertEqual(series.adjusted_closes, [])
        self.assertEqual(series.session_dates, [])
        self.assertIsNotNone(series.missing_reason)
        self.assertIn(self.session.session_date.isoformat(), series.missing_reason)

    def test_duplicate_conflicting_session_is_invalidated(self):
        bars = _make_bars(
            self.dates,
            [100.0 + i for i in range(64)],
            calendar=self.calendar,
            collected_at=self.collected_at,
        )
        # Inject a conflicting duplicate close for the 10th-from-last session.
        conflict_day = self.dates[-10]
        bars.append(
            DailyBar(
                session_date=conflict_day,
                close=999.99,
                available_at=self.calendar.close_utc(conflict_day),
                collected_at=self.collected_at,
                feed="iex",
            )
        )

        series = build_price_series(
            ticker="NVDA",
            bars=bars,
            session=self.session,
            calendar=self.calendar,
            feed="iex",
            provider="alpaca",
            ref=ALPACA_BARS_URL,
            collected_at=self.collected_at,
        )

        # Only the 9 sessions strictly after conflict_day remain contiguous.
        self.assertEqual(len(series.adjusted_closes), 9)
        self.assertEqual(series.session_dates, self.dates[-9:])
        self.assertIsNotNone(series.missing_reason)
        self.assertIn("conflicting duplicate", series.missing_reason)

    def test_non_positive_close_invalidates_session(self):
        closes = [100.0] * 64
        closes[-1] = 0.0  # Invalid close on session_date itself
        bars = _make_bars(
            self.dates, closes, calendar=self.calendar, collected_at=self.collected_at
        )

        series = build_price_series(
            ticker="NVDA",
            bars=bars,
            session=self.session,
            calendar=self.calendar,
            feed="iex",
            provider="alpaca",
            ref=ALPACA_BARS_URL,
            collected_at=self.collected_at,
        )

        self.assertIsNone(series.raw_close)
        self.assertEqual(series.adjusted_closes, [])
        self.assertIsNotNone(series.missing_reason)
        self.assertIn("non-positive", series.missing_reason)

    def test_feed_mismatch_in_bars_raises_invalid_feed(self):
        bars = _make_bars(
            self.dates[-3:], [100.0] * 3, calendar=self.calendar, collected_at=self.collected_at
        )
        bars.append(
            DailyBar(
                session_date=self.dates[-4],
                close=99.0,
                available_at=self.calendar.close_utc(self.dates[-4]),
                collected_at=self.collected_at,
                feed="sip",
            )
        )

        with self.assertRaises(PriceProviderError) as ctx:
            build_price_series(
                ticker="NVDA",
                bars=bars,
                session=self.session,
                calendar=self.calendar,
                feed="iex",
                provider="alpaca",
                ref=ALPACA_BARS_URL,
                collected_at=self.collected_at,
            )
        self.assertEqual(ctx.exception.code, "INVALID_FEED")


class AlpacaClientAndLocalFileTests(unittest.TestCase):
    def setUp(self):
        self.calendar = default_us_calendar()
        self.session = _make_session(date(2026, 11, 27))
        self.collected_at = datetime(2026, 11, 27, 22, 0, 0, tzinfo=UTC)
        self.dates = expected_trading_sessions(
            self.session.session_date, self.calendar, max_sessions=64
        )

    def _alpaca_bar_json(self, d: date, close: float) -> dict:
        # Alpaca daily bar timestamp is midnight ET (05:00Z in EST or 04:00Z in EDT).
        return {
            "t": f"{d.isoformat()}T05:00:00Z",
            "available_at": self.calendar.close_utc(d).isoformat(),
            "o": close,
            "h": close + 1.0,
            "l": close - 1.0,
            "c": close,
            "v": 100000,
        }

    def test_pagination_merges_pages_and_strips_secrets(self):
        seen_requests: list[httpx.Request] = []
        page1_bars = [self._alpaca_bar_json(d, 100.0 + i) for i, d in enumerate(self.dates[:32])]
        page2_bars = [
            self._alpaca_bar_json(d, 100.0 + i) for i, d in enumerate(self.dates[32:], start=32)
        ]

        def handler(request: httpx.Request) -> httpx.Response:
            seen_requests.append(request)
            self.assertEqual(request.method, "GET")
            self.assertEqual(request.url.host, "data.alpaca.markets")
            self.assertEqual(request.url.path, "/v2/stocks/bars")
            self.assertEqual(request.url.params.get("feed"), "iex")
            self.assertEqual(request.url.params.get("adjustment"), "raw")
            self.assertEqual(request.url.params.get("timeframe"), "1Day")
            self.assertEqual(request.url.params.get("asof"), self.session.session_date.isoformat())

            if request.url.params.get("page_token") is None:
                return httpx.Response(
                    200, json={"bars": {"NVDA": page1_bars}, "next_page_token": "tok_page_2"}
                )
            self.assertEqual(request.url.params.get("page_token"), "tok_page_2")
            return httpx.Response(
                200, json={"bars": {"NVDA": page2_bars}, "next_page_token": None}
            )

        http_client = httpx.Client(transport=httpx.MockTransport(handler))
        client = AlpacaPriceClient(
            api_key="PK_SECRET_KEY",
            api_secret="SK_SECRET_VALUE",
            http_client=http_client,
            sleep_fn=lambda _: None,
        )

        series = client.fetch_price_series(
            ticker="NVDA",
            session=self.session,
            calendar=self.calendar,
            collected_at=self.collected_at,
        )

        self.assertEqual(len(seen_requests), 2)
        self.assertEqual(len(series.adjusted_closes), 64)
        self.assertEqual(series.raw_close, 163.0)
        self.assertEqual(series.session_dates, self.dates)
        self.assertIsNone(series.missing_reason)

        src = series.sources["prices_iex"]
        self.assertEqual(src.provider, "alpaca")
        self.assertNotIn("PK_SECRET_KEY", src.ref)
        self.assertNotIn("SK_SECRET_VALUE", src.ref)
        # Ensure available_at is the session cutoff, NOT bar start timestamp 05:00Z.
        self.assertEqual(src.available_at, self.session.cutoff)

    def test_auth_401_and_403_abort_immediately_without_retry(self):
        for status_code in (401, 403):
            with self.subTest(status_code=status_code):
                attempts = 0
                sleeps: list[float] = []

                def handler(request: httpx.Request) -> httpx.Response:
                    nonlocal attempts
                    attempts += 1
                    return httpx.Response(status_code, json={"message": "forbidden"})

                client = AlpacaPriceClient(
                    api_key="k",
                    api_secret="s",
                    http_client=httpx.Client(transport=httpx.MockTransport(handler)),
                    sleep_fn=sleeps.append,
                )

                with self.assertRaises(PriceProviderError) as ctx:
                    client.fetch_price_series(
                        ticker="NVDA",
                        session=self.session,
                        calendar=self.calendar,
                        collected_at=self.collected_at,
                    )
                self.assertEqual(ctx.exception.code, "AUTH_ERROR")
                self.assertEqual(attempts, 1)
                self.assertEqual(sleeps, [])

    def test_503_retries_up_to_two_times_and_recovers_on_third(self):
        attempts = 0
        sleeps: list[float] = []

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                return httpx.Response(503, text="Service Unavailable")
            bars = [self._alpaca_bar_json(self.session.session_date, 125.0)]
            return httpx.Response(200, json={"bars": {"NVDA": bars}, "next_page_token": None})

        client = AlpacaPriceClient(
            api_key="k",
            api_secret="s",
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
            sleep_fn=sleeps.append,
        )

        series = client.fetch_price_series(
            ticker="NVDA",
            session=self.session,
            calendar=self.calendar,
            collected_at=self.collected_at,
        )
        self.assertEqual(attempts, 3)
        self.assertEqual(len(sleeps), 2)
        self.assertEqual(series.raw_close, 125.0)

    def test_503_exhausts_retries_after_three_attempts(self):
        attempts = 0
        sleeps: list[float] = []

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            return httpx.Response(503, text="Service Unavailable")

        client = AlpacaPriceClient(
            api_key="k",
            api_secret="s",
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
            sleep_fn=sleeps.append,
        )

        with self.assertRaises(PriceProviderError) as ctx:
            client.fetch_price_series(
                ticker="NVDA",
                session=self.session,
                calendar=self.calendar,
                collected_at=self.collected_at,
            )
        self.assertEqual(ctx.exception.code, "NETWORK_ERROR")
        self.assertEqual(attempts, 3)
        self.assertEqual(len(sleeps), 2)

    def test_429_respects_retry_after_header(self):
        attempts = 0
        sleeps: list[float] = []

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            return httpx.Response(429, headers={"Retry-After": "3"}, text="Too Many Requests")

        client = AlpacaPriceClient(
            api_key="k",
            api_secret="s",
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
            sleep_fn=sleeps.append,
        )

        with self.assertRaises(PriceProviderError) as ctx:
            client.fetch_price_series(
                ticker="NVDA",
                session=self.session,
                calendar=self.calendar,
                collected_at=self.collected_at,
            )
        self.assertEqual(ctx.exception.code, "RATE_LIMIT")
        self.assertEqual(attempts, 3)
        self.assertEqual(sleeps, [3.0, 3.0])

    def test_disallowed_host_and_unconfigured_sip_feed_rejected(self):
        for bad_url in (
            "https://evil.example.com/v2/stocks/bars",
            "http://data.alpaca.markets/v2/stocks/bars",
            "https://data.alpaca.markets/v1beta1/news",
            "https://user:pass@data.alpaca.markets/v2/stocks/bars",
        ):
            with self.subTest(bad_url=bad_url), self.assertRaises(PriceProviderError) as ctx:
                AlpacaPriceClient(api_key="k", api_secret="s", base_url=bad_url)
            self.assertEqual(ctx.exception.code, "INVALID_HOST")

        with self.assertRaises(PriceProviderError) as ctx:
            AlpacaPriceClient(api_key="k", api_secret="s", feed="sip")
        self.assertEqual(ctx.exception.code, "INVALID_FEED")

        # Explicitly allowing SIP succeeds.
        sip_client = AlpacaPriceClient(api_key="k", api_secret="s", feed="sip", allow_sip=True)
        self.assertEqual(sip_client.feed, "sip")

    def test_redirect_response_is_rejected(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(302, headers={"Location": "https://evil.example.com/bars"})

        client = AlpacaPriceClient(
            api_key="k",
            api_secret="s",
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
            sleep_fn=lambda _: None,
        )
        with self.assertRaises(PriceProviderError) as ctx:
            client.fetch_price_series(
                ticker="NVDA",
                session=self.session,
                calendar=self.calendar,
                collected_at=self.collected_at,
            )
        self.assertEqual(ctx.exception.code, "INVALID_HOST")

    def test_local_file_loader_matches_alpaca_price_series_structure(self):
        split_ex_date = self.dates[32]
        raw_closes = [100.0 if d < split_ex_date else 50.0 for d in self.dates]
        split = SplitEvent(
            ex_date=split_ex_date,
            numerator=2.0,
            denominator=1.0,
            source=Source(
                provider="verified-actions",
                ref="file://splits.json",
                available_at=self.calendar.close_utc(split_ex_date),
                collected_at=self.collected_at,
            ),
            source_id="split_2for1",
        )

        alpaca_bars = [
            self._alpaca_bar_json(d, c) for d, c in zip(self.dates, raw_closes)
        ]
        client = AlpacaPriceClient(
            api_key="k",
            api_secret="s",
            http_client=httpx.Client(
                transport=httpx.MockTransport(
                    lambda req: httpx.Response(
                        200, json={"bars": {"NVDA": alpaca_bars}, "next_page_token": None}
                    )
                )
            ),
            sleep_fn=lambda _: None,
        )
        alpaca_series = client.fetch_price_series(
            ticker="NVDA",
            session=self.session,
            calendar=self.calendar,
            splits=[split],
            collected_at=self.collected_at,
        )

        file_payload = {
            "ticker": "NVDA",
            "feed": "iex",
            "collected_at": "2026-11-27T22:00:00Z",
            "bars": [
                {"session_date": d.isoformat(), "close": c, "available_at": self.calendar.close_utc(d).isoformat()}
                for d, c in zip(self.dates, raw_closes)
            ],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "nvda_iex.json"
            path.write_text(json.dumps(file_payload), encoding="utf-8")
            file_series = load_bars_file(
                path,
                session=self.session,
                calendar=self.calendar,
                splits=[split],
                expected_feed="iex",
            )

        self.assertEqual(file_series.ticker, alpaca_series.ticker)
        self.assertEqual(file_series.feed, alpaca_series.feed)
        self.assertEqual(file_series.raw_close, alpaca_series.raw_close)
        self.assertEqual(file_series.adjusted_closes, alpaca_series.adjusted_closes)
        self.assertEqual(file_series.session_dates, alpaca_series.session_dates)
        self.assertEqual(file_series.missing_reason, alpaca_series.missing_reason)
        self.assertEqual(set(file_series.sources.keys()), set(alpaca_series.sources.keys()))


if __name__ == "__main__":
    unittest.main()
