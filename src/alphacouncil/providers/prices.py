"""US daily bar collection (Alpaca API & local JSON files) and contiguity validation."""

from __future__ import annotations

import json
from contextlib import nullcontext
import time as time_mod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from math import isclose, isfinite
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from src.alphacouncil.contracts import Source
from src.alphacouncil.providers.actions import SplitEvent, normalize_closes_for_splits, parse_split_page
from src.alphacouncil.session import (
    NEW_YORK_TZ,
    Session,
    SessionError,
    TradingCalendar,
    is_available,
)

ALPACA_BARS_URL = "https://data.alpaca.markets/v2/stocks/bars"
ACTIONS_URL = "https://data.alpaca.markets/v1/corporate-actions"
ALLOWED_ALPACA_HOST = "data.alpaca.markets"
ALLOWED_ALPACA_PATH = "/v2/stocks/bars"
DEFAULT_MAX_SESSIONS = 64
MAX_PAGINATION_PAGES = 50
MAX_RETRIES = 2  # Total 3 attempts

FeedType = Literal["iex", "sip", "synthetic"]
AlpacaFeedType = Literal["iex", "sip"]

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


class PriceProviderError(ValueError):
    """Raised when price collection, host/feed policy, or data validation fails."""

    def __init__(self, message: str, code: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class DailyBar:
    """Single daily closing bar with point-in-time availability metadata."""

    session_date: date
    close: float
    available_at: datetime
    collected_at: datetime
    feed: str


@dataclass(frozen=True)
class PriceSeries:
    """Validated contiguous close series ready for deterministic metric computation."""

    ticker: str
    feed: FeedType
    raw_close: float | None
    adjusted_closes: list[float]
    session_dates: list[date]
    sources: dict[str, Source]
    missing_reason: str | None = None
    raw_bars: tuple[DailyBar, ...] = ()
    splits: tuple[SplitEvent, ...] = ()


def sanitize_ref(ref: str) -> str:
    """Strip credentials and sensitive query parameters from a provenance reference."""
    if not isinstance(ref, str) or not ref.strip():
        raise PriceProviderError("Source ref must be a non-empty string", code="DATA_ERROR")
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


def _validate_alpaca_url(url: str) -> str:
    parts = urlsplit(url)
    if (
        parts.scheme != "https"
        or parts.hostname != ALLOWED_ALPACA_HOST
        or parts.path != ALLOWED_ALPACA_PATH
        or parts.port not in (None, 443)
        or parts.username is not None
        or parts.password is not None
        or parts.query != ""
        or parts.fragment != ""
    ):
        raise PriceProviderError(
            f"Disallowed Alpaca endpoint URL: {sanitize_ref(url)!r}. "
            f"Only {ALPACA_BARS_URL!r} is permitted.",
            code="INVALID_HOST",
        )
    return ALPACA_BARS_URL


def _validate_alpaca_feed(feed: str, *, allow_sip: bool) -> AlpacaFeedType:
    if feed == "iex":
        return "iex"
    if feed == "sip":
        if not allow_sip:
            raise PriceProviderError(
                "Feed 'sip' is not permitted unless explicitly configured (allow_sip=True)",
                code="INVALID_FEED",
            )
        return "sip"
    raise PriceProviderError(
        f"Unsupported Alpaca feed {feed!r}; expected 'iex' or explicitly configured 'sip'",
        code="INVALID_FEED",
    )


def _is_valid_close(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and isfinite(value)
        and value > 0
    )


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
            raise PriceProviderError(
                f"Invalid ISO datetime for {field_name}: {value!r}", code="DATA_ERROR"
            ) from exc
    else:
        raise PriceProviderError(
            f"Missing or invalid datetime for {field_name}", code="DATA_ERROR"
        )
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise PriceProviderError(
            f"Datetime for {field_name} must be timezone-aware", code="DATA_ERROR"
        )
    return dt.astimezone(timezone.utc)


def _format_utc_z(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def expected_trading_sessions(
    session_date: date,
    calendar: TradingCalendar,
    max_sessions: int = DEFAULT_MAX_SESSIONS,
) -> list[date]:
    """Return up to ``max_sessions`` consecutive trading days ending on ``session_date``."""
    if max_sessions <= 0:
        raise PriceProviderError("max_sessions must be positive", code="DATA_ERROR")

    # Verify session_date itself is a trading day in the calendar.
    resolved = calendar.previous_or_same(session_date)
    if resolved != session_date:
        raise PriceProviderError(
            f"{session_date.isoformat()} is not a trading day in calendar {calendar.version!r}",
            code="DATA_ERROR",
        )

    sessions_rev = [session_date]
    cursor = session_date
    while len(sessions_rev) < max_sessions:
        prev_day = cursor - timedelta(days=1)
        try:
            prev_session = calendar.previous_or_same(prev_day)
        except SessionError:
            break
        if prev_session >= cursor:
            break
        sessions_rev.append(prev_session)
        cursor = prev_session

    sessions_rev.reverse()
    return sessions_rev


def build_price_series(
    *,
    ticker: str,
    bars: Sequence[DailyBar],
    session: Session,
    calendar: TradingCalendar,
    feed: FeedType,
    provider: str,
    ref: str,
    collected_at: datetime,
    splits: Sequence[SplitEvent] = (),
    max_sessions: int = DEFAULT_MAX_SESSIONS,
) -> PriceSeries:
    """Validate bars, enforce contiguity backward from ``session.session_date``, and normalize splits."""
    if feed not in ("iex", "sip", "synthetic"):
        raise PriceProviderError(f"Invalid feed: {feed!r}", code="INVALID_FEED")

    collected_utc = _parse_iso_datetime(collected_at, "collected_at")
    safe_ref = sanitize_ref(ref)

    for bar in bars:
        if bar.feed != feed:
            raise PriceProviderError(
                f"Feed mismatch for {ticker}: expected {feed!r}, got {bar.feed!r}",
                code="INVALID_FEED",
            )

    grouped: dict[date, list[DailyBar]] = {}
    invalid_dates: dict[date, str] = {}
    for bar in bars:
        if bar.session_date > session.session_date:
            continue
        try:
            earliest = calendar.close_utc(bar.session_date)
        except SessionError:
            continue
        if (not is_available(bar.available_at, bar.collected_at, session)
                or bar.available_at < earliest or bar.available_at > collected_utc):
            invalid_dates[bar.session_date] = "No verified close version available by cutoff"
            continue
        grouped.setdefault(bar.session_date, []).append(bar)

    valid_by_date: dict[date, DailyBar] = {}

    for bar_date, day_bars in grouped.items():
        if any(not _is_valid_close(b.close) for b in day_bars):
            invalid_dates[bar_date] = (
                f"non-positive or non-finite close on {bar_date.isoformat()}"
            )
            continue

        first_close = float(day_bars[0].close)
        if any(
            not isclose(float(b.close), first_close, rel_tol=0.0, abs_tol=1e-9)
            for b in day_bars[1:]
        ):
            invalid_dates[bar_date] = (
                f"conflicting duplicate closes on {bar_date.isoformat()}"
            )
            continue

        canonical = max(day_bars, key=lambda b: (b.available_at, b.collected_at))
        valid_by_date[bar_date] = DailyBar(
            session_date=bar_date,
            close=first_close,
            available_at=canonical.available_at.astimezone(timezone.utc),
            collected_at=canonical.collected_at.astimezone(timezone.utc),
            feed=feed,
        )

    expected_dates = expected_trading_sessions(
        session.session_date, calendar, max_sessions=max_sessions
    )

    contiguous_rev: list[DailyBar] = []
    gap_date: date | None = None
    gap_detail: str | None = None

    for expected_day in reversed(expected_dates):
        bar = valid_by_date.get(expected_day)
        if bar is None:
            gap_date = expected_day
            gap_detail = invalid_dates.get(
                expected_day, f"missing trading day {expected_day.isoformat()}"
            )
            break
        contiguous_rev.append(bar)

    contiguous_bars = list(reversed(contiguous_rev))

    if not contiguous_bars:
        reason = gap_detail or f"missing close bar for {session.session_date.isoformat()}"
        return PriceSeries(
            ticker=ticker,
            feed=feed,
            raw_close=None,
            adjusted_closes=[],
            session_dates=[],
            sources={},
            missing_reason=reason,
        )

    adjusted_closes, applied_split_ids = normalize_closes_for_splits(
        contiguous_bars, splits, session
    )
    session_dates = [bar.session_date for bar in contiguous_bars]
    raw_close = contiguous_bars[-1].close

    latest_avail = max(bar.available_at for bar in contiguous_bars)
    effective_collected = max(collected_utc, latest_avail)
    price_source_id = f"prices_{feed}"
    sources: dict[str, Source] = {
        price_source_id: Source(
            provider=provider,
            ref=safe_ref,
            available_at=latest_avail,
            collected_at=effective_collected,
        )
    }

    split_by_id: dict[str, SplitEvent] = {}
    for split in splits:
        if split.ex_date <= session.session_date and is_available(
            split.available_at, split.collected_at, session
        ):
            split_by_id.setdefault(split.resolved_source_id(), split)

    for sid in applied_split_ids:
        split = split_by_id.get(sid)
        if split is not None:
            sources[sid] = Source(
                provider=split.source.provider,
                ref=sanitize_ref(split.source.ref),
                available_at=split.source.available_at,
                collected_at=split.source.collected_at,
            )

    missing_reason: str | None = None
    if gap_date is not None:
        missing_reason = (
            f"contiguous history truncated ({len(contiguous_bars)}/{max_sessions} sessions): "
            f"{gap_detail}"
        )

    return PriceSeries(
        ticker=ticker,
        feed=feed,
        raw_close=raw_close,
        adjusted_closes=adjusted_closes,
        session_dates=session_dates,
        sources=sources,
        missing_reason=missing_reason,
        raw_bars=tuple(contiguous_bars),
        splits=tuple(split_by_id[sid] for sid in applied_split_ids),
    )


def _parse_retry_after(header_value: str | None, default_delay: float = 1.0) -> float:
    if not header_value:
        return default_delay
    try:
        delay = float(header_value.strip())
        if isfinite(delay) and delay >= 0:
            return delay
    except ValueError:
        pass
    return default_delay


def _alpaca_bar_to_daily_bar(
    raw_bar: dict[str, Any],
    *,
    feed: str,
    collected_at: datetime,
    calendar: TradingCalendar,
) -> DailyBar | None:
    timestamp_raw = raw_bar.get("t")
    if not isinstance(timestamp_raw, str):
        raise PriceProviderError("Alpaca bar is missing timestamp 't'", code="DATA_ERROR")
    bar_ts = _parse_iso_datetime(timestamp_raw, "bar.t")
    bar_date = bar_ts.astimezone(NEW_YORK_TZ).date()

    # A session close is a lower bound, never a version publication timestamp.
    try:
        close_at = calendar.close_utc(bar_date)
        stamp = raw_bar.get("available_at") or raw_bar.get("updated_at")
        available_at = _parse_iso_datetime(stamp, "bar.available_at") if stamp else collected_at
        if available_at < close_at:
            return None
    except SessionError:
        return None

    close_val = raw_bar.get("c")
    if isinstance(close_val, bool) or not isinstance(close_val, (int, float)):
        close_float = float("nan")
    else:
        close_float = float(close_val)

    return DailyBar(
        session_date=bar_date,
        close=close_float,
        available_at=available_at.astimezone(timezone.utc),
        collected_at=collected_at,
        feed=feed,
    )


class AlpacaPriceClient:
    """Allowlisted GET-only Alpaca daily bars client with pagination and retry policy."""

    def __init__(
        self,
        *,
        api_key: str,
        api_secret: str,
        feed: AlpacaFeedType = "iex",
        allow_sip: bool = False,
        base_url: str = ALPACA_BARS_URL,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time_mod.sleep,
        timeout_seconds: float = 10.0,
        max_retries: int = MAX_RETRIES,
        observed_bars: dict[str, tuple[float, datetime]] | None = None,
    ) -> None:
        self.observed_bars = observed_bars or {}
        self._url = _validate_alpaca_url(base_url)
        self.feed: AlpacaFeedType = _validate_alpaca_feed(feed, allow_sip=allow_sip)
        self._api_key = api_key
        self._api_secret = api_secret
        self._http_client = http_client
        self._sleep_fn = sleep_fn
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries

    def _get_page(
        self,
        client: httpx.Client,
        params: dict[str, str],
        headers: dict[str, str],
        *, actions: bool = False,
    ) -> dict[str, Any]:
        attempts = self._max_retries + 1
        last_error: PriceProviderError | None = None

        for attempt in range(attempts):
            try:
                response = client.get(
                    ACTIONS_URL if actions else self._url,
                    params=params,
                    headers=headers,
                    timeout=self._timeout_seconds,
                    follow_redirects=False,
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = PriceProviderError(
                    f"Alpaca network/timeout error on attempt {attempt + 1}: {exc}",
                    code="NETWORK_ERROR",
                )
                if attempt < attempts - 1:
                    self._sleep_fn(float(attempt + 1))
                    continue
                raise last_error from exc

            status = response.status_code

            if status in (401, 403):
                raise PriceProviderError(
                    f"Alpaca authentication/authorization failed (HTTP {status})",
                    code="AUTH_ERROR",
                )

            if 300 <= status < 400:
                raise PriceProviderError(
                    f"Alpaca redirect rejected (HTTP {status})",
                    code="INVALID_HOST",
                )

            if status == 429:
                last_error = PriceProviderError(
                    "Alpaca rate limit exceeded (HTTP 429)",
                    code="RATE_LIMIT",
                )
                if attempt < attempts - 1:
                    delay = _parse_retry_after(response.headers.get("Retry-After"))
                    self._sleep_fn(delay)
                    continue
                raise last_error

            if 500 <= status < 600:
                last_error = PriceProviderError(
                    f"Alpaca server error (HTTP {status})",
                    code="NETWORK_ERROR",
                )
                if attempt < attempts - 1:
                    self._sleep_fn(float(attempt + 1))
                    continue
                raise last_error

            if status != 200:
                raise PriceProviderError(
                    f"Unexpected Alpaca HTTP status {status}",
                    code="DATA_ERROR",
                )

            try:
                payload = response.json()
            except ValueError as exc:
                raise PriceProviderError(
                    f"Invalid JSON in Alpaca response: {exc}",
                    code="DATA_ERROR",
                ) from exc

            if not isinstance(payload, dict):
                raise PriceProviderError(
                    "Alpaca response payload must be a JSON object",
                    code="DATA_ERROR",
                )
            return payload

        assert last_error is not None
        raise last_error

    def fetch_splits(self, ticker: str, session: Session, start: date, collected_at: datetime,
                     observations: dict[str, datetime]) -> list[SplitEvent]:
        params = {"symbols": ticker, "types": "forward_split,reverse_split",
                  "start": start.isoformat(), "end": session.session_date.isoformat(),
                  "limit": "1000", "data_quality": "all"}
        ref = ACTIONS_URL + "?" + urlencode(params)
        headers = {"APCA-API-KEY-ID": self._api_key, "APCA-API-SECRET-KEY": self._api_secret}
        seen = set()
        by_day: dict[date, SplitEvent] = {}
        with (nullcontext(self._http_client) if self._http_client else httpx.Client(trust_env=False)) as client:
            for _ in range(MAX_PAGINATION_PAGES):
                page = self._get_page(client, params, headers, actions=True)
                for event in parse_split_page(page, ticker, session, collected_at, ref, observations):
                    if by_day.setdefault(event.ex_date, event) != event:
                        raise PriceProviderError("Conflicting split history", code="DATA_ERROR")
                token = page.get("next_page_token")
                if token is None or token == "":
                    return sorted(by_day.values(), key=lambda e: e.ex_date)
                if not isinstance(token, str) or token in seen:
                    raise PriceProviderError("Invalid split pagination", code="DATA_ERROR")
                seen.add(token)
                params["page_token"] = token
        raise PriceProviderError("Incomplete split history", code="DATA_ERROR")

    def fetch_bars(
        self,
        *,
        ticker: str,
        session: Session,
        calendar: TradingCalendar,
        collected_at: datetime | None = None,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
    ) -> tuple[list[DailyBar], str, datetime]:
        """Fetch raw daily bars from Alpaca across all pages."""
        coll_utc = (
            _parse_iso_datetime(collected_at, "collected_at")
            if collected_at is not None
            else datetime.now(timezone.utc)
        )
        expected_dates = expected_trading_sessions(
            session.session_date, calendar, max_sessions=max_sessions
        )
        start_local = datetime.combine(expected_dates[0], time(0, 0), tzinfo=NEW_YORK_TZ)
        base_params = {
            "symbols": ticker,
            "timeframe": "1Day",
            "feed": self.feed,
            "adjustment": "raw",
            "sort": "asc",
            "start": _format_utc_z(start_local),
            "end": _format_utc_z(session.cutoff),
            "asof": session.session_date.isoformat(),
        }
        headers = {
            "APCA-API-KEY-ID": self._api_key,
            "APCA-API-SECRET-KEY": self._api_secret,
            "Accept": "application/json",
        }
        canonical_ref = sanitize_ref(f"{self._url}?{urlencode(base_params)}")

        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(follow_redirects=False)
        bars: list[DailyBar] = []
        seen_tokens: set[str] = set()
        next_token: str | None = None

        try:
            for _ in range(MAX_PAGINATION_PAGES):
                params = dict(base_params)
                if next_token:
                    params["page_token"] = next_token

                payload = self._get_page(client, params, headers)
                bars_map = payload.get("bars")
                if bars_map is None:
                    raw_bars: list[Any] = []
                elif isinstance(bars_map, dict):
                    raw_bars = bars_map.get(ticker, [])
                    if not isinstance(raw_bars, list):
                        raise PriceProviderError(
                            f"Alpaca bars[{ticker!r}] must be a list",
                            code="DATA_ERROR",
                        )
                else:
                    raise PriceProviderError(
                        "Alpaca response 'bars' must be an object",
                        code="DATA_ERROR",
                    )

                for item in raw_bars:
                    if not isinstance(item, dict):
                        raise PriceProviderError(
                            "Each Alpaca bar entry must be an object",
                            code="DATA_ERROR",
                        )
                    if self.observed_bars:
                        bar_time = _parse_iso_datetime(item.get("t"), "bar.t")
                        key = bar_time.astimezone(NEW_YORK_TZ).date().isoformat()
                        evidence = self.observed_bars.get(key)
                        if evidence and item.get("c") == evidence[0] and not (
                            item.get("updated_at") or item.get("available_at")
                        ):
                            item = {**item, "available_at": evidence[1]}
                    daily_bar = _alpaca_bar_to_daily_bar(
                        item,
                        feed=self.feed,
                        collected_at=coll_utc,
                        calendar=calendar,
                    )
                    if daily_bar is not None:
                        bars.append(daily_bar)

                token = payload.get("next_page_token")
                if not token:
                    break
                if not isinstance(token, str) or token in seen_tokens:
                    raise PriceProviderError(
                        "Invalid or cyclic next_page_token in Alpaca response",
                        code="DATA_ERROR",
                    )
                seen_tokens.add(token)
                next_token = token
            else:
                raise PriceProviderError(
                    f"Alpaca pagination exceeded {MAX_PAGINATION_PAGES} pages",
                    code="DATA_ERROR",
                )
        finally:
            if owns_client:
                client.close()

        return bars, canonical_ref, coll_utc

    def fetch_price_series(
        self,
        *,
        ticker: str,
        session: Session,
        calendar: TradingCalendar,
        splits: Sequence[SplitEvent] = (),
        collected_at: datetime | None = None,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
    ) -> PriceSeries:
        """Fetch daily bars from Alpaca and return a validated, split-normalized PriceSeries."""
        bars, canonical_ref, coll_utc = self.fetch_bars(
            ticker=ticker,
            session=session,
            calendar=calendar,
            collected_at=collected_at,
            max_sessions=max_sessions,
        )
        return build_price_series(
            ticker=ticker,
            bars=bars,
            session=session,
            calendar=calendar,
            feed=self.feed,
            provider="alpaca",
            ref=canonical_ref,
            collected_at=coll_utc,
            splits=splits,
            max_sessions=max_sessions,
        )


def load_bars_file(
    path: str | Path,
    *,
    session: Session,
    calendar: TradingCalendar,
    splits: Sequence[SplitEvent] = (),
    expected_feed: FeedType | None = None,
    collected_at: datetime | None = None,
    max_sessions: int = DEFAULT_MAX_SESSIONS,
) -> PriceSeries:
    """Load local JSON daily bars (or synthetic closes) into the standard PriceSeries format."""
    file_path = Path(path)
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PriceProviderError(
            f"Failed to read price file {file_path.name}: {exc}", code="DATA_ERROR"
        ) from exc

    if not isinstance(payload, dict):
        raise PriceProviderError(
            "Price JSON file must contain a top-level object", code="DATA_ERROR"
        )

    ticker = payload.get("ticker")
    if not isinstance(ticker, str) or not ticker.strip():
        raise PriceProviderError("Price file is missing 'ticker'", code="DATA_ERROR")
    ticker = ticker.strip()

    raw_feed = payload.get("feed")
    if raw_feed is None:
        file_feed: str = "synthetic" if "closes" in payload else "iex"
    elif isinstance(raw_feed, str):
        file_feed = raw_feed.strip()
    else:
        raise PriceProviderError("Price file 'feed' must be a string", code="INVALID_FEED")

    if file_feed not in ("iex", "sip", "synthetic"):
        raise PriceProviderError(
            f"Unsupported feed {file_feed!r} in price file", code="INVALID_FEED"
        )
    if expected_feed is not None and file_feed != expected_feed:
        raise PriceProviderError(
            f"Feed mismatch in {file_path.name}: expected {expected_feed!r}, got {file_feed!r}",
            code="INVALID_FEED",
        )
    feed: FeedType = file_feed  # type: ignore[assignment]

    provider = str(payload.get("provider") or ("synthetic" if feed == "synthetic" else "local-file")).strip()
    ref = sanitize_ref(str(payload.get("ref") or f"file://{file_path.name}"))

    if collected_at is not None:
        coll_utc = _parse_iso_datetime(collected_at, "collected_at")
    elif "collected_at" in payload:
        coll_utc = _parse_iso_datetime(payload["collected_at"], "collected_at")
    else:
        coll_utc = datetime.now(timezone.utc)

    bars: list[DailyBar] = []

    if "bars" in payload:
        raw_bars = payload["bars"]
        if isinstance(raw_bars, dict):
            raw_bars = raw_bars.get(ticker, [])
        if not isinstance(raw_bars, list):
            raise PriceProviderError("Price file 'bars' must be a list", code="DATA_ERROR")

        for idx, item in enumerate(raw_bars):
            if not isinstance(item, dict):
                raise PriceProviderError(
                    f"Bar entry at index {idx} must be an object", code="DATA_ERROR"
                )
            bar_feed = str(item.get("feed", feed)).strip()
            if bar_feed != feed:
                raise PriceProviderError(
                    f"Feed mismatch at bar index {idx}: expected {feed!r}, got {bar_feed!r}",
                    code="INVALID_FEED",
                )

            if "session_date" in item or "date" in item:
                raw_date = item.get("session_date", item.get("date"))
                if not isinstance(raw_date, str):
                    raise PriceProviderError(
                        f"Invalid session_date at bar index {idx}", code="DATA_ERROR"
                    )
                try:
                    bar_date = date.fromisoformat(raw_date.strip())
                except ValueError as exc:
                    raise PriceProviderError(
                        f"Invalid ISO date at bar index {idx}: {raw_date!r}",
                        code="DATA_ERROR",
                    ) from exc
            elif "t" in item:
                bar_ts = _parse_iso_datetime(item["t"], f"bars[{idx}].t")
                bar_date = bar_ts.astimezone(NEW_YORK_TZ).date()
            else:
                raise PriceProviderError(
                    f"Bar entry at index {idx} missing 'session_date' or 't'",
                    code="DATA_ERROR",
                )

            if "available_at" in item and item["available_at"] is not None:
                avail_utc = _parse_iso_datetime(
                    item["available_at"], f"bars[{idx}].available_at"
                )
            else:
                avail_utc = None

            bar_coll_utc = (
                _parse_iso_datetime(item["collected_at"], f"bars[{idx}].collected_at")
                if "collected_at" in item and item["collected_at"] is not None
                else coll_utc
            )

            close_val = item.get("close", item.get("c"))
            if isinstance(close_val, bool) or not isinstance(close_val, (int, float)):
                close_float = float("nan")
            else:
                close_float = float(close_val)

            bars.append(
                DailyBar(
                    session_date=bar_date,
                    close=close_float,
                    available_at=avail_utc or bar_coll_utc,
                    collected_at=bar_coll_utc,
                    feed=bar_feed,
                )
            )
    elif "closes" in payload:
        raw_closes = payload["closes"]
        if not isinstance(raw_closes, list):
            raise PriceProviderError("Price file 'closes' must be a list", code="DATA_ERROR")
        if raw_closes:
            target_dates = expected_trading_sessions(
                session.session_date, calendar, max_sessions=len(raw_closes)
            )
            aligned_closes = raw_closes[-len(target_dates) :]
            for bar_date, close_val in zip(target_dates, aligned_closes):
                close_float = (
                    float(close_val)
                    if isinstance(close_val, (int, float)) and not isinstance(close_val, bool)
                    else float("nan")
                )
                bars.append(
                    DailyBar(
                        session_date=bar_date,
                        close=close_float,
                        available_at=coll_utc,
                        collected_at=coll_utc,
                        feed=feed,
                    )
                )
    else:
        raise PriceProviderError(
            "Price JSON file must contain either 'bars' or 'closes'", code="DATA_ERROR"
        )

    return build_price_series(
        ticker=ticker,
        bars=bars,
        session=session,
        calendar=calendar,
        feed=feed,
        provider=provider,
        ref=ref,
        collected_at=coll_utc,
        splits=splits,
        max_sessions=max_sessions,
    )
