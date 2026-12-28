"""Alpaca news provider with strict host allowlist, point-in-time filtering, and URL deduplication."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import isfinite
import re
import time as time_mod
from typing import Any, Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from ..contracts import METRICS, NewsItem, Source
from ..session import Session, is_available

ALPACA_NEWS_URL = "https://data.alpaca.markets/v1beta1/news"
ALLOWED_ALPACA_NEWS_HOST = "data.alpaca.markets"
ALLOWED_ALPACA_NEWS_PATH = "/v1beta1/news"
MAX_NEWS_ITEMS = 5
MAX_HEADLINE_LEN = 180
MAX_SUMMARY_LEN = 300
DEFAULT_LOOKBACK_DAYS = 7
DEFAULT_LIMIT = 50
DEFAULT_MAX_RETRIES = 2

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
_WHITESPACE_RE = re.compile(r"\s+")


class NewsProviderError(ValueError):
    """Raised when news client configuration or input validation fails."""

    def __init__(self, message: str, code: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class NewsResult:
    """Result of fetching and point-in-time filtering news articles."""

    status: Literal["OK", "EMPTY", "UNAVAILABLE"]
    items: list[NewsItem]
    sources: dict[str, Source]
    error_code: str | None = None


@dataclass(frozen=True)
class _CandidateArticle:
    dedup_key: str
    headline: str
    summary: str
    safe_ref: str
    created_at: datetime
    updated_at: datetime
    available_at: datetime


def _sanitize_url(url: str) -> str:
    """Strip credentials, fragments, and sensitive query parameters from a URL."""
    cleaned = url.strip()
    if not cleaned:
        return ""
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


def _normalize_dedup_url(url: str) -> str:
    """Normalize a URL for deduplication by stripping query params, fragment, and trailing slash."""
    cleaned = url.strip()
    parts = urlsplit(cleaned)
    scheme = parts.scheme.lower()
    hostname = (parts.hostname or "").lower()
    port = parts.port
    if (scheme == "https" and port == 443) or (scheme == "http" and port == 80):
        port = None
    netloc = f"{hostname}:{port}" if port is not None else hostname
    path = parts.path.rstrip("/")
    return urlunsplit((scheme, netloc, path, "", ""))


def _validate_alpaca_news_url(url: str) -> str:
    """Allow ONLY https://data.alpaca.markets/v1beta1/news without embedded credentials or query."""
    parts = urlsplit(url)
    if (
        parts.scheme != "https"
        or parts.hostname != ALLOWED_ALPACA_NEWS_HOST
        or parts.path != ALLOWED_ALPACA_NEWS_PATH
        or parts.port not in (None, 443)
        or parts.username is not None
        or parts.password is not None
        or parts.query != ""
        or parts.fragment != ""
    ):
        raise NewsProviderError(
            f"Disallowed Alpaca news endpoint URL: {_sanitize_url(url)!r}. "
            f"Only {ALPACA_NEWS_URL!r} is permitted.",
            code="INVALID_HOST",
        )
    return ALPACA_NEWS_URL


def _parse_aware_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str) and value.strip():
        raw = value.strip()
        if raw.endswith(("Z", "z")):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError:
            return None
    else:
        return None
    if dt.tzinfo is None or dt.utcoffset() is None:
        return None
    return dt.astimezone(timezone.utc)


def _format_utc_z(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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


def _clean_text(value: Any, max_len: int) -> str:
    """Normalize whitespace and safely truncate untrusted article text as plain data."""
    if not isinstance(value, str):
        return ""
    collapsed = _WHITESPACE_RE.sub(" ", value).strip()
    if len(collapsed) > max_len:
        collapsed = collapsed[:max_len].strip()
    return collapsed


def filter_and_build_news(
    raw_articles: Sequence[Mapping[str, Any]],
    *,
    ticker: str,
    session: Session,
    collected_at: datetime,
) -> NewsResult:
    """Filter raw Alpaca news articles by ticker and cutoff, deduplicate URLs, and take top 5."""
    collected_utc = _parse_aware_datetime(collected_at)
    if collected_utc is None:
        raise NewsProviderError("collected_at must be a timezone-aware datetime", code="DATA_ERROR")

    norm_ticker = ticker.strip().upper()
    if not norm_ticker:
        raise NewsProviderError("ticker must be non-empty", code="DATA_ERROR")

    candidates: list[_CandidateArticle] = []

    for article in raw_articles:
        if not isinstance(article, Mapping):
            continue

        # Filter by ticker if symbols field is present
        if "symbols" in article and article["symbols"] is not None:
            symbols = article["symbols"]
            if not isinstance(symbols, Sequence) or isinstance(symbols, (str, bytes)):
                continue
            symbol_set = {
                s.strip().upper()
                for s in symbols
                if isinstance(s, str) and s.strip()
            }
            if norm_ticker not in symbol_set:
                continue

        # Require both created_at and updated_at to be valid and <= min(cutoff, collected_at)
        created_at = _parse_aware_datetime(article.get("created_at"))
        if created_at is None or not is_available(created_at, collected_utc, session):
            continue

        updated_at = _parse_aware_datetime(article.get("updated_at"))
        if updated_at is None or not is_available(updated_at, collected_utc, session):
            continue

        raw_url = article.get("url")
        if not isinstance(raw_url, str) or not raw_url.strip():
            continue

        safe_ref = _sanitize_url(raw_url)
        if not safe_ref:
            continue
        dedup_key = _normalize_dedup_url(raw_url)
        if not dedup_key:
            continue

        headline = _clean_text(article.get("headline"), MAX_HEADLINE_LEN)
        if not headline:
            continue
        summary = _clean_text(article.get("summary"), MAX_SUMMARY_LEN)

        available_at = max(created_at, updated_at)
        candidates.append(
            _CandidateArticle(
                dedup_key=dedup_key,
                headline=headline,
                summary=summary,
                safe_ref=safe_ref,
                created_at=created_at,
                updated_at=updated_at,
                available_at=available_at,
            )
        )

    # Sort newest-first by created_at (tie-break by updated_at desc, dedup_key asc)
    candidates.sort(key=lambda c: (-c.created_at.timestamp(), -c.updated_at.timestamp(), c.dedup_key))

    selected: list[_CandidateArticle] = []
    seen_urls: set[str] = set()
    for cand in candidates:
        if cand.dedup_key in seen_urls:
            continue
        seen_urls.add(cand.dedup_key)
        selected.append(cand)
        if len(selected) >= MAX_NEWS_ITEMS:
            break

    items: list[NewsItem] = []
    sources: dict[str, Source] = {}

    for idx, cand in enumerate(selected, start=1):
        item_id = f"news_{idx}"
        assert item_id not in METRICS
        source_id = f"news_src_{idx}"
        items.append(
            NewsItem(
                id=item_id,
                headline=cand.headline,
                summary=cand.summary,
                source_id=source_id,
            )
        )
        sources[source_id] = Source(
            provider="alpaca_news",
            ref=cand.safe_ref,
            available_at=cand.available_at,
            collected_at=collected_utc,
        )

    status: Literal["OK", "EMPTY"] = "OK" if items else "EMPTY"
    return NewsResult(status=status, items=items, sources=sources, error_code=None)


class AlpacaNewsClient:
    """Allowlisted GET-only Alpaca news client with retry policy and fail-safe NewsResult."""

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        *,
        base_url: str = ALPACA_NEWS_URL,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time_mod.sleep,
        timeout_seconds: float = 10.0,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ) -> None:
        self._url = _validate_alpaca_news_url(base_url)
        self._api_key = api_key
        self._api_secret = api_secret
        self._http_client = http_client
        self._sleep_fn = sleep_fn
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries

    def fetch_news(
        self,
        ticker: str,
        session: Session,
        *,
        collected_at: datetime | None = None,
    ) -> NewsResult:
        """Fetch up to 5 point-in-time verified news items for ``ticker`` within 7 days of cutoff."""
        norm_ticker = ticker.strip().upper()
        if not norm_ticker:
            raise NewsProviderError("ticker must be non-empty", code="DATA_ERROR")

        coll_utc = (
            _parse_aware_datetime(collected_at)
            if collected_at is not None
            else datetime.now(timezone.utc)
        )
        if coll_utc is None:
            raise NewsProviderError("collected_at must be a timezone-aware datetime", code="DATA_ERROR")

        start_utc = session.cutoff - timedelta(days=DEFAULT_LOOKBACK_DAYS)
        params = {
            "symbols": norm_ticker,
            "start": _format_utc_z(start_utc),
            "end": _format_utc_z(session.cutoff),
            "include_content": "false",
            "sort": "desc",
            "limit": str(DEFAULT_LIMIT),
        }
        headers = {
            "APCA-API-KEY-ID": self._api_key,
            "APCA-API-SECRET-KEY": self._api_secret,
            "Accept": "application/json",
        }

        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(follow_redirects=False)
        attempts = self._max_retries + 1
        last_error_code = "NETWORK_ERROR"

        try:
            for attempt in range(attempts):
                try:
                    response = client.get(
                        self._url,
                        params=params,
                        headers=headers,
                        timeout=self._timeout_seconds,
                        follow_redirects=False,
                    )
                except httpx.TimeoutException:
                    last_error_code = "TIMEOUT"
                    if attempt < attempts - 1:
                        self._sleep_fn(float(attempt + 1))
                        continue
                    return NewsResult(
                        status="UNAVAILABLE",
                        items=[],
                        sources={},
                        error_code=last_error_code,
                    )
                except httpx.HTTPError:
                    last_error_code = "NETWORK_ERROR"
                    if attempt < attempts - 1:
                        self._sleep_fn(float(attempt + 1))
                        continue
                    return NewsResult(
                        status="UNAVAILABLE",
                        items=[],
                        sources={},
                        error_code=last_error_code,
                    )

                status = response.status_code

                if status in (401, 403):
                    return NewsResult(
                        status="UNAVAILABLE",
                        items=[],
                        sources={},
                        error_code="AUTH_ERROR",
                    )

                if 300 <= status < 400:
                    return NewsResult(
                        status="UNAVAILABLE",
                        items=[],
                        sources={},
                        error_code="INVALID_HOST",
                    )

                if status == 429:
                    last_error_code = "RATE_LIMIT"
                    if attempt < attempts - 1:
                        delay = _parse_retry_after(response.headers.get("Retry-After"))
                        self._sleep_fn(delay)
                        continue
                    return NewsResult(
                        status="UNAVAILABLE",
                        items=[],
                        sources={},
                        error_code=last_error_code,
                    )

                if 500 <= status < 600:
                    last_error_code = "SERVER_ERROR"
                    if attempt < attempts - 1:
                        self._sleep_fn(float(attempt + 1))
                        continue
                    return NewsResult(
                        status="UNAVAILABLE",
                        items=[],
                        sources={},
                        error_code=last_error_code,
                    )

                if status != 200:
                    return NewsResult(
                        status="UNAVAILABLE",
                        items=[],
                        sources={},
                        error_code=f"HTTP_{status}",
                    )

                try:
                    payload = response.json()
                except ValueError:
                    return NewsResult(
                        status="UNAVAILABLE",
                        items=[],
                        sources={},
                        error_code="DATA_ERROR",
                    )

                if not isinstance(payload, Mapping):
                    return NewsResult(
                        status="UNAVAILABLE",
                        items=[],
                        sources={},
                        error_code="DATA_ERROR",
                    )

                raw_articles = payload.get("news", [])
                if raw_articles is None:
                    raw_articles = []
                if not isinstance(raw_articles, list):
                    return NewsResult(
                        status="UNAVAILABLE",
                        items=[],
                        sources={},
                        error_code="DATA_ERROR",
                    )

                return filter_and_build_news(
                    raw_articles,
                    ticker=norm_ticker,
                    session=session,
                    collected_at=coll_utc,
                )

            return NewsResult(
                status="UNAVAILABLE",
                items=[],
                sources={},
                error_code=last_error_code,
            )
        finally:
            if owns_client:
                client.close()
