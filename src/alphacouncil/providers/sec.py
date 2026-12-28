"""SEC EDGAR annual fundamentals provider with strict point-in-time verification."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from math import isfinite
import re
import time
from typing import Any
from urllib.parse import urlparse

import httpx

from ..contracts import Source
from ..metrics import annual_metrics
from ..session import NEW_YORK_TZ, Session, is_available
from .actions import SplitEvent

ALLOWED_SEC_HOSTS: frozenset[str] = frozenset({"data.sec.gov", "www.sec.gov"})
COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL_TEMPLATE = "https://data.sec.gov/submissions/CIK{cik}.json"
HISTORICAL_SUBMISSIONS_URL_TEMPLATE = "https://data.sec.gov/submissions/{filename}"
COMPANYFACTS_URL_TEMPLATE = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"

REVENUE_TAGS: tuple[str, ...] = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
)
EPS_TAG = "EarningsPerShareDiluted"
EQUITY_TAG = "StockholdersEquity"
SHARES_TAG = "CommonStockSharesOutstanding"

MIN_ANNUAL_DAYS = 350
MAX_ANNUAL_DAYS = 380
MAX_CONSECUTIVE_GAP_DAYS = 10
MAX_ATTEMPTS = 3

_SAFE_SUBMISSION_FILE_RE = re.compile(r"^[A-Za-z0-9._-]+\.json$")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


class SecProviderError(ValueError):
    """Raised when SEC EDGAR access, validation, or payload parsing fails."""

    def __init__(self, message: str, code: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class AnnualFundamentals:
    """Point-in-time verified annual fundamentals extracted from SEC EDGAR."""

    ticker: str
    cik: str
    fiscal_end: date | None
    revenue: float | None
    prior_revenue: float | None
    eps: float | None
    equity: float | None
    shares: float | None
    sources: dict[str, Source]
    missing_reasons: dict[str, str]
    accession_numbers: list[str]
    basis_checked: bool = False
    applied_splits: tuple[SplitEvent, ...] = ()
    reported_eps: float | None = None
    reported_shares: float | None = None

    def to_annual_metrics(self, close: float | None) -> dict[str, float | None]:
        """Compute PER, PBR, and revenue YoY using the deterministic metrics module."""
        return annual_metrics(
            close=close,
            eps=self.eps,
            equity=self.equity,
            shares=self.shares,
            revenue=self.revenue,
            prior_revenue=self.prior_revenue,
        )


@dataclass(frozen=True)
class _FilingRecord:
    accn: str
    form: str
    report_date: date | None
    filing_date: date | None
    available_at: datetime


def format_cik(cik: int | str) -> str:
    """Normalize a CIK integer or string into a 10-digit zero-padded string."""
    if isinstance(cik, bool):
        raise SecProviderError("CIK must be a numeric string or integer", code="DATA_ERROR")
    raw = str(cik).strip()
    if raw.upper().startswith("CIK"):
        raw = raw[3:].strip()
    if not raw or not raw.isdigit() or len(raw) > 10:
        raise SecProviderError(f"Invalid CIK value: {cik!r}", code="DATA_ERROR")
    return raw.zfill(10)


def validate_sec_url(url: str) -> str:
    """Ensure a URL uses HTTPS and targets an allowlisted SEC host without userinfo."""
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise SecProviderError(
            f"Disallowed URL scheme {parsed.scheme!r}; only https is permitted",
            code="INVALID_HOST",
        )
    if parsed.username is not None or parsed.password is not None:
        raise SecProviderError(
            "URL must not contain embedded credentials",
            code="INVALID_HOST",
        )
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_SEC_HOSTS:
        raise SecProviderError(
            f"Disallowed SEC host {host!r}; allowed hosts are {sorted(ALLOWED_SEC_HOSTS)}",
            code="INVALID_HOST",
        )
    return url


def _validate_user_agent(user_agent: str | None) -> str:
    if not isinstance(user_agent, str) or not user_agent.strip():
        raise SecProviderError(
            "SEC EDGAR requests require a non-empty User-Agent header",
            code="MISSING_USER_AGENT",
        )
    return user_agent.strip()


def _sanitize_ref(ref: str) -> str:
    """Strip any accidental email/contact strings from a source reference."""
    cleaned = _EMAIL_RE.sub("[redacted]", ref)
    return cleaned.strip()


def _parse_retry_after(header_value: str | None, attempt: int) -> float:
    if header_value:
        stripped = header_value.strip()
        try:
            seconds = float(stripped)
            if isfinite(seconds) and seconds >= 0:
                return seconds
        except ValueError:
            pass
        try:
            dt = parsedate_to_datetime(stripped)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            delta = (dt.astimezone(timezone.utc) - datetime.now(timezone.utc)).total_seconds()
            return max(0.0, delta)
        except (TypeError, ValueError):
            pass
    return float(attempt + 1)


def _is_aware(dt: datetime | None) -> bool:
    return isinstance(dt, datetime) and dt.tzinfo is not None and dt.utcoffset() is not None


def _parse_iso_date(value: Any) -> date | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return date.fromisoformat(value.strip())
    except ValueError:
        return None


def _parse_aware_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if _is_aware(value) else None
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    if not _is_aware(parsed):
        return None
    return parsed.astimezone(timezone.utc)


def _as_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if isfinite(result) else None


def lookup_cik_from_tickers(
    ticker: str,
    company_tickers_payload: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> str:
    """Resolve a US equity ticker to a 10-digit zero-padded CIK from company_tickers.json."""
    target = ticker.strip().upper()
    if not target:
        raise SecProviderError("Ticker must be non-empty", code="DATA_ERROR")

    if isinstance(company_tickers_payload, Mapping):
        entries = list(company_tickers_payload.values())
    elif isinstance(company_tickers_payload, Sequence) and not isinstance(
        company_tickers_payload, (str, bytes)
    ):
        entries = list(company_tickers_payload)
    else:
        raise SecProviderError("Invalid company_tickers.json structure", code="DATA_ERROR")

    matched_ciks: set[str] = set()
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        entry_ticker = entry.get("ticker")
        if isinstance(entry_ticker, str) and entry_ticker.strip().upper() == target:
            cik_raw = entry.get("cik_str")
            if cik_raw is None:
                continue
            matched_ciks.add(format_cik(cik_raw))

    if not matched_ciks:
        raise SecProviderError(f"Ticker {target!r} not found in SEC company tickers", code="DATA_ERROR")
    if len(matched_ciks) > 1:
        raise SecProviderError(
            f"Ambiguous CIK mapping for ticker {target!r}: {sorted(matched_ciks)}",
            code="DATA_ERROR",
        )
    return next(iter(matched_ciks))


class SecClient:
    """HTTP client for SEC EDGAR JSON endpoints with strict host and retry controls."""

    def __init__(
        self,
        user_agent: str,
        *,
        client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        timeout: float = 15.0,
    ) -> None:
        self._user_agent = _validate_user_agent(user_agent)
        self._client = client
        self._sleep_fn = sleep_fn
        self._timeout = timeout

    def get_json(self, url: str) -> dict[str, Any]:
        """Fetch a JSON document from an allowlisted SEC host using GET without redirects."""
        validated_url = validate_sec_url(url)
        headers = {
            "User-Agent": self._user_agent,
            "Accept": "application/json",
        }

        if self._client is not None:
            return self._request_with_retries(self._client, validated_url, headers)

        with httpx.Client(timeout=self._timeout, follow_redirects=False) as owned_client:
            return self._request_with_retries(owned_client, validated_url, headers)

    def _request_with_retries(
        self,
        client: httpx.Client,
        url: str,
        headers: dict[str, str],
    ) -> dict[str, Any]:
        last_error: SecProviderError | None = None

        for attempt in range(MAX_ATTEMPTS):
            try:
                response = client.get(url, headers=headers, follow_redirects=False)
            except httpx.TimeoutException as exc:
                last_error = SecProviderError(
                    f"SEC request timed out on attempt {attempt + 1}",
                    code="NETWORK_ERROR",
                )
                if attempt + 1 < MAX_ATTEMPTS:
                    self._sleep_fn(0.5 * (attempt + 1))
                    continue
                raise last_error from exc
            except httpx.HTTPError as exc:
                last_error = SecProviderError(
                    f"SEC network error on attempt {attempt + 1}: {type(exc).__name__}",
                    code="NETWORK_ERROR",
                )
                if attempt + 1 < MAX_ATTEMPTS:
                    self._sleep_fn(0.5 * (attempt + 1))
                    continue
                raise last_error from exc

            status = response.status_code
            if status in (401, 403):
                raise SecProviderError(
                    f"SEC request rejected with HTTP {status}",
                    code="AUTH_ERROR",
                )
            if 300 <= status < 400:
                raise SecProviderError(
                    f"SEC redirects are disallowed (HTTP {status})",
                    code="INVALID_HOST",
                )
            if status == 429:
                last_error = SecProviderError(
                    "SEC rate limit exceeded (HTTP 429)",
                    code="RATE_LIMIT",
                )
                if attempt + 1 < MAX_ATTEMPTS:
                    delay = _parse_retry_after(response.headers.get("Retry-After"), attempt)
                    self._sleep_fn(delay)
                    continue
                raise last_error
            if 500 <= status < 600:
                last_error = SecProviderError(
                    f"SEC server error (HTTP {status})",
                    code="NETWORK_ERROR",
                )
                if attempt + 1 < MAX_ATTEMPTS:
                    self._sleep_fn(0.5 * (attempt + 1))
                    continue
                raise last_error
            if status == 404:
                raise SecProviderError(
                    "SEC resource not found (HTTP 404)",
                    code="DATA_ERROR",
                )
            if status != 200:
                raise SecProviderError(
                    f"Unexpected SEC HTTP status {status}",
                    code="NETWORK_ERROR",
                )

            try:
                payload = response.json()
            except ValueError as exc:
                raise SecProviderError("Invalid JSON payload from SEC", code="DATA_ERROR") from exc
            if not isinstance(payload, dict):
                raise SecProviderError("Expected JSON object from SEC", code="DATA_ERROR")
            return payload

        raise last_error or SecProviderError("SEC request failed", code="NETWORK_ERROR")

    def fetch_company_tickers(self) -> dict[str, Any]:
        """Fetch SEC company_tickers.json."""
        return self.get_json(COMPANY_TICKERS_URL)

    def lookup_cik(self, ticker: str) -> str:
        """Fetch company_tickers.json and resolve ticker to a 10-digit CIK."""
        payload = self.fetch_company_tickers()
        return lookup_cik_from_tickers(ticker, payload)

    def fetch_submissions(
        self,
        cik: str,
        *,
        include_historical_files: bool = False,
    ) -> dict[str, Any]:
        """Fetch submissions/CIK{cik}.json and optionally load historical filings.files batches."""
        padded_cik = format_cik(cik)
        payload = self.get_json(SUBMISSIONS_URL_TEMPLATE.format(cik=padded_cik))
        if include_historical_files:
            self._load_historical_submission_files(payload)
        return payload

    def _load_historical_submission_files(self, submissions: dict[str, Any]) -> None:
        filings = submissions.get("filings")
        if not isinstance(filings, dict):
            return
        files = filings.get("files")
        if not isinstance(files, list):
            return
        historical: list[dict[str, Any]] = []
        for entry in files:
            if not isinstance(entry, Mapping):
                continue
            name = entry.get("name")
            if not isinstance(name, str) or not _SAFE_SUBMISSION_FILE_RE.match(name):
                continue
            batch = self.get_json(HISTORICAL_SUBMISSIONS_URL_TEMPLATE.format(filename=name))
            historical.append(batch)
        if historical:
            filings["_historical"] = historical

    def fetch_companyfacts(self, cik: str) -> dict[str, Any]:
        """Fetch api/xbrl/companyfacts/CIK{cik}.json."""
        padded_cik = format_cik(cik)
        return self.get_json(COMPANYFACTS_URL_TEMPLATE.format(cik=padded_cik))

    def fetch_annual_fundamentals(
        self,
        ticker: str,
        session: Session,
        collected_at: datetime,
        *,
        cik: str | None = None,
        observed_at_by_accn: Mapping[str, datetime] | None = None,
        split_factor_since_filing: float | None = 1.0,
    ) -> AnnualFundamentals:
        """Fetch SEC submissions + companyfacts (with filings.files fallback) and extract fundamentals."""
        padded_cik = format_cik(cik) if cik is not None else self.lookup_cik(ticker)
        submissions = self.fetch_submissions(padded_cik, include_historical_files=False)

        # Fallback to filings.files when filings.recent has no eligible 10-K.
        if not _has_eligible_10k(submissions, session, collected_at, observed_at_by_accn):
            self._load_historical_submission_files(submissions)

        companyfacts = self.fetch_companyfacts(padded_cik)
        return extract_annual_fundamentals(
            ticker=ticker,
            cik=padded_cik,
            submissions=submissions,
            companyfacts=companyfacts,
            session=session,
            collected_at=collected_at,
            observed_at_by_accn=observed_at_by_accn,
            split_factor_since_filing=split_factor_since_filing,
        )


def _iter_columnar_batches(submissions: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    batches: list[Mapping[str, Any]] = []
    filings = submissions.get("filings")
    if isinstance(filings, Mapping):
        recent = filings.get("recent")
        if isinstance(recent, Mapping):
            batches.append(recent)
        historical = filings.get("_historical")
        if isinstance(historical, Sequence) and not isinstance(historical, (str, bytes)):
            for item in historical:
                if isinstance(item, Mapping):
                    batches.append(item)
        files = filings.get("files")
        if isinstance(files, Sequence) and not isinstance(files, (str, bytes)):
            for item in files:
                if isinstance(item, Mapping) and "accessionNumber" in item:
                    batches.append(item)
    elif "accessionNumber" in submissions:
        batches.append(submissions)
    return batches


def _resolve_available_at(
    accn: str,
    acceptance_raw: Any,
    observed_at_by_accn: Mapping[str, datetime] | None,
) -> datetime | None:
    acceptance_dt = _parse_aware_datetime(acceptance_raw)
    observed_dt: datetime | None = None
    if observed_at_by_accn is not None and accn in observed_at_by_accn:
        observed_dt = _parse_aware_datetime(observed_at_by_accn[accn])
        if observed_dt is None:
            return None

    if observed_dt is not None:
        if acceptance_dt is not None:
            return max(observed_dt, acceptance_dt)
        return observed_dt
    return None  # acceptance is not evidence of dissemination


def _collect_eligible_filings(
    submissions: Mapping[str, Any],
    session: Session,
    collected_at: datetime,
    observed_at_by_accn: Mapping[str, datetime] | None,
) -> list[_FilingRecord]:
    records: list[_FilingRecord] = []
    seen_accns: set[str] = set()

    for batch in _iter_columnar_batches(submissions):
        accns = batch.get("accessionNumber")
        forms = batch.get("form")
        if not isinstance(accns, Sequence) or not isinstance(forms, Sequence):
            continue
        acceptances = batch.get("acceptanceDateTime")
        published = batch.get("disseminationDateTime")
        report_dates = batch.get("reportDate")
        filing_dates = batch.get("filingDate")

        count = min(len(accns), len(forms))
        for idx in range(count):
            accn_val = accns[idx]
            form_val = forms[idx]
            if not isinstance(accn_val, str) or not accn_val.strip():
                continue
            if not isinstance(form_val, str) or not form_val.strip():
                continue
            accn = accn_val.strip()
            if accn in seen_accns:
                continue
            form = form_val.strip().upper()
            if form not in ("10-K", "10-K/A"):
                continue

            acceptance_raw = (
                acceptances[idx]
                if isinstance(acceptances, Sequence) and idx < len(acceptances)
                else None
            )
            observations = observed_at_by_accn
            if isinstance(published, list) and idx < len(published) and published[idx]:
                observations = {accn: published[idx]}
            available_at = _resolve_available_at(accn, acceptance_raw, observations)
            if not is_available(available_at, collected_at, session):
                continue
            assert available_at is not None

            report_raw = (
                report_dates[idx]
                if isinstance(report_dates, Sequence) and idx < len(report_dates)
                else None
            )
            filing_raw = (
                filing_dates[idx]
                if isinstance(filing_dates, Sequence) and idx < len(filing_dates)
                else None
            )
            seen_accns.add(accn)
            records.append(
                _FilingRecord(
                    accn=accn,
                    form=form,
                    report_date=_parse_iso_date(report_raw),
                    filing_date=_parse_iso_date(filing_raw),
                    available_at=available_at,
                )
            )
    return records


def _has_eligible_10k(
    submissions: Mapping[str, Any],
    session: Session,
    collected_at: datetime,
    observed_at_by_accn: Mapping[str, datetime] | None,
) -> bool:
    return any(
        rec.form == "10-K" and rec.report_date is not None
        for rec in _collect_eligible_filings(submissions, session, collected_at, observed_at_by_accn)
    )


def _get_us_gaap_unit_facts(
    companyfacts: Mapping[str, Any],
    tag: str,
    unit: str,
) -> list[Mapping[str, Any]]:
    facts_root = companyfacts.get("facts")
    if not isinstance(facts_root, Mapping):
        return []
    us_gaap = facts_root.get("us-gaap")
    if not isinstance(us_gaap, Mapping):
        return []
    concept = us_gaap.get(tag)
    if not isinstance(concept, Mapping):
        return []
    units = concept.get("units")
    if not isinstance(units, Mapping):
        return []
    items = units.get(unit)
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        return []
    return [item for item in items if isinstance(item, Mapping)]


def _is_annual_duration(start: date, end: date) -> bool:
    days = (end - start).days
    return MIN_ANNUAL_DAYS <= days <= MAX_ANNUAL_DAYS


def _extract_unique_period_fact(
    facts: Sequence[Mapping[str, Any]],
    accn: str,
    fiscal_end: date,
) -> tuple[float | None, date | None, str | None]:
    """Return (val, start_date, error_reason) for an annual period ending on fiscal_end."""
    matches: list[tuple[date, float]] = []
    saw_non_annual_for_end = False

    for item in facts:
        if item.get("accn") != accn:
            continue
        start = _parse_iso_date(item.get("start"))
        end = _parse_iso_date(item.get("end"))
        val = _as_finite_float(item.get("val"))
        if end != fiscal_end or val is None:
            continue
        if start is None or not _is_annual_duration(start, end):
            saw_non_annual_for_end = True
            continue
        matches.append((start, val))

    if not matches:
        if saw_non_annual_for_end:
            return None, None, "Only non-annual duration facts found for fiscal_end"
        return None, None, None

    unique_values = {(s, v) for s, v in matches}
    if len(unique_values) > 1:
        return None, None, "Conflicting annual facts for fiscal_end"
    start, val = next(iter(unique_values))
    return val, start, None


def _extract_consecutive_revenue_pair(
    companyfacts: Mapping[str, Any],
    accn: str,
    fiscal_end: date,
) -> tuple[float | None, float | None, str | None]:
    """Find ONE revenue tag with two consecutive annual periods in the same filing."""
    saw_any_tag_fact = False
    last_reason: str | None = None

    for tag in REVENUE_TAGS:
        facts = _get_us_gaap_unit_facts(companyfacts, tag, "USD")
        filing_facts = [f for f in facts if f.get("accn") == accn]
        if not filing_facts:
            continue
        saw_any_tag_fact = True

        current_val, current_start, current_err = _extract_unique_period_fact(
            filing_facts, accn, fiscal_end
        )
        if current_val is None or current_start is None:
            last_reason = current_err or f"{tag}: missing current annual period ending {fiscal_end.isoformat()}"
            continue

        prior_matches: list[tuple[date, date, float]] = []
        for item in filing_facts:
            start = _parse_iso_date(item.get("start"))
            end = _parse_iso_date(item.get("end"))
            val = _as_finite_float(item.get("val"))
            if start is None or end is None or val is None:
                continue
            if end >= fiscal_end:
                continue
            if not _is_annual_duration(start, end):
                continue
            fiscal_gap = (fiscal_end - end).days
            boundary_gap = (current_start - end).days
            if MIN_ANNUAL_DAYS <= fiscal_gap <= MAX_ANNUAL_DAYS and 0 <= boundary_gap <= MAX_CONSECUTIVE_GAP_DAYS:
                prior_matches.append((start, end, val))

        unique_priors = {(s, e, v) for s, e, v in prior_matches}
        if len(unique_priors) == 1:
            _, _, prior_val = next(iter(unique_priors))
            return current_val, prior_val, None
        if len(unique_priors) > 1:
            last_reason = f"{tag}: conflicting prior annual periods"
        else:
            last_reason = f"{tag}: missing consecutive prior annual period"

    if not saw_any_tag_fact:
        return None, None, None
    return None, None, last_reason or "No valid consecutive annual revenue pair found"


def _extract_instant_fact(
    companyfacts: Mapping[str, Any],
    tag: str,
    unit: str,
    accn: str,
    fiscal_end: date,
) -> tuple[float | None, str | None]:
    """Extract a point-in-time balance sheet fact strictly matching end == fiscal_end."""
    facts = _get_us_gaap_unit_facts(companyfacts, tag, unit)
    filing_facts = [f for f in facts if f.get("accn") == accn]
    if not filing_facts:
        return None, None

    matches: list[float] = []
    saw_other_end = False
    for item in filing_facts:
        end = _parse_iso_date(item.get("end"))
        val = _as_finite_float(item.get("val"))
        if val is None or end is None:
            continue
        if end != fiscal_end:
            saw_other_end = True
            continue
        if item.get("start") is not None:
            continue
        matches.append(val)

    if not matches:
        if saw_other_end:
            return None, f"{tag} end date does not match fiscal_end {fiscal_end.isoformat()}"
        return None, f"{tag} missing instant fact for fiscal_end {fiscal_end.isoformat()}"

    unique_vals = set(matches)
    if len(unique_vals) > 1:
        return None, f"{tag} has conflicting values for fiscal_end {fiscal_end.isoformat()}"
    return next(iter(unique_vals)), None


def _build_source(cik: str, filing: _FilingRecord, collected_at: datetime) -> Source:
    raw_ref = f"https://data.sec.gov/submissions/CIK{cik}.json#form={filing.form}&accn={filing.accn}"
    return Source(
        provider="sec_edgar",
        ref=_sanitize_ref(raw_ref),
        available_at=filing.available_at,
        collected_at=collected_at.astimezone(timezone.utc),
    )


def extract_annual_fundamentals(
    ticker: str,
    cik: str,
    submissions: Mapping[str, Any],
    companyfacts: Mapping[str, Any],
    session: Session,
    collected_at: datetime,
    observed_at_by_accn: Mapping[str, datetime] | None = None,
    split_factor_since_filing: float | None = 1.0,
) -> AnnualFundamentals:
    """Extract point-in-time verified annual fundamentals from SEC submissions and companyfacts."""
    norm_ticker = ticker.strip().upper()
    padded_cik = format_cik(cik)

    if not _is_aware(collected_at):
        raise SecProviderError("collected_at must be a timezone-aware datetime", code="DATA_ERROR")

    eligible = _collect_eligible_filings(submissions, session, collected_at, observed_at_by_accn)
    eligible_10ks = [rec for rec in eligible if rec.form == "10-K" and rec.report_date is not None]

    if not eligible_10ks:
        reason = "No eligible 10-K filing available by session cutoff"
        return AnnualFundamentals(
            ticker=norm_ticker,
            cik=padded_cik,
            fiscal_end=None,
            revenue=None,
            prior_revenue=None,
            eps=None,
            equity=None,
            shares=None,
            sources={},
            missing_reasons={
                "sec_10k": reason,
                "revenue": reason,
                "prior_revenue": reason,
                "eps": reason,
                "equity": reason,
                "shares": reason,
            },
            accession_numbers=[],
        )

    base_10k = max(eligible_10ks, key=lambda r: (r.report_date, r.available_at, r.accn))
    assert base_10k.report_date is not None
    fiscal_end = base_10k.report_date

    amendments = sorted(
        (
            rec
            for rec in eligible
            if rec.form == "10-K/A"
            and rec.report_date == fiscal_end
            and rec.available_at >= base_10k.available_at
        ),
        key=lambda r: (r.available_at, r.accn),
    )

    missing_reasons: dict[str, str] = {}

    # Base 10-K extraction
    revenue, prior_revenue, rev_err = _extract_consecutive_revenue_pair(
        companyfacts, base_10k.accn, fiscal_end
    )
    if revenue is None or prior_revenue is None:
        reason = rev_err or f"Missing consecutive annual revenue pair in {base_10k.accn}"
        missing_reasons["revenue"] = reason
        missing_reasons["prior_revenue"] = reason

    eps_facts = _get_us_gaap_unit_facts(companyfacts, EPS_TAG, "USD/shares")
    eps, _, eps_err = _extract_unique_period_fact(eps_facts, base_10k.accn, fiscal_end)
    if eps is None:
        missing_reasons["eps"] = eps_err or f"Missing annual {EPS_TAG} in {base_10k.accn}"

    equity, equity_err = _extract_instant_fact(
        companyfacts, EQUITY_TAG, "USD", base_10k.accn, fiscal_end
    )
    if equity is None:
        missing_reasons["equity"] = equity_err or f"Missing {EQUITY_TAG} for {fiscal_end.isoformat()}"

    shares, shares_err = _extract_instant_fact(
        companyfacts, SHARES_TAG, "shares", base_10k.accn, fiscal_end
    )
    if shares is None:
        missing_reasons["shares"] = shares_err or f"Missing {SHARES_TAG} for {fiscal_end.isoformat()}"

    sources: dict[str, Source] = {"sec_10k": _build_source(padded_cik, base_10k, collected_at)}
    accession_numbers: list[str] = [base_10k.accn]

    # Apply eligible 10-K/A amendments only for amended items
    applied_amendments = 0
    for amend in amendments:
        amended_any = False

        a_rev, a_prior, _ = _extract_consecutive_revenue_pair(companyfacts, amend.accn, fiscal_end)
        if a_rev is not None and a_prior is not None:
            revenue, prior_revenue = a_rev, a_prior
            missing_reasons.pop("revenue", None)
            missing_reasons.pop("prior_revenue", None)
            amended_any = True

        a_eps, _, _ = _extract_unique_period_fact(eps_facts, amend.accn, fiscal_end)
        if a_eps is not None:
            eps = a_eps
            missing_reasons.pop("eps", None)
            amended_any = True

        a_equity, _ = _extract_instant_fact(
            companyfacts, EQUITY_TAG, "USD", amend.accn, fiscal_end
        )
        if a_equity is not None:
            equity = a_equity
            missing_reasons.pop("equity", None)
            amended_any = True

        a_shares, _ = _extract_instant_fact(
            companyfacts, SHARES_TAG, "shares", amend.accn, fiscal_end
        )
        if a_shares is not None:
            shares = a_shares
            missing_reasons.pop("shares", None)
            amended_any = True

        if amended_any:
            applied_amendments += 1
            key = "sec_10ka" if applied_amendments == 1 else f"sec_10ka_{applied_amendments}"
            sources[key] = _build_source(padded_cik, amend, collected_at)
            accession_numbers.append(amend.accn)

    # Split alignment for per-share and share-count fields
    if split_factor_since_filing is None:
        eps = None
        shares = None
        split_reason = "Ambiguous split adjustment since filing"
        missing_reasons["eps"] = split_reason
        missing_reasons["shares"] = split_reason
    elif isinstance(split_factor_since_filing, bool) or not isfinite(split_factor_since_filing) or split_factor_since_filing <= 0:
        eps = None
        shares = None
        split_reason = "Invalid split factor since filing"
        missing_reasons["eps"] = split_reason
        missing_reasons["shares"] = split_reason
    elif split_factor_since_filing != 1.0:
        if eps is not None:
            eps = eps / split_factor_since_filing
        if shares is not None:
            shares = shares * split_factor_since_filing

    # Metric-level rejection notes for non-positive denominators/inputs
    if prior_revenue is not None and prior_revenue <= 0:
        missing_reasons["revenue_yoy"] = "Prior annual revenue must be positive"
    elif revenue is not None and revenue < 0:
        missing_reasons["revenue_yoy"] = "Current annual revenue must be non-negative"

    if eps is not None and eps <= 0:
        missing_reasons["per_fy"] = "Annual diluted EPS must be positive"

    if equity is not None and equity <= 0:
        missing_reasons["pbr_fy"] = "Stockholders equity must be positive"
    elif shares is not None and shares <= 0:
        missing_reasons["pbr_fy"] = "Common shares outstanding must be positive"

    return AnnualFundamentals(
        ticker=norm_ticker,
        cik=padded_cik,
        fiscal_end=fiscal_end,
        revenue=revenue,
        prior_revenue=prior_revenue,
        eps=eps,
        equity=equity,
        shares=shares,
        sources=sources,
        missing_reasons=missing_reasons,
        accession_numbers=accession_numbers,
    )


def align_share_basis(facts: AnnualFundamentals,
                      splits: Sequence[SplitEvent] | None) -> AnnualFundamentals:
    """Only adjust events unequivocally later than all applicable filing versions."""
    if not facts.fiscal_end:
        return facts
    events = tuple(e for e in splits or () if e.ex_date > facts.fiscal_end)
    latest = max(s.available_at.astimezone(NEW_YORK_TZ).date() for s in facts.sources.values())
    if splits is None or any(e.ex_date <= latest for e in events):
        reason = "Unverified split history or ambiguous filing share basis"
        return replace(facts, eps=None, shares=None,
                       missing_reasons={**facts.missing_reasons, "eps": reason, "shares": reason})
    eps, shares = facts.eps, facts.shares
    for event in events:
        if eps is not None:
            eps /= event.factor
        if shares is not None:
            shares *= event.factor
    return replace(facts, eps=eps, shares=shares, applied_splits=events, basis_checked=True,
                   reported_eps=facts.eps, reported_shares=facts.shares)
