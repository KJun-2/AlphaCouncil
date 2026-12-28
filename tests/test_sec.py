"""Offline unit tests for SEC EDGAR annual fundamentals provider (AC-04)."""

from __future__ import annotations

from datetime import date, datetime, timezone
import json
import unittest

import httpx

from src.alphacouncil.metrics import annual_metrics
from src.alphacouncil.providers.sec import (
    AnnualFundamentals,
    SecClient,
    SecProviderError,
    extract_annual_fundamentals,
    format_cik,
    lookup_cik_from_tickers,
    validate_sec_url,
)
from src.alphacouncil.session import Session


def _make_session(
    session_day: date = date(2026, 11, 27),
    cutoff: datetime = datetime(2026, 11, 27, 18, 0, 0, tzinfo=timezone.utc),
) -> Session:
    return Session(
        as_of=session_day,
        session_date=session_day,
        cutoff=cutoff,
        calendar_version="us-nasdaq-2025-2026-v1",
    )


def _make_submissions(entries: list[dict[str, str | None]], files: list[dict] | None = None) -> dict:
    recent: dict[str, list] = {
        "accessionNumber": [],
        "acceptanceDateTime": [],
        "filingDate": [],
        "reportDate": [],
        "form": [],
    }
    for entry in entries:
        recent["accessionNumber"].append(entry.get("accessionNumber"))
        recent["acceptanceDateTime"].append(entry.get("acceptanceDateTime"))
        # Synthetic archive supplies separate publication evidence.
        recent.setdefault("disseminationDateTime", []).append(entry.get("acceptanceDateTime"))
        recent["filingDate"].append(entry.get("filingDate"))
        recent["reportDate"].append(entry.get("reportDate"))
        recent["form"].append(entry.get("form"))
    return {"filings": {"recent": recent, "files": files or []}}


def _make_standard_companyfacts(
    accn: str,
    *,
    fiscal_end: str = "2026-01-25",
    fiscal_start: str = "2025-01-27",
    prior_start: str = "2024-01-29",
    prior_end: str = "2025-01-26",
    revenue: float = 130_000_000_000.0,
    prior_revenue: float = 60_000_000_000.0,
    eps: float = 2.94,
    equity: float = 79_000_000_000.0,
    shares: float = 24_500_000_000.0,
    revenue_tag: str = "Revenues",
    equity_end: str | None = None,
    shares_end: str | None = None,
) -> dict:
    return {
        "facts": {
            "us-gaap": {
                revenue_tag: {
                    "units": {
                        "USD": [
                            {
                                "accn": accn,
                                "start": prior_start,
                                "end": prior_end,
                                "val": prior_revenue,
                                "fy": 2026,
                                "fp": "FY",
                                "form": "10-K",
                            },
                            {
                                "accn": accn,
                                "start": fiscal_start,
                                "end": fiscal_end,
                                "val": revenue,
                                "fy": 2026,
                                "fp": "FY",
                                "form": "10-K",
                            },
                        ]
                    }
                },
                "EarningsPerShareDiluted": {
                    "units": {
                        "USD/shares": [
                            {
                                "accn": accn,
                                "start": fiscal_start,
                                "end": fiscal_end,
                                "val": eps,
                                "fy": 2026,
                                "fp": "FY",
                                "form": "10-K",
                            }
                        ]
                    }
                },
                "StockholdersEquity": {
                    "units": {
                        "USD": [
                            {
                                "accn": accn,
                                "end": equity_end or fiscal_end,
                                "val": equity,
                                "fy": 2026,
                                "fp": "FY",
                                "form": "10-K",
                            }
                        ]
                    }
                },
                "CommonStockSharesOutstanding": {
                    "units": {
                        "shares": [
                            {
                                "accn": accn,
                                "end": shares_end or fiscal_end,
                                "val": shares,
                                "fy": 2026,
                                "fp": "FY",
                                "form": "10-K",
                            }
                        ]
                    }
                },
            }
        }
    }


class TestSecExtraction(unittest.TestCase):
    def setUp(self) -> None:
        self.session = _make_session()
        self.collected_at = datetime(2026, 11, 27, 19, 0, 0, tzinfo=timezone.utc)
        self.accn_10k = "0001045810-26-000021"

    def test_valid_10k_extraction_matches_annual_metrics(self) -> None:
        submissions = _make_submissions(
            [
                {
                    "accessionNumber": self.accn_10k,
                    "acceptanceDateTime": "2026-02-26T21:15:00.000Z",
                    "filingDate": "2026-02-26",
                    "reportDate": "2026-01-25",
                    "form": "10-K",
                }
            ]
        )
        companyfacts = _make_standard_companyfacts(
            self.accn_10k,
            revenue=550_000_000.0,
            prior_revenue=500_000_000.0,
            eps=4.0,
            equity=100_000_000.0,
            shares=25_000_000.0,
            revenue_tag="RevenueFromContractWithCustomerExcludingAssessedTax",
        )

        result = extract_annual_fundamentals(
            ticker="nvda",
            cik="1045810",
            submissions=submissions,
            companyfacts=companyfacts,
            session=self.session,
            collected_at=self.collected_at,
        )

        self.assertIsInstance(result, AnnualFundamentals)
        self.assertEqual(result.ticker, "NVDA")
        self.assertEqual(result.cik, "0001045810")
        self.assertEqual(result.fiscal_end, date(2026, 1, 25))
        self.assertEqual(result.revenue, 550_000_000.0)
        self.assertEqual(result.prior_revenue, 500_000_000.0)
        self.assertEqual(result.eps, 4.0)
        self.assertEqual(result.equity, 100_000_000.0)
        self.assertEqual(result.shares, 25_000_000.0)
        self.assertEqual(result.accession_numbers, [self.accn_10k])
        self.assertEqual(result.missing_reasons, {})
        self.assertIn("sec_10k", result.sources)
        self.assertNotIn("@", result.sources["sec_10k"].ref)

        close = 118.87
        expected = annual_metrics(
            close=close,
            eps=4.0,
            equity=100_000_000.0,
            shares=25_000_000.0,
            revenue=550_000_000.0,
            prior_revenue=500_000_000.0,
        )
        computed = result.to_annual_metrics(close)
        self.assertAlmostEqual(computed["per_fy"], expected["per_fy"])
        self.assertAlmostEqual(computed["pbr_fy"], expected["pbr_fy"])
        self.assertAlmostEqual(computed["revenue_yoy"], expected["revenue_yoy"])
        self.assertAlmostEqual(computed["per_fy"], 29.7175)
        self.assertAlmostEqual(computed["revenue_yoy"], 0.10)

    def test_pre_cutoff_10ka_applied_and_post_cutoff_10ka_excluded(self) -> None:
        accn_10ka_pre = "0001045810-26-000055"
        accn_10ka_post = "0001045810-26-000099"
        submissions = _make_submissions(
            [
                {
                    "accessionNumber": self.accn_10k,
                    "acceptanceDateTime": "2026-02-26T21:15:00.000Z",
                    "filingDate": "2026-02-26",
                    "reportDate": "2026-01-25",
                    "form": "10-K",
                },
                {
                    "accessionNumber": accn_10ka_pre,
                    "acceptanceDateTime": "2026-11-27T18:00:00.000Z",  # exact cutoff -> eligible
                    "filingDate": "2026-11-27",
                    "reportDate": "2026-01-25",
                    "form": "10-K/A",
                },
                {
                    "accessionNumber": accn_10ka_post,
                    "acceptanceDateTime": "2026-11-27T18:00:01.000Z",  # 1s after cutoff -> excluded
                    "filingDate": "2026-11-27",
                    "reportDate": "2026-01-25",
                    "form": "10-K/A",
                },
            ]
        )
        companyfacts = _make_standard_companyfacts(self.accn_10k, eps=3.00, equity=80_000_000.0)
        # Pre-cutoff 10-K/A amends ONLY EPS to 3.25
        companyfacts["facts"]["us-gaap"]["EarningsPerShareDiluted"]["units"]["USD/shares"].extend(
            [
                {
                    "accn": accn_10ka_pre,
                    "start": "2025-01-27",
                    "end": "2026-01-25",
                    "val": 3.25,
                    "fy": 2026,
                    "fp": "FY",
                    "form": "10-K/A",
                },
                {
                    "accn": accn_10ka_post,
                    "start": "2025-01-27",
                    "end": "2026-01-25",
                    "val": 9.99,
                    "fy": 2026,
                    "fp": "FY",
                    "form": "10-K/A",
                },
            ]
        )

        result = extract_annual_fundamentals(
            ticker="NVDA",
            cik="1045810",
            submissions=submissions,
            companyfacts=companyfacts,
            session=self.session,
            collected_at=self.collected_at,
        )

        self.assertEqual(result.eps, 3.25)
        self.assertEqual(result.equity, 80_000_000.0)  # preserved from base 10-K
        self.assertEqual(result.accession_numbers, [self.accn_10k, accn_10ka_pre])
        self.assertNotIn(accn_10ka_post, result.accession_numbers)
        self.assertEqual(set(result.sources.keys()), {"sec_10k", "sec_10ka"})
        self.assertIn(self.accn_10k, result.sources["sec_10k"].ref)
        self.assertIn(accn_10ka_pre, result.sources["sec_10ka"].ref)

    def test_mixing_quarterly_and_annual_facts_rejected(self) -> None:
        submissions = _make_submissions(
            [
                {
                    "accessionNumber": self.accn_10k,
                    "acceptanceDateTime": "2026-02-26T21:15:00.000Z",
                    "filingDate": "2026-02-26",
                    "reportDate": "2026-01-25",
                    "form": "10-K",
                }
            ]
        )
        # Current period is annual (~363d), but prior period is Q4 (~90d) even though fy=2025
        companyfacts = {
            "facts": {
                "us-gaap": {
                    "Revenues": {
                        "units": {
                            "USD": [
                                {
                                    "accn": self.accn_10k,
                                    "start": "2024-10-28",
                                    "end": "2025-01-26",  # 90 days (quarterly, NOT annual)
                                    "val": 18_000_000_000.0,
                                    "fy": 2025,
                                    "fp": "Q4",
                                },
                                {
                                    "accn": self.accn_10k,
                                    "start": "2025-01-27",
                                    "end": "2026-01-25",  # 363 days (annual)
                                    "val": 130_000_000_000.0,
                                    "fy": 2026,
                                    "fp": "FY",
                                },
                            ]
                        }
                    },
                    "EarningsPerShareDiluted": {
                        "units": {
                            "USD/shares": [
                                {
                                    "accn": self.accn_10k,
                                    "start": "2025-10-27",
                                    "end": "2026-01-25",  # 90 days (quarterly)
                                    "val": 0.85,
                                    "fy": 2026,
                                    "fp": "Q4",
                                }
                            ]
                        }
                    },
                }
            }
        }

        result = extract_annual_fundamentals(
            ticker="NVDA",
            cik="1045810",
            submissions=submissions,
            companyfacts=companyfacts,
            session=self.session,
            collected_at=self.collected_at,
        )

        self.assertIsNone(result.revenue)
        self.assertIsNone(result.prior_revenue)
        self.assertIsNone(result.eps)
        self.assertIn("revenue", result.missing_reasons)
        self.assertIn("prior_revenue", result.missing_reasons)
        self.assertIn("eps", result.missing_reasons)

    def test_prior_revenue_zero_yields_none_revenue_yoy(self) -> None:
        submissions = _make_submissions(
            [
                {
                    "accessionNumber": self.accn_10k,
                    "acceptanceDateTime": "2026-02-26T21:15:00.000Z",
                    "filingDate": "2026-02-26",
                    "reportDate": "2026-01-25",
                    "form": "10-K",
                }
            ]
        )
        companyfacts = _make_standard_companyfacts(
            self.accn_10k,
            revenue=100_000_000.0,
            prior_revenue=0.0,
        )

        result = extract_annual_fundamentals(
            ticker="NVDA",
            cik="1045810",
            submissions=submissions,
            companyfacts=companyfacts,
            session=self.session,
            collected_at=self.collected_at,
        )

        self.assertEqual(result.prior_revenue, 0.0)
        self.assertIn("revenue_yoy", result.missing_reasons)
        metrics = result.to_annual_metrics(close=120.0)
        self.assertIsNone(metrics["revenue_yoy"])

    def test_negative_eps_yields_none_per_fy(self) -> None:
        submissions = _make_submissions(
            [
                {
                    "accessionNumber": self.accn_10k,
                    "acceptanceDateTime": "2026-02-26T21:15:00.000Z",
                    "filingDate": "2026-02-26",
                    "reportDate": "2026-01-25",
                    "form": "10-K",
                }
            ]
        )
        companyfacts = _make_standard_companyfacts(self.accn_10k, eps=-1.75)

        result = extract_annual_fundamentals(
            ticker="NVDA",
            cik="1045810",
            submissions=submissions,
            companyfacts=companyfacts,
            session=self.session,
            collected_at=self.collected_at,
        )

        self.assertEqual(result.eps, -1.75)
        self.assertIn("per_fy", result.missing_reasons)
        metrics = result.to_annual_metrics(close=120.0)
        self.assertIsNone(metrics["per_fy"])
        self.assertIsNotNone(metrics["pbr_fy"])
        self.assertIsNotNone(metrics["revenue_yoy"])

    def test_mismatched_balance_sheet_end_date_rejected(self) -> None:
        submissions = _make_submissions(
            [
                {
                    "accessionNumber": self.accn_10k,
                    "acceptanceDateTime": "2026-02-26T21:15:00.000Z",
                    "filingDate": "2026-02-26",
                    "reportDate": "2026-01-25",
                    "form": "10-K",
                }
            ]
        )
        companyfacts = _make_standard_companyfacts(
            self.accn_10k,
            equity_end="2025-01-26",  # prior year end, does not match fiscal_end
            shares_end="2026-02-20",  # cover page date, does not match fiscal_end
        )

        result = extract_annual_fundamentals(
            ticker="NVDA",
            cik="1045810",
            submissions=submissions,
            companyfacts=companyfacts,
            session=self.session,
            collected_at=self.collected_at,
        )

        self.assertIsNone(result.equity)
        self.assertIsNone(result.shares)
        self.assertIn("equity", result.missing_reasons)
        self.assertIn("shares", result.missing_reasons)
        metrics = result.to_annual_metrics(close=120.0)
        self.assertIsNone(metrics["pbr_fy"])

    def test_split_factor_adjusts_eps_and_shares(self) -> None:
        submissions = _make_submissions(
            [
                {
                    "accessionNumber": self.accn_10k,
                    "acceptanceDateTime": "2026-02-26T21:15:00.000Z",
                    "filingDate": "2026-02-26",
                    "reportDate": "2026-01-25",
                    "form": "10-K",
                }
            ]
        )
        companyfacts = _make_standard_companyfacts(
            self.accn_10k,
            eps=4.0,
            shares=10_000_000.0,
            equity=100_000_000.0,
        )

        result = extract_annual_fundamentals(
            ticker="NVDA",
            cik="1045810",
            submissions=submissions,
            companyfacts=companyfacts,
            session=self.session,
            collected_at=self.collected_at,
            split_factor_since_filing=2.0,
        )

        self.assertAlmostEqual(result.eps, 2.0)
        self.assertAlmostEqual(result.shares, 20_000_000.0)
        self.assertAlmostEqual(result.equity, 100_000_000.0)

        # Ambiguous split factor clears eps and shares with missing_reasons
        ambiguous = extract_annual_fundamentals(
            ticker="NVDA",
            cik="1045810",
            submissions=submissions,
            companyfacts=companyfacts,
            session=self.session,
            collected_at=self.collected_at,
            split_factor_since_filing=None,
        )
        self.assertIsNone(ambiguous.eps)
        self.assertIsNone(ambiguous.shares)
        self.assertIn("eps", ambiguous.missing_reasons)
        self.assertIn("shares", ambiguous.missing_reasons)
        self.assertIsNotNone(ambiguous.revenue)

    def test_unknown_available_at_excluded_without_filing_date_fallback(self) -> None:
        submissions = _make_submissions(
            [
                {
                    "accessionNumber": self.accn_10k,
                    "acceptanceDateTime": "",  # unknown acceptance time
                    "filingDate": "2026-02-26",  # must NOT fabricate midnight
                    "reportDate": "2026-01-25",
                    "form": "10-K",
                }
            ]
        )
        companyfacts = _make_standard_companyfacts(self.accn_10k)

        excluded = extract_annual_fundamentals(
            ticker="NVDA",
            cik="1045810",
            submissions=submissions,
            companyfacts=companyfacts,
            session=self.session,
            collected_at=self.collected_at,
        )
        self.assertIsNone(excluded.fiscal_end)
        self.assertIsNone(excluded.revenue)
        self.assertEqual(excluded.accession_numbers, [])
        self.assertEqual(excluded.sources, {})
        self.assertIn("sec_10k", excluded.missing_reasons)

        # Providing a conservative observed_at_by_accn before cutoff makes it eligible
        observed_at = datetime(2026, 2, 27, 14, 0, 0, tzinfo=timezone.utc)
        included = extract_annual_fundamentals(
            ticker="NVDA",
            cik="1045810",
            submissions=submissions,
            companyfacts=companyfacts,
            session=self.session,
            collected_at=self.collected_at,
            observed_at_by_accn={self.accn_10k: observed_at},
        )
        self.assertEqual(included.fiscal_end, date(2026, 1, 25))
        self.assertEqual(included.sources["sec_10k"].available_at, observed_at)


class TestSecClientAndSecurity(unittest.TestCase):
    def test_missing_user_agent_rejected(self) -> None:
        for bad_ua in ("", "   "):
            with self.assertRaises(SecProviderError) as ctx:
                SecClient(user_agent=bad_ua)
            self.assertEqual(ctx.exception.code, "MISSING_USER_AGENT")

    def test_disallowed_host_scheme_and_redirect_rejected(self) -> None:
        for bad_url in (
            "https://evil.example.com/submissions/CIK0001045810.json",
            "http://data.sec.gov/submissions/CIK0001045810.json",
            "https://user:pass@data.sec.gov/submissions/CIK0001045810.json",
        ):
            with self.assertRaises(SecProviderError) as ctx:
                validate_sec_url(bad_url)
            self.assertEqual(ctx.exception.code, "INVALID_HOST")

        # Redirects must not be followed
        def redirect_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(302, headers={"Location": "https://evil.example.com/leak"})

        mock_client = httpx.Client(transport=httpx.MockTransport(redirect_handler))
        sec_client = SecClient("AlphaCouncil research@example.com", client=mock_client)
        with self.assertRaises(SecProviderError) as ctx:
            sec_client.get_json("https://data.sec.gov/submissions/CIK0001045810.json")
        self.assertEqual(ctx.exception.code, "INVALID_HOST")

    def test_cik_formatting_and_ticker_lookup(self) -> None:
        self.assertEqual(format_cik(1045810), "0001045810")
        self.assertEqual(format_cik("CIK1045810"), "0001045810")
        payload = {
            "0": {"cik_str": 1045810, "ticker": "NVDA", "title": "NVIDIA CORP"},
            "1": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
        }
        self.assertEqual(lookup_cik_from_tickers("nvda", payload), "0001045810")
        with self.assertRaises(SecProviderError) as ctx:
            lookup_cik_from_tickers("UNKNOWN", payload)
        self.assertEqual(ctx.exception.code, "DATA_ERROR")

    def test_retry_policy_auth_rate_limit_and_server_errors(self) -> None:
        # 403 aborts immediately (1 attempt, 0 sleeps)
        attempts = 0
        sleeps: list[float] = []

        def auth_handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            return httpx.Response(403)

        sec = SecClient(
            "AlphaCouncil ops@example.com",
            client=httpx.Client(transport=httpx.MockTransport(auth_handler)),
            sleep_fn=sleeps.append,
        )
        with self.assertRaises(SecProviderError) as ctx:
            sec.get_json("https://data.sec.gov/submissions/CIK0001045810.json")
        self.assertEqual(ctx.exception.code, "AUTH_ERROR")
        self.assertEqual(attempts, 1)
        self.assertEqual(sleeps, [])

        # 429 respects Retry-After and succeeds on 2nd attempt
        attempts = 0
        sleeps.clear()

        def rate_limit_then_ok(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return httpx.Response(429, headers={"Retry-After": "1.5"})
            return httpx.Response(200, json={"ok": True})

        sec = SecClient(
            "AlphaCouncil ops@example.com",
            client=httpx.Client(transport=httpx.MockTransport(rate_limit_then_ok)),
            sleep_fn=sleeps.append,
        )
        self.assertEqual(
            sec.get_json("https://data.sec.gov/submissions/CIK0001045810.json"),
            {"ok": True},
        )
        self.assertEqual(attempts, 2)
        self.assertEqual(sleeps, [1.5])

        # 503 retries at most 2 times (total 3 attempts) then raises NETWORK_ERROR
        attempts = 0
        sleeps.clear()

        def server_error_handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            return httpx.Response(503)

        sec = SecClient(
            "AlphaCouncil ops@example.com",
            client=httpx.Client(transport=httpx.MockTransport(server_error_handler)),
            sleep_fn=sleeps.append,
        )
        with self.assertRaises(SecProviderError) as ctx:
            sec.get_json("https://data.sec.gov/submissions/CIK0001045810.json")
        self.assertEqual(ctx.exception.code, "NETWORK_ERROR")
        self.assertEqual(attempts, 3)
        self.assertEqual(len(sleeps), 2)

    def test_fetch_annual_fundamentals_uses_filings_files_fallback(self) -> None:
        accn = "0001045810-26-000021"
        tickers_payload = {"0": {"cik_str": 1045810, "ticker": "NVDA", "title": "NVIDIA CORP"}}
        submissions_payload = _make_submissions(
            entries=[],  # empty recent -> triggers filings.files fallback
            files=[{"name": "CIK0001045810-submissions-001.json"}],
        )
        historical_batch = {
            "accessionNumber": [accn],
            "acceptanceDateTime": ["2026-02-26T21:15:00.000Z"],
            "disseminationDateTime": ["2026-02-26T21:17:00.000Z"],
            "filingDate": ["2026-02-26"],
            "reportDate": ["2026-01-25"],
            "form": ["10-K"],
        }
        companyfacts_payload = _make_standard_companyfacts(accn)
        seen_urls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.headers.get("User-Agent"), "AlphaCouncil ops@example.com")
            url = str(request.url)
            seen_urls.append(url)
            if url.endswith("/files/company_tickers.json"):
                return httpx.Response(200, content=json.dumps(tickers_payload).encode())
            if url.endswith("/submissions/CIK0001045810.json"):
                return httpx.Response(200, content=json.dumps(submissions_payload).encode())
            if url.endswith("/submissions/CIK0001045810-submissions-001.json"):
                return httpx.Response(200, content=json.dumps(historical_batch).encode())
            if url.endswith("/api/xbrl/companyfacts/CIK0001045810.json"):
                return httpx.Response(200, content=json.dumps(companyfacts_payload).encode())
            return httpx.Response(404)

        sec = SecClient(
            "AlphaCouncil ops@example.com",
            client=httpx.Client(transport=httpx.MockTransport(handler)),
            sleep_fn=lambda _: None,
        )
        result = sec.fetch_annual_fundamentals(
            ticker="NVDA",
            session=_make_session(),
            collected_at=datetime(2026, 11, 27, 19, 0, 0, tzinfo=timezone.utc),
        )

        self.assertEqual(result.cik, "0001045810")
        self.assertEqual(result.fiscal_end, date(2026, 1, 25))
        self.assertEqual(result.accession_numbers, [accn])
        self.assertIn("https://data.sec.gov/submissions/CIK0001045810-submissions-001.json", seen_urls)
        # Ensure contact email from User-Agent never leaks into Source.ref
        self.assertNotIn("ops@example.com", result.sources["sec_10k"].ref)


if __name__ == "__main__":
    unittest.main()
