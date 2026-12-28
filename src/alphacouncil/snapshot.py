"""MarketSnapshot assembly from prices, SEC fundamentals, and news, plus anti-tampering verification."""

from __future__ import annotations

from dataclasses import replace
from math import isclose

from pydantic import TypeAdapter

from .providers.actions import normalize_closes_for_splits

from .contracts import METRICS, Fact, MarketSnapshot, Source
from .metrics import price_metrics
from .providers.news import NewsResult
from .providers.prices import PriceSeries
from .providers.sec import AnnualFundamentals
from .session import Session, is_available

_INPUTS = TypeAdapter(tuple[PriceSeries, AnnualFundamentals])

_PRICE_METRIC_MIN_BARS: dict[str, int] = {
    "sma20": 20,
    "sma60": 60,
    "rsi14": 15,
    "return63": 64,
    "vol63": 64,
    "mdd63": 64,
}

_METRIC_FORMULAS: dict[str, str] = {
    "close": "raw session close",
    "sma20": "mean(adjusted_closes[-20:])",
    "sma60": "mean(adjusted_closes[-60:])",
    "rsi14": "Wilder RSI(14) on adjusted_closes[-64:]",
    "return63": "adjusted_closes[-1] / adjusted_closes[-64] - 1",
    "vol63": "stdev(daily_returns_63) * sqrt(252)",
    "mdd63": "min(close_t / running_peak_t - 1) over 64 sessions",
    "per_fy": "raw_close / diluted_eps_fy",
    "pbr_fy": "(raw_close * shares_fy) / stockholders_equity_fy",
    "revenue_yoy": "revenue_fy / prior_revenue_fy - 1",
}

_PRICE_METRIC_PERIODS: dict[str, str] = {
    "sma20": "20 trading days",
    "sma60": "60 trading days",
    "rsi14": "14 trading days",
    "return63": "63 trading days",
    "vol63": "63 trading days",
    "mdd63": "63 trading days",
}


def _compute_all_metrics(
    prices: PriceSeries,
    fundamentals: AnnualFundamentals,
) -> dict[str, float | None]:
    if prices.adjusted_closes:
        p_metrics = price_metrics(prices.adjusted_closes[-64:])
    else:
        p_metrics = dict.fromkeys(_PRICE_METRIC_MIN_BARS, None)

    a_metrics = fundamentals.to_annual_metrics(prices.raw_close)
    return {
        "close": prices.raw_close,
        **p_metrics,
        **a_metrics,
    }


def _resolve_price_source_ids(prices: PriceSeries) -> tuple[list[str], list[str]]:
    """Return (raw_price_source_ids, adjusted_price_source_ids)."""
    all_price_ids = list(prices.sources.keys())
    expected_primary = f"prices_{prices.feed}"
    if expected_primary in prices.sources:
        raw_ids = [expected_primary]
    else:
        non_split = [sid for sid in all_price_ids if not sid.startswith("split_")]
        raw_ids = non_split if non_split else list(all_price_ids)
    return raw_ids, all_price_ids


def _price_metric_missing_reason(key: str, n_bars: int, prices: PriceSeries) -> str:
    required = _PRICE_METRIC_MIN_BARS[key]
    base = f"Requires at least {required} contiguous sessions (have {n_bars})"
    if prices.missing_reason:
        return f"{base}; {prices.missing_reason}"
    return base


def _annual_metric_missing_reason(
    key: str,
    prices: PriceSeries,
    fundamentals: AnnualFundamentals,
) -> str:
    reasons = fundamentals.missing_reasons
    if key == "revenue_yoy":
        for field in ("revenue_yoy", "prior_revenue", "revenue", "sec_10k"):
            if field in reasons:
                return reasons[field]
        if fundamentals.prior_revenue is not None and fundamentals.prior_revenue <= 0:
            return "Prior annual revenue must be positive"
        if fundamentals.revenue is not None and fundamentals.revenue < 0:
            return "Current annual revenue must be non-negative"
        return "Missing comparable annual revenue pair"

    if prices.raw_close is None or prices.raw_close <= 0:
        return prices.missing_reason or "Missing positive session close"

    if key == "per_fy":
        for field in ("per_fy", "eps", "sec_10k"):
            if field in reasons:
                return reasons[field]
        if fundamentals.eps is not None and fundamentals.eps <= 0:
            return "Annual diluted EPS must be positive"
        return "Missing positive annual diluted EPS"

    if key == "pbr_fy":
        for field in ("pbr_fy", "equity", "shares", "sec_10k"):
            if field in reasons:
                return reasons[field]
        if fundamentals.equity is not None and fundamentals.equity <= 0:
            return "Stockholders equity must be positive"
        if fundamentals.shares is not None and fundamentals.shares <= 0:
            return "Common shares outstanding must be positive"
        return "Missing positive stockholders equity or shares outstanding"

    return "Missing required inputs"


def _build_fact(
    *,
    key: str,
    value: float | None,
    period: str,
    source_ids: list[str],
    missing_reason: str | None,
) -> Fact:
    _, unit = METRICS[key]
    if value is None:
        return Fact(
            value=None,
            unit=unit,
            period=period,
            source_ids=[],
            formula=_METRIC_FORMULAS[key],
            missing_reason=missing_reason or f"Missing value for {key}",
        )
    return Fact(
        value=float(value),
        unit=unit,
        period=period,
        source_ids=list(source_ids),
        formula=_METRIC_FORMULAS[key],
        missing_reason=None,
    )


def assemble_market_snapshot(
    *,
    ticker: str,
    session: Session,
    prices: PriceSeries,
    fundamentals: AnnualFundamentals,
    news: NewsResult,
) -> MarketSnapshot:
    """Assemble and validate a frozen MarketSnapshot from prices, SEC fundamentals, and news."""
    norm_ticker = ticker.strip().upper()
    if prices.ticker != norm_ticker or fundamentals.ticker != norm_ticker:
        raise ValueError("Snapshot ticker mismatch")
    if (prices.session_dates and prices.session_dates[-1] != session.session_date) or (
        prices.raw_close is not None and not prices.session_dates
    ):
        raise ValueError("Price session mismatch")
    if fundamentals.fiscal_end and fundamentals.fiscal_end > session.session_date:
        raise ValueError("Future fiscal period")
    computed = _compute_all_metrics(prices, fundamentals)

    raw_price_ids, adjusted_price_ids = _resolve_price_source_ids(prices)
    sec_ids = list(fundamentals.sources.keys())
    split_sources = {e.resolved_source_id(): e.source for e in fundamentals.applied_splits}
    combined_price_sec_ids = list(dict.fromkeys([*raw_price_ids, *sec_ids, *split_sources]))

    n_bars = len(prices.adjusted_closes[-64:]) if prices.adjusted_closes else 0
    fy_period = (
        f"FY ending {fundamentals.fiscal_end.isoformat()}"
        if fundamentals.fiscal_end is not None
        else "FY"
    )

    facts: dict[str, Fact] = {}

    # 1. close
    close_val = computed["close"]
    facts["close"] = _build_fact(
        key="close",
        value=close_val,
        period=session.session_date.isoformat(),
        source_ids=raw_price_ids,
        missing_reason=(
            prices.missing_reason or f"Missing close for {session.session_date.isoformat()}"
            if close_val is None
            else None
        ),
    )

    # 2. Price technical metrics (cite price + applied split sources)
    for key in _PRICE_METRIC_MIN_BARS:
        val = computed[key]
        facts[key] = _build_fact(
            key=key,
            value=val,
            period=_PRICE_METRIC_PERIODS[key],
            source_ids=adjusted_price_ids,
            missing_reason=(
                _price_metric_missing_reason(key, n_bars, prices)
                if val is None
                else None
            ),
        )

    # 3. Annual fundamental metrics
    rev_val = computed["revenue_yoy"]
    facts["revenue_yoy"] = _build_fact(
        key="revenue_yoy",
        value=rev_val,
        period=fy_period,
        source_ids=sec_ids,
        missing_reason=(
            _annual_metric_missing_reason("revenue_yoy", prices, fundamentals)
            if rev_val is None
            else None
        ),
    )

    for key in ("per_fy", "pbr_fy"):
        val = computed[key]
        facts[key] = _build_fact(
            key=key,
            value=val,
            period=fy_period,
            source_ids=combined_price_sec_ids,
            missing_reason=(
                _annual_metric_missing_reason(key, prices, fundamentals)
                if val is None
                else None
            ),
        )

    # Merge candidate sources and retain all referenced Source objects
    candidate_sources: dict[str, Source] = {}
    for source_map in (prices.sources, fundamentals.sources, split_sources, news.sources):
        for sid, src in source_map.items():
            existing = candidate_sources.get(sid)
            if existing is not None and existing != src:
                raise ValueError(f"Conflicting source definition for source_id {sid!r}")
            candidate_sources[sid] = src

    news_items = list(news.items) if news.status == "OK" else []
    referenced_ids: set[str] = set()
    for fact in facts.values():
        referenced_ids.update(fact.source_ids)
    for item in news_items:
        referenced_ids.add(item.source_id)

    merged_sources: dict[str, Source] = {
        sid: candidate_sources[sid]
        for sid in candidate_sources
        if sid in referenced_ids
    }

    snapshot = MarketSnapshot(
        schema_version="1.0",
        ticker=norm_ticker,
        as_of=session.as_of,
        session_date=session.session_date,
        cutoff=session.cutoff,
        feed=prices.feed,
        sources=merged_sources,
        facts=facts,
        news_status=news.status,
        news=news_items,
    )
    snapshot._calculation_json = _INPUTS.dump_json((prices, fundamentals)).decode()
    return snapshot


def verify_snapshot_recalculation(
    snapshot: MarketSnapshot,
    *,
    prices: PriceSeries,
    fundamentals: AnnualFundamentals,
    tol: float = 1e-9,
) -> None:
    """Recompute all 10 metrics from source inputs and raise ValueError on any mismatch."""
    expected = _compute_all_metrics(prices, fundamentals)

    for key in METRICS:
        stored = snapshot.facts[key].value
        recomputed = expected[key]
        if stored is None and recomputed is None:
            continue
        if stored is None or recomputed is None:
            raise ValueError(
                f"Snapshot metric {key!r} mismatch: stored={stored!r}, recomputed={recomputed!r}"
            )
        if not isclose(stored, recomputed, rel_tol=tol, abs_tol=tol):
            raise ValueError(
                f"Snapshot metric {key!r} mismatch: stored={stored!r}, recomputed={recomputed!r}"
            )


def verify_frozen_inputs(snapshot: MarketSnapshot, payload: str) -> None:
    """Rebuild numerical inputs independently from the saved evidence, without network access."""
    prices, annual = _INPUTS.validate_json(payload, strict=True)
    if (snapshot.ticker != prices.ticker or snapshot.ticker != annual.ticker
            or snapshot.feed != prices.feed):
        raise ValueError("Inconsistent calculation identity")
    session = Session(snapshot.as_of, snapshot.session_date, snapshot.cutoff, "archived")
    if prices.session_dates and prices.session_dates[-1] != snapshot.session_date:
        raise ValueError("Inconsistent session")
    if prices.raw_bars:
        if any(a >= b for a, b in zip(prices.session_dates, prices.session_dates[1:])):
            raise ValueError("Unordered archived bars")
        if [b.session_date for b in prices.raw_bars] != prices.session_dates or any(
            b.feed != prices.feed or not is_available(b.available_at, b.collected_at, session)
            for b in prices.raw_bars
        ):
            raise ValueError("Invalid archived bar")
        adjusted, _ = normalize_closes_for_splits(prices.raw_bars, prices.splits, session)
        if prices.raw_close != prices.raw_bars[-1].close:
            raise ValueError("Inconsistent raw close")
        if prices.adjusted_closes and adjusted != prices.adjusted_closes:
            raise ValueError("Inconsistent split adjustment")
        if not prices.adjusted_closes and not prices.missing_reason:
            raise ValueError("Unexplained empty adjusted series")
    if annual.basis_checked:
        eps, shares = annual.reported_eps, annual.reported_shares
        for event in annual.applied_splits:
            if (event.ex_date > session.session_date or event.factor <= 0
                    or not is_available(event.available_at, event.collected_at, session)):
                raise ValueError("Invalid archived split")
            if eps is not None:
                eps /= event.factor
            if shares is not None:
                shares *= event.factor
        if eps != annual.eps or shares != annual.shares:
            raise ValueError("Inconsistent fiscal split adjustment")
        annual = replace(annual, eps=eps, shares=shares)
    verify_snapshot_recalculation(snapshot, prices=prices, fundamentals=annual)
