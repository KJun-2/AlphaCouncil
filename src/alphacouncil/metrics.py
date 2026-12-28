"""AlphaCouncil's deterministic price and annual financial metrics."""

from math import isfinite, sqrt
from statistics import mean, stdev
from typing import TypeGuard


def _rsi14(closes: list[float]) -> float | None:
    """Wilder RSI, initialized with the first 14 changes in the supplied history."""
    if len(closes) < 15:
        return None
    changes = [new - old for old, new in zip(closes, closes[1:])]
    gain = mean(max(d, 0.0) for d in changes[:14])
    loss = mean(max(-d, 0.0) for d in changes[:14])
    for change in changes[14:]:
        gain = (13 * gain + max(change, 0.0)) / 14
        loss = (13 * loss + max(-change, 0.0)) / 14
    if gain == loss == 0:
        return 50.0
    return 100.0 * (gain / (gain + loss))


def price_metrics(closes: list[float]) -> dict[str, float | None]:
    """Use consecutive, split-normalized closes, oldest first, through the cutoff.

    RSI is in points. Return, annualized volatility and signed drawdown are
    fractions. Short windows give None. Invalid prices invalidate the series.
    """
    if any(not isfinite(price) or price <= 0 for price in closes):
        raise ValueError("Closing prices must be finite and positive")

    result: dict[str, float | None] = {
        "sma20": mean(closes[-20:]) if len(closes) >= 20 else None,
        "sma60": mean(closes[-60:]) if len(closes) >= 60 else None,
        "rsi14": _rsi14(closes),
        "return63": None,
        "vol63": None,
        "mdd63": None,
    }
    if len(closes) < 64:
        return result

    window = closes[-64:]
    returns = [new / old - 1 for old, new in zip(window, window[1:])]
    peak = window[0]
    drawdown = 0.0
    for price in window[1:]:
        peak = max(peak, price)
        drawdown = min(drawdown, price / peak - 1)
    result.update(
        return63=window[-1] / window[0] - 1,
        vol63=stdev(returns) * sqrt(252),
        mdd63=drawdown,
    )
    return result


def _positive(value: float | None) -> TypeGuard[float]:
    return value is not None and isfinite(value) and value > 0


def annual_metrics(
    close: float | None,
    eps: float | None,
    equity: float | None,
    shares: float | None,
    revenue: float | None,
    prior_revenue: float | None,
) -> dict[str, float | None]:
    """Use comparable FY data, matching currencies and consistent share bases.

    Missing or invalid inputs affect only their dependent metrics. Multiples
    require positive inputs. Revenue may fall to zero, with a positive base.
    """
    per = pbr = growth = None
    if _positive(close) and _positive(eps):
        per = close / eps
    if _positive(close) and _positive(equity) and _positive(shares):
        pbr = close * shares / equity
    if (
        revenue is not None
        and isfinite(revenue)
        and revenue >= 0
        and _positive(prior_revenue)
    ):
        growth = revenue / prior_revenue - 1
    return {"per_fy": per, "pbr_fy": pbr, "revenue_yoy": growth}
