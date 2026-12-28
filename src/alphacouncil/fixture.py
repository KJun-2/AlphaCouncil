"""Fictional data and fixed replies for the DEMO contract exercise only."""
import json
from datetime import date, datetime
from pathlib import Path

from .contracts import METRICS, Fact, MarketSnapshot, NewsItem, Source
from .metrics import annual_metrics, price_metrics

INPUT = Path(__file__).resolve().parents[2] / "examples" / "input.json"


def snapshot_fixture(case: str) -> MarketSnapshot:
    raw = json.loads(INPUT.read_text(encoding="utf-8"))
    if raw["ticker"] != "DEMO":
        raise ValueError("DEMO 합성 데이터 전용입니다.")
    if case == "missing":
        raw["annual"]["prior_revenue"] = None
    session = date.fromisoformat(raw["session_date"])
    sources = {
        key: Source(provider="가상 자료", ref=f"examples/input.json#/{ref}",
                    available_at=datetime.fromisoformat(raw[time]),
                    collected_at=datetime.fromisoformat(raw["collected_at"]))
        for key, ref, time in [
            ("px", "closes", "cutoff"), ("fy", "annual", "filing_at"), ("news", "headline", "news_at")
        ]
    }
    closes = raw["closes"][-64:]
    prices = {"close": closes[-1], **price_metrics(closes)}
    annual = annual_metrics(closes[-1], **raw["annual"])
    facts = {}
    for key, val in (prices | annual).items():
        refs = ["px"] if key in prices else (["fy"] if key == "revenue_yoy" else ["px", "fy"])
        period = str(session) if key in prices else raw["fiscal_period"]
        facts[key] = Fact(value=val, unit=METRICS[key][1], period=period, source_ids=refs,
                          formula=f"{key}@1", missing_reason="전년 매출 누락" if val is None else None)
    return MarketSnapshot(
        schema_version="1.0", ticker="DEMO", as_of=session, session_date=session,
        cutoff=datetime.fromisoformat(raw["cutoff"]), feed="synthetic", sources=sources,
        facts=facts, news_status="OK", news=[NewsItem(id="n1", headline=raw["headline"],
        summary=raw["summary"], source_id="news")],
    )


def claim(text, *ids):
    return {"text": text, "evidence_ids": list(ids)}


def opinion_json(role, snapshot, case):
    # No peer outputs or history are accepted at this boundary.
    if snapshot.feed != "synthetic" or snapshot.ticker != "DEMO":
        raise ValueError("합성 데이터만 지원합니다.")
    if case == "invalid" and role == "technical":
        return '{"role":'
    stance, score, point, risk = {
        "fundamental": ("BULLISH", 0.7, claim("전년보다 연 매출이 늘었다.", "revenue_yoy"),
                        claim("증설 비용의 영향은 아직 알 수 없다.", "n1")),
        "technical": ("BULLISH", 0.65, claim("종가가 두 이동평균을 웃돈다.", "close", "sma20", "sma60"),
                      claim("상승 구간에도 고점에서 밀린 적이 있다.", "mdd63")),
        "value": ("NEUTRAL", 0.55, claim("이익과 순자산 대비 가격만으로 안전마진을 확정하기 어렵다.", "per_fy", "pbr_fy"),
                  claim("실적 기대가 낮아지면 현재 배수가 부담이 될 수 있다.", "per_fy")),
        "skeptic": ("BEARISH", 0.6, claim("증설 일정 재검토로 향후 공급 능력이 불확실하다.", "n1"),
                    claim("직전 연도의 성장이 이어진다는 보장은 없다.", "revenue_yoy")),
    }[role]
    return json.dumps(dict(role=role, stance=stance, confidence=score, key_points=[point], risk_factors=[risk]))


def debate_fixture():
    return [
        ("bull", 1, "skeptic", claim("일정 재검토가 이미 확인된 매출 성장을 무효화하지는 않는다.", "n1", "revenue_yoy")),
        ("bear", 1, "bull-1", claim("지난 매출은 증설 지연에 따른 앞으로의 공급 제약을 설명하지 못한다.", "revenue_yoy", "n1")),
        ("bull", 2, "bear-1", claim("일정은 아직 검토 중이므로 공급 제약이 확정됐다고 보기 어렵다.", "n1")),
        ("bear", 2, "bull-2", claim("지연이 확정되지 않았어도 이익 대비 가격을 뒷받침할 추가 근거가 필요하다.", "n1", "per_fy")),
    ]


def risk_fixture():
    return {
        "verdict": "HOLD", "confidence": 0.58,
        "rationale": claim("매출은 늘었지만 증설 일정과 수익성에 대한 의문이 남아 추가 확인이 필요하다.", "revenue_yoy", "n1", "per_fy"),
        "scenarios": [
            {"loss": "증설 지연으로 공급이 부족해지면 매출이 둔화할 수 있다.",
             "signal": "후속 공시에서 증설 연기를 확정한다.", "evidence_ids": ["n1", "revenue_yoy"]},
            {"loss": "이익이 감소하면 현재 주가를 지지하던 기대가 약해질 수 있다.",
             "signal": "다음 연간 공시에서 희석 주당순이익이 전년보다 낮아진다.", "evidence_ids": ["per_fy"]},
            {"loss": "상승 추세가 꺾이면 고점 대비 손실이 커질 수 있다.",
             "signal": "다음 거래일 종가가 단기 이동평균 아래로 내려간다.", "evidence_ids": ["close", "sma20", "mdd63"]},
        ],
    }
