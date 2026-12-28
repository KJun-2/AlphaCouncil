"""Shared wire contracts. Validate model output, then validate its evidence against the frozen snapshot."""
from datetime import date, datetime
from typing import Annotated, Literal

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field, model_validator

METRICS = {
    "close": ("종가", "USD"), "sma20": ("단기 이동평균 · 20일", "USD"),
    "sma60": ("장기 이동평균 · 60일", "USD"), "rsi14": ("RSI · 14일", "point"),
    "return63": ("구간 수익률 · 63일", "ratio"), "vol63": ("연환산 변동성 · 63일", "ratio"),
    "mdd63": ("최대 낙폭 · 63일", "ratio"), "per_fy": ("PER · 연간", "multiple"),
    "pbr_fy": ("PBR · 연간", "multiple"), "revenue_yoy": ("연 매출 증가율", "ratio"),
}
ROLES = ("fundamental", "technical", "value", "skeptic")


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, str_strip_whitespace=True)


def check_prose(text: str) -> str:
    if (any(ch.isnumeric() or ch in "%＄$％<>\n\r[]|`" for ch in text)
            or "://" in text or "www." in text.lower()):
        raise ValueError("시장 수치나 링크를 직접 쓰지 말고 근거 ID를 지정하세요.")
    return text


Prose = Annotated[str, Field(min_length=1, max_length=240), AfterValidator(check_prose)]
Key = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]{0,47}$")]
Score = Annotated[float, Field(ge=0, le=1)]


class Source(Contract):
    provider: str = Field(min_length=1)
    ref: str = Field(min_length=1)
    available_at: AwareDatetime
    collected_at: AwareDatetime


class Fact(Contract):
    value: float | None
    unit: Literal["USD", "ratio", "multiple", "point"]
    period: str = Field(min_length=1)
    source_ids: list[Key]
    formula: str = Field(min_length=1)
    missing_reason: str | None = None


class NewsItem(Contract):
    id: Key
    headline: str = Field(min_length=1, max_length=180)
    summary: str = Field(max_length=300)
    source_id: Key


class MarketSnapshot(Contract):
    schema_version: Literal["1.0"]
    ticker: str = Field(pattern=r"^[A-Z][A-Z0-9.-]{0,9}$")
    as_of: date
    session_date: date
    cutoff: AwareDatetime
    feed: Literal["synthetic", "iex", "sip"]
    sources: dict[Key, Source]
    facts: dict[Key, Fact]
    news_status: Literal["OK", "EMPTY", "UNAVAILABLE"]
    news: list[NewsItem] = Field(max_length=5)

    @model_validator(mode="after")
    def check_sources(self):
        if self.session_date > self.as_of or self.cutoff.date() != self.session_date:
            raise ValueError("기준일과 미국 거래 세션 불일치")
        if set(self.facts) != set(METRICS):
            raise ValueError("누락된 지표도 null로 기록하세요.")
        for source in self.sources.values():
            if source.available_at > min(source.collected_at, self.cutoff):
                raise ValueError("기준 시점에 미공개된 자료")
        for key, fact in self.facts.items():
            if fact.unit != METRICS[key][1] or set(fact.source_ids) - self.sources.keys():
                raise ValueError(f"{key} 단위 또는 출처 오류")
            if fact.value is None:
                if not fact.missing_reason:
                    raise ValueError(f"{key} 결측 사유 필요")
            elif not fact.source_ids or fact.missing_reason is not None:
                raise ValueError(f"{key} 출처 또는 결측 표기 오류")
        ids = {n.id for n in self.news}
        if len(ids) != len(self.news) or ids & self.facts.keys():
            raise ValueError("근거 ID 중복")
        if bool(self.news) != (self.news_status == "OK") or any(n.source_id not in self.sources for n in self.news):
            raise ValueError("뉴스 상태 또는 출처 오류")
        return self

    def check_ids(self, ids: list[str]):
        allowed = {k for k, f in self.facts.items() if f.value is not None} | {n.id for n in self.news}
        if not ids or set(ids) - allowed or len(ids) != len(set(ids)):
            raise ValueError(f"사용할 수 없는 근거 {ids}")


class Claim(Contract):
    text: Prose
    evidence_ids: list[Key] = Field(max_length=5)


class AgentOpinion(Contract):
    role: Key
    stance: Literal["BULLISH", "BEARISH", "NEUTRAL"]
    confidence: Score
    key_points: list[Claim] = Field(max_length=3)
    risk_factors: list[Claim] = Field(max_length=3)

    @model_validator(mode="after")
    def allow_explicit_abstention(self):
        if not self.key_points or not self.risk_factors:
            if self.key_points or self.risk_factors or self.stance != "NEUTRAL" or self.confidence != 0:
                raise ValueError("근거가 없으면 중립, 점수 영, 두 배열을 비워야 합니다.")
        return self

    def check(self, snapshot: MarketSnapshot, expected_role: str):
        if self.role != expected_role:
            raise ValueError("요청 역할과 응답 불일치")
        for claim in self.key_points + self.risk_factors:
            snapshot.check_ids(claim.evidence_ids)


class DebateTurn(Contract):
    side: Literal["bull", "bear"]
    round: int = Field(ge=1, le=2)
    reply_to: Key
    argument: Claim


class Scenario(Contract):
    loss: Prose
    signal: Prose
    evidence_ids: list[Key] = Field(min_length=1, max_length=5)


class RiskAssessment(Contract):
    verdict: Literal["BUY", "HOLD", "AVOID"] | None
    confidence: Score
    rationale: Claim
    scenarios: list[Scenario] = Field(max_length=3)

    @model_validator(mode="after")
    def check_decision(self):
        if self.verdict is None:
            if self.confidence != 0 or self.scenarios:
                raise ValueError("보류 시 점수와 시나리오를 비우세요.")
        elif len({s.loss for s in self.scenarios}) != 3 or len({s.signal for s in self.scenarios}) != 3:
            raise ValueError("서로 다른 위험과 경보 세 쌍 필요")
        return self


class AgentState(Contract):
    run_id: str = Field(min_length=1)
    snapshot: MarketSnapshot
    max_rounds: int = Field(ge=1, le=2)
    opinions: dict[Key, AgentOpinion]
    failures: dict[Key, str]
    debate_round: int = Field(ge=0, le=2)
    debate: list[DebateTurn]
    risk: RiskAssessment
    status: Literal["COMPLETED", "DEGRADED", "INSUFFICIENT_EVIDENCE"]

    @model_validator(mode="after")
    def check_all(self):
        for name, opinion in self.opinions.items():
            opinion.check(self.snapshot, name)
            if not opinion.key_points:
                raise ValueError("근거가 없는 역할은 failures에 기록하세요.")
        if self.opinions.keys() & self.failures.keys():
            raise ValueError("역할 성공과 실패 중복")
        if self.debate_round != len(self.debate) // 2 or len(self.debate) > 2 * self.max_rounds:
            raise ValueError("토론 상한 또는 라운드 오류")
        target = "skeptic" if "skeptic" in self.opinions else "value"
        for i, turn in enumerate(self.debate):
            side = ("bull", "bear")[i % 2]
            if (turn.round, turn.side, turn.reply_to) != (i // 2 + 1, side, target):
                raise ValueError("토론 순서 또는 반박 대상 오류")
            self.snapshot.check_ids(turn.argument.evidence_ids)
            target = f"{turn.side}-{turn.round}"
        if self.risk.verdict is not None or self.risk.rationale.evidence_ids:
            self.snapshot.check_ids(self.risk.rationale.evidence_ids)
        for item in self.risk.scenarios:
            self.snapshot.check_ids(item.evidence_ids)
        if self.risk.verdict is None:
            if self.status != "INSUFFICIENT_EVIDENCE":
                raise ValueError("보류 상태 오류")
        else:
            if {"risk", "bull", "bear"} & self.failures.keys():
                raise ValueError("토론 또는 위험 평가가 실패하면 판정할 수 없습니다.")
            if not eligible(self.snapshot, self.opinions) or self.debate_round != self.max_rounds:
                raise ValueError("판정에 필요한 근거 부족")
            if self.status != final_status(self.snapshot, self.opinions, self.failures):
                raise ValueError("완료 상태 오류")
        return self


def sufficient_data(snapshot):
    facts = snapshot.facts
    close = facts["close"].value
    return (close is not None and close > 0 and facts["sma20"].value is not None
            and facts["revenue_yoy"].value is not None)


def eligible(snapshot, opinions):
    return sufficient_data(snapshot) and len(set(ROLES) & opinions.keys()) >= 3


def final_status(snapshot, opinions, failures):
    missing = any(f.value is None for f in snapshot.facts.values())
    if failures or missing or not set(ROLES) <= opinions.keys() or snapshot.news_status == "UNAVAILABLE":
        return "DEGRADED"
    return "COMPLETED"
