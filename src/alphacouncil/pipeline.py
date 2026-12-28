"""Bounded LangGraph pipelines: S0 offline exercise and MVP debate/risk graph."""
from __future__ import annotations

import unicodedata
from collections.abc import Callable
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from .contracts import (
    AgentOpinion,
    AgentState,
    DebateTurn,
    MarketSnapshot,
    ROLES,
    RiskAssessment,
    eligible,
    final_status,
    sufficient_data,
)
from .fixture import claim, debate_fixture, opinion_json, risk_fixture, snapshot_fixture
from .models.provider import (
    AttemptRecord,
    CallBudget,
    ERR_BUDGET_EXHAUSTED,
    ERR_VALIDATION_ERROR,
    ModelProvider,
    invoke_structured,
    run_independent_analysts,
)
from .report import render
from .roles import RoleRegistry, build_debate_messages, build_risk_messages


class Work(TypedDict, total=False):
    run_id: str
    case: str
    max_rounds: int
    snapshot: str
    opinions: dict
    failures: dict
    attempts: dict
    debate: list
    debate_round: int
    terminal: str
    report: str


class MVPWork(TypedDict, total=False):
    run_id: str
    max_rounds: int
    snapshot: str
    opinions: dict[str, dict[str, Any]]
    failures: dict[str, str]
    debate: list[dict[str, Any]]
    debate_round: int
    risk: dict[str, Any] | None
    events: list[dict[str, Any]]
    terminal: str


def ingest(work):
    snap = snapshot_fixture(work["case"])
    return dict(snapshot=snap.model_dump_json(), opinions={}, failures={}, attempts={}, debate=[], debate_round=0)


def analyze(work):
    snap = MarketSnapshot.model_validate_json(work["snapshot"])
    opinions, failures, attempts = {}, {}, {}
    if not sufficient_data(snap):
        return dict(failures={"data": "필수 지표가 비어 있어 분석을 건너뛰었습니다."})
    for role in ROLES:
        for attempt in range(1, 4):
            attempts[role] = attempt
            try:
                response = opinion_json(role, snap.model_copy(deep=True), work["case"])
                op = AgentOpinion.model_validate_json(response)
                op.check(snap, role)
                if op.key_points:
                    opinions[role] = op.model_dump()
                else:
                    failures[role] = "근거 없음"
                break
            except (ValidationError, ValueError):
                if attempt == 3:
                    failures[role] = "응답 검증 3회 실패 · 의견 제외"
    return dict(opinions=opinions, failures=failures, attempts=attempts)


def route(work):
    snap = MarketSnapshot.model_validate_json(work["snapshot"])
    if not eligible(snap, work["opinions"]) or work["debate_round"] >= work["max_rounds"]:
        return "review"
    return "debate_pair"


def debate_pair(work):
    r = work["debate_round"] + 1
    turns = [dict(side=side, round=i, reply_to=target, argument=argument)
             for side, i, target, argument in debate_fixture() if i == r]
    return dict(debate=work["debate"] + turns, debate_round=r)


def review(work):
    snap = MarketSnapshot.model_validate_json(work["snapshot"])
    failures = work["failures"].copy()
    if work["case"] == "risk-fail":
        failures["risk"] = "위험 평가 실패를 모의한 사례입니다."
    if not eligible(snap, work["opinions"]) or "risk" in failures:
        reason = "위험 평가를 완료하지 못했다." if "risk" in failures else "필수 근거가 부족해 판정을 보류한다."
        risk = dict(verdict=None, confidence=0.0, rationale=claim(reason), scenarios=[])
        status = "INSUFFICIENT_EVIDENCE"
    else:
        risk = risk_fixture()
        status = final_status(snap, work["opinions"], failures)
    state = AgentState(run_id=work["run_id"], max_rounds=work["max_rounds"], snapshot=snap,
                       opinions=work["opinions"], failures=failures, debate=work["debate"],
                       debate_round=work["debate_round"], risk=risk, status=status)
    return dict(terminal=state.model_dump_json(), failures=failures)


def publish(work):
    return {"report": render(AgentState.model_validate_json(work["terminal"]))}


def build(checkpointer=None):
    graph = StateGraph(Work)
    for node in (ingest, analyze, debate_pair, review, publish):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "ingest")
    graph.add_edge("ingest", "analyze")
    for before in ("analyze", "debate_pair"):
        graph.add_conditional_edges(before, route, ["debate_pair", "review"])
    graph.add_edge("review", "publish")
    graph.add_edge("publish", END)
    return graph.compile(checkpointer=checkpointer)


def _serialize_event(node: str, record: AttemptRecord) -> dict[str, Any]:
    return {
        "node": node,
        "role": record.role,
        "round": record.round,
        "attempt": record.attempt,
        "code": record.code,
        "model": record.model,
        "prompt_version": record.prompt_version,
        "latency_ms": record.latency_ms,
        "input_tokens": record.input_tokens,
        "output_tokens": record.output_tokens,
    }


def _normalize_scenario_text(text: str) -> str:
    """Normalize Korean/ASCII scenario prose by stripping whitespace and punctuation."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(ch for ch in normalized if ch.isalnum())


def _make_budget(
    *,
    analyst_count: int,
    max_rounds: int,
    max_attempts: int,
    max_calls: int | None,
    events: list[dict[str, Any]],
) -> CallBudget:
    total_limit = (
        max_calls
        if max_calls is not None
        else CallBudget.expected_max_calls(analyst_count, max_rounds, max_attempts)
    )
    used = sum(1 for ev in events if ev.get("code") != ERR_BUDGET_EXHAUSTED)
    budget = CallBudget(max_calls=total_limit)
    for _ in range(min(used, total_limit)):
        budget.reserve()
    return budget


def _validate_risk_assessment(assessment: RiskAssessment, snap: MarketSnapshot) -> None:
    if assessment.verdict is not None or assessment.rationale.evidence_ids:
        snap.check_ids(assessment.rationale.evidence_ids)
    for scenario in assessment.scenarios:
        snap.check_ids(scenario.evidence_ids)
    if assessment.verdict is not None:
        norm_losses = {_normalize_scenario_text(s.loss) for s in assessment.scenarios}
        norm_signals = {_normalize_scenario_text(s.signal) for s in assessment.scenarios}
        if len(norm_losses) != 3 or "" in norm_losses:
            raise ValueError("서로 다른 손실 시나리오 세 개가 필요합니다.")
        if len(norm_signals) != 3 or "" in norm_signals:
            raise ValueError("서로 다른 경보 신호 세 개가 필요합니다.")


def build_mvp_graph(
    model_provider: ModelProvider,
    roles: RoleRegistry,
    default_model: str,
    *,
    snapshot_loader: Callable[[MVPWork], MarketSnapshot] | None = None,
    timeout_s: int = 120,
    max_attempts: int = 3,
    max_calls: int | None = None,
    checkpointer=None,
):
    """Build the MVP LangGraph pipeline with separate analyze, bull, bear, risk, and finalize nodes."""
    analyst_count = len(roles.active_analysts())

    def _budget_for(work: MVPWork) -> CallBudget:
        return _make_budget(
            analyst_count=analyst_count,
            max_rounds=int(work["max_rounds"]),
            max_attempts=max_attempts,
            max_calls=max_calls,
            events=list(work.get("events", [])),
        )

    def mvp_analyze(work: MVPWork) -> MVPWork:
        if work.get("snapshot"):
            snap = MarketSnapshot.model_validate_json(work["snapshot"])
            snap_json = work["snapshot"]
        elif snapshot_loader is not None:
            snap = snapshot_loader(work)
            snap_json = snap.model_dump_json()
        else:
            raise ValueError("Initial state must provide 'snapshot' JSON or a snapshot_loader.")

        events = list(work.get("events", []))
        failures = dict(work.get("failures", {}))
        if not sufficient_data(snap):
            failures["data"] = "필수 지표가 비어 있어 분석을 건너뛰었습니다."
            return {
                "snapshot": snap_json,
                "opinions": {},
                "failures": failures,
                "debate": [],
                "debate_round": 0,
                "risk": None,
                "events": events,
            }

        budget = _budget_for(work)
        opinions_typed, analyst_failures, records = run_independent_analysts(
            model_provider,
            snap,
            roles,
            default_model=default_model,
            timeout_s=timeout_s,
            max_attempts=max_attempts,
            budget=budget,
        )
        failures.update(analyst_failures)
        events.extend(_serialize_event("analyze", rec) for rec in records)
        return {
            "snapshot": snap_json,
            "opinions": {role_id: op.model_dump(mode="json") for role_id, op in opinions_typed.items()},
            "failures": failures,
            "debate": list(work.get("debate", [])),
            "debate_round": int(work.get("debate_round", 0)),
            "risk": None,
            "events": events,
        }

    def route_after_analyze(work: MVPWork) -> str:
        snap = MarketSnapshot.model_validate_json(work["snapshot"])
        opinions = work.get("opinions", {})
        if not eligible(snap, opinions):
            return "finalize"
        if int(work.get("debate_round", 0)) >= int(work["max_rounds"]):
            return "risk"
        return "bull"

    def mvp_bull(work: MVPWork) -> MVPWork:
        snap = MarketSnapshot.model_validate_json(work["snapshot"])
        opinions = {
            role_id: AgentOpinion.model_validate(raw)
            for role_id, raw in work.get("opinions", {}).items()
        }
        debate_raw = list(work.get("debate", []))
        debate_history = [DebateTurn.model_validate(item) for item in debate_raw]
        debate_round = int(work.get("debate_round", 0))
        expected_round = debate_round + 1
        expected_reply_to = (
            ("skeptic" if "skeptic" in opinions else "value")
            if expected_round == 1
            else f"bear-{debate_round}"
        )

        role_spec = roles.get("bull")
        messages = build_debate_messages(
            role_spec,
            snap,
            round_num=expected_round,
            reply_to=expected_reply_to,
            opinions=opinions,
            debate_history=debate_history,
        )
        model_name = role_spec.model or default_model
        budget = _budget_for(work)

        def _validate_bull(turn: DebateTurn) -> None:
            if turn.side != "bull":
                raise ValueError("요청 역할과 응답 불일치")
            if turn.round != expected_round:
                raise ValueError("토론 라운드 불일치")
            if turn.reply_to != expected_reply_to:
                raise ValueError("반박 대상 오류")
            snap.check_ids(turn.argument.evidence_ids)

        parsed, failure_reason, records = invoke_structured(
            model_provider,
            role="bull",
            messages=messages,
            response_model=DebateTurn,
            model=model_name,
            prompt_version=role_spec.prompt_version,
            timeout_s=timeout_s,
            max_tokens=role_spec.max_tokens,
            round_num=expected_round,
            max_attempts=max_attempts,
            budget=budget,
            extra_validator=_validate_bull,
        )
        events = list(work.get("events", []))
        events.extend(_serialize_event("bull", rec) for rec in records)

        if parsed is None:
            failures = dict(work.get("failures", {}))
            failures["bull"] = failure_reason or ERR_VALIDATION_ERROR
            return {"failures": failures, "events": events}

        debate_raw.append(parsed.model_dump(mode="json"))
        return {"debate": debate_raw, "events": events}

    def route_after_bull(work: MVPWork) -> str:
        if "bull" in work.get("failures", {}):
            return "finalize"
        return "bear"

    def mvp_bear(work: MVPWork) -> MVPWork:
        snap = MarketSnapshot.model_validate_json(work["snapshot"])
        opinions = {
            role_id: AgentOpinion.model_validate(raw)
            for role_id, raw in work.get("opinions", {}).items()
        }
        debate_raw = list(work.get("debate", []))
        debate_history = [DebateTurn.model_validate(item) for item in debate_raw]
        debate_round = int(work.get("debate_round", 0))
        expected_round = debate_round + 1
        expected_reply_to = f"bull-{expected_round}"

        role_spec = roles.get("bear")
        messages = build_debate_messages(
            role_spec,
            snap,
            round_num=expected_round,
            reply_to=expected_reply_to,
            opinions=opinions,
            debate_history=debate_history,
        )
        model_name = role_spec.model or default_model
        budget = _budget_for(work)

        def _validate_bear(turn: DebateTurn) -> None:
            if turn.side != "bear":
                raise ValueError("요청 역할과 응답 불일치")
            if turn.round != expected_round:
                raise ValueError("토론 라운드 불일치")
            if turn.reply_to != expected_reply_to:
                raise ValueError("반박 대상 오류")
            snap.check_ids(turn.argument.evidence_ids)

        parsed, failure_reason, records = invoke_structured(
            model_provider,
            role="bear",
            messages=messages,
            response_model=DebateTurn,
            model=model_name,
            prompt_version=role_spec.prompt_version,
            timeout_s=timeout_s,
            max_tokens=role_spec.max_tokens,
            round_num=expected_round,
            max_attempts=max_attempts,
            budget=budget,
            extra_validator=_validate_bear,
        )
        events = list(work.get("events", []))
        events.extend(_serialize_event("bear", rec) for rec in records)

        if parsed is None:
            failures = dict(work.get("failures", {}))
            failures["bear"] = failure_reason or ERR_VALIDATION_ERROR
            return {"failures": failures, "events": events}

        debate_raw.append(parsed.model_dump(mode="json"))
        return {
            "debate": debate_raw,
            "debate_round": expected_round,
            "events": events,
        }

    def route_after_bear(work: MVPWork) -> str:
        if "bear" in work.get("failures", {}):
            return "finalize"
        if int(work.get("debate_round", 0)) < int(work["max_rounds"]):
            return "bull"
        return "risk"

    def mvp_risk(work: MVPWork) -> MVPWork:
        snap = MarketSnapshot.model_validate_json(work["snapshot"])
        opinions = {
            role_id: AgentOpinion.model_validate(raw)
            for role_id, raw in work.get("opinions", {}).items()
        }
        debate_history = [DebateTurn.model_validate(item) for item in work.get("debate", [])]

        role_spec = roles.get("risk")
        messages = build_risk_messages(
            role_spec,
            snap,
            opinions=opinions,
            debate_history=debate_history,
        )
        model_name = role_spec.model or default_model
        budget = _budget_for(work)

        def _validate_risk(assessment: RiskAssessment) -> None:
            _validate_risk_assessment(assessment, snap)

        parsed, failure_reason, records = invoke_structured(
            model_provider,
            role="risk",
            messages=messages,
            response_model=RiskAssessment,
            model=model_name,
            prompt_version=role_spec.prompt_version,
            timeout_s=timeout_s,
            max_tokens=role_spec.max_tokens,
            round_num=0,
            max_attempts=max_attempts,
            budget=budget,
            extra_validator=_validate_risk,
        )
        events = list(work.get("events", []))
        events.extend(_serialize_event("risk", rec) for rec in records)

        if parsed is None:
            failures = dict(work.get("failures", {}))
            failures["risk"] = failure_reason or ERR_VALIDATION_ERROR
            return {"failures": failures, "risk": None, "events": events}

        return {"risk": parsed.model_dump(mode="json"), "events": events}

    def mvp_finalize(work: MVPWork) -> MVPWork:
        snap = MarketSnapshot.model_validate_json(work["snapshot"])
        opinions = dict(work.get("opinions", {}))
        failures = dict(work.get("failures", {}))
        debate = list(work.get("debate", []))
        debate_round = int(work.get("debate_round", 0))
        max_rounds = int(work["max_rounds"])
        risk_raw = work.get("risk")

        blocked = (
            not eligible(snap, opinions)
            or bool({"bull", "bear", "risk"} & failures.keys())
            or debate_round != max_rounds
            or risk_raw is None
        )

        if blocked:
            if "data" in failures:
                reason = "필수 지표가 결측되어 분석을 보류한다."
            elif not eligible(snap, opinions):
                reason = "유효한 기본 분석가 의견이 부족해 판정을 보류한다."
            elif "bull" in failures or "bear" in failures:
                reason = "토론 검증을 완료하지 못해 판정을 보류한다."
            elif "risk" in failures:
                reason = "위험 평가를 완료하지 못해 판정을 보류한다."
            else:
                reason = "필수 근거가 부족해 판정을 보류한다."
            risk_payload: dict[str, Any] = {
                "verdict": None,
                "confidence": 0.0,
                "rationale": {"text": reason, "evidence_ids": []},
                "scenarios": [],
            }
            status = "INSUFFICIENT_EVIDENCE"
        else:
            risk_payload = risk_raw
            if risk_payload.get("verdict") is None:
                status = "INSUFFICIENT_EVIDENCE"
            else:
                status = final_status(snap, opinions, failures)

        state = AgentState(
            run_id=work["run_id"],
            max_rounds=max_rounds,
            snapshot=snap,
            opinions=opinions,
            failures=failures,
            debate=debate,
            debate_round=debate_round,
            risk=risk_payload,
            status=status,
        )
        return {
            "terminal": state.model_dump_json(),
            "failures": failures,
            "risk": state.risk.model_dump(mode="json"),
        }

    graph = StateGraph(MVPWork)
    graph.add_node("analyze", mvp_analyze)
    graph.add_node("bull", mvp_bull)
    graph.add_node("bear", mvp_bear)
    graph.add_node("risk", mvp_risk)
    graph.add_node("finalize", mvp_finalize)

    graph.add_edge(START, "analyze")
    graph.add_conditional_edges("analyze", route_after_analyze, ["bull", "risk", "finalize"])
    graph.add_conditional_edges("bull", route_after_bull, ["bear", "finalize"])
    graph.add_conditional_edges("bear", route_after_bear, ["bull", "risk", "finalize"])
    graph.add_edge("risk", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer)
