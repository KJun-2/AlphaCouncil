"""Offline checks at the snapshot, model reply and final report boundaries."""
import unittest
from datetime import timedelta

from pydantic import ValidationError

from src.alphacouncil.contracts import (
    ROLES, AgentOpinion, AgentState, Claim, MarketSnapshot, RiskAssessment,
)
from src.alphacouncil.fixture import (
    debate_fixture, opinion_json, risk_fixture, snapshot_fixture,
)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = snapshot_fixture("ok")

    def test_source_published_after_close_is_rejected_even_if_collected_later(self):
        data = self.snapshot.model_dump()
        news = data["sources"]["news"]
        news["available_at"] = data["cutoff"] + timedelta(seconds=1)
        news["collected_at"] = data["cutoff"] + timedelta(hours=1)
        with self.assertRaises(ValidationError):
            MarketSnapshot.model_validate(data)

    def test_fact_requires_source_and_expected_unit(self):
        for change in ({"source_ids": []}, {"source_ids": ["bogus"]}, {"unit": "ratio"}):
            with self.subTest(change=change), self.assertRaises(ValidationError):
                data = self.snapshot.model_dump()
                data["facts"]["close"].update(change)
                MarketSnapshot.model_validate(data)

    def test_news_id_cannot_shadow_fact_id(self):
        data = self.snapshot.model_dump()
        data["news"][0]["id"] = "close"
        with self.assertRaises(ValidationError):
            MarketSnapshot.model_validate(data)

    def test_null_is_retained_but_not_citable(self):
        snapshot = snapshot_fixture("missing")
        self.assertIsNone(snapshot.facts["revenue_yoy"].value)
        self.assertTrue(snapshot.facts["revenue_yoy"].missing_reason)
        snapshot.check_ids(["close", "n1"])
        for ids in ([], ["close", "close"], ["missing"], ["revenue_yoy"]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                snapshot.check_ids(ids)

    def test_claim_forbids_direct_digits_and_urls(self):
        for text in ("종가가 118.87이다.", "약 ５０퍼센트", "https://example.org"):
            with self.subTest(text=text), self.assertRaises(ValidationError):
                Claim(text=text, evidence_ids=["close"])

    def test_agent_response_is_bound_to_requested_role_and_schema(self):
        raw = opinion_json("value", self.snapshot, "ok")
        opinion = AgentOpinion.model_validate_json(raw)
        with self.assertRaises(ValueError):
            opinion.check(self.snapshot, "technical")
        with self.assertRaises(ValidationError):
            AgentOpinion.model_validate({**opinion.model_dump(), "order": "BUY"})
        with self.assertRaises(ValidationError):
            AgentOpinion.model_validate_json(opinion_json("technical", self.snapshot, "invalid"))


class DecisionTests(unittest.TestCase):
    def setUp(self):
        snapshot = snapshot_fixture("ok")
        self.data = dict(
            run_id="test", snapshot=snapshot, max_rounds=2, debate_round=2,
            opinions={role: AgentOpinion.model_validate_json(opinion_json(role, snapshot, "ok"))
                      for role in ROLES},
            failures={}, risk=risk_fixture(), status="COMPLETED",
            debate=[dict(side=side, round=n, reply_to=target, argument=claim)
                    for side, n, target, claim in debate_fixture()],
        )

    def test_full_state_json_round_trip(self):
        state = AgentState.model_validate(self.data)
        self.assertEqual(AgentState.model_validate_json(state.model_dump_json()), state)

    def test_debate_must_reply_to_previous_turn(self):
        self.data["debate"][2]["reply_to"] = "bull-1"
        with self.assertRaises(ValidationError):
            AgentState.model_validate(self.data)

    def test_risk_requires_distinct_losses_and_signals(self):
        for field in ("loss", "signal"):
            scenarios = risk_fixture()["scenarios"]
            scenarios[1][field] = scenarios[0][field]
            with self.subTest(field=field), self.assertRaises(ValidationError):
                RiskAssessment.model_validate({**risk_fixture(), "scenarios": scenarios})

    def test_scenario_cannot_cite_unknown_evidence(self):
        self.data["risk"]["scenarios"][0]["evidence_ids"] = ["bogus"]
        with self.assertRaises(ValidationError):
            AgentState.model_validate(self.data)

    def test_critical_failure_cannot_be_downgraded_to_warning(self):
        self.data["status"] = "DEGRADED"
        for role in ("bull", "bear", "risk"):
            self.data["failures"] = {role: "schema_failed"}
            with self.subTest(role=role), self.assertRaises(ValidationError):
                AgentState.model_validate(self.data)

    def test_too_few_valid_opinions_block_verdict(self):
        for role in ("fundamental", "technical"):
            self.data["opinions"].pop(role)
            self.data["failures"][role] = "schema_failed"
        self.data["status"] = "DEGRADED"
        with self.assertRaises(ValidationError):
            AgentState.model_validate(self.data)

    def test_abstention_requires_zero_confidence_and_matching_status(self):
        risk = dict(verdict=None, confidence=0.0, scenarios=[],
                    rationale={"text": "근거가 부족하다.", "evidence_ids": []})
        self.data["risk"] = risk
        with self.assertRaises(ValidationError):
            AgentState.model_validate(self.data)
        self.data["status"] = "INSUFFICIENT_EVIDENCE"
        self.assertIsNone(AgentState.model_validate(self.data).risk.verdict)
        risk["confidence"] = 0.1
        with self.assertRaises(ValidationError):
            AgentState.model_validate(self.data)
