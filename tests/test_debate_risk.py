"""Offline unit tests for AC-07: MVP debate and risk verification LangGraph pipeline."""
from __future__ import annotations

import json
import unittest
from collections import defaultdict
from typing import Any

from src.alphacouncil.contracts import AgentState, MarketSnapshot
from src.alphacouncil.fixture import claim, debate_fixture, opinion_json, risk_fixture, snapshot_fixture
from src.alphacouncil.models.provider import ERR_BUDGET_EXHAUSTED, ModelCallResult
from src.alphacouncil.pipeline import build_mvp_graph
from src.alphacouncil.roles import load_roles


class FakeModelProvider:
    """Deterministic offline ModelProvider keyed by role or (role, call_index)."""

    def __init__(
        self,
        snapshot: MarketSnapshot,
        *,
        overrides: dict[str, list[str]] | None = None,
        skeptic_missing: bool = False,
    ) -> None:
        self.snapshot = snapshot
        self.overrides = {k: list(v) for k, v in (overrides or {}).items()}
        self.skeptic_missing = skeptic_missing
        self.calls: list[dict[str, Any]] = []
        self._role_counts: dict[str, int] = defaultdict(int)
        self._debate_turns = {
            (side, rnd): {"side": side, "round": rnd, "reply_to": target, "argument": arg}
            for side, rnd, target, arg in debate_fixture()
        }

    def generate(
        self,
        *,
        role: str,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        model: str,
        timeout_s: int,
        max_tokens: int,
    ) -> ModelCallResult:
        idx = self._role_counts[role]
        self._role_counts[role] += 1
        self.calls.append(
            {
                "role": role,
                "messages": messages,
                "model": model,
                "timeout_s": timeout_s,
                "max_tokens": max_tokens,
            }
        )

        if role in self.overrides and self.overrides[role]:
            content = self.overrides[role].pop(0)
            return ModelCallResult(content=content, model=model, latency_ms=5, input_tokens=100, output_tokens=50)

        if role in ("fundamental", "technical", "value", "skeptic"):
            content = opinion_json(role, self.snapshot.model_copy(deep=True), "ok")
        elif role in ("bull", "bear"):
            # Determine round from user message header "Side: ... | Round: N | Reply-To: ..."
            user_text = messages[1]["content"]
            rnd = 1 if "Round: 1" in user_text else 2
            turn = dict(self._debate_turns[(role, rnd)])
            if role == "bull" and rnd == 1 and self.skeptic_missing:
                turn["reply_to"] = "value"
            content = json.dumps(turn, ensure_ascii=False)
        elif role == "risk":
            content = json.dumps(risk_fixture(), ensure_ascii=False)
        else:
            raise AssertionError(f"Unexpected role: {role}")

        return ModelCallResult(content=content, model=model, latency_ms=10, input_tokens=120, output_tokens=60)

    def roles_called(self) -> list[str]:
        return [c["role"] for c in self.calls]


class DebateRiskPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.roles = load_roles()
        self.ok_snapshot = snapshot_fixture("ok")
        self.missing_snapshot = snapshot_fixture("missing")

    def _run(
        self,
        provider: FakeModelProvider,
        *,
        snapshot: MarketSnapshot | None = None,
        max_rounds: int = 2,
        max_attempts: int = 3,
        max_calls: int | None = None,
        snapshot_loader=None,
        initial_events: list[dict[str, Any]] | None = None,
    ) -> tuple[dict[str, Any], AgentState]:
        graph = build_mvp_graph(
            model_provider=provider,
            roles=self.roles,
            default_model="test-local-model",
            snapshot_loader=snapshot_loader,
            max_attempts=max_attempts,
            max_calls=max_calls,
        )
        initial: dict[str, Any] = {
            "run_id": "run-test-001",
            "max_rounds": max_rounds,
        }
        if snapshot is not None:
            initial["snapshot"] = snapshot.model_dump_json()
        if initial_events is not None:
            initial["events"] = initial_events
        work = graph.invoke(initial)
        state = AgentState.model_validate_json(work["terminal"])
        return work, state

    def test_happy_path_one_and_two_rounds(self) -> None:
        for rounds in (1, 2):
            with self.subTest(max_rounds=rounds):
                provider = FakeModelProvider(self.ok_snapshot)
                work, state = self._run(provider, snapshot=self.ok_snapshot, max_rounds=rounds)

                self.assertEqual(state.status, "COMPLETED")
                self.assertEqual(len(state.opinions), 4)
                self.assertEqual(state.failures, {})
                self.assertEqual(state.debate_round, rounds)
                self.assertEqual(len(state.debate), 2 * rounds)
                self.assertEqual(state.risk.verdict, "HOLD")
                self.assertEqual(len(state.risk.scenarios), 3)

                expected_calls = 4 + 2 * rounds + 1
                self.assertEqual(len(provider.calls), expected_calls)
                self.assertEqual(len(work["events"]), expected_calls)
                self.assertTrue(all(ev["code"] == "OK" for ev in work["events"]))
                expected_nodes = (
                    ["analyze"] * 4
                    + (["bull", "bear"] * rounds)
                    + ["risk"]
                )
                self.assertEqual([ev["node"] for ev in work["events"]], expected_nodes)

    def test_snapshot_loader_is_supported(self) -> None:
        provider = FakeModelProvider(self.ok_snapshot)
        loaded_for: list[str] = []

        def loader(work):
            loaded_for.append(work["run_id"])
            return self.ok_snapshot

        work, state = self._run(provider, snapshot=None, max_rounds=1, snapshot_loader=loader)
        self.assertEqual(loaded_for, ["run-test-001"])
        self.assertEqual(state.status, "COMPLETED")
        self.assertEqual(len(work["events"]), 7)

    def test_skeptic_fails_bull_replies_to_value_and_degraded(self) -> None:
        provider = FakeModelProvider(
            self.ok_snapshot,
            overrides={"skeptic": ["not-json", "not-json", "not-json"]},
            skeptic_missing=True,
        )
        work, state = self._run(provider, snapshot=self.ok_snapshot, max_rounds=2)

        self.assertEqual(state.status, "DEGRADED")
        self.assertNotIn("skeptic", state.opinions)
        self.assertIn("skeptic", state.failures)
        self.assertEqual(len(state.opinions), 3)
        self.assertEqual(state.debate[0].side, "bull")
        self.assertEqual(state.debate[0].round, 1)
        self.assertEqual(state.debate[0].reply_to, "value")
        self.assertEqual(state.debate_round, 2)
        self.assertEqual(state.risk.verdict, "HOLD")
        # 3 analysts (1 call each) + skeptic (3 calls) + 4 debate turns + 1 risk = 11 calls
        self.assertEqual(len(provider.calls), 11)
        self.assertEqual(len(work["events"]), 11)

    def test_wrong_reply_to_retried_and_succeeds(self) -> None:
        wrong_bull = json.dumps(
            {
                "side": "bull",
                "round": 1,
                "reply_to": "value",  # wrong because skeptic succeeded
                "argument": claim("매출 성장 근거는 여전히 유효하다.", "revenue_yoy"),
            },
            ensure_ascii=False,
        )
        valid_bull = json.dumps(
            {
                "side": "bull",
                "round": 1,
                "reply_to": "skeptic",
                "argument": claim("매출 성장 근거는 여전히 유효하다.", "revenue_yoy"),
            },
            ensure_ascii=False,
        )
        provider = FakeModelProvider(
            self.ok_snapshot,
            overrides={"bull": [wrong_bull, valid_bull]},
        )
        work, state = self._run(provider, snapshot=self.ok_snapshot, max_rounds=1)

        self.assertEqual(state.status, "COMPLETED")
        self.assertEqual(state.debate[0].reply_to, "skeptic")
        bull_events = [ev for ev in work["events"] if ev["node"] == "bull"]
        self.assertEqual([ev["code"] for ev in bull_events], ["VALIDATION_ERROR", "OK"])

    def test_wrong_reply_to_exhausts_retries_returns_insufficient_evidence(self) -> None:
        wrong_bull = json.dumps(
            {
                "side": "bull",
                "round": 1,
                "reply_to": "value",  # wrong because skeptic succeeded
                "argument": claim("매출 성장 근거는 여전히 유효하다.", "revenue_yoy"),
            },
            ensure_ascii=False,
        )
        provider = FakeModelProvider(
            self.ok_snapshot,
            overrides={"bull": [wrong_bull, wrong_bull, wrong_bull]},
        )
        work, state = self._run(provider, snapshot=self.ok_snapshot, max_rounds=2)

        self.assertEqual(state.status, "INSUFFICIENT_EVIDENCE")
        self.assertIsNone(state.risk.verdict)
        self.assertEqual(state.risk.confidence, 0.0)
        self.assertEqual(state.risk.scenarios, [])
        self.assertIn("bull", state.failures)
        self.assertEqual(state.debate, [])
        self.assertEqual(state.debate_round, 0)
        self.assertNotIn("bear", provider.roles_called())
        self.assertNotIn("risk", provider.roles_called())
        self.assertEqual(len([ev for ev in work["events"] if ev["node"] == "bull"]), 3)

    def test_bull_round2_fails_preserves_round1_and_skips_risk(self) -> None:
        bull_r1 = json.dumps(
            {
                "side": "bull",
                "round": 1,
                "reply_to": "skeptic",
                "argument": claim("일정 재검토가 이미 확인된 매출 성장을 무효화하지는 않는다.", "n1", "revenue_yoy"),
            },
            ensure_ascii=False,
        )
        provider = FakeModelProvider(
            self.ok_snapshot,
            overrides={"bull": [bull_r1, "{bad", "{bad", "{bad"]},
        )
        _, state = self._run(provider, snapshot=self.ok_snapshot, max_rounds=2)

        self.assertEqual(state.status, "INSUFFICIENT_EVIDENCE")
        self.assertIsNone(state.risk.verdict)
        self.assertIn("bull", state.failures)
        self.assertEqual(len(state.debate), 2)
        self.assertEqual(state.debate_round, 1)
        self.assertEqual([t.side for t in state.debate], ["bull", "bear"])
        self.assertNotIn("risk", provider.roles_called())

    def test_bear_fails_after_three_retries_preserves_bull_and_skips_risk(self) -> None:
        provider = FakeModelProvider(
            self.ok_snapshot,
            overrides={"bear": ["{bad", "{bad", "{bad"]},
        )
        _, state = self._run(provider, snapshot=self.ok_snapshot, max_rounds=2)

        self.assertEqual(state.status, "INSUFFICIENT_EVIDENCE")
        self.assertIsNone(state.risk.verdict)
        self.assertIn("bear", state.failures)
        self.assertEqual(len(state.debate), 1)
        self.assertEqual(state.debate[0].side, "bull")
        self.assertEqual(state.debate[0].round, 1)
        # debate_round must NOT increment when bear fails
        self.assertEqual(state.debate_round, 0)
        self.assertNotIn("risk", provider.roles_called())

    def test_risk_fails_returns_insufficient_evidence(self) -> None:
        provider = FakeModelProvider(
            self.ok_snapshot,
            overrides={"risk": ["{broken", "{broken", "{broken"]},
        )
        _, state = self._run(provider, snapshot=self.ok_snapshot, max_rounds=1)

        self.assertEqual(state.status, "INSUFFICIENT_EVIDENCE")
        self.assertIsNone(state.risk.verdict)
        self.assertEqual(state.risk.confidence, 0.0)
        self.assertEqual(state.risk.scenarios, [])
        self.assertIn("risk", state.failures)
        self.assertEqual(len(state.opinions), 4)
        self.assertEqual(len(state.debate), 2)
        self.assertEqual(state.debate_round, 1)

    def test_risk_near_duplicate_loss_rejected(self) -> None:
        dup_risk = risk_fixture()
        # Same Korean words as scenario 0, differing only in whitespace & punctuation
        dup_risk["scenarios"][1]["loss"] = "증설지연으로, 공급이 부족해지면 매출이 둔화할 수 있다!"
        bad_json = json.dumps(dup_risk, ensure_ascii=False)
        provider = FakeModelProvider(
            self.ok_snapshot,
            overrides={"risk": [bad_json, bad_json, bad_json]},
        )
        work, state = self._run(provider, snapshot=self.ok_snapshot, max_rounds=1)

        self.assertEqual(state.status, "INSUFFICIENT_EVIDENCE")
        self.assertIsNone(state.risk.verdict)
        self.assertIn("risk", state.failures)
        risk_events = [ev for ev in work["events"] if ev["node"] == "risk"]
        self.assertEqual([ev["code"] for ev in risk_events], ["VALIDATION_ERROR"] * 3)

    def test_risk_near_duplicate_signal_rejected(self) -> None:
        dup_risk = risk_fixture()
        # Same Korean words as scenario 0 signal, differing only in spacing & punctuation
        dup_risk["scenarios"][2]["signal"] = "후속공시에서 증설연기를 확정한다"
        bad_json = json.dumps(dup_risk, ensure_ascii=False)
        provider = FakeModelProvider(
            self.ok_snapshot,
            overrides={"risk": [bad_json, bad_json, bad_json]},
        )
        work, state = self._run(provider, snapshot=self.ok_snapshot, max_rounds=1)

        self.assertEqual(state.status, "INSUFFICIENT_EVIDENCE")
        self.assertIsNone(state.risk.verdict)
        self.assertIn("risk", state.failures)
        risk_events = [ev for ev in work["events"] if ev["node"] == "risk"]
        self.assertEqual([ev["code"] for ev in risk_events], ["VALIDATION_ERROR"] * 3)

    def test_fewer_than_three_analysts_skips_debate_and_risk(self) -> None:
        provider = FakeModelProvider(
            self.ok_snapshot,
            overrides={
                "technical": ["bad", "bad", "bad"],
                "skeptic": ["bad", "bad", "bad"],
            },
        )
        _, state = self._run(provider, snapshot=self.ok_snapshot, max_rounds=2)

        self.assertEqual(state.status, "INSUFFICIENT_EVIDENCE")
        self.assertIsNone(state.risk.verdict)
        self.assertEqual(set(state.opinions.keys()), {"fundamental", "value"})
        self.assertEqual(set(state.failures.keys()), {"technical", "skeptic"})
        self.assertEqual(state.debate, [])
        self.assertEqual(state.debate_round, 0)
        self.assertNotIn("bull", provider.roles_called())
        self.assertNotIn("bear", provider.roles_called())
        self.assertNotIn("risk", provider.roles_called())

    def test_call_budget_exhausted_mid_run(self) -> None:
        # 4 analysts + bull-1 = 5 calls; bear-1 hits budget limit cleanly
        provider = FakeModelProvider(self.ok_snapshot)
        work, state = self._run(
            provider,
            snapshot=self.ok_snapshot,
            max_rounds=2,
            max_calls=5,
        )

        self.assertEqual(len(provider.calls), 5)
        self.assertEqual(state.status, "INSUFFICIENT_EVIDENCE")
        self.assertIsNone(state.risk.verdict)
        self.assertEqual(state.failures.get("bear"), ERR_BUDGET_EXHAUSTED)
        self.assertEqual(len(state.debate), 1)
        self.assertEqual(state.debate_round, 0)
        self.assertNotIn("risk", provider.roles_called())
        self.assertEqual(work["events"][-1]["code"], ERR_BUDGET_EXHAUSTED)
        self.assertEqual(work["events"][-1]["node"], "bear")

    def test_budget_respects_preexisting_events_on_resume(self) -> None:
        # Simulate 3 prior calls already recorded in events, with max_calls=5 -> only 2 calls allowed
        prior_events = [
            {
                "node": "analyze",
                "role": f"prior-{i}",
                "round": 0,
                "attempt": 1,
                "code": "OK",
                "model": "test-local-model",
                "prompt_version": "abc123",
                "latency_ms": 5,
                "input_tokens": 10,
                "output_tokens": 10,
            }
            for i in range(3)
        ]
        provider = FakeModelProvider(self.ok_snapshot)
        _, state = self._run(
            provider,
            snapshot=self.ok_snapshot,
            max_rounds=1,
            max_calls=5,
            initial_events=prior_events,
        )

        self.assertEqual(len(provider.calls), 2)
        self.assertEqual(state.status, "INSUFFICIENT_EVIDENCE")
        self.assertIsNone(state.risk.verdict)
        self.assertEqual(len(state.opinions), 2)
        self.assertNotIn("bull", provider.roles_called())
        self.assertNotIn("risk", provider.roles_called())

    def test_missing_required_snapshot_data_makes_zero_calls(self) -> None:
        provider = FakeModelProvider(self.missing_snapshot)
        work, state = self._run(provider, snapshot=self.missing_snapshot, max_rounds=2)

        self.assertEqual(len(provider.calls), 0)
        self.assertEqual(work["events"], [])
        self.assertEqual(state.status, "INSUFFICIENT_EVIDENCE")
        self.assertIsNone(state.risk.verdict)
        self.assertIn("data", state.failures)
        self.assertEqual(state.opinions, {})
        self.assertEqual(state.debate, [])
        self.assertEqual(state.debate_round, 0)


if __name__ == "__main__":
    unittest.main()
