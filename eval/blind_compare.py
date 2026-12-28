"""Blind comparison harness for evaluating single-call vs multi-agent AlphaCouncil runs.

Implements the AC-09 evaluation protocol from docs/backlog.md:
- Strips system names and role-count cues before presenting A/B report pairs.
- Randomizes pair order and A/B assignment with a deterministic seed.
- Writes sealed answer_key.json separately from blind_packets/.
- Computes median and max operational metrics (calls, input/output tokens, latency_ms).
- Scores 0..2 reviewer ratings (evidence_accuracy, counterargument, observable_signal)
  against the pass gate: no increase in evidence errors and >= 70% (7/10) pairs
  improving combined (counterargument + observable_signal) score.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SYSTEM_SINGLE = "single_call"
SYSTEM_MULTI = "multi_agent"
VALID_SYSTEMS = frozenset({SYSTEM_SINGLE, SYSTEM_MULTI})

SCORE_DIMENSIONS = ("evidence_accuracy", "counterargument", "observable_signal")
METRIC_FIELDS = ("calls", "input_tokens", "output_tokens", "latency_ms")
DEFAULT_PASS_THRESHOLD = 0.7

_BLIND_REDACTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\b(?:single[-_ ]?call|multi[-_ ]?agent)\b"),
    re.compile(r"(?i)\b(?:single[-_ ]?agent|multi[-_ ]?role)\b"),
    re.compile(r"(?:단일\s*호출|다중\s*역할|다중\s*에이전트)"),
    re.compile(r"(?i)\b(?:role_count|roles_count|num_roles|role\s*count)\s*[:=]\s*\d+\b"),
    re.compile(r"(?i)\b\d+\s*(?:roles|agents)\b"),
    re.compile(r"(?:역할\s*수|에이전트\s*수)\s*[:=]\s*\d+\s*개?"),
    re.compile(r"(?i)\b(?:system|mode)\s*[:=]\s*(?:single|multi)[a-z0-9_-]*\b"),
)


@dataclass(frozen=True)
class RunMetrics:
    """Operational telemetry recorded for a single comparison run."""

    calls: int
    input_tokens: int
    output_tokens: int
    latency_ms: float

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> RunMetrics:
        return cls(
            calls=int(data["calls"]),
            input_tokens=int(data["input_tokens"]),
            output_tokens=int(data["output_tokens"]),
            latency_ms=float(data["latency_ms"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ComparisonPair:
    """Matched single-call and multi-agent reports for the same frozen snapshot."""

    pair_id: str
    ticker: str
    as_of: str
    single_report: str
    multi_report: str
    single_metrics: RunMetrics | None = None
    multi_metrics: RunMetrics | None = None


@dataclass(frozen=True)
class BlindPacket:
    """Blinded A/B comparison packet with system identity and role count stripped."""

    pair_id: str
    ticker: str
    as_of: str
    report_a: str
    report_b: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sanitize_blind_text(text: str) -> str:
    """Remove system name and role-count hints from report text for blind review."""
    cleaned = text
    for pattern in _BLIND_REDACTION_PATTERNS:
        cleaned = pattern.sub("[BLINDED]", cleaned)
    return cleaned


def _summarize_metric_list(runs: Sequence[RunMetrics | Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    if not runs:
        return {field: {"median": 0.0, "max": 0.0} for field in METRIC_FIELDS}

    normalized = [
        run if isinstance(run, RunMetrics) else RunMetrics.from_mapping(run)
        for run in runs
    ]
    summary: dict[str, dict[str, float]] = {}
    for field in METRIC_FIELDS:
        values = [float(getattr(item, field)) for item in normalized]
        summary[field] = {
            "median": float(statistics.median(values)),
            "max": float(max(values)),
        }
    return summary


@dataclass(frozen=True)
class MetricsSummary:
    """Median and max operational metrics for single-call vs multi-agent runs."""

    single_call: dict[str, dict[str, float]]
    multi_agent: dict[str, dict[str, float]]

    @classmethod
    def from_runs(
        cls,
        single_runs: Sequence[RunMetrics | Mapping[str, Any]],
        multi_runs: Sequence[RunMetrics | Mapping[str, Any]],
    ) -> MetricsSummary:
        return cls(
            single_call=_summarize_metric_list(single_runs),
            multi_agent=_summarize_metric_list(multi_runs),
        )

    @classmethod
    def from_pairs(cls, pairs: Sequence[ComparisonPair]) -> MetricsSummary:
        single_runs = [p.single_metrics for p in pairs if p.single_metrics is not None]
        multi_runs = [p.multi_metrics for p in pairs if p.multi_metrics is not None]
        return cls.from_runs(single_runs, multi_runs)

    def to_dict(self) -> dict[str, Any]:
        return {
            SYSTEM_SINGLE: self.single_call,
            SYSTEM_MULTI: self.multi_agent,
        }


def create_blind_packets(
    pairs: Sequence[ComparisonPair],
    *,
    seed: int = 42,
    output_dir: Path | str | None = None,
    key_path: Path | str | None = None,
) -> tuple[list[BlindPacket], dict[str, Any]]:
    """Blind and deterministically shuffle comparison pairs, optionally writing packets and sealed key.

    When ``output_dir`` is provided:
    - Blind packets are written to ``<output_dir>/blind_packets/<pair_id>.json``.
    - Sealed answer key is written separately to ``key_path`` (or ``<output_dir>/answer_key.json``),
      never inside ``blind_packets/``.
    """
    seen_ids: set[str] = set()
    for pair in pairs:
        if not pair.pair_id or pair.pair_id in seen_ids:
            raise ValueError(f"Invalid or duplicate pair_id: {pair.pair_id!r}")
        seen_ids.add(pair.pair_id)

    rng = random.Random(seed)
    ordered_pairs = list(pairs)
    rng.shuffle(ordered_pairs)

    packets: list[BlindPacket] = []
    pair_key: dict[str, dict[str, str]] = {}

    for pair in ordered_pairs:
        single_clean = sanitize_blind_text(pair.single_report)
        multi_clean = sanitize_blind_text(pair.multi_report)
        if rng.random() < 0.5:
            report_a, report_b = single_clean, multi_clean
            mapping = {"A": SYSTEM_SINGLE, "B": SYSTEM_MULTI}
        else:
            report_a, report_b = multi_clean, single_clean
            mapping = {"A": SYSTEM_MULTI, "B": SYSTEM_SINGLE}

        packets.append(
            BlindPacket(
                pair_id=pair.pair_id,
                ticker=pair.ticker,
                as_of=pair.as_of,
                report_a=report_a,
                report_b=report_b,
            )
        )
        pair_key[pair.pair_id] = mapping

    answer_key: dict[str, Any] = {
        "seed": seed,
        "pairs": pair_key,
    }

    if output_dir is not None:
        base = Path(output_dir)
        packets_dir = base / "blind_packets"
        packets_dir.mkdir(parents=True, exist_ok=True)
        for packet in packets:
            target = packets_dir / f"{packet.pair_id}.json"
            target.write_text(
                json.dumps(packet.to_dict(), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

        sealed_key_path = Path(key_path) if key_path is not None else base / "answer_key.json"
        if sealed_key_path.resolve().parent == packets_dir.resolve():
            raise ValueError("answer_key.json must be stored separately from blind_packets/")
        sealed_key_path.parent.mkdir(parents=True, exist_ok=True)
        sealed_key_path.write_text(
            json.dumps(answer_key, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    return packets, answer_key


def _extract_pair_key_map(answer_key: Mapping[str, Any]) -> Mapping[str, Mapping[str, str]]:
    if "pairs" in answer_key and isinstance(answer_key["pairs"], Mapping):
        return answer_key["pairs"]
    return answer_key


def _validate_rating_block(block: Any, *, pair_id: str, label: str) -> dict[str, int]:
    if not isinstance(block, Mapping):
        raise ValueError(f"Missing or invalid rating block {label!r} for pair {pair_id!r}")
    validated: dict[str, int] = {}
    for dim in SCORE_DIMENSIONS:
        val = block.get(dim)
        if isinstance(val, bool) or not isinstance(val, int) or val < 0 or val > 2:
            raise ValueError(
                f"Rating {pair_id!r}.{label}.{dim} must be an integer in 0..2, got {val!r}"
            )
        validated[dim] = val
    return validated


def score_evaluations(
    scores: list[dict[str, Any]],
    answer_key: dict[str, Any],
    *,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
) -> dict[str, Any]:
    """Unblind reviewer ratings and evaluate against the AC-09 pass criteria.

    Each score entry must contain:
      {
        "pair_id": "...",
        "A": {"evidence_accuracy": 0..2, "counterargument": 0..2, "observable_signal": 0..2},
        "B": {"evidence_accuracy": 0..2, "counterargument": 0..2, "observable_signal": 0..2},
      }

    Pass criteria:
    1. Multi-agent evidence errors (sum of ``2 - evidence_accuracy``) do NOT increase
       relative to single-call (``multi_evidence_errors <= single_evidence_errors``).
    2. At least ``pass_threshold`` (default 0.70, e.g. >= 7 of 10 pairs) show strictly
       higher combined ``(counterargument + observable_signal)`` for multi-agent.
    """
    if not (0.0 < pass_threshold <= 1.0):
        raise ValueError(f"pass_threshold must be in (0, 1], got {pass_threshold!r}")
    if not scores:
        raise ValueError("scores must be a non-empty list")

    key_map = _extract_pair_key_map(answer_key)
    seen_pairs: set[str] = set()

    single_evidence_errors = 0
    multi_evidence_errors = 0
    evidence_regressions = 0
    improved_pairs = 0
    tied_pairs = 0
    regressed_pairs = 0
    per_pair: list[dict[str, Any]] = []

    for entry in scores:
        if not isinstance(entry, Mapping):
            raise ValueError("Each score entry must be a mapping")
        pair_id = entry.get("pair_id")
        if not isinstance(pair_id, str) or not pair_id:
            raise ValueError(f"Invalid pair_id in score entry: {pair_id!r}")
        if pair_id in seen_pairs:
            raise ValueError(f"Duplicate pair_id in scores: {pair_id!r}")
        if pair_id not in key_map:
            raise ValueError(f"pair_id {pair_id!r} not found in answer_key")
        seen_pairs.add(pair_id)

        mapping = key_map[pair_id]
        sys_a = mapping.get("A")
        sys_b = mapping.get("B")
        if {sys_a, sys_b} != VALID_SYSTEMS:
            raise ValueError(f"Invalid answer_key mapping for pair {pair_id!r}: {mapping!r}")

        rating_a = _validate_rating_block(entry.get("A"), pair_id=pair_id, label="A")
        rating_b = _validate_rating_block(entry.get("B"), pair_id=pair_id, label="B")

        by_system = {sys_a: rating_a, sys_b: rating_b}
        single_r = by_system[SYSTEM_SINGLE]
        multi_r = by_system[SYSTEM_MULTI]

        s_err = 2 - single_r["evidence_accuracy"]
        m_err = 2 - multi_r["evidence_accuracy"]
        single_evidence_errors += s_err
        multi_evidence_errors += m_err
        if m_err > s_err:
            evidence_regressions += 1

        s_comb = single_r["counterargument"] + single_r["observable_signal"]
        m_comb = multi_r["counterargument"] + multi_r["observable_signal"]
        delta = m_comb - s_comb
        if delta > 0:
            improved_pairs += 1
        elif delta == 0:
            tied_pairs += 1
        else:
            regressed_pairs += 1

        per_pair.append(
            {
                "pair_id": pair_id,
                "single_evidence_accuracy": single_r["evidence_accuracy"],
                "multi_evidence_accuracy": multi_r["evidence_accuracy"],
                "single_combined": s_comb,
                "multi_combined": m_comb,
                "combined_delta": delta,
                "improved": delta > 0,
            }
        )

    total_pairs = len(per_pair)
    improvement_rate = improved_pairs / total_pairs
    evidence_errors_not_increased = multi_evidence_errors <= single_evidence_errors
    meets_improvement_threshold = improvement_rate + 1e-12 >= pass_threshold
    passed = evidence_errors_not_increased and meets_improvement_threshold

    return {
        "passed": passed,
        "total_pairs": total_pairs,
        "improved_pairs": improved_pairs,
        "tied_pairs": tied_pairs,
        "regressed_pairs": regressed_pairs,
        "improvement_rate": round(improvement_rate, 4),
        "pass_threshold": pass_threshold,
        "meets_improvement_threshold": meets_improvement_threshold,
        "single_evidence_errors": single_evidence_errors,
        "multi_evidence_errors": multi_evidence_errors,
        "evidence_regressions": evidence_regressions,
        "evidence_errors_not_increased": evidence_errors_not_increased,
        "per_pair": per_pair,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AlphaCouncil AC-09 blind comparison scoring harness."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    score_cmd = sub.add_parser(
        "score",
        help="Unblind reviewer scores against answer_key.json and evaluate pass criteria.",
    )
    score_cmd.add_argument(
        "--scores",
        type=Path,
        required=True,
        help="Path to JSON list of blinded A/B reviewer scores.",
    )
    score_cmd.add_argument(
        "--key",
        type=Path,
        required=True,
        help="Path to sealed answer_key.json.",
    )
    score_cmd.add_argument(
        "--metrics",
        type=Path,
        default=None,
        help="Optional JSON file containing {'single_call': [...], 'multi_agent': [...]} run metrics.",
    )
    score_cmd.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_PASS_THRESHOLD,
        help=f"Minimum fraction of improved pairs required to pass (default: {DEFAULT_PASS_THRESHOLD}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "score":
        scores_payload = json.loads(args.scores.read_text(encoding="utf-8"))
        key_payload = json.loads(args.key.read_text(encoding="utf-8"))
        result = score_evaluations(
            scores_payload,
            key_payload,
            pass_threshold=args.threshold,
        )
        if args.metrics is not None:
            metrics_payload = json.loads(args.metrics.read_text(encoding="utf-8"))
            summary = MetricsSummary.from_runs(
                metrics_payload.get(SYSTEM_SINGLE, []),
                metrics_payload.get(SYSTEM_MULTI, []),
            )
            result["metrics"] = summary.to_dict()

        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["passed"] else 1

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
