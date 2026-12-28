"""Deterministic report renderer for synthetic and live market snapshots. No model calls or data fetching."""
import re
from collections.abc import Iterable
from urllib.parse import quote, urlsplit

from .contracts import AgentState, Fact, METRICS, ROLES

RENDERER_VERSION = "1.0"
SECTIONS = ("summary", "risk", "opinions", "debate", "evidence", "sources")
ALLOWED_SOURCE_HOSTS = frozenset({"data.alpaca.markets", "data.sec.gov", "www.sec.gov"})

ROLE_NAMES = {"fundamental": "재무", "technical": "기술", "value": "장기 가치", "skeptic": "회의적 검토"}
STATUS = {"COMPLETED": "완료", "DEGRADED": "일부 누락", "INSUFFICIENT_EVIDENCE": "판정 보류"}
FEED_LABELS = {
    "synthetic": "synthetic (합성 데이터)",
    "iex": "IEX 기준 (단일 거래소)",
    "sip": "SIP 기준",
}
FEED_DISCLAIMERS = {
    "synthetic": "> 가상 기업과 고정된 응답으로 만든 개발 예제입니다. 실제 종목의 투자 의견이 아닙니다.",
    "iex": "> 시세는 IEX 기준 (단일 거래소)이며 미국 전체 시장 통합 종가가 아닙니다. 정보 제공 목적이며 투자 자문이 아닙니다.",
    "sip": "> 시세는 SIP 기준입니다. 정보 제공 목적이며 투자 자문이 아닙니다.",
}
NEWS_STATUS = {
    "OK": "OK (수집 완료)",
    "EMPTY": "EMPTY (해당 기간 기사 없음)",
    "UNAVAILABLE": "UNAVAILABLE (수집 불가)",
}

_BEARER_RE = re.compile(r"(?i)\b(Bearer)\s+[A-Za-z0-9._\-+/=]{6,}")
_SECRET_KV_RE = re.compile(
    r"(?i)\b(api[_-]?key|api[_-]?secret|access[_-]?token|auth[_-]?token|secret[_-]?key|"
    r"apca-api-key-id|apca-api-secret-key|authorization|token|secret|password|passwd|pwd)"
    r"\b(\s*[=:]\s*)([^\s&;,\"'<>]+)"
)
_KEY_PREFIX_RE = re.compile(r"\b(?:PK[A-Z0-9]{16,}|AK[A-Z0-9]{16,}|sk-[A-Za-z0-9_-]{16,})\b")
_URL_USERINFO_RE = re.compile(r"(?i)(https?://)([^/\s@]+)@")
_WHITESPACE_CTRL_RE = re.compile(r"[\r\n\t]+")
_WWW_RE = re.compile(r"(?i)\bwww\.")
_UNSAFE_CODE_RE = re.compile(r"[<>|`\[\]\r\n]")


def display(fact: Fact) -> str:
    if fact.value is None:
        return f"데이터 없음 ({fact.missing_reason})"
    if fact.unit == "ratio":
        return f"{fact.value:.2%}"
    unit = {"USD": " USD", "multiple": "배", "point": "점"}[fact.unit]
    return f"{fact.value:,.2f}{unit}"


def refs(ids: Iterable[str]) -> str:
    return " ".join(f"`{i}`" for i in ids)


def scrub_secrets(text: str) -> str:
    """Redact common API keys, tokens, credentials, and URL userinfo."""
    cleaned = _URL_USERINFO_RE.sub(r"\1[REDACTED]@", text)
    cleaned = _BEARER_RE.sub(r"\1 [REDACTED]", cleaned)
    cleaned = _SECRET_KV_RE.sub(r"\1\2[REDACTED]", cleaned)
    cleaned = _KEY_PREFIX_RE.sub("[REDACTED]", cleaned)
    return cleaned


def escape_untrusted(text: str) -> str:
    """Safely escape untrusted external text for Markdown prose and tables."""
    cleaned = scrub_secrets(text).replace("\x00", "")
    cleaned = _WHITESPACE_CTRL_RE.sub(" ", cleaned).strip()
    cleaned = cleaned.replace("://", "&#58;//")
    cleaned = _WWW_RE.sub("www&#46;", cleaned)
    cleaned = cleaned.replace("\\", "\\\\")
    cleaned = cleaned.replace("<", "&lt;").replace(">", "&gt;")
    cleaned = cleaned.replace("|", "&#124;")
    for ch in ("[", "]", "`", "*", "_"):
        cleaned = cleaned.replace(ch, f"\\{ch}")
    return cleaned


def _format_code(text: str) -> str:
    cleaned = _WHITESPACE_CTRL_RE.sub(" ", scrub_secrets(text).replace("\x00", "")).strip()
    if cleaned and not _UNSAFE_CODE_RE.search(cleaned) and "://" not in cleaned:
        return f"`{cleaned}`"
    return escape_untrusted(cleaned)


def _format_source_ref(ref: str) -> str:
    cleaned = _WHITESPACE_CTRL_RE.sub(" ", scrub_secrets(ref).replace("\x00", "")).strip()
    parsed = urlsplit(cleaned)
    if (
        parsed.scheme == "https"
        and parsed.hostname in ALLOWED_SOURCE_HOSTS
        and parsed.username is None
        and parsed.password is None
    ):
        safe_url = quote(cleaned, safe=":/?#@!$&'*+,;=-._~%")
        safe_url = safe_url.replace("(", "%28").replace(")", "%29")
        label = f"{parsed.hostname}{parsed.path}"
        if parsed.query:
            label = f"{label}?{parsed.query}"
        return f"[{escape_untrusted(label)}]({safe_url})"
    if parsed.scheme in ("http", "https", "javascript", "data", "ftp") or "://" in cleaned:
        return escape_untrusted(cleaned)
    return _format_code(cleaned)


def _display_safe(fact: Fact) -> str:
    if fact.value is None:
        return f"데이터 없음 ({escape_untrusted(fact.missing_reason or '')})"
    return display(fact)


def _ordered_roles(keys: Iterable[str]) -> list[str]:
    key_set = set(keys)
    ordered = [r for r in ROLES if r in key_set]
    ordered.extend(sorted(r for r in key_set if r not in ROLES))
    return ordered


def _render_summary(state: AgentState) -> list[str]:
    snap, risk = state.snapshot, state.risk
    session_info = f"요청일 {snap.as_of} · 거래일 {snap.session_date}"
    if snap.session_date != snap.as_of:
        session_info += " (직전 완료 거래일)"
    lines = [
        f"# {snap.ticker} · {snap.session_date} 리서치 검증 보고서",
        "",
        FEED_DISCLAIMERS[snap.feed],
        "",
        f"**{STATUS[state.status]}**　|　{risk.verdict or '종합 의견 없음'}　|　{FEED_LABELS[snap.feed]}",
        "",
        f"{session_info}　|　기준 시각 {snap.cutoff.isoformat()}　|　뉴스 {NEWS_STATUS[snap.news_status]}",
        "",
        f"{risk.rationale.text} {refs(risk.rationale.evidence_ids)}".rstrip(),
        "",
    ]
    if risk.verdict is not None:
        lines.extend([f"신뢰도 {risk.confidence:.2f} · 보정된 수익 확률을 뜻하지 않습니다.", ""])
    for role in _ordered_roles(state.failures.keys()):
        label = ROLE_NAMES.get(role, escape_untrusted(role))
        lines.extend([f"> **{label}** · {escape_untrusted(state.failures[role])}", ""])
    return lines


def _render_risk(state: AgentState, *, explicit: bool) -> list[str]:
    scenarios = state.risk.scenarios
    if not scenarios:
        if explicit:
            return ["## 먼저 확인할 위험", "", "판정 보류로 시나리오가 없습니다."]
        return []
    lines = ["## 먼저 확인할 위험", "", "| 손실 가능성 | 다시 검토할 신호 | 근거 |", "| --- | --- | --- |"]
    for item in scenarios:
        lines.append(f"| {item.loss} | {item.signal} | {refs(item.evidence_ids)} |")
    return lines


def _render_opinions(state: AgentState, *, explicit: bool) -> list[str]:
    if not state.opinions:
        if explicit:
            return ["## 독립 의견", "", "유효한 독립 의견이 없습니다."]
        return []
    lines = ["## 독립 의견", ""]
    for role in _ordered_roles(state.opinions.keys()):
        opinion = state.opinions[role]
        label = ROLE_NAMES.get(role, role)
        lines.extend([f"**{label} · {opinion.stance} · {opinion.confidence:.2f}**", ""])
        for claim in opinion.key_points + opinion.risk_factors:
            lines.append(f"- {claim.text} {refs(claim.evidence_ids)}")
        lines.append("")
    return lines


def _render_debate(state: AgentState, *, explicit: bool) -> list[str]:
    if not state.debate:
        if explicit:
            return ["## 반론과 재반박", "", "진행된 토론이 없습니다."]
        return []
    lines = ["## 반론과 재반박", ""]
    for turn in state.debate:
        lines.append(
            f"- **{turn.side}-{turn.round}** → `{turn.reply_to}`　"
            f"{turn.argument.text} {refs(turn.argument.evidence_ids)}"
        )
    return lines


def _render_evidence(state: AgentState) -> list[str]:
    snap = state.snapshot
    lines = [
        "## 근거 대장",
        "",
        "| ID | 항목 | 값 | 기간 | 수식 | 출처 |",
        "| --- | --- | ---: | --- | --- | --- |",
    ]
    for key in METRICS:
        fact = snap.facts[key]
        lines.append(
            f"| `{key}` | {METRICS[key][0]} | {_display_safe(fact)} | "
            f"{escape_untrusted(fact.period)} | {_format_code(fact.formula)} | "
            f"{refs(fact.source_ids)} |"
        )
    lines.extend(["", f"뉴스 상태: {NEWS_STATUS[snap.news_status]}"])
    for item in snap.news:
        headline = escape_untrusted(item.headline)
        summary = escape_untrusted(item.summary)
        body = f"{headline} · {summary}" if summary else headline
        lines.extend(["", f"- `{item.id}`　{body}　`{item.source_id}`"])
    return lines


def _render_sources(state: AgentState, renderer_version: str) -> list[str]:
    snap = state.snapshot
    lines = ["## 원자료와 실행 기록", ""]
    for key in sorted(snap.sources.keys()):
        src = snap.sources[key]
        provider = escape_untrusted(src.provider)
        ref_str = _format_source_ref(src.ref)
        lines.append(
            f"- `{key}` · {provider} · {ref_str} · "
            f"공개 {src.available_at.isoformat()} · 수집 {src.collected_at.isoformat()}"
        )
    lines.extend([
        "",
        f"실행 `{state.run_id}` · 렌더러 v{renderer_version} · 스키마 v{snap.schema_version} · {FEED_LABELS[snap.feed]}",
    ])
    return lines


def render_report(
    state: AgentState,
    *,
    renderer_version: str = RENDERER_VERSION,
    section: str | None = None,
) -> str:
    """Render a deterministic Markdown report for synthetic or live market states."""
    if renderer_version != RENDERER_VERSION:
        raise ValueError(f"지원하지 않는 렌더러 버전입니다: {renderer_version}")
    if section is not None and section not in SECTIONS:
        raise ValueError(f"알 수 없는 섹션입니다: {section}")

    if section == "summary":
        return "\n".join(_render_summary(state)).rstrip() + "\n"
    if section == "risk":
        return "\n".join(_render_risk(state, explicit=True)).rstrip() + "\n"
    if section == "opinions":
        return "\n".join(_render_opinions(state, explicit=True)).rstrip() + "\n"
    if section == "debate":
        return "\n".join(_render_debate(state, explicit=True)).rstrip() + "\n"
    if section == "evidence":
        return "\n".join(_render_evidence(state)).rstrip() + "\n"
    if section == "sources":
        return "\n".join(_render_sources(state, renderer_version)).rstrip() + "\n"

    blocks = [
        _render_summary(state),
        _render_risk(state, explicit=False),
        _render_opinions(state, explicit=False),
        _render_debate(state, explicit=False),
        _render_evidence(state),
        _render_sources(state, renderer_version),
    ]
    rendered_blocks = ["\n".join(block).strip() for block in blocks if block]
    return "\n\n".join(rendered_blocks).rstrip() + "\n"


def render(state: AgentState) -> str:
    snap, risk = state.snapshot, state.risk
    if snap.feed != "synthetic" or snap.ticker != "DEMO":
        raise ValueError("오프라인 예제는 DEMO 전용입니다.")
    lines = [
        f"# {snap.ticker} · {snap.session_date} 리서치 검증 보고서", "",
        "> 가상 기업과 고정된 응답으로 만든 개발 예제입니다. 실제 종목의 투자 의견이 아닙니다.", "",
        f"**{STATUS[state.status]}**　|　{risk.verdict or '종합 의견 없음'}　|　{snap.feed}　|　기준 {snap.cutoff.isoformat()}", "",
        f"{risk.rationale.text} {refs(risk.rationale.evidence_ids)}", "",
    ]
    if risk.verdict:
        lines.extend([f"예시 신뢰도 {risk.confidence:.2f} · 수익 확률을 뜻하지 않습니다.", ""])
    for role, reason in state.failures.items():
        lines.extend([f"> **{ROLE_NAMES.get(role, role)}** · {reason}", ""])
    if risk.scenarios:
        lines += ["## 먼저 확인할 위험", "", "| 손실 가능성 | 다시 검토할 신호 | 근거 |", "| --- | --- | --- |"]
        for item in risk.scenarios:
            lines.append(f"| {item.loss} | {item.signal} | {refs(item.evidence_ids)} |")
    if state.opinions:
        lines += ["", "## 독립 의견", ""]
        for role, opinion in state.opinions.items():
            lines += [f"**{ROLE_NAMES[role]} · {opinion.stance} · {opinion.confidence:.2f}**", ""]
            for claim in opinion.key_points + opinion.risk_factors:
                lines.append(f"- {claim.text} {refs(claim.evidence_ids)}")
            lines.append("")
    if state.debate:
        lines += ["## 반론과 재반박", ""]
        for t in state.debate:
            lines += [f"- **{t.side}-{t.round}** → `{t.reply_to}`　{t.argument.text} {refs(t.argument.evidence_ids)}"]
    lines += ["", "## 근거 대장", "", "| ID | 항목 | 값 | 기준 | 출처 |", "| --- | --- | ---: | --- | --- |"]
    for key, fact in snap.facts.items():
        lines.append(f"| `{key}` | {METRICS[key][0]} | {display(fact)} | {fact.period} | {refs(fact.source_ids)} |")
    for n in snap.news:
        lines += ["", f"`{n.id}`　{n.headline} · {n.summary}　`{n.source_id}`"]
    lines += ["", "## 원자료와 실행 기록", ""]
    for key, src in snap.sources.items():
        lines.append(f"- `{key}` · {src.provider} · `{src.ref}` · 공개 {src.available_at.isoformat()} · 수집 {src.collected_at.isoformat()}")
    lines += ["", f"실행 `{state.run_id}` · 지표 수식 v1 · 정보 시점 및 응답 모두 예시"]
    return "\n".join(lines).rstrip() + "\n"
