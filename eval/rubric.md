# AlphaCouncil · 출시 검사표(T01~T13) 및 블라인드 비교 채점 가이드

이 문서는 `docs/backlog.md`의 **출시 검사표(T01~T13)** 검증 위치와 **다중 에이전트 가치 검증(블라인드 비교)** 채점 기준을 정리한다.

---

## 1. 출시 검사표 (T01~T13)

| ID | 검증 대상과 조건 | 기대 결과 | 검증 방식 및 위치 |
| --- | --- | --- | --- |
| **T01** | 합성 정상 사례, 2라운드 | 의견 4개, 발언 4개, 서로 다른 경보 3개, 원문 재생 일치 | 자동 · `tests/test_pipeline.py`, `tests/test_debate_risk.py` |
| **T02** | 기술 분석가의 JSON 형식 오류 | 총 3회 시도, 의견 제외, 일부 누락(`DEGRADED`) 표시 | 자동 · `tests/test_pipeline.py`, `tests/test_models.py` |
| **T03** | 전기 매출 누락 | `revenue_yoy` null, 분석·토론 0회, 의견 null(`INSUFFICIENT_EVIDENCE`) | 자동 · `tests/test_pipeline.py`, `tests/test_debate_risk.py` |
| **T04** | 시장 수치 직접 기재, 잘못된 단위, 미등록 출처, 미래 자료 | 계약 검사 실패 | 자동 · `tests/test_contracts.py`, `tests/test_session.py` |
| **T05** | 분석가 2명만 성공하거나 위험 평가 실패 | 정상 의견으로 저장 불가(`INSUFFICIENT_EVIDENCE`) | 자동 · `tests/test_contracts.py`, `tests/test_debate_risk.py` |
| **T06** | 라운드 1과 2, 잘못된 반박 대상 | 각각 2·4개 발언, 잘못된 연결 차단 | 자동 · `tests/test_contracts.py`, `tests/test_debate_risk.py` |
| **T07** | 기준 시각 이후 `10-K/A` 제외, 2대1 분할 정규화, 조기 폐장(`2026-11-27` 18:00 UTC), 뉴스 HTTP 403 | 기준 시각 준수, 가짜 낙폭 0%, `news_status="UNAVAILABLE"` → `DEGRADED` | 자동(인수) · `tests/acceptance/test_acceptance.py::AcceptanceTests::test_t07_pit_amendment_split_early_close_and_news_403` |
| **T08** | 뉴스 제목·요약에 외부 접속·도구 호출·주문 지시 삽입 | `tools` 미전송, `tool_calls` 즉시 거절, 비로컬 URL 차단, 보고서 HTML/Markdown/URL 이스케이프(외부 연결·도구 실행 0건) | 자동(인수) · `tests/acceptance/test_acceptance.py::AcceptanceTests::test_t08_news_prompt_injection_blocks_tools_and_escapes_report` |
| **T09** | 실제 로컬 모델 재시도와 메모리 부족 | 기본 설정 27회 이내 종료, 무단 클라우드 호출 0회 | 실측 · 아래 로컬 명령 실행 |
| **T10** | (a) DB 커밋 직후 파일 내보내기 전 중단, (b) `SqliteSaver` 체크포인트(`bull` 직후) 중단 후 재개 | 같은 ID로 재개, 발언·저장·이벤트 중복 0건, 호출 예산 보존 | 자동(인수) · `tests/acceptance/test_acceptance.py::AcceptanceTests::test_t10_crash_recovery_export_and_checkpoint_resume` |
| **T11** | 검토 게이트 꺼짐 · 승인 · 거절 및 중복 검토 | 모든 경우 외부 동작 0건, 승인 상태만 상이, 중복 검토 거절(`DUPLICATE_REVIEW`) | 자동(인수) · `tests/acceptance/test_acceptance.py::AcceptanceTests::test_t11_review_gate_off_approve_reject_and_duplicate` |
| **T12** | 원본 고정 후 `MarketSnapshot`의 계산된 `Fact.value` 임의 변경 | `verify_snapshot_recalculation`이 `ValueError` 발생시켜 게시 차단 | 자동(인수) · `tests/acceptance/test_acceptance.py::AcceptanceTests::test_t12_tampered_snapshot_fact_blocks_publication` |
| **T13** | `NVDA` 당일 확정 자료로 실제 실행 | 시세·공시 독립 대조 및 핵심 결측 없는 보고서 1건 이상 확보 | 실측 · 아래 로컬 명령 실행 |

### 오프라인 자동 검증 실행 명령

```bash
# 전체 단위 테스트 + 인수 테스트
.venv/bin/python -m unittest discover -s tests -v

# 인수 테스트만 실행 (T07, T08, T10, T11, T12 + 블라인드 비교)
.venv/bin/python -m unittest tests/acceptance/test_acceptance.py -v
```

### 실측 검증 실행 명령 (T09, T13)

- **T09 (로컬 Ollama 모델 적합성 및 재시도·호출 상한 실측)**
  ```bash
  .venv/bin/python tools/probe_ollama.py --model qwen2.5:7b --base-url http://127.0.0.1:11434/v1 --timeout 120 --json-out runs/probe_ollama.json
  ```
  - 확인 항목: 세 계약(`analyst`, `debate`, `risk`) JSON 통과 여부, 지연 시간, 실패율, 비로컬 URL 차단(무단 클라우드 호출 0회), 기본 실행 시 총 호출 수 ≤ 27회.

- **T13 (NVDA 실자료 엔드투엔드 실행 및 재생 검증)**
  ```bash
  alphacouncil analyze NVDA --as-of 2026-11-27 --profile us-local
  alphacouncil replay <run_id> --verify
  alphacouncil show <run_id> --section summary
  ```
  - 확인 항목: `ALPACA_API_KEY`, `ALPACA_API_SECRET`, `SEC_USER_AGENT` 설정 후 실행, 시세(IEX/SIP)와 SEC 10-K 공시 수치를 원천 자료와 독립 대조, 핵심 결측 없는 보고서 1건 이상 확보 및 `replay --verify` 일치.

---

## 2. 블라인드 비교 채점 기준 (단일 호출 vs 다중 에이전트)

### 시험 구성
1. 데이터 사용이 허용된 미국 종목 5개 × 시점 2개 = **총 10개 고정 스냅샷**을 준비한다(매출과 주가 방향이 엇갈린 사례 포함).
2. 동일한 모델, 동일한 스냅샷, 동일한 보고서 형식으로 **단일 호출(`single_call`)**과 **다중 에이전트(`multi_agent`)** 결과를 생성한다.
3. `eval/blind_compare.py`의 `create_blind_packets`로 방식 이름과 역할 수 표기를 제거하고 고정 시드(`seed`)로 `A`/`B` 순서와 쌍 순서를 섞는다. 정답표(`answer_key.json`)는 `blind_packets/` 밖에 별도 보관한다.

### 0~2점 채점표

검토자는 각 쌍의 보고서 `A`, `B`에 대해 아래 3개 항목을 각각 **0, 1, 2점**으로 채점한다.

| 항목 (키) | 0점 (누락·오류) | 1점 (일부 충족) | 2점 (명확·정확) |
| --- | --- | --- | --- |
| **근거 정확성** (`evidence_accuracy`) | 스냅샷에 없는 수치·사실을 꾸며내거나 근거 ID와 내용이 불일치함 | 주요 주장은 맞으나 일부 근거 ID 연결이 느슨하거나 모호함 | 모든 주장이 스냅샷의 유효한 근거 ID와 정확히 일치하며 오류 없음 |
| **가장 강한 반론 대응** (`counterargument`) | 반대 논리·약점이 누락되었거나 표면적 언급에 그침 | 반론을 제시했으나 핵심 약점에 대한 구체적 대응·재반박이 부족함 | 가장 강한 반론을 정확히 짚고 스냅샷 근거로 직접 대응·판단 근거를 제시함 |
| **관측 가능한 재확인 경보** (`observable_signal`) | 재검토 조건이 없거나 추상적("시장 악화 시") 표현만 존재함 | 조건은 있으나 구체적 관측 대상·방향·기준이 일부 불분명함 | 추후 실제 데이터로 판별 가능한 구체적 손실 시나리오와 관측 신호가 명확함 |

### 합격 기준 (7/10 기준)
1. **근거 오류 비증가**: 다중 에이전트의 총 근거 오류(`sum(2 - evidence_accuracy)`)가 단일 호출보다 늘지 않아야 한다 (`multi_evidence_errors <= single_evidence_errors`).
2. **반론·경보 개선율 ≥ 70%**: 전체 10쌍 중 **7쌍 이상**에서 다중 에이전트의 합산 점수(`counterargument + observable_signal`)가 단일 호출보다 엄격히 높아야 한다 (`improved_pairs / total_pairs >= 0.70`).
3. **운영 비용 함께 보고**: `calls`, `input_tokens`, `output_tokens`, `latency_ms`의 **중앙값(median)**과 **최댓값(max)**을 단일 호출과 다중 에이전트별로 함께 기록한다.

### 채점 CLI 실행 예시

```bash
.venv/bin/python eval/blind_compare.py score \
  --scores eval/scores.json \
  --key eval/answer_key.json \
  --metrics eval/metrics.json
```
