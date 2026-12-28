# AlphaCouncil · 구현 설계와 데이터 계약

[기획서](../PRD-AlphaCouncil.md) · [데이터 선택·지표 수식](data.md) · [인수 테스트](backlog.md) · [검증된 상태 예시](../examples/state.json)

## 1. 구현 경계

| 계층 | S0에서 작동하는 부분 | 미국 MVP에서 추가할 부분 |
| --- | --- | --- |
| 입력 | `demo.py`의 네 가지 합성 사례 | 티커와 기준일, 거래 일정, 공급자 설정 |
| 수집·연산 | `fixture.py`가 고정 입력을 읽고 `metrics.py`가 지표 계산 | 시세·공시·뉴스 수집 프로세스, 분할 보정, 원자료 대조 |
| 추론 | `pipeline.py`에서 분석가별 고정 JSON 검증, 정해진 찬반 발언과 위험 응답 사용 | Ollama 호출, 프롬프트 로딩, 모든 역할의 재시도, 동시성 제어 |
| 검증·출력 | `contracts.py`의 교차 검사, `report.py`의 DEMO 전용 렌더링 | 실데이터 내용 검증, 안전한 외부 텍스트 표시, 수식별 근거 링크 |
| 저장·복구 | SQLite 체크포인트와 최종 결과 저장, 실행 ID 조회 | 중단 재개 CLI, 호출별 감사 이력, 저장 복구와 검토 대기 |

[LangGraph의 StateGraph](https://docs.langchain.com/oss/python/langgraph/graph-api)를 사용한다. 아래는 MVP 목표 흐름이다. S0는 한 라운드의 두 발언을 한 노드에서 처리한다.

```mermaid
flowchart TD
    A[티커와 기준일 검사] --> B[수집기 · 가격과 공시와 뉴스]
    B --> C[코드 계산과 시점 검증]
    C --> D{필수 지표 충족}
    D -->|예| E[독립 분석가 네 명]
    E --> F{유효 의견 세 개 이상}
    F -->|예| G[Bull]
    G --> H[Bear]
    H --> I{라운드 상한 도달}
    I -->|아니요| G
    I -->|예| J[리스크 매니저]
    D -->|아니요| K[판정 보류]
    F -->|아니요| K
    G -->|최종 실패| K
    H -->|최종 실패| K
    J -->|검증 실패| K
    J -->|검증 통과| L[최종 상태 검증]
    K --> L
    L --> M[보고서와 감사 기록 저장]
    M --> N{검토 대기 설정}
    N -->|꺼짐| O[종료]
    N -->|켜짐| P[승인 또는 거절 기록]
    P --> O
```

### 권한과 데이터 흐름

1. **수집기**만 시세·공시·뉴스용 인증 정보를 읽는다. 등록된 호스트와 읽기 경로만 허용하고 임의 URL, 리다이렉트, 주문 호스트를 거부한다. 사용자 입력을 URL 전체로 사용하지 않는다.
2. **실행기**가 수집 응답을 검증하고 출처가 연결된 스냅샷 하나를 확정한다. 분석가에게는 공통 지침, 자신의 역할, 스냅샷 사본, 출력 스키마만 준다. 토론자는 검증을 마친 의견·발언만 추가로 받는다.
3. **모델 어댑터**는 기본적으로 로컬 추론 주소에만 연결한다. 도구 호출, 웹 검색, 파일 경로, 수집기 환경 변수를 제공하지 않는다. 실제 격리 시험에서는 수집기와 별도 프로세스에 최소 환경 변수만 넘기고 네트워크 정책으로 외부 연결 차단을 확인한다.
4. 뉴스 제목과 요약은 신뢰하지 않는 데이터로 전달한다. 기사 속 지시와 링크를 실행하지 않는다. 프로그램이 허용한 출처만 링크로 만들고 외부 문자열의 HTML, Markdown 제어문자와 표 구분자를 이스케이프한다.
5. **렌더러**는 검증된 결과를 정해진 순서로 출력한다. 보고서 작성을 위해 모델을 추가 호출하지 않는다. 주문·외부 전송 모듈은 배포하지 않는다.

## 2. 데이터 계약

동작하는 정의는 [contracts.py](../src/alphacouncil/contracts.py), 채워진 JSON은 [state.json](../examples/state.json)을 기준으로 한다. `schema_version=1.0`에서는 알 수 없는 속성, 숫자 문자열의 암묵적 변환, NaN과 무한대를 거부한다. 계약이 바뀌면 저장 상태 버전과 읽기 변환을 함께 추가한다.

| 타입 | 필수 필드와 의미 |
| --- | --- |
| `MarketSnapshot` | 티커, 요청일 `as_of`, 실제 `session_date`, 종료 시각 `cutoff`, `feed`, `sources`, `facts`, `news_status`, `news`, `schema_version` |
| `Source` | 제공자 `provider`, 원자료 경로·접수번호 `ref`, 해당 버전의 공개 시각 `available_at`, 수집 시각 `collected_at` |
| `Fact` | `value`는 유한 실수 또는 null. `unit`, `period`, `formula`, `source_ids`를 포함한다. 결측 시 `missing_reason`을 채운다. |
| `NewsItem` | `id`, `headline`, `summary`, `source_id`. 뉴스 ID와 지표 키는 겹치지 않는다. |
| `Claim` | `text`는 1~240자, `evidence_ids`는 서로 다른 유효 근거 1~5개. 판정 보류 사유에만 빈 근거를 허용한다. |
| `AgentOpinion` | `role`, `stance`, `confidence`, `key_points`, `risk_factors`. 근거가 없으면 중립·0점·두 빈 배열로 응답하고 실패 목록으로 이동한다. |
| `DebateTurn` | `side`, `round`, `reply_to`, `argument: Claim`. `debate` 배열이 발언 순서를 보존한다. |
| `RiskAssessment` | `verdict`, `confidence`, `rationale`, `scenarios`. 판정 시 `loss`, `signal`, `evidence_ids` 조합 세 개를 요구한다. |
| `AgentState` | `run_id`, `snapshot`, `max_rounds`, `opinions`, `failures`, `debate_round`, `debate`, `risk`, `status`를 한 번 더 검증한 최종 결과다. |

실행 중에는 `Work`에 현재까지 확보한 필드만 둔다. `snapshot`과 `terminal`은 직렬화한 JSON, `opinions`와 `attempts`는 역할별 맵, `debate`는 순서가 있는 배열이다. 체크포인트가 중간 상태를 저장하고 최종 상태는 `AgentState`를 통과해야 한다. 최종 의견은 `risk.verdict` 한 곳에서 읽는다.

### 실제 주장 한 건의 이동

```json
{
  "text": "종가가 단기 이동평균보다 높다.",
  "evidence_ids": ["close", "sma20"]
}
```

1. 모델은 금액을 쓰지 않는다. 검증기는 키의 존재와 결측 여부, 단위와 출처를 확인한다.
2. 렌더러가 `close`와 `sma20`을 찾아 **118.87 USD**, **112.17 USD**로 표시한다. 두 값 모두 합성 시세 `px`에 연결된다.
3. 출시 전에는 원시 종가로 평균을 다시 계산해 저장 값과 대조한다. 가격의 대소 관계 등 기계 검증이 가능한 주장은 비교 연산자와 양쪽 키를 별도 구조로 받아 검사한다.
4. 숫자 문자와 출처 ID 검사는 문장의 참까지 보증하지 않는다. 한글로 풀어 쓴 수량, 문맥에 맞지 않는 인용, 표현만 다른 동일 위험은 검토 표본에서 사람이 따로 판정한다.

## 3. 모델 호출 규칙

```python
class MarketProvider(Protocol):
    def snapshot(self, ticker: str, as_of: date) -> MarketSnapshot: ...

class ModelProvider(Protocol):
    def generate(self, *, role: str, messages: list[dict], schema: dict,
                 model: str, timeout_s: int, max_tokens: int) -> str: ...
```

프로토콜은 구현할 인터페이스다. 공급자별 요청 변환은 어댑터에 둔다. [Ollama 호환 엔드포인트](https://docs.ollama.com/api/openai-compatibility)로 `POST /v1/chat/completions`를 호출하고 [구조화 출력](https://docs.ollama.com/capabilities/structured-outputs)에 맞춰 역할의 JSON Schema를 전달한다. 모델이 반환한 메시지 본문은 `model_validate_json`과 근거 검사를 차례로 통과해야 한다.

| 역할 | 보고 답할 질문 | 독립 실행·입력 규칙 |
| --- | --- | --- |
| fundamental | 연 매출과 이익 대비 가격이 무엇을 시사하는가 | 다른 분석가 의견은 전달하지 않음 |
| technical | 종가와 이동평균, 변동성의 방향이 일치하는가 | 같은 스냅샷, 자체 대화 이력 없음 |
| value | 장기 보유 가정 중 확인되지 않은 것은 무엇인가 | 비교 자료가 없으면 안전마진을 단정하지 않음 |
| skeptic | 긍정적 가정이 무너질 조건은 무엇인가 | 없는 악재를 만들어내지 않음 |
| bull / bear | 상대가 놓친 근거는 무엇인가 | 검증된 의견과 직전 발언을 인용해 반박 |
| risk | 가장 강한 반론을 반영해도 결론이 유지되는가 | 전체 검증 발언, 원자료, 손실과 경보의 연결 확인 |

- [공통 지침](../prompts/common.md)과 역할 파일을 조합한다. `roles.toml`에 등록한 활성 분석가별로 같은 계약을 사용한다. 역할 ID와 파일 경로를 검사하고 사용한 본문 버전을 감사 기록에 보존한다. S0에서는 프롬프트 파일을 읽지 않는다.
- 기본 `MAX_CONCURRENCY=1`, 검증 후 2까지 허용한다. `Send`로 분기할 경우 역할 ID 기준으로 결과를 합치며 같은 키의 다른 결과는 오류로 처리한다. 순서가 달라져도 보고서의 역할 순서는 고정한다.
- 라운드 하나는 Bull과 Bear 각 한 번이다. 기본 경로는 `skeptic → bull-1 → bear-1 → bull-2 → bear-2`다. skeptic이 실패하면 value의 위험 주장을 처음에 검토한다. Bear 검증 성공 뒤에만 카운터를 올린다. 한 라운드에서는 Bull의 직접 재반박이 생략된다.
- `R`라운드, 분석가 `A`명에서 정상 호출은 `A + 2R + 1`회다. 기본 4명과 2라운드는 9회, 재시도 포함 최대 27회다. 역할이 늘어나면 실행 전 총예산을 재검증한다.
- 단일 어댑터에서만 최초 1회와 추가 2회를 허용한다. 파싱·스키마·근거 오류는 오류 코드와 잘못된 필드만 알려 재요청한다. SDK와 그래프 자체의 중첩 재시도를 끈다. 시간 초과와 일시 장애도 같은 예산을 쓴다. 인증 실패는 즉시 중지한다.
- 출력 상한은 분석가·토론자 각각 800토큰, 위험 평가 1,200토큰으로 시작한다. 기본 최대 출력 예산은 `(8 × 800 + 1,200) × 3 = 22,800`토큰이다. 입력은 별도 계측하고 초과 시 뉴스 요약부터 줄인다. 필수 지표나 반박 대상이 잘릴 경우 보류한다.
- 로컬 모델은 사용 가능한 설치 목록에서 지정한다. 개발 초기에 3개 스키마의 실제 응답, 제한 시간, 메모리 사용을 측정한다. 동일 계약을 통과한 클라우드 프로필만 설정으로 선택할 수 있다. 자동 전환은 금지하고 외부 전송 여부, 입력 제한, 예상 비용을 명시한다.

## 4. 판정 우선순위

위에서부터 먼저 해당하는 행을 적용한다. 실패를 정상 관망 의견으로 변환하지 않는다.

| 조건 | 동작 | 최종 상태 |
| --- | --- | --- |
| 미완료 세션, 미래 요청, 잘못된 티커나 설정 | 원인 출력 후 호출 없이 종료 | 입력 거절 |
| 스냅샷이 유효하지만 종가가 양수가 아니거나 종가·20일선·연 매출 증가율이 결측 | 분석 시작 전 보류하고 결측 사유 공개 | `INSUFFICIENT_EVIDENCE` |
| 기본 분석가 유효 의견 3개 미만 | 성공한 의견만 보존하고 토론 생략 | `INSUFFICIENT_EVIDENCE` |
| 토론 한쪽 최종 실패, 순서 오류, 위험 검증 실패, 시나리오 부족 | 완료된 발언 보존, 의견 null, 신뢰도 0, 시나리오 빈 배열 | `INSUFFICIENT_EVIDENCE` |
| 위 조건 통과 후 분석가 실패, 선택 지표 결측 또는 뉴스 장애 | 누락을 상단에 적고 검증된 의견만 제공 | `DEGRADED` |
| 모든 검사 통과. 뉴스 조회 결과 0건도 허용 | 근거와 최종 의견 게시 | `COMPLETED` |
| 파일·DB 저장 장애 또는 복원 불가능한 상태 오류 | 성공 표시 금지, 마지막 체크포인트와 오류 코드 보존 | 운영 상태 `FAILED` |

운영 오류는 제품 판정과 별도 관리한다. 모델의 `confidence`는 0~1 사이의 자기평가이며 보정된 수익 확률이 아니다. 종합 의견은 평균 신뢰도나 찬성 표의 수로 만들지 않는다.

## 5. 이력과 복구

S0의 `runs/audit.db`에는 실행별로 `run_id`, 시작 시각, 티커, 기준일, 사례, 상태, 의견, 소요 시간, 분석가 시도 횟수, 전체 상태 JSON, 원문 Markdown을 저장한다. `runs/checkpoints.db`는 [LangGraph 체크포인트](https://docs.langchain.com/oss/python/langgraph/persistence)용이다. `thread_id=run_id`로 양쪽을 연결한다.

미국 MVP에서는 다음을 추가한다.

- `run_events(run_id, node, role, round, attempt, code, model, prompt_version, latency_ms, input_tokens, output_tokens)`. 모든 키를 명시하고 최초 요청 전 시도 번호를 예약한다. 재개 시 기존 예산을 이어 쓴다.
- `run_inputs(run_id, schema_version, config_json, calendar_version, source_manifest, snapshot_json)`. 비밀값을 제외하고 공급자가 허용한 자료만 보존한다. 원본 보관이 금지되면 참조와 검증 정보만 남기고 재계산 제약을 표시한다.
- 실행 ID별 저장은 한 번만 확정한다. DB에 최종 원문과 상태를 먼저 커밋하고 파일은 임시 경로에서 완성한 뒤 이름을 바꾼다. 파일 쓰기 실패 시 같은 DB 원문으로 내보내기만 재시도한다.
- 재조회는 저장 원문을 읽는다. 재생은 저장 상태와 당시 렌더러 버전으로 다시 만들어 비교한다. 모델 재분석은 새 실행 ID를 만든다. S0의 `--show`는 재생 일치까지 확인한다.
- `REVIEW_GATE=true`일 때 별도 노드에서 [interrupt와 Command](https://docs.langchain.com/oss/python/langgraph/interrupts)를 사용한다. 승인 또는 거절은 별도 검토 상태에만 기록한다. 재개 시 노드가 처음부터 실행되므로 저장 작업을 게이트 앞에 둔다. 어느 경로에도 주문이나 알림 전송이 없다.
