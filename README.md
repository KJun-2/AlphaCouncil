# AlphaCouncil

**미국 주식 한 종목을 입력해 판단의 근거와 반론, 다시 확인할 신호를 추적하는 로컬 리서치 도구**의 기획서와 개발 시작 예제다. 한국 주식은 미국 버전의 검증이 끝난 뒤 확장한다.

**[기획서 읽기](PRD-AlphaCouncil.md)**　·　**[가상 종목 보고서 보기](examples/report.md)**　·　**[첫 이슈 AC-01 시작하기](docs/backlog.md#ac-01)**

| 알고 싶은 것 | 문서와 파일 |
| --- | --- |
| 왜 이 제품을 만들고 어디까지 출시할까 | [제품 기획서](PRD-AlphaCouncil.md) |
| 모델이 근거 없는 수치를 만들거나 응답에 실패하면 어떻게 할까 | [구현 설계와 판정 규칙](docs/system.md) |
| 시세·공시·뉴스를 어떤 기준으로 수집하고 계산할까 | [미국 데이터 명세와 원문 링크](docs/data.md) |
| 오늘 무엇부터 만들고 언제 완료로 볼까 | [개발 이슈 9개와 출시 검사 13개](docs/backlog.md) |
| 입력에서 결과까지 어떤 값이 전달될까 | [합성 입력](examples/input.json) → [최종 상태](examples/state.json) → [보고서](examples/report.md) |
| 어떤 계약과 프롬프트를 쓰게 될까 | [Pydantic 정의](src/alphacouncil/contracts.py) · [JSON Schema](examples/agent-state.schema.json) · [공통 지침](prompts/common.md) · [설정 초안](.env.example) |

## 지금 실행하기

Windows PowerShell에서 이 파일이 있는 폴더를 연다. Python 3.13과 [uv](https://docs.astral.sh/uv/)로 검증했다. 첫 패키지 설치에는 네트워크가 필요할 수 있다. 설치 후 예제는 API 키와 Ollama 없이 실행된다.

```powershell
uv sync --frozen --python 3.13
uv run --frozen python demo.py
uv run --frozen python -m unittest discover -s tests -v
```

실행하면 고유한 실행 ID와 `COMPLETED HOLD`, 결과 경로가 출력된다. `runs/<실행 ID>/report.md`에서 보고서를 열고 `state.json`에서 같은 값의 출처를 확인한다. 기본 결과는 준비한 가상 응답이다.

### 실패를 직접 확인하기

```powershell
uv run --frozen python demo.py --case invalid
uv run --frozen python demo.py --case missing
uv run --frozen python demo.py --case risk-fail
uv run --frozen python demo.py --rounds 1
uv run --frozen python demo.py --history
```

| 실행 사례 | 기대 출력 | 확인할 차이 |
| --- | --- | --- |
| 기본값 `ok` | `COMPLETED HOLD` | 독립 의견 4개, 찬반 발언 4개, 손실 시나리오 3개 |
| `invalid` | `DEGRADED HOLD` | 기술 분석 응답이 세 번 깨져 해당 의견만 제외 |
| `missing` | `INSUFFICIENT_EVIDENCE NO_VERDICT` | 전년 매출이 없어 분석과 토론을 시작하지 않음 |
| `risk-fail` | `INSUFFICIENT_EVIDENCE NO_VERDICT` | 토론을 마쳐도 위험 평가 실패 시 판정을 내리지 않음 |
| `--rounds 1` | `COMPLETED HOLD` | Bull과 Bear 발언이 각각 한 번으로 종료 |

`uv run --frozen python demo.py --show 실행ID`에서 마지막 인수를 이력에 표시된 실제 ID로 바꾸면 과거 보고서와 저장된 상태를 대조해 출력한다. 이력은 `runs/audit.db`에, 진행 중 체크포인트는 `runs/checkpoints.db`에 기록한다.

## 현재 구현의 범위

- **실제로 동작한다**　[지표 계산](src/alphacouncil/metrics.py), JSON·근거·발언 순서 검증, 분석가 재시도, [LangGraph 흐름](src/alphacouncil/pipeline.py), [Markdown 렌더링](src/alphacouncil/report.py), SQLite 저장과 조회. 계산 11건, 계약 13건, 흐름 4건으로 총 28건을 검사한다.
- **준비한 값이다**　[가상 종목과 역할별 응답](src/alphacouncil/fixture.py), 점수와 경보다. 합성 입력을 바꿔도 고정된 문장이 시장 상황에 맞춰 달라지지 않는다. 실제 가격이나 다른 종목에 사용하지 않는다.
- **앞으로 구현한다**　미국 시장 수집기, 실제 Ollama 추론, 역할 파일 로딩, 의미와 수식의 추가 대조, 강제 종료 후 재개, 검토 대기. `.env.example`은 설계안이며 현재 예제에 키를 입력할 필요가 없다. 자동 주문 기능은 없다.

첫 작업은 [거래 세션과 공개 시각 검사](docs/backlog.md#ac-01)다. 예제의 계약을 유지한 채 자료 수집과 추론을 한 계층씩 교체한다.
